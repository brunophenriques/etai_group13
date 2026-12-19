"""Dry-run packaging checks use temporary Git indexes and synthetic bundle bytes."""

import json
from pathlib import Path
import subprocess

import pytest

from webapp import preflight, submission_check
from webapp.tests.test_preflight import bundle


@pytest.fixture
def package(bundle):
    root, manifest_path, manifest, records = bundle
    target = root / "webapp/artifact_manifest.json"
    manifest_path.replace(target)
    (root / "src").mkdir()
    (root / "src/example.py").write_text("# temporary fixture\n")
    (root / "README.md").write_text("Temporary fixture\n")
    for name in (".gitattributes", ".gitignore", "requirements.txt"):
        (root / name).write_text("# temporary fixture\n")
    policy_path = root / "webapp/submission_allowlist.json"
    policy_path.write_bytes(submission_check.POLICY.read_bytes())
    policy = json.loads(policy_path.read_text())
    for relative in policy["source_files"]:
        path = root / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("temporary source fixture\n")
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    tracked = sorted(set([item["path"] for item in manifest["datasets"]] + policy["source_files"] + ["webapp/artifact_manifest.json", "webapp/submission_allowlist.json", "src/example.py"]))
    subprocess.run(["git", "-C", str(root), "-c", "core.autocrlf=false", "add", "--", *tracked], check=True, capture_output=True)
    def run():
        return submission_check.inventory(root, policy_path, target,
            preflight_check=lambda: preflight.check(root, target, version_getter=lambda name: "1.0", python_version=manifest["python"]))
    return root, records, run


def test_inventory_is_read_only_and_distinguishes_source_artifacts(package, monkeypatch):
    root, records, run = package
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    def forbidden(*args, **kwargs): pytest.fail("Dry run attempted mutation")
    with monkeypatch.context() as guard:
        for name in ("write_bytes", "write_text", "mkdir", "unlink", "rename", "replace"):
            guard.setattr(Path, name, forbidden)
        result = run()
    assert result["ok"] and result["dry_run_only"] and not result["distribution_authorized"]
    assert not result["source_clean"]  # Staged temporary source; not a reviewed commit.
    assert result["artifact_count"] == 5
    assert {item["origin"] for item in result["candidates"]} == {
        "tracked_source", "generated_runtime_artifact", "optional_research_artifact", "competition_artifact",
    }
    dataset = next(item for item in result["candidates"] if item["path"] == "Project_data/train.csv")
    assert dataset["privacy"] == "dataset" and dataset["requires_distribution_approval"]
    evidence = next(item for item in result["candidates"] if item["path"] == "scientific_evidence/regression/phase8j_manifest.json")
    assert evidence["privacy"] == "aggregate_evidence_review" and evidence["requires_distribution_approval"]
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert all(not Path(item["path"]).is_absolute() for item in result["candidates"])


def test_untracked_files_and_tracked_exclusions_do_not_enter_bundle(package):
    root, _, run = package
    (root / "private-untracked.csv").write_text("Never include\n")
    (root / ".env").write_text("fixture secret; never read for inventory")
    subprocess.run(["git", "-C", str(root), "add", ".env"], check=True)
    result = run()
    assert result["ok"] and ".env" in result["excluded_tracked"]
    paths = {item["path"] for item in result["candidates"]}
    assert ".env" not in paths and "private-untracked.csv" not in paths


def test_unknown_tracked_path_blocks_inventory(package):
    root, _, run = package
    (root / "unreviewed.csv").write_text("fixture")
    subprocess.run(["git", "-C", str(root), "add", "unreviewed.csv"], check=True)
    result = run()
    assert not result["ok"] and any("outside approved" in error for error in result["errors"])


def test_required_and_optional_artifacts(package):
    root, records, run = package
    for identifier in ("study_manifest", "study_summary"):
        (root / records[identifier]["path"]).unlink()
    result = run()
    assert result["ok"] and result["artifact_count"] == 3 and result["warnings"]
    (root / records["classifier"]["path"]).write_bytes(b"corrupt")
    result = run()
    assert not result["ok"] and any("hash/size mismatch" in x for x in result["errors"])


def test_required_dataset_must_be_tracked(package):
    root, _, run = package
    subprocess.run(["git", "-C", str(root), "rm", "--cached", "--", "Project_data/train.csv"], check=True, capture_output=True)
    result = run()
    assert not result["ok"] and any("not included as tracked" in x for x in result["errors"])


def test_git_symlink_entry_rejected_without_following(package):
    root, _, run = package
    digest = subprocess.check_output(["git", "-C", str(root), "hash-object", "src/example.py"], text=True).strip()
    subprocess.run(["git", "-C", str(root), "update-index", "--add", "--cacheinfo", f"120000,{digest},src/link"], check=True)
    result = run()
    assert not result["ok"] and any("Non-regular" in x for x in result["errors"])


def test_cli_stdout_only(package, monkeypatch, capsys):
    _, _, run = package
    result = run()
    monkeypatch.setattr(submission_check, "inventory", lambda: result)
    assert submission_check.main(["--json"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run_only"]
    result["ok"] = False
    assert submission_check.main([]) == 1
    assert "No files copied or ZIP created" in capsys.readouterr().out


def test_missing_private_regression_preserves_classification_inventory(package):
    root, _, run = package
    result = run()
    assert result["ok"] and not result["combined_ready"]
    assert not result["regression_explanations_ready"] and not result["full_runtime_ready"]
    assert any("missing private artifact" in warning for warning in result["warnings"])
    assert not any(item["path"].startswith("models/regression_") for item in result["candidates"])


def test_historical_result_is_inventoried_only_with_distribution_review(package):
    root, _, run = package
    result_file = root / "results/validation_predictions.csv"
    result_file.parent.mkdir()
    result_file.write_text("ID,prediction\nfixture,1\n")
    subprocess.run(["git", "-C", str(root), "add", "--", "results/validation_predictions.csv"], check=True)
    result = run()
    record = next(item for item in result["candidates"] if item["path"] == "results/validation_predictions.csv")
    assert record["privacy"] == "historical_results_review"
    assert record["requires_distribution_approval"] and not result["distribution_authorized"]


def test_private_regression_artifact_and_policy_tampering_are_rejected(package):
    root, _, run = package
    artifact = root / "models/regression_candidate.joblib"
    artifact.parent.mkdir(exist_ok=True)
    artifact.write_bytes(b"not a trusted model")
    result = run()
    assert not result["ok"] and any("private artifact hash/size mismatch" in x for x in result["errors"])
    policy = root / "webapp/submission_allowlist.json"
    payload = json.loads(policy.read_text())
    payload["private_runtime_artifacts"][0]["sha256"] = "0" * 64
    policy.write_text(json.dumps(payload))
    result = run()
    assert not result["ok"] and any("identity mismatch" in x for x in result["errors"])
