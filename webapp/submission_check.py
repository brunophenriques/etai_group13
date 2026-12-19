"""Read-only packaging dry run: inventory tracked source and explicit manifest artifacts.

No copying, ZIP creation, deserialization, generation, downloads or Git mutations.
A valid inventory does not establish privacy permission or submission compliance.
"""

import argparse
from fnmatch import fnmatchcase
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess

from . import preflight

ROOT = Path(__file__).resolve().parents[1]
POLICY = ROOT / "webapp/submission_allowlist.json"
PRIVATE_REGRESSION = {
    "regression_model": ("models/regression_candidate.joblib", "5d9c9e69713fc133be7f5c9768610b65855a87cc5d4486658b30631747bfd0de", 300962),
    "regression_shap_reference": ("webapp/artifacts/regression_explanations.json", "afce3f07d2dca7a3c1b13decceb4cb5c1a51572b2451dde31457986b7205bc8f", 7140),
}


def inventory(root=ROOT, policy_path=POLICY, manifest_path=None, *, preflight_check=None):
    """Return proposed paths/provenance/sizes; never read excluded source contents.

    Only Git-tracked regular source files under the allowlist are included. Exact
    manifest artifacts are a separate exception, verified by the existing preflight.
    Untracked files are not scanned or implicitly included. Dirty source is reported
    separately: final packaging must use a reviewed clean commit.
    """
    root = Path(root).resolve()
    manifest_path = manifest_path or root / "webapp/artifact_manifest.json"
    result = {"ok": False, "dry_run_only": True, "source_clean": False,
              "candidates": [], "excluded_tracked": [], "warnings": [], "errors": [],
              "distribution_authorized": False,
              "manual_gates": ["Data/model privacy and recipient approval", "Regression and required terminal workflows", "Browser and macOS acceptance", "Official submission checklist and final extracted-package verification"]}
    try:
        policy = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        if not isinstance(policy, dict) or type(policy.get("format_version")) is not int or policy["format_version"] != 1:
            raise ValueError("Unsupported allowlist format")
        for field in ("source_files", "source_directories", "excluded_directories", "excluded_prefixes", "excluded_name_patterns"):
            if not isinstance(policy.get(field), list) or not policy[field] or any(not isinstance(x, str) or not x for x in policy[field]):
                raise ValueError(f"Invalid policy field: {field}")
        for relative in [*policy["source_files"], *policy["source_directories"], *policy["excluded_prefixes"]]:
            preflight.resolve_path(root, relative)
        private_records = policy.get("private_runtime_artifacts")
        if not isinstance(private_records, list) or len(private_records) != len(PRIVATE_REGRESSION):
            raise ValueError("Invalid private Regression artifact policy")
        records = {}
        for item in private_records:
            if not isinstance(item, dict) or set(item) != {"id", "path", "sha256", "size_bytes"}:
                raise ValueError("Invalid private Regression artifact record")
            expected = PRIVATE_REGRESSION.get(item["id"])
            if item["id"] in records or expected != (item["path"], item["sha256"], item["size_bytes"]):
                raise ValueError("Private Regression identity mismatch")
            preflight.resolve_path(root, item["path"])
            records[item["id"]] = item
        manifest = preflight.read_manifest(manifest_path, root)
        verified = (preflight_check or (lambda: preflight.check(root, manifest_path)))()
        result["errors"].extend(verified["errors"])
        result["warnings"].extend(verified["warnings"])
        dataset_paths = {item["path"] for item in manifest["datasets"]}
        def git(*args):
            return subprocess.check_output(["git", "--no-optional-locks", "-C", str(root), *args], stderr=subprocess.PIPE).decode("utf-8")
        entries = git("ls-files", "--stage", "-z").split("\0")
        result["source_clean"] = not git("status", "--porcelain=v1", "--untracked-files=no").strip()
        if not result["source_clean"]:
            result["warnings"].append("Tracked source has uncommitted changes; use a reviewed clean commit for any later package.")
        selected = set()
        for entry in filter(None, entries):
            header, relative = entry.split("\t", 1)
            mode, _, stage = header.split()
            path = PurePosixPath(relative)
            excluded = (any(part in policy["excluded_directories"] for part in path.parts)
                or any(relative == prefix or relative.startswith(prefix + "/") for prefix in policy["excluded_prefixes"])
                or any(fnmatchcase(path.name, pattern) for pattern in policy["excluded_name_patterns"]))
            if excluded:
                result["excluded_tracked"].append(relative)
                result["warnings"].append(f"Tracked excluded path requires review: {relative}")
                continue
            if mode not in ("100644", "100755") or stage != "0":
                raise ValueError(f"Non-regular or unmerged tracked entry: {relative}")
            if relative not in policy["source_files"] and not any(relative.startswith(prefix + "/") for prefix in policy["source_directories"]):
                raise ValueError(f"Tracked path outside approved source allowlist: {relative}")
            source = preflight.resolve_path(root, relative)
            if not source.is_file() or source.is_symlink() or any(parent.is_symlink() for parent in (root / relative).parents if parent != root and parent.is_relative_to(root)):
                raise ValueError(f"Missing/non-regular source: {relative}")
            data = source.read_bytes()
            record = {"path": relative, "origin": "tracked_source", "size_bytes": len(data), "sha256_raw": sha256(data).hexdigest()}
            if relative in dataset_paths:
                record.update(privacy="dataset", requires_distribution_approval=True)
            elif relative.startswith("scientific_evidence/"):
                record.update(privacy="aggregate_evidence_review", requires_distribution_approval=True)
            elif relative.startswith("results/"):
                # Preserve the historical Classification inventory while making
                # its potentially row-level files subject to explicit review.
                record.update(privacy="historical_results_review", requires_distribution_approval=True)
            else:
                record["privacy"] = "source"
            result["candidates"].append(record)
            selected.add(relative)
        for item in manifest["datasets"]:
            if item["required"] and item["path"] not in selected:
                raise ValueError(f"Required dataset/configuration is not included as tracked source: {item['path']}")
        for relative in [*policy["source_files"], "webapp/artifact_manifest.json", "webapp/submission_allowlist.json"]:
            if relative not in selected:
                raise ValueError(f"Required source metadata is not tracked/included: {relative}")
        for item in manifest["artifacts"]:
            source = preflight.resolve_path(root, item["path"])
            if source.is_file():
                if item["path"] in selected:
                    raise ValueError("Artifact incorrectly classified as source")
                data = source.read_bytes()
                origin = "generated_runtime_artifact" if item["required"] else "optional_research_artifact"
                if item["id"] == "kaggle_classifier":
                    origin = "competition_artifact"
                result["candidates"].append({"path": item["path"], "origin": origin,
                    "size_bytes": len(data), "sha256_raw": sha256(data).hexdigest(), "sha256_expected": item["sha256"], "requires_distribution_approval": True})
        private_verified = set()
        for identifier, item in records.items():
            source = preflight.resolve_path(root, item["path"])
            if not source.is_file():
                result["warnings"].append(f"{identifier}: missing private artifact; Classification remains independent.")
                continue
            data = source.read_bytes()
            if len(data) != item["size_bytes"] or sha256(data).hexdigest() != item["sha256"]:
                result["errors"].append(f"{identifier}: private artifact hash/size mismatch; no artifact was loaded.")
                continue
            if identifier == "regression_shap_reference":
                reference = json.loads(data.decode("utf-8"))
                regression_manifest = json.loads((root / "webapp/regression_manifest.json").read_text(encoding="utf-8"))
                train = next(entry for entry in manifest["datasets"] if entry["id"] == "train")
                versions = reference["versions"]
                if (reference["model_sha256"] != PRIVATE_REGRESSION["regression_model"][1]
                        or regression_manifest["artifact"]["sha256"] != reference["model_sha256"]
                        or reference["source_train_sha256"] != train["raw_sha256"]
                        or reference["selected_features"] != regression_manifest["selected_features"]
                        or versions.get("python") != manifest["python"]
                        or any(manifest["dependencies"].get(k) != v for k, v in versions.items() if k != "python")):
                    raise ValueError("Regression SHAP reference provenance mismatch")
            result["candidates"].append({"path": item["path"], "origin": "generated_runtime_artifact",
                "size_bytes": len(data), "sha256_raw": item["sha256"], "sha256_expected": item["sha256"],
                "requires_distribution_approval": True})
            private_verified.add(identifier)
        result["combined_ready"] = bool(verified.get("combined_ready") and "regression_model" in private_verified)
        result["regression_explanations_ready"] = bool(result["combined_ready"] and "regression_shap_reference" in private_verified)
        result["full_runtime_ready"] = bool(verified.get("classification_ready") and result["regression_explanations_ready"])
        result["candidates"].sort(key=lambda item: item["path"])
        result["total_bytes"] = sum(item["size_bytes"] for item in result["candidates"])
        result["source_count"] = sum(item["origin"] == "tracked_source" for item in result["candidates"])
        result["artifact_count"] = len(result["candidates"]) - result["source_count"]
        result["ok"] = not result["errors"]
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as error:
        result["errors"].append(f"Dry run failed: {error}. No files were copied or packaged.")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print complete candidate inventory to stdout only")
    args = parser.parse_args(argv)
    result = inventory()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(f"DRY RUN: {result.get('source_count', 0)} source files, {result.get('artifact_count', 0)} explicit artifacts, {result.get('total_bytes', 0)} bytes")
        print(f"Tracked source clean: {result['source_clean']}")
        for field in ("warnings", "errors"):
            for message in result[field]: print(f"{field.upper()}: {message}")
        print("Inventory PASS" if result["ok"] else "Inventory FAIL")
        print("No distribution authorized; manual submission gates remain. No files copied or ZIP created.")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
