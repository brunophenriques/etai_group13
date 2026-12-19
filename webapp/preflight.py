"""Read-only trusted-manifest checks. Never deserialize, train, download or repair.

Run from any directory with the repository importable: python -B -m webapp.preflight.
The reviewed manifest is the trust anchor; checksums do not authenticate its origin.
"""

import argparse
from copy import deepcopy
from datetime import date
from hashlib import sha256
from importlib import metadata
import json
import math
from pathlib import Path, PurePosixPath
import platform
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "webapp/artifact_manifest.json"


def classification_profile(config):
    """Project editable YAML onto the profile required by the pinned classifier."""
    delivery = deepcopy(config["classification_delivery"])
    finalist = delivery["finalists"]["models"]["logistic_regression"]
    delivery.update(model="logistic_regression",
                    model_file="classification_finalists_logistic_regression.joblib",
                    submission_file="kaggle_submission_finalists_logistic_regression.csv",
                    parameters=deepcopy(finalist["parameters"]))
    preprocessing = deepcopy(config["preprocessing"])
    preprocessing["feature_engineering"] = {
        "enabled": True, "features": deepcopy(delivery["finalists"]["features"])}
    parameters = deepcopy(config["modeling"]["models"]["logistic_regression"]["parameters"])
    parameters.update(finalist["parameters"])
    return {"classification_delivery": delivery, "preprocessing": preprocessing,
            "columns": config["columns"], "validation": config["validation"],
            "anomaly": config["anomaly"], "random_state": config["random_state"],
            "model_parameters": parameters, "threshold": finalist["threshold"]}


def validate_classification_profile(data, manifest):
    """Check the editable YAML fields used by the pinned classifier."""
    try:
        config = yaml.safe_load(data)
        if not isinstance(config, dict):
            raise ValueError("Configuration must be a mapping")
        profile = classification_profile(config)
        canonical = json.dumps(profile, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if sha256(canonical.encode("utf-8")).hexdigest() != manifest["classification_profile_sha256"]:
            raise ValueError("Classification settings are incompatible with the pinned fitted model")
        return config
    except (yaml.YAMLError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid Classification configuration: {error}") from error


def validate_operational_config(data, manifest):
    """Validate settings without loading a fitted model or treating YAML as immutable."""
    try:
        config = validate_classification_profile(data, manifest)
        if config["validation"]["target_horizon_days"] != 90:
            raise ValueError("The target horizon must be 90 days")
        if config["hyperparameter_tuning"]["nested_cv"]["inner"]["target_horizon_days"] != 90:
            raise ValueError("The inner target horizon must be 90 days")
        regression = config["regression"]
        delivery = regression["delivery"]
        if not isinstance(regression["overrides"], dict) or not isinstance(delivery, dict):
            raise ValueError("Regression settings must be mappings")
        effective = deepcopy(config)
        def merge(target, overrides):
            for key, value in overrides.items():
                if isinstance(value, dict) and isinstance(target.get(key), dict):
                    merge(target[key], value)
                else:
                    target[key] = deepcopy(value)
        merge(effective, regression["overrides"])
        if (effective["validation"]["target_horizon_days"] != 90
                or effective["hyperparameter_tuning"]["nested_cv"]["inner"]["target_horizon_days"] != 90):
            raise ValueError("Regression target horizons must both be 90 days")
        model = delivery["model"]
        if not isinstance(model, str) or not model:
            raise ValueError("Regression model must be named")
        models = effective["modeling"]["regression_models"]
        if model not in models or not models[model].get("enabled"):
            raise ValueError("Regression model must be enabled in the configuration")
        parameters = delivery["parameters"]
        if not isinstance(parameters, dict):
            raise ValueError("Regression parameters must be a mapping")
        grid = delivery["alpha_grid"]
        if not isinstance(grid, list) or not grid or any(
                isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x <= 0 for x in grid):
            raise ValueError("Regression alpha grid must contain positive finite values")
        if model == "lasso":
            alpha = parameters.get("alpha")
            if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not math.isfinite(alpha) or alpha <= 0:
                raise ValueError("Lasso alpha must be positive and finite")
        date.fromisoformat(str(delivery["prediction_start"]))
        for field in ("training_sha256", "classification_sha256", "regression_sha256"):
            if field == "regression_sha256" and delivery[field] is None:
                continue  # An explicit trusted hash can be supplied to the CLI.
            if not isinstance(delivery[field], str) or not re.fullmatch(r"[0-9a-f]{64}", delivery[field]):
                raise ValueError(f"Invalid trusted hash: {field}")
        for field in ("model_file", "manifest_file", "classification_model_file", "combined_file"):
            if not isinstance(delivery[field], str) or not delivery[field].strip():
                raise ValueError(f"Invalid Regression delivery path: {field}")
        if delivery.get("returners_file") is not None and (
                not isinstance(delivery["returners_file"], str) or not delivery["returners_file"].strip()):
            raise ValueError("Invalid returners-only output path")
        cleaning = effective["preprocessing"]["invalid_values"]
        if cleaning.get("apply_to_tasks") != ["regression"] or not isinstance(cleaning.get("rules"), list) or not cleaning["rules"]:
            raise ValueError("Invalid Regression cleaning policy")
        if type(cleaning.get("add_correction_indicator")) is not bool:
            raise ValueError("Regression cleaning indicator must be boolean")
        for rule in cleaning["rules"]:
            if (not isinstance(rule, dict) or set(rule) - {"column", "min_value", "sentinel_values", "max_column"}
                    or not isinstance(rule.get("column"), str) or not rule["column"]):
                raise ValueError("Invalid Regression cleaning rule")
            if "max_column" in rule and (not isinstance(rule["max_column"], str) or not rule["max_column"]):
                raise ValueError("Invalid Regression cleaning comparison column")
            if "sentinel_values" in rule and not isinstance(rule["sentinel_values"], list):
                raise ValueError("Regression cleaning sentinels must be a list")
        years = effective["regression_tuning"]["outer_cv_years"]
        holdout = effective["validation"]["holdout_year"]
        if (type(holdout) is not int or not isinstance(years, list) or not years
                or any(type(year) is not int or year >= holdout for year in years)
                or years != sorted(set(years))):
            raise ValueError("Regression validation years must be ordered and before the holdout")
        classifier = delivery["classification_model"]
        if classifier not in config["classification_delivery"]["finalists"]["models"]:
            raise ValueError("Regression delivery classifier is not a configured finalist")
        threshold = config["classification_delivery"]["finalists"]["models"][classifier]["threshold"]
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Regression delivery threshold must be between zero and one")
        return config
    except (yaml.YAMLError, KeyError, TypeError, AttributeError) as error:
        raise ValueError(f"Invalid operational configuration: {error}") from error


def resolve_path(root, relative):
    """Resolve portable manifest paths; reject absolute, traversal and escaped symlinks."""
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Paths must be relative POSIX paths")
    path = PurePosixPath(relative)
    if path.is_absolute() or str(path) != relative or any(part in (".", "..") for part in relative.split("/")):
        raise ValueError("Absolute/traversal paths are forbidden")
    destination = (Path(root) / path).resolve()
    if not destination.is_relative_to(Path(root).resolve()):
        raise ValueError("Path escapes repository")
    return destination


def read_manifest(path, root):
    """Validate the versioned manifest before reading any listed artifact."""
    manifest = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or type(manifest.get("format_version")) is not int or manifest["format_version"] != 1:
        raise ValueError("Unsupported manifest format")
    if not isinstance(manifest.get("python"), str) or not re.fullmatch(r"\d+\.\d+\.\d+", manifest["python"]):
        raise ValueError("Manifest requires an exact Python version")
    if not isinstance(manifest.get("classification_profile_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", manifest["classification_profile_sha256"]):
        raise ValueError("Missing trusted Classification profile fingerprint")
    dependencies = manifest.get("dependencies")
    if not isinstance(dependencies, dict) or not dependencies or any(
        not isinstance(k, str) or not isinstance(v, str) or not k or not v for k, v in dependencies.items()
    ):
        raise ValueError("Invalid dependency requirements")
    records = []
    for group in ("datasets", "artifacts"):
        if not isinstance(manifest.get(group), list) or not manifest[group]:
            raise ValueError(f"Missing {group}")
        for item in manifest[group]:
            if not isinstance(item, dict):
                raise ValueError("Invalid file record")
            if not isinstance(item.get("id"), str) or not item["id"]:
                raise ValueError("Missing record ID")
            resolve_path(root, item.get("path"))
            if not isinstance(item.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"]):
                raise ValueError("Invalid SHA-256")
            if "raw_sha256" in item and (not isinstance(item["raw_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["raw_sha256"])):
                raise ValueError("Invalid raw-source SHA-256")
            if type(item.get("size_bytes")) is not int or item["size_bytes"] < 0:
                raise ValueError("Invalid file size")
            if type(item.get("required")) is not bool:
                raise ValueError("Required flag must be boolean")
            if item.get("hash_mode") not in ("raw", "lf"):
                raise ValueError("Unsupported hash mode")
            if group == "artifacts" and item["hash_mode"] != "raw":
                raise ValueError("Artifact identities require raw-byte hashing")
            if not isinstance(item.get("depends_on"), list):
                raise ValueError("Missing dependency IDs")
            if not isinstance(item.get("metadata", {}), dict):
                raise ValueError("Invalid JSON metadata expectations")
            if any(not isinstance(key, str) or not key or any(not part for part in key.split(".")) for key in item.get("metadata", {})):
                raise ValueError("Invalid JSON metadata path")
            records.append(item)
    ids = [item["id"] for item in records]
    if len(set(ids)) != len(ids) or len({item["path"] for item in records}) != len(records):
        raise ValueError("Duplicate record ID/path")
    for item in records:
        for dependency in item["depends_on"]:
            if not isinstance(dependency, str) or dependency not in ids or dependency == item["id"]:
                raise ValueError("Unknown/self dependency")
    by_id = {item["id"]: item for item in records}
    config_record = by_id.get("config")
    if (config_record is None or config_record not in manifest["datasets"]
            or config_record["path"] != "config.yaml" or not config_record["required"]):
        raise ValueError("Manifest requires the operational config.yaml")
    def visit(identifier, ancestors):
        if identifier in ancestors:
            raise ValueError("Cyclic artifact dependency")
        for dependency in by_id[identifier]["depends_on"]:
            visit(dependency, ancestors | {identifier})
    for identifier in ids:
        visit(identifier, set())
    try:
        model, reference, train = (by_id[name] for name in ("classifier", "shap_reference", "train"))
        expected = reference["metadata"]
        if (model["identity"] != "finalists/logistic_regression:sha256:" + model["sha256"]
                or expected["model_sha256"] != model["sha256"]
                or expected["global.model_id"] != model["identity"]
                or expected["global.reference_id"] != reference["identity"]
                or expected["source_train_sha256"] != train["raw_sha256"]):
            raise ValueError("Inconsistent model/reference/source identities")
        versions = expected["global.versions"]
        if not isinstance(versions, dict) or versions.get("python") != manifest["python"] or any(
            manifest["dependencies"].get(name) != version for name, version in versions.items() if name != "python"
        ):
            raise ValueError("Inconsistent reference dependency requirements")
    except KeyError as error:
        raise ValueError(f"Missing Classification identity metadata: {error}") from error
    return manifest


def check(root=ROOT, manifest_path=MANIFEST, *, version_getter=None, python_version=None):
    """Return diagnostics and readiness without importing ML or loading pickle/joblib.

    Missing optional research outputs are warnings. Present corrupted outputs fail
    integrity verification. LF hashing only normalizes CRLF, preserving other edits;
    the accepted training source also requires its original raw-byte hash.
    """
    result = {"ok": False, "checks": [], "warnings": [], "errors": []}
    try:
        manifest = read_manifest(manifest_path, root)
    except (OSError, ValueError, TypeError) as error:
        result["errors"].append(f"Manifest invalid: {error}. Restore the reviewed manifest; no files were repaired.")
        return result
    version_getter = version_getter or metadata.version
    actual_python = python_version or platform.python_version()
    if actual_python != manifest["python"]:
        result["errors"].append(f"Python: expected {manifest['python']}, found {actual_python}. Use the approved environment.")
    for name, expected in manifest["dependencies"].items():
        try:
            actual = version_getter(name)
        except metadata.PackageNotFoundError:
            actual = "missing"
        if actual != expected:
            result["errors"].append(f"Dependency {name}: expected {expected}, found {actual}. Check requirements in an isolated environment.")
    verified = set()
    present = []
    for item in [*manifest["datasets"], *manifest["artifacts"]]:
        try:
            path = resolve_path(root, item["path"])
            if not path.is_file():
                message = f"{item['id']}: missing {item['path']}. "
                if item["required"]:
                    result["errors"].append(message + "Provision the trusted file; do not auto-generate or overwrite outputs.")
                else:
                    result["warnings"].append(message + "Optional retrospective output; not needed for interactive inference.")
                continue
            data = path.read_bytes()
            hashed = data.replace(b"\r\n", b"\n") if item["hash_mode"] == "lf" else data
            if item["id"] == "config" and item["path"] == "config.yaml":
                validate_classification_profile(data, manifest)
                try:
                    validate_operational_config(data, manifest)
                except ValueError as error:
                    result["errors"].append(f"operational configuration: {error}")
                result["warnings"].append("Operational training settings do not change an already fitted model; the webapp uses its pinned artifacts.")
            elif sha256(hashed).hexdigest() != item["sha256"] or len(hashed) != item["size_bytes"]:
                raise ValueError("hash/size mismatch; restore trusted bytes (check Git line endings for source data)")
            if item.get("raw_sha256") and sha256(data).hexdigest() != item["raw_sha256"]:
                raise ValueError("raw source hash mismatch; accepted SHAP requires CRLF checkout bytes; do not rewrite the reference")
            # Only trusted JSON bytes are interpreted. The joblib is NEVER loaded.
            if item.get("metadata"):
                payload = json.loads(data.decode("utf-8"))
                for dotted, expected in item["metadata"].items():
                    actual = payload
                    for part in dotted.split("."):
                        actual = actual[part]
                    if actual != expected:
                        raise ValueError(f"inconsistent metadata: {dotted}")
            verified.add(item["id"])
            present.append(item)
            if item["id"] == "config" and item["path"] == "config.yaml":
                result["checks"].append("config: validated pinned Classification profile; operational settings checked separately")
            else:
                result["checks"].append(f"{item['id']}: verified {item['path']}")
        except (OSError, ValueError, TypeError, KeyError) as error:
            result["errors"].append(f"{item['id']}: {error}. No file was loaded as a model or repaired.")
    for item in present:
        missing = [name for name in item["depends_on"] if name not in verified]
        if missing:
            messages = result["errors"] if item["required"] else result["warnings"]
            messages.append(f"{item['id']}: dependencies not verified: {', '.join(missing)}")
    # Regression is optional for classification readiness, but combined readiness
    # requires independently verified manifest, runtime versions and model bytes.
    regression_errors = []
    try:
        from hashlib import sha256 as digest
        info = json.loads((Path(root) / "webapp/regression_manifest.json").read_text(encoding="utf-8"))
        artifact = info["artifact"]
        expected = "5d9c9e69713fc133be7f5c9768610b65855a87cc5d4486658b30631747bfd0de"
        if (artifact["sha256"] != expected or info["target"] != "spend_next_90d"
                or info["unit"] != "EUR" or info["selected_alpha"] != 100
                or len(info["selected_features"]) != 34
                or info["verified_runtime_versions"] != {"numpy": "2.5.5", "pandas": "3.1.1"}):
            raise ValueError("Regression manifest mismatch")
        if actual_python != info["python"] or any(
                version_getter(name) != info["verified_runtime_versions"].get(name, expected_version)
                for name, expected_version in info["versions"].items()):
            raise ValueError("Regression runtime version mismatch")
        candidate = Path(root) / "models/regression_candidate.joblib"
        payload = candidate.read_bytes()
        if digest(payload).hexdigest() != expected or len(payload) != artifact["bytes"]:
            raise ValueError("Regression artifact hash/size mismatch")
        result["checks"].append("regression: manifest, runtime and artifact bytes verified")
    except (OSError, ValueError, TypeError, KeyError, metadata.PackageNotFoundError) as error:
        regression_errors.append(f"Regression unavailable: {error}")
        result["warnings"].extend(regression_errors)
    result["classification_ready"] = not any(
        not error.startswith("operational configuration:") for error in result["errors"])
    result["combined_ready"] = result["classification_ready"] and not regression_errors
    result["ok"] = not result["errors"]
    result["checks"].append("Metadata/hash verification only: no model deserialization or inference. Run real-artifact acceptance separately.")
    return result


def main(argv=None):
    """Print actionable read-only diagnostics; exit 0 on success and 1 on failure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print machine-readable diagnostics")
    args = parser.parse_args(argv)
    result = check()
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for key, label in (("checks", "OK"), ("warnings", "WARN"), ("errors", "ERROR")):
            for message in result[key]:
                print(f"{label}: {message}")
        print("PASS" if result["ok"] else "FAIL")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
