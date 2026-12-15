"""Write a new combined batch CSV from trusted fitted artifacts."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.classification_delivery import require_new_output, write_atomic
from src.data_loader import PROJECT_ROOT, load_config
from webapp.backend.inference import ClassificationService
from webapp.backend.regression import RegressionService


def write_combined(output):
    require_new_output(Path(output))
    config = load_config()
    classifier = ClassificationService()
    regression = RegressionService()
    classifier.initialize()
    regression.initialize()
    if not classifier.available or not regression.available:
        raise RuntimeError("Both trusted models must be available")
    if classifier.threshold != .425:
        raise ValueError("Unexpected classification threshold")
    test = pd.read_csv(PROJECT_ROOT / config["paths"]["test"], dtype={"ID": "string"})
    sample = pd.read_csv(PROJECT_ROOT / config["classification_delivery"]["sample_submission"], dtype={"ID": "string"})
    ids, expected = pd.Index(test.ID), pd.Index(sample.ID)
    if ids.hasnans or expected.hasnans or not ids.is_unique or not expected.is_unique or len(ids) != len(expected) or not expected.isin(ids).all():
        raise ValueError("Test and sample IDs must match uniquely")
    test = test.set_index("ID").loc[expected].reset_index()
    dates = pd.to_datetime(test.purchase_date, errors="coerce")
    if dates.isna().any() or dates.lt("2025-05-24").any():
        raise ValueError("Invalid prediction date")
    probability = np.asarray(classifier.pipeline.predict(test))
    if probability.shape != (len(test),) or not np.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError("Invalid classification predictions")
    decision = probability >= classifier.threshold
    spend = np.full(len(test), np.nan)
    if decision.any():
        spend[decision] = np.round(regression.predict(test.loc[decision]), 2)
    result = pd.DataFrame({"ID": test.ID, "repeat_purchase_90d": decision.astype(int), "spend_next_90d": spend})
    write_atomic(Path(output), lambda path: result.to_csv(path, index=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New CSV path; existing files are rejected")
    args = parser.parse_args()
    result = write_combined(args.output)
    print(f"Published {len(result)} rows to {args.output}")


if __name__ == "__main__":
    main()
