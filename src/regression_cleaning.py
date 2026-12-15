"""Regression-only invalid input handling from the audited candidate."""

import pandas as pd


def clean_invalid_values(df: pd.DataFrame, config: dict, task=None) -> pd.DataFrame:
    """Treat values that break the rules in ``preprocessing.invalid_values`` as missing.

    Each rule names a column and the values that are impossible for it: below
    ``min_value``, equal to one of ``sentinel_values`` and/or larger than the
    column named in ``max_column``. Invalid values become missing, so the
    existing recovery and imputation steps can fill them.
    Applied only to the tasks listed in ``apply_to_tasks``.
    """
    data = df.copy()
    settings = config["preprocessing"]["invalid_values"]

    if task not in settings["apply_to_tasks"]:
        return data

    allowed_keys = {"column", "min_value", "sentinel_values", "max_column"}

    for rule in settings["rules"]:
        unknown_keys = set(rule) - allowed_keys
        if unknown_keys:
            raise ValueError(f"Unknown invalid-value rule keys: {sorted(unknown_keys)}.")

        column = rule["column"]
        invalid = pd.Series(False, index=data.index)

        if "min_value" in rule:
            invalid |= data[column].notna() & (data[column] < rule["min_value"])

        if "sentinel_values" in rule:
            invalid |= data[column].isin(rule["sentinel_values"])

        if "max_column" in rule:
            invalid |= data[column].notna() & (data[column] > data[rule["max_column"]] + 0.01)

        if settings["add_correction_indicator"]:
            indicator = f"{column}_was_corrected"
            if indicator in data.columns:          # keep flags set by an earlier cleaning step
                invalid_flag = data[indicator].astype(bool) | invalid
            else:
                invalid_flag = invalid
            data[indicator] = invalid_flag.astype(int)

        data.loc[invalid, column] = float("nan")

    return data
