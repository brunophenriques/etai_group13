"""Audit of the columns that arrive already computed in the CSV (history, rolling windows, targets).

The pipeline tests show that what is *learned* (imputation, scaling, selection) is fitted on the
training fold only. These tests cover the other half: the historical columns of the raw file must
use only the past of each customer, and the targets must be built only from the future.

Only development years are used (the 2024 holdout is excluded by load_development_data), and only
the header of the competition test file is read, never its rows.

Run with pytest, or directly: python -m tests.test_leakage_audit
"""

import numpy as np
import pandas as pd

from src.data_loader import PROJECT_ROOT, load_config, load_development_data

DATE = "purchase_date"
CUSTOMER = "customer_id"
VALUE = "Total a Pagar"
SENTINEL = 1e8  # spend_365d has the placeholder 1,000,000,000 in a few rows


def development_purchases():
    config = load_config()
    data = load_development_data(config)
    data[DATE] = pd.to_datetime(data[DATE], errors="coerce")
    data = data.dropna(subset=[DATE, CUSTOMER])
    return config, data.sort_values([CUSTOMER, DATE]).reset_index(drop=True)


def window_sums(data, days, direction):
    """Sum of VALUE of the same customer's other purchases in the previous/next `days` days.

    The current purchase is never included. Purchases on the same day are ignored in both
    directions so that the result does not depend on their order.
    """
    result = pd.Series(0.0, index=data.index)
    delta = np.timedelta64(days, "D")
    for _, group in data.groupby(CUSTOMER, sort=False):
        dates = group[DATE].to_numpy()
        cumulative = np.concatenate([[0.0], np.cumsum(group[VALUE].to_numpy(dtype=float))])
        if direction == "past":
            low = np.searchsorted(dates, dates - delta, side="left")
            high = np.searchsorted(dates, dates, side="left")
        else:
            low = np.searchsorted(dates, dates, side="right")
            high = np.searchsorted(dates, dates + delta, side="right")
        result.loc[group.index] = cumulative[high] - cumulative[low]
    return result


def share_equal(column, expected, mask):
    return ((column - expected).abs() < 1.0)[mask].mean()


def test_features_do_not_contain_the_targets():
    config, data = development_purchases()
    targets = {config["columns"]["classification_target"], config["columns"]["regression_target"]}
    test_header = pd.read_csv(PROJECT_ROOT / config["paths"]["test"], nrows=0).columns
    assert not targets & set(test_header), "The competition file must not carry the targets."
    assert set(data.columns) - targets <= set(test_header), (
        "Every feature of the development data must exist in the test file."
    )


def test_customer_history_never_decreases():
    _, data = development_purchases()
    for column in ("prior_purchase_count", "prior_total_spend", "customer_tenure_days"):
        decreases = data.groupby(CUSTOMER)[column].diff().dropna().lt(0).mean()
        assert decreases == 0, f"{column} decreases for the same customer ({decreases:.4f})."


def test_prior_total_spend_is_the_sum_of_earlier_purchases():
    _, data = development_purchases()
    groups = data.groupby(CUSTOMER)
    increase = groups["prior_total_spend"].shift(-1) - data["prior_total_spend"]
    known = increase.notna() & (data["prior_total_spend"] < SENTINEL)
    matches = ((increase - data[VALUE]).abs() < 0.5)[known].mean()
    assert matches > 0.97, f"prior_total_spend does not follow the earlier purchases ({matches:.3f})."


def test_rolling_windows_use_only_the_past():
    _, data = development_purchases()
    for days in (30, 90, 180):
        column = data[f"spend_{days}d"]
        valid = column < SENTINEL
        past = window_sums(data, days, "past")
        future = window_sums(data, days, "future")
        informative = valid & ((past > 0) | (future > 0))
        past_match = share_equal(column, past, informative)
        future_match = share_equal(column, future, informative)
        assert past_match > 0.95, f"spend_{days}d does not match the past window ({past_match:.3f})."
        assert future_match < 0.05, f"spend_{days}d matches the future window ({future_match:.3f})."


def test_spend_target_is_built_only_from_later_purchases():
    config, data = development_purchases()
    target = config["columns"]["regression_target"]
    future = window_sums(data, 90, "future")
    # Purchases within 90 days of the end of the development period miss some later rows.
    complete = data[DATE] + pd.Timedelta(days=90) <= data[DATE].max()
    eligible = data[target].notna() & complete
    matches = share_equal(data[target], future, eligible)
    assert matches > 0.9, f"spend_next_90d is not the sum of the next 90 days ({matches:.3f})."


def test_no_single_feature_predicts_the_target_almost_perfectly():
    config, data = development_purchases()
    classification = config["columns"]["classification_target"]
    regression = config["columns"]["regression_target"]
    returners = data[data[classification].eq(1) & data[regression].notna()]
    numeric = returners.select_dtypes("number").drop(columns=[classification, regression, "ID"], errors="ignore")
    numeric = numeric.where(numeric < SENTINEL)
    correlation = numeric.corrwith(returners[regression]).abs().max()
    assert correlation < 0.9, f"A feature has correlation {correlation:.2f} with spend_next_90d."


if __name__ == "__main__":
    for name, function in sorted(globals().items()):
        if name.startswith("test_") and callable(function):
            function()
            print("ok  ", name)
    print("Leakage audit checks passed.")
