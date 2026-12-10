"""Stage 03 - Temporal partitioning and label availability.

Invoked repeatedly by evaluation/tuning; RFECV retains its distinct split policy.

Outer and tuning-inner temporal splits with a strict label-availability embargo.

Outer windows include both endpoints; tuning-inner windows are half-open. Keep
these conventions distinct: sharing this module does not unify the split policies.
RFECV retains its own feature-count search splits in src.feature_selection.
"""

import pandas as pd


VALID_STRATEGIES = {"expanding_window", "sliding_window"}


def temporal_split(
    df: pd.DataFrame,
    validation_start: str,
    validation_end: str,
    date_column: str = "purchase_date",
    horizon_days: int = 90,
    strategy: str = "expanding_window",
    train_years: int | None = None,
):
    """Separate purchases while excluding labels unavailable at validation start.

    Parameters:
        df: Transaction DataFrame with nonmissing parseable dates and disjoint row
            indices.
        validation_start: Inclusive validation start, convertible to Timestamp.
        validation_end: Inclusive validation end, convertible to Timestamp.
        date_column: Date column to split on.
        horizon_days: Nonnegative target-observation horizon.
        strategy: expanding_window or sliding_window.
        train_years: Positive calendar-year training length required in sliding mode.

    Returns:
        tuple[DataFrame, DataFrame]: Copies of training and validation rows.

    Notes:
        Training requires date + horizon < validation_start, strictly. Sliding adds a
        calendar-year lower bound. Invalid dates/settings and overlapping row indices
        fail rather than weaken the embargo.
    """
    if date_column not in df.columns:
        raise KeyError(f"Missing date column: {date_column}")

    dates = pd.to_datetime(df[date_column], errors="raise")
    if dates.isna().any():
        raise ValueError("Temporal splitting requires non-missing dates.")

    start = pd.Timestamp(validation_start)
    end = pd.Timestamp(validation_end)
    if start > end:
        raise ValueError("validation_start must be <= validation_end")
    if horizon_days < 0:
        raise ValueError("horizon_days must be non-negative")
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unsupported validation strategy: {strategy}")

    train_mask = dates + pd.Timedelta(days=horizon_days) < start
    if strategy == "sliding_window":
        if isinstance(train_years, bool) or not isinstance(train_years, int) or train_years < 1:
            raise ValueError("sliding_window requires train_years >= 1")
        train_start = start - pd.DateOffset(years=train_years)
        train_mask &= dates >= train_start

    validation_mask = dates.between(start, end, inclusive="both")
    train_df = df.loc[train_mask].copy()
    validation_df = df.loc[validation_mask].copy()

    if not train_df.index.intersection(validation_df.index).empty:
        raise AssertionError("Train and validation rows overlap.")
    if not train_df.empty:
        latest_label_date = (
            pd.to_datetime(train_df[date_column]).max()
            + pd.Timedelta(days=horizon_days)
        )
        if not latest_label_date < start:
            raise AssertionError("Training contains labels unavailable at validation start.")

    return train_df, validation_df


def temporal_cv(
    df: pd.DataFrame,
    validation_years,
    horizon_days: int = 90,
    strategy: str = "expanding_window",
    train_years: int | None = None,
):
    """Yield yearly outer folds using the label-availability rule.

    Parameters:
        df: Dated transaction DataFrame using purchase_date.
        validation_years: Iterable of years in the requested yield order.
        horizon_days: Label-observation horizon.
        strategy: Expanding or sliding training policy.
        train_years: Calendar-year lookback for sliding mode.

    Yields:
        generator: Tuples (year, train_fold, validation_fold).

    Notes:
        Calls temporal_split for each calendar year; empty train/validation folds
        raise. Uses purchase_date internally, not a configurable column parameter.
    """
    for year in validation_years:
        train_fold, val_fold = temporal_split(
            df,
            validation_start=f"{year}-01-01",
            validation_end=f"{year}-12-31",
            horizon_days=horizon_days,
            strategy=strategy,
            train_years=train_years,
        )
        if train_fold.empty or val_fold.empty:
            raise ValueError(
                f"Empty training or validation fold for {year} "
                f"(strategy={strategy}, train_years={train_years})."
            )
        yield year, train_fold, val_fold


def make_inner_folds(train_df, config):
    """Build tuning validation windows entirely inside an outer training portion.

    Parameters:
        train_df: Outer training rows with nonmissing purchase_date.
        config: Nested inner window/count/minimum-size settings and matching target
            horizon.

    Returns:
        list[dict]: Chronological folds with train, val, validation_start,
        validation_end.

    Notes:
        Inner validation is [start, end), unlike inclusive outer windows. Training
        labels finish strictly before each start; undersized windows are skipped and
        no valid windows raises. Does not implement RFECV cutoffs.
    """
    settings = config["hyperparameter_tuning"]["nested_cv"]["inner"]
    strategy = settings["strategy"]
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Unsupported inner CV strategy: {strategy}")

    max_splits = int(settings["max_splits"])
    window_days = int(settings["validation_window_days"])
    step_days = int(settings["step_days"])
    horizon_days = int(settings["target_horizon_days"])
    min_train = int(settings["min_train_rows"])
    min_val = int(settings["min_validation_rows"])

    if min(max_splits, window_days, step_days, min_train, min_val) <= 0 or horizon_days < 0:
        raise ValueError("Invalid inner CV configuration.")
    if horizon_days != int(config["validation"]["target_horizon_days"]):
        raise ValueError("Inner and outer target horizons must match.")

    train_years = None
    if strategy == "sliding_window":
        # By default, the same sliding-window length is used inside and outside.
        train_years = int(
            settings.get("train_years", config["validation"]["sliding_window"]["train_years"])
        )
        if train_years < 1:
            raise ValueError("inner train_years must be >= 1")

    df = train_df.copy()
    df["purchase_date"] = pd.to_datetime(df["purchase_date"], errors="raise")
    if df["purchase_date"].isna().any():
        raise ValueError("Inner CV contains missing purchase dates.")
    df = df.sort_values("purchase_date")
    if df.empty:
        raise ValueError("Cannot create inner folds from empty outer training data.")

    end = df["purchase_date"].max().normalize() + pd.Timedelta(days=1)
    folds = []

    for offset in range(max_splits):
        val_end = end - pd.Timedelta(days=offset * step_days)
        val_start = val_end - pd.Timedelta(days=window_days)

        dates = df["purchase_date"]
        train_mask = dates + pd.Timedelta(days=horizon_days) < val_start
        if strategy == "sliding_window":
            train_start = val_start - pd.DateOffset(years=train_years)
            train_mask &= dates >= train_start

        val_mask = (dates >= val_start) & (dates < val_end)
        inner_train = df.loc[train_mask].copy()
        inner_val = df.loc[val_mask].copy()

        if len(inner_train) < min_train or len(inner_val) < min_val:
            continue

        latest_label_date = inner_train["purchase_date"].max() + pd.Timedelta(days=horizon_days)
        if not latest_label_date < val_start:
            raise AssertionError("Inner train labels overlap validation start.")
        if not inner_train.index.intersection(inner_val.index).empty:
            raise AssertionError("Inner train and validation rows overlap.")

        folds.append({
            "train": inner_train,
            "val": inner_val,
            "validation_start": val_start,
            "validation_end": val_end,
        })

    folds.reverse()
    if not folds:
        raise ValueError(
            "No valid inner folds. Review window sizes and minimum observation requirements."
        )
    return folds
