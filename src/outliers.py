"""Stage 07 - Optional anomaly scoring.

Also owns the preserved detector-comparison experiment; the stage is currently disabled
by configuration.

Anomaly score (Isolation Forest or LOF) as a learned step of the pipeline.

Same idea as the AnomalyScore step taught in class: a detector is fitted on the
training rows only and its score is appended as ONE extra feature, `anomaly_score`
(higher = more unusual). The score is kept as a feature; no row is ever removed,
because every customer needs a prediction.

Where it runs: right after the feature transformer and BEFORE feature selection, so
the selection can keep or drop the score like any other feature (same order as in
class: preprocessing -> anomaly score -> feature selection -> model). Settings: the
top-level `anomaly` block of config.yaml, with `method: none` switching the step off.

Compare the methods on the same folds:

    python -m src.outliers                      # task from modeling.task
    python -m src.outliers --task regression
"""

from copy import deepcopy

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

METHODS = ("none", "isolation_forest", "lof")
SCORE_COLUMN = "anomaly_score"

# Used when config.yaml has no `anomaly` section (step switched off).
DEFAULTS = {
    "method": "none",
    "n_estimators": 100,
    "n_neighbors": 20,
    "columns": "all",
    "exclude_columns": ["purchase_year"],
    "experiment": {
        "methods": ["none", "isolation_forest", "lof"],
        "models": {
            "classification": ["logistic_regression", "random_forest", "hist_gradient_boosting"],
            "regression": ["ridge", "random_forest", "hist_gradient_boosting"],
        },
    },
}


class AnomalyScore(TransformerMixin, BaseEstimator):
    """Append one learned unusualness feature without removing observations.

    Parameters:
        method: isolation_forest or lof.
        n_estimators: Isolation Forest tree count.
        n_neighbors: LOF neighbor count; should exceed duplicate-row group size.
        columns: all or continuous (more than two training values).
        exclude_columns: Feature suffixes excluded from detection, such as
            purchase_year.
        random_state: Isolation Forest seed.

    Attributes:
        detector_: Fitted novelty detector. used_columns_: Training-selected columns
        or None for arrays. n_features_in_: Original input width.

    Notes:
        Isolation score is negated score_samples, often around 0.5 for ordinary rows.
        LOF uses log(1 + LOF), around 0.7 when LOF is near one, to contain extreme
        values observed up to about 85000. DataFrames retain names/indices; arrays
        receive one extra column. Train only on available training rows.
    """

    def __init__(self, method="isolation_forest", n_estimators=100, n_neighbors=20,
                 columns="all", exclude_columns=(), random_state=None):
        self.method = method
        self.n_estimators = n_estimators
        self.n_neighbors = n_neighbors
        self.columns = columns
        self.exclude_columns = exclude_columns
        self.random_state = random_state

    # column handling
    def _choose_columns(self, X):
        """Select detector inputs using training-only variability.

        Parameters:
            X: Numeric DataFrame, or array when no named filtering is requested.

        Returns:
            list[str] or None: Retained DataFrame names, or all array columns.

        Notes:
            Exclusions match the suffix after an encoding prefix. Excluding purchase_year
            avoids treating calendar progression alone as an anomaly. Continuous
            filtering must not be reestimated on future query rows.
        """
        if not isinstance(X, pd.DataFrame):
            if self.columns != "all" or list(self.exclude_columns):
                raise ValueError("`columns` and `exclude_columns` need a DataFrame.")
            return None
        if self.columns not in ("all", "continuous"):
            raise ValueError("columns must be 'all' or 'continuous'.")

        excluded = set(self.exclude_columns)
        chosen = [c for c in X.columns if str(c).split("__", 1)[-1] not in excluded]
        if self.columns == "continuous":
            chosen = [c for c in chosen if X[c].nunique() > 2]
        if not chosen:
            raise ValueError("No columns left for the anomaly detector.")
        return chosen

    def _values(self, X):
        """Extract the fitted detector columns and require finite numeric input.

        Parameters:
            X: Frame/array compatible with the fitted detector schema.

        Returns:
            ndarray: Numeric detector inputs.

        Notes:
            Missing or infinite values raise; domain imputation must precede anomaly
            scoring.
        """
        values = X[self.used_columns_] if self.used_columns_ is not None else X
        values = np.asarray(values, dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("The anomaly detector needs finite inputs (impute first).")
        return values

    # scikit-learn contract
    def fit(self, X, y=None):
        """Fit the configured detector using only supplied training inputs.

        Parameters:
            X: Finite numeric training matrix.
            y: Ignored sklearn-compatible argument.

        Returns:
            AnomalyScore: This fitted instance.

        Notes:
            LOF uses novelty=True to permit future-row scoring. This method alone does not
            append scores; fit_transform has a distinct training-LOF path.
        """
        if self.method == "isolation_forest":
            self.detector_ = IsolationForest(
                n_estimators=self.n_estimators, random_state=self.random_state
            )
        elif self.method == "lof":
            # novelty=True is what lets the detector score NEW rows.
            self.detector_ = LocalOutlierFactor(n_neighbors=self.n_neighbors, novelty=True)
        else:
            raise ValueError(
                f"Unknown anomaly method: {self.method}. Options: isolation_forest, lof"
            )
        self.used_columns_ = self._choose_columns(X)
        self.detector_.fit(self._values(X))
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def _append(self, X, score):
        """Attach a score while preserving the original row representation.

        Parameters:
            X: Predictor DataFrame or numeric array.
            score: One detector score per row.

        Returns:
            DataFrame or ndarray: Original predictors plus one score column.

        Notes:
            Rejects an existing named anomaly_score column to prevent accidental double
            augmentation.
        """
        if isinstance(X, pd.DataFrame):
            if SCORE_COLUMN in X.columns:
                raise ValueError(f"X already has a '{SCORE_COLUMN}' column.")
            return X.assign(**{SCORE_COLUMN: score})
        return np.column_stack([X, score])

    def fit_transform(self, X, y=None):
        """Fit and append training scores with the correct LOF neighbor convention.

        Parameters:
            X: Finite training matrix.
            y: Ignored sklearn-compatible argument.

        Returns:
            DataFrame or ndarray: Training matrix with anomaly_score appended.

        Notes:
            LOF uses negative_outlier_factor_ so training rows do not count as their own
            neighbors. Replacing this with fit().transform() changes LOF behavior.
        """
        self.fit(X)
        if self.method == "lof":
            score = np.log1p(-self.detector_.negative_outlier_factor_)
            return self._append(X, score)
        return self.transform(X)

    def transform(self, X):
        """Score new rows against the frozen training detector.

        Parameters:
            X: Query matrix matching fitted detector inputs.

        Returns:
            DataFrame or ndarray: Query predictors plus one unusualness score.

        Notes:
            Does not refit or use other query rows as detector training data. LOF novelty
            scores are log-transformed; training rows should use fit_transform during
            fitting.
        """
        raw = -self.detector_.score_samples(self._values(X))
        score = np.log1p(raw) if self.method == "lof" else raw
        return self._append(X, score)

    def get_feature_names_out(self, input_features=None):
        """Append the score name to the input schema.

        Parameters:
            input_features: Optional original feature names; omitted uses x0, x1, and so
                on.

        Returns:
            ndarray: Input names followed by anomaly_score.

        Notes:
            Requires fitted input width when names are omitted.
        """
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.append(np.asarray(input_features, dtype=object), SCORE_COLUMN)


# config helpers
def anomaly_settings(config):
    """Resolve and validate the top-level anomaly configuration.

    Parameters:
        config: Mapping with an optional anomaly block.

    Returns:
        dict: Copied defaults overlaid with configured values.

    Notes:
        Missing settings switch the stage off. Nested mappings use the existing
        shallow update policy; unsupported methods raise.
    """
    settings = deepcopy(DEFAULTS)
    for key, value in (config.get("anomaly") or {}).items():
        if isinstance(value, dict) and isinstance(settings.get(key), dict):
            settings[key].update(value)
        else:
            settings[key] = value
    if settings["method"] not in METHODS:
        raise ValueError(
            f"Unknown anomaly method: {settings['method']}. Options: {list(METHODS)}"
        )
    return settings


def build_anomaly_scorer(config, method=None):
    """Construct an unfitted optional detector from configuration.

    Parameters:
        config: Anomaly settings and default seed.
        method: Optional method override, otherwise the configured method.

    Returns:
        AnomalyScore or None: Unfitted transformer, or None for the disabled stage.

    Notes:
        No data are inspected here; fitting remains the caller training-fold
        responsibility.
    """
    settings = anomaly_settings(config)
    method = settings["method"] if method is None else method
    if method not in METHODS:
        raise ValueError(f"Unknown anomaly method: {method}. Options: {list(METHODS)}")
    if method == "none":
        return None
    return AnomalyScore(
        method=method,
        n_estimators=settings["n_estimators"],
        n_neighbors=settings["n_neighbors"],
        columns=settings["columns"],
        exclude_columns=settings["exclude_columns"],
        random_state=config.get("random_state"),
    )


def add_anomaly_score(X_train, X_val, config):
    """Fit on training predictors and append scores to both matrices.

    Parameters:
        X_train: Prepared training matrix.
        X_val: Prepared query matrix with matching detector inputs.
        config: Detector method and parameters.

    Returns:
        tuple: Scored training, scored query, fitted scorer; disabled returns inputs
        and None.

    Notes:
        Call after encoding and before selection. RFECV must rebuild its own training-
        fitted detector inside inner splits, rather than reuse outer scores.
    """
    scorer = build_anomaly_scorer(config)
    if scorer is None:
        return X_train, X_val, None
    return scorer.fit_transform(X_train), scorer.transform(X_val), scorer


# comparison of the methods
def anomaly_profile(config, task):
    """Compare outcomes of highly unusual validation purchases with the rest.

    Parameters:
        config: Temporal, preprocessing, target, and detector settings.
        task: classification or regression.

    Returns:
        DataFrame: Mean top-5-percent/rest outcomes by detector over folds.

    Notes:
        Fits detectors on training only but uses validation outcomes for descriptive
        diagnostics, not a feature. Uses the historical manual preparation path
        without selection; does not establish anomaly causality.
    """
    from src.data_loader import load_data
    from src.feature_transformer import apply_feature_transformer, fit_feature_transformer
    from src.fold_preprocessing import prepare_numeric_fold
    from src.preprocessing import prepare_rows
    from src.validation import temporal_cv

    validation = config["validation"]
    classification_target = config["columns"]["classification_target"]
    target = config["columns"][f"{task}_target"]
    data = prepare_rows(load_data(config)[0], config)
    rows = []

    for year, train, val in temporal_cv(
        data,
        validation["cv_years"],
        horizon_days=validation["target_horizon_days"],
        strategy=validation["strategy"],
        train_years=validation.get("sliding_window", {}).get("train_years"),
    ):
        prep_train, prep_val, _ = prepare_numeric_fold(train, val, config)

        if task == "regression":
            train_mask = ((train[classification_target] == 1) & train[target].notna()).to_numpy()
            val_mask = ((val[classification_target] == 1) & val[target].notna()).to_numpy()
            prep_train, prep_val = prep_train[train_mask], prep_val[val_mask]
            outcome = val.loc[val_mask, target].to_numpy()
        else:
            outcome = val[target].to_numpy()

        transformer, columns = fit_feature_transformer(prep_train, config, task=task)
        X_train = apply_feature_transformer(prep_train, transformer, columns, config)
        X_val = apply_feature_transformer(prep_val, transformer, columns, config)

        for method in ("isolation_forest", "lof"):
            scorer = build_anomaly_scorer(config, method).fit(X_train)
            score = scorer.transform(X_val)[SCORE_COLUMN].to_numpy()
            top = score >= np.quantile(score, 0.95)
            rows.append({"fold": year, "method": method,
                         "top_5pct": outcome[top].mean(), "rest": outcome[~top].mean()})

    profile = pd.DataFrame(rows).groupby("method")[["top_5pct", "rest"]].mean().round(3)
    profile.columns = [f"{'return rate' if task == 'classification' else 'mean spend (EUR)'}: {c}"
                       for c in ("top 5% anomalies", "all others")]
    return profile


def compare_methods(task=None, models=None, skip_selection=False):
    """Run preserved paired anomaly-method experiments and write their evidence.

    Parameters:
        task: Optional task override.
        models: Optional enabled-model list, otherwise anomaly experiment defaults.
        skip_selection: Disable classification selection to isolate detector changes.

    Returns:
        DataFrame: Combined fold/model results with paired deltas versus none.

    Notes:
        Also writes comparison/report artifacts and runs profiles. Includes the no-
        detector reference, preserves both task paths, and does not change operational
        config.yaml.
    """
    from datetime import datetime
    from pprint import pformat

    from src.data_loader import PROJECT_ROOT, load_config
    from src.evaluate_models import LOWER_IS_BETTER, run_evaluation

    base = load_config()
    if task is not None:
        base["modeling"]["task"] = task
    task = base["modeling"]["task"]
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")

    experiment = anomaly_settings(base)["experiment"]
    methods = experiment["methods"]
    if "none" not in methods or any(m not in METHODS for m in methods):
        raise ValueError(f"experiment.methods must include 'none' and use {list(METHODS)}.")

    # Same models in every run, so a difference comes from the anomaly score alone.
    models_key = "regression_models" if task == "regression" else "models"
    configured = base["modeling"][models_key]
    wanted = list(models or experiment["models"][task])
    unavailable = [m for m in wanted if not configured.get(m, {}).get("enabled", False)]
    if unavailable:
        raise ValueError(f"Models not enabled in config.yaml ({models_key}): {unavailable}")
    for name, spec in configured.items():
        spec["enabled"] = spec.get("enabled", False) and name in wanted

    if skip_selection:
        base["preprocessing"]["feature_selection"]["enabled"] = False

    evaluation = base["modeling"]["regression_evaluation" if task == "regression" else "evaluation"]
    metrics, primary = evaluation["metrics"], evaluation["primary_metric"]
    keys = ["fold", "model"] + (["target_form"] if task == "regression" else [])

    runs = {}
    for method in methods:
        print(f"\n{'#' * 70}\n# ANOMALY METHOD: {method}\n{'#' * 70}")
        config = deepcopy(base)
        config.setdefault("anomaly", {})["method"] = method
        runs[method], _ = run_evaluation(task, config=config)

    results = pd.concat([df.assign(method=m) for m, df in runs.items()], ignore_index=True)
    reference = results[results["method"] == "none"].set_index(keys)[metrics]
    index = pd.MultiIndex.from_frame(results[keys])
    for metric in metrics:
        results[f"delta_{metric}"] = (
            results[metric].to_numpy() - reference[metric].reindex(index).to_numpy()
        )

    delta_columns = [f"delta_{m}" for m in metrics]
    means = results.groupby("method")[metrics].mean().reindex(methods)
    deltas = results.groupby("method")[delta_columns].mean().reindex(methods)
    deltas[f"{primary}_delta_std"] = (
        results.groupby("method")[f"delta_{primary}"].std().reindex(methods)
    )
    by_model = results.assign(
        model=results["model"] if task == "classification"
        else results["model"] + " (" + results["target_form"] + ")"
    ).pivot_table(index="model", columns="method", values=primary)[methods]
    profile = anomaly_profile(base, task)

    direction = "lower" if primary in LOWER_IS_BETTER else "higher"
    sections = [
        ("MEAN METRICS (over folds and models)", means.round(4)),
        (f"DIFFERENCE TO 'none' (negative is better for: {sorted(LOWER_IS_BETTER)})", deltas.round(4)),
        (f"{primary.upper()} BY MODEL ({direction} is better)", by_model.round(4)),
        ("THE MOST ANOMALOUS ROWS (top 5% of each validation fold)", profile),
    ]

    print(f"\nTASK: {task} | primary metric: {primary} | models: {', '.join(wanted)}")
    for title, table in sections:
        print(f"\n{title}\n{table.to_string()}")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output = PROJECT_ROOT / base["paths"]["results"] / f"outliers_{task}" / stamp
    output.mkdir(parents=True, exist_ok=False)
    results.to_csv(output / "fold_results.csv", index=False)
    with (output / "summary.txt").open("w", encoding="utf-8") as file:
        file.write(f"ANOMALY SCORE COMPARISON ({task})\n{'=' * 65}\n\n")
        file.write(f"Settings:\n{pformat(anomaly_settings(base), sort_dicts=False)}\n")
        file.write(f"Feature selection skipped: {skip_selection}\n")
        file.write(f"Validation: {base['validation']['strategy']}, folds {base['validation']['cv_years']}\n")
        for title, table in sections:
            file.write(f"\n{title}\n{'-' * 65}\n{table.to_string()}\n")
        file.write(
            "\nREADING GUIDE\nA method only matters if its difference to 'none' is larger "
            f"than the spread across folds ({primary}_delta_std).\n"
        )
    print(f"\nSaved to {output}")
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Compare anomaly-score methods.")
    parser.add_argument("--task", choices=["classification", "regression"],
                        help="Overrides modeling.task from config.yaml.")
    parser.add_argument("--models", nargs="+",
                        help="Models to compare (default: anomaly.experiment.models).")
    parser.add_argument("--skip-selection", action="store_true",
                        help="Classification: skip feature selection (faster).")
    args = parser.parse_args()
    compare_methods(args.task, args.models, args.skip_selection)
