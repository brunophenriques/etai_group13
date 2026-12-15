
"""Stage 11 - Nested tuning, thresholds, and matrix caching.

An execution controller that repeatedly invokes stages 03-10; not a single final step.

Classification-only nested temporal search and its prepared-matrix cache.

Ordinary tuning selects parameters and thresholds inside each outer training fold.
Opt-in constrained and finalist profiles have different trial-selection policies;
the explicit exploratory-holdout mode is not a fresh independent final evaluation.
TuningCache stores matrices, not its manager instance. Source fingerprints include
the consolidated implementations so structural edits invalidate old cache entries.
"""

import argparse
import hashlib
import json
from copy import deepcopy
from inspect import signature
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from pprint import pformat

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import ParameterGrid, ParameterSampler
from joblib import parallel_config

from src.data_loader import PROJECT_ROOT, load_config, load_development_data
from src.preprocessing import prepare_rows
from src.validation import temporal_cv, make_inner_folds
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    average_precision_score,
    roc_auc_score,
)
from src.models import build_models
from src.pipeline_preprocessing import FittedTaskFeatures


PREPROCESSING_FILES = [
    "src/imputation.py",
    "src/preprocessing.py",
    "src/fold_preprocessing.py",
    "src/feature_transformer.py",
    "src/validation.py",
    "src/data_loader.py",
    "src/outliers.py",
    "src/feature_selection.py",
    "src/pipeline_preprocessing.py",
    "src/tune_models.py",
]


class TuningCache:
    """Persist reusable prepared fold matrices for classification search.

    Parameters:
        cache_dir: Cache directory; relative paths use the current working directory.

    Attributes:
        cache_dir: Created directory containing keyed joblib payloads.

    Notes:
        Constructing an instance creates its directory. The cache stores computed
        payloads, not the manager in delivered pipelines; source versions separate
        incompatible preparations.
    """

    def __init__(self, cache_dir="data/cache/tuning"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def make_key(
        self,
        outer_year,
        inner_index,
        config,
        train_df,
        val_df,
        code_version,
    ):
        """Fingerprint a particular split and its feature-preparation contract.

        Parameters:
            outer_year: Outer fold identifier.
            inner_index: Inner fold identifier; zero is used for outer matrices.
            config: Preparation, column, anomaly, validation, and seed settings.
            train_df: Actual training rows, including indices/content.
            val_df: Actual query rows.
            code_version: Caller-supplied source/dependency fingerprint.

        Returns:
            str: SHA-256 cache key.

        Notes:
            Data and settings prevent cross-fold/configuration reuse. Estimator
            hyperparameters need not invalidate matrices when preparation is identical.
        """

        fingerprint = {
            "outer_year": outer_year,
            "inner_index": inner_index,
            "preprocessing": config["preprocessing"],
            "columns": config["columns"],
            "anomaly": config.get("anomaly"),
            "validation": config.get("validation"),
            "random_state": config.get("random_state"),
            "train_data": joblib.hash(train_df),
            "val_data": joblib.hash(val_df),
            "code_version": code_version,
        }

        serialized = json.dumps(
            fingerprint,
            sort_keys=True,
            default=str,
        )

        return hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()

    def get_or_compute(self, key, compute_fn):
        """Load a prepared payload or compute and save it atomically.

        Parameters:
            key: Cache fingerprint returned by make_key.
            compute_fn: Zero-argument callable returning a joblib-serializable payload.

        Returns:
            object: Cached or newly computed payload.

        Notes:
            Prints hit/miss status. Writes via a temporary sibling before replacement;
            does not validate or refit a loaded payload.
        """

        cache_path = self.cache_dir / f"{key}.joblib"

        if cache_path.exists():
            print(f"[CACHE HIT] {key[:12]}")
            return joblib.load(cache_path)

        print(f"[CACHE MISS] {key[:12]}")

        result = compute_fn()

        temporary_path = cache_path.with_suffix(".tmp")
        try:
            joblib.dump(result, temporary_path)
            temporary_path.replace(cache_path)
        finally:
            temporary_path.unlink(missing_ok=True)

        return result


def preprocessing_version():
    """Hash preparation source owners and sklearn version for cache invalidation.

    Returns:
        str: SHA-256 source/dependency fingerprint.

    Notes:
        Reads PREPROCESSING_FILES relative to the working directory. Documentation
        edits also change hashes; this is not a complete fingerprint of every
        dependency.
    """

    digest = hashlib.sha256()

    for filename in PREPROCESSING_FILES:
        path = Path(filename)
        digest.update(filename.encode("utf-8"))
        digest.update(path.read_bytes())

    digest.update(
        f"sklearn={__import__('sklearn').__version__}".encode()
    )

    return digest.hexdigest()


def prepare_matrices(train, val, config):
    """Fit full classification features exclusively on one training portion.

    Parameters:
        train: Raw classification training rows with labels.
        val: Raw validation rows with labels for scoring.
        config: Shared feature and target settings.

    Returns:
        tuple: X_train, X_val, y_train, y_val; labels are NumPy arrays.

    Notes:
        Training features/labels use the fitted eligibility mask. Validation
        transforms without fitting; its labels are returned for scoring, never
        selection fitting.
    """

    fitted = FittedTaskFeatures(config, "classification")
    x_train = fitted.fit_transform(train)
    x_val = fitted.transform(val)

    target = config["columns"]["classification_target"]

    y_train = train.loc[fitted.training_mask_, target].to_numpy()
    y_val = val[target].to_numpy()

    return x_train, x_val, y_train, y_val


def get_cached_matrices(
    cache, outer_year, inner_index,
    train, val, config, version
):
    """Reuse preparation only when split data, settings, and code match.

    Parameters:
        cache: TuningCache instance.
        outer_year: Outer fold identifier.
        inner_index: Inner fold identifier or zero for outer preparation.
        train: Training rows.
        val: Validation rows.
        config: Preparation/target configuration.
        version: Source fingerprint from preprocessing_version.

    Returns:
        tuple: X_train, X_val, y_train, y_val from cache or prepare_matrices.

    Notes:
        Caching avoids repeated expensive selector fits across parameter trials
        without sharing state across different data splits.
    """

    key = cache.make_key(
        outer_year=outer_year,
        inner_index=inner_index,
        config=config,
        train_df=train,
        val_df=val,
        code_version=version,
    )

    return cache.get_or_compute(
        key,
        lambda: prepare_matrices(train, val, config),
    )


def score_candidate(base_model, params, prepared_folds, threshold):
    """Fit one candidate per prepared inner fold and collect paired F1 values.

    Parameters:
        base_model: Unfitted template to clone.
        params: Estimator parameter overrides.
        prepared_folds: Tuples of X_train, X_val, y_train, y_val.
        threshold: Inclusive positive-class decision cutoff.

    Returns:
        tuple[list, list]: Training F1 scores and validation F1 scores, in fold order.

    Notes:
        Each clone sees inner training labels only. Returning paired scores supports
        gap/ceiling diagnostics; the function does not aggregate or select trials.
    """

    scores = []
    train_scores = []

    for x_train, x_val, y_train, y_val in prepared_folds:
        model = clone(base_model)
        model.set_params(**params)
        model.fit(x_train, y_train)

        positive_index = list(model.classes_).index(1)
        probabilities = model.predict_proba(x_val)[
            :, positive_index
        ]

        predictions = (
            probabilities >= threshold
        ).astype(int)

        scores.append(
            f1_score(y_val, predictions, zero_division=0)
        )
        train_scores.append(f1_score(
            y_train, model.predict_proba(x_train)[:, positive_index] >= threshold,
            zero_division=0,
        ))

    return train_scores, scores


def make_candidates(settings, seed):
    """Generate settings for the custom temporal grid/randomized loop.

    Parameters:
        settings: Tuning method, model-specific search space, and iteration budget.
        seed: ParameterSampler seed.

    Returns:
        list[dict]: Candidate parameter dictionaries.

    Notes:
        This generates candidates, not an ordinary random-CV
        GridSearchCV/RandomizedSearchCV fit.
    """

    method = settings["method"]
    model_name = settings["model"]

    space = settings["search_space"][model_name][method]

    if method == "randomized":
        return list(
            ParameterSampler(
                space,
                n_iter=settings["randomized"]["n_iter"],
                random_state=seed,
            )
        )

    if method == "grid":
        return list(ParameterGrid(space))

    raise ValueError(f"Unsupported candidate method: {method}")


def suggest_optuna_parameters(trial, space):
    """Translate the configured parameter schema into Optuna suggestions.

    Parameters:
        trial: Optuna trial providing suggest methods.
        space: Parameter-to-spec mapping with categorical, int, or float types.

    Returns:
        dict: Suggested estimator parameters.

    Notes:
        Preserves configured integer steps and float log ranges; unknown parameter-
        spec types raise.
    """

    params = {}

    for name, spec in space.items():
        kind = spec["type"]

        if kind == "categorical":
            params[name] = trial.suggest_categorical(
                name, spec["choices"]
            )

        elif kind == "int":
            params[name] = trial.suggest_int(
                name,
                spec["low"],
                spec["high"],
                step=spec.get("step", 1),
            )

        elif kind == "float":
            params[name] = trial.suggest_float(
                name,
                spec["low"],
                spec["high"],
                log=spec.get("log", False),
            )

        else:
            raise ValueError(
                f"Unsupported Optuna parameter type: {kind}"
            )

    return params


def select_regularized_trial(trials, tolerance):
    """Choose a low-gap trial among near-best eligible validation scores.

    Parameters:
        trials: Trial dictionaries with eligibility, mean F1, absolute gap, and trial
            ID.
        tolerance: Allowed validation-F1 distance below the eligible best.

    Returns:
        dict or None: Original selected trial object, or None when none is eligible.

    Notes:
        Minimizes absolute paired gap, then prefers higher F1 and earlier trial; does
        not enforce the training ceiling itself.
    """
    eligible = [trial for trial in trials if trial["eligible"]]
    if not eligible:
        return None
    lower_bound = max(trial["inner_f1_mean"] for trial in eligible) - tolerance
    return min(
        (trial for trial in eligible if trial["inner_f1_mean"] >= lower_bound),
        key=lambda trial: (trial["inner_abs_f1_gap_mean"], -trial["inner_f1_mean"], trial["trial"]),
    )


def configure_regularization(config, *, finalist_analysis=False, exploratory_holdout=False):
    """Copy configuration into the constrained or finalist-analysis search profile.

    Parameters:
        config: Base configuration left unchanged.
        finalist_analysis: Offer extra features and use validation-only trial
            selection.
        exploratory_holdout: Mark explicit holdout follow-up instead of development-
            only folds.

    Returns:
        dict: Modified copy with model-specific Optuna space and fixed threshold 0.50.

    Notes:
        Disables threshold optimization for these runs. Constrained and finalist
        policies differ; CLI requires finalist analysis for exploratory holdout.
    """
    config = deepcopy(config)
    settings = config["hyperparameter_tuning"]
    regularization = settings["regularization"]
    name = settings["model"]
    if name not in regularization["models"]:
        raise ValueError(f"No regularization profile for {name}.")
    profile = regularization["models"][name]
    settings["regularization_enabled"] = True
    settings["finalist_analysis"] = finalist_analysis
    settings["exploratory_holdout"] = exploratory_holdout
    settings["method"] = "optuna"
    settings["threshold_optimization"]["enabled"] = False
    settings["search_space"].setdefault(name, {})["optuna"] = profile["search_space"]
    features = regularization["features"].copy()
    if finalist_analysis:
        features.extend(regularization["additional_features"])
    config["preprocessing"]["feature_engineering"] = {"enabled": True, "features": features}
    config["modeling"]["evaluation"]["classification_threshold"] = 0.50
    return config


def search_parameters(
    base_model, prepared_folds, config, outer_year
):
    """Select classifier parameters using prepared inner folds only.

    Parameters:
        base_model: Estimator template.
        prepared_folds: Inner train/validation feature-label tuples.
        config: Search space, method, seed, threshold, and optional profile.
        outer_year: Fold identifier recorded with trials.

    Returns:
        tuple: Best parameter dict, inner score, and trial records; constrained
        failure returns None, NaN, records.

    Notes:
        Ordinary/finalist modes maximize validation F1. Constrained mode rejects
        trials exceeding any training-F1 ceiling and applies near-best low-gap
        selection. Never receives outer validation matrices.
    """

    settings = config["hyperparameter_tuning"]
    method = settings["method"]
    threshold = config["modeling"]["evaluation"][
        "classification_threshold"
    ]

    seed = int(settings["random_state"])
    trials = []
    parameters = []
    regularization = settings.get("regularization") if settings.get("regularization_enabled") else None
    constrained = regularization is not None and not settings.get("finalist_analysis")

    def evaluate(params):
        train_scores, fold_scores = score_candidate(
            base_model, params, prepared_folds, threshold
        )
        mean_f1 = float(np.mean(fold_scores))
        max_train_f1 = max(train_scores)
        gaps = np.subtract(train_scores, fold_scores)
        parameters.append(params.copy())

        trials.append({
            "outer_year": outer_year,
            "trial": len(trials) + 1,
            "inner_f1_mean": mean_f1,
            "inner_f1_std": float(np.std(fold_scores)),
            "inner_train_f1_mean": float(np.mean(train_scores)),
            "inner_train_f1_max": max_train_f1,
            "inner_f1_gap_mean": float(np.mean(gaps)),
            "inner_abs_f1_gap_mean": float(np.abs(gaps).mean()),
            "inner_train_f1_by_fold": json.dumps(train_scores),
            "inner_validation_f1_by_fold": json.dumps(fold_scores),
            "eligible": not constrained or max_train_f1 <= regularization["train_f1_ceiling"],
            "parameters": repr(params),
        })

        print(
            f"  Trial {len(trials)} | "
            f"Inner train F1: {np.mean(train_scores):.4f} (max {max_train_f1:.4f}) | "
            f"Inner validation F1: {mean_f1:.4f} | {params}"
        )

        return mean_f1

    if method in {"randomized", "grid"}:
        candidates = make_candidates(settings, seed)

        best_score = -1.0
        best_params = None

        for params in candidates:
            score = evaluate(params)

            if score > best_score:
                best_score = score
                best_params = params.copy()

    elif method == "optuna":
        try:
            import optuna
        except ImportError as exc:
            raise ImportError(
                "Install Optuna with: pip install optuna"
            ) from exc

        space = settings["search_space"][
            settings["model"]
        ]["optuna"]

        sampler = optuna.samplers.TPESampler(seed=seed)

        study = optuna.create_study(
            direction="maximize",
            sampler=sampler,
        )
        if regularization:
            for params in regularization["models"][settings["model"]]["starting_trials"]:
                study.enqueue_trial(params)

        def objective(trial):
            params = suggest_optuna_parameters(
                trial, space
            )
            score = evaluate(params)
            if constrained and not trials[-1]["eligible"]:
                return regularization["train_f1_ceiling"] - trials[-1]["inner_train_f1_max"] - 1
            return score

        study.optimize(
            objective,
            n_trials=settings["optuna"]["n_trials"],
            n_jobs=1,
        )

        if regularization:
            chosen = (
                select_regularized_trial(trials, regularization["validation_f1_tolerance"])
                if constrained else trials[study.best_trial.number]
            )
            for trial in trials:
                trial["selected"] = trial is chosen
            if chosen is None:
                return None, float("nan"), trials
            return parameters[chosen["trial"] - 1], chosen["inner_f1_mean"], trials
        best_score = study.best_value
        best_params = study.best_params.copy()

    else:
        raise ValueError(
            f"Unsupported tuning method: {method}"
        )

    return best_params, best_score, trials


def validate_search_space(base_model, settings):
    """Reject invalid classifier search settings before preparing expensive matrices.

    Parameters:
        base_model: Estimator whose supported parameter names/types are inspected.
        settings: Selected method/model and its search-space schema.

    Returns:
        None on success; raises ValueError for unsupported or invalid settings.

    Notes:
        Checks configuration before trial work rather than silently accepting unused
        parameter names; no estimator is trained.
    """
    method = settings["method"]
    model_name = settings["model"]
    if method not in {"optuna", "randomized", "grid"}:
        raise ValueError(f"Unsupported tuning method: {method}")

    spaces = settings.get("search_space") or {}
    model_spaces = spaces.get(model_name) or {} if isinstance(spaces, Mapping) else {}
    space = model_spaces.get(method) if isinstance(model_spaces, Mapping) else None
    if not isinstance(space, Mapping) or not space:
        raise ValueError(f"Configure search_space.{model_name}.{method} before tuning.")

    # CatBoost exposes only explicitly set options in get_params().
    known = set(base_model.get_params()) | set(signature(type(base_model)).parameters)
    unknown = sorted(space.keys() - known)
    if unknown:
        raise ValueError(f"Unknown tuning parameters for {model_name}: {', '.join(unknown)}")

    if method != "optuna":
        make_candidates(settings, settings["random_state"])
        return

    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    for name, spec in space.items():
        try:
            match spec["type"]:
                case "categorical":
                    CategoricalDistribution(spec["choices"])
                case "int":
                    IntDistribution(spec["low"], spec["high"], step=spec.get("step", 1))
                case "float":
                    FloatDistribution(spec["low"], spec["high"], log=spec.get("log", False))
                case kind:
                    raise ValueError(f"Unsupported parameter type: {kind}")
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid search space for {model_name}.{name}: {error}") from error


def positive_probabilities(model, x):
    """Extract class-1 probabilities by fitted class labels.

    Parameters:
        model: Fitted classifier exposing classes_ and predict_proba.
        x: Compatible prepared predictor matrix.

    Returns:
        ndarray: One class-1 probability per row.

    Notes:
        Raises when class 1 is absent instead of assuming probability-column order.
    """

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Positive class 1 not found.")

    positive_index = classes.index(1)

    return model.predict_proba(x)[:, positive_index]


def classification_metrics(y_true, probabilities, threshold):
    """Calculate all tuning classification scores at the given threshold.

    Parameters:
        y_true: Aligned binary labels.
        probabilities: Class-1 probabilities.
        threshold: Inclusive positive cutoff.

    Returns:
        dict[str, float]: F1, precision, recall, average precision, and ROC-AUC.

    Notes:
        Returns NaN ROC-AUC for a single observed class. pr_auc is average precision;
        differs from the configurable evaluation helper in edge-case handling.
    """

    predictions = (probabilities >= threshold).astype(int)

    metrics = {
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "pr_auc": average_precision_score(
            y_true, probabilities
        ),
        "roc_auc": (
            roc_auc_score(y_true, probabilities)
            if len(np.unique(y_true)) == 2
            else float("nan")
        ),
    }

    return {
        name: float(value)
        for name, value in metrics.items()
    }


def optimize_threshold(
    base_model,
    best_params,
    prepared_folds,
    config,
):
    """Choose a decision threshold using only inner validation predictions.

    Parameters:
        base_model: Classifier template.
        best_params: Parameters already selected by inner search.
        prepared_folds: Inner train/validation feature-label tuples.
        config: Threshold grid, default threshold, and enable/metric settings.

    Returns:
        tuple[float, float]: Selected threshold and mean inner F1; disabled returns
        default and NaN.

    Notes:
        Fits once per fold and reuses probabilities across thresholds. Ties prefer
        closeness to default. Reuses parameter-selection folds, so the returned score
        is a selection score, not unbiased performance.
    """

    settings = config["hyperparameter_tuning"][
        "threshold_optimization"
    ]

    default_threshold = config["modeling"][
        "evaluation"
    ]["classification_threshold"]

    if not settings["enabled"]:
        return float(default_threshold), float("nan")

    if settings["metric"] != "f1":
        raise ValueError("Only F1 threshold tuning is supported.")

    start = float(settings["min_threshold"])
    end = float(settings["max_threshold"])
    step = float(settings["step"])

    if step <= 0 or not 0 < start <= end < 1:
        raise ValueError("Invalid threshold search range.")

    # Fit one model per inner fold, not one per threshold.
    cached_predictions = []

    for x_train, x_val, y_train, y_val in prepared_folds:
        model = clone(base_model)
        model.set_params(**best_params)
        model.fit(x_train, y_train)

        probabilities = positive_probabilities(model, x_val)

        cached_predictions.append(
            (y_val, probabilities)
        )

    thresholds = np.arange(
        start, end + step / 2, step
    )

    best_threshold = float(default_threshold)
    best_score = -1.0

    for threshold in thresholds:
        threshold = float(threshold)

        fold_scores = [
            f1_score(
                y_val,
                (probabilities >= threshold).astype(int),
                zero_division=0,
            )
            for y_val, probabilities in cached_predictions
        ]

        score = float(np.mean(fold_scores))

        # Prefer the threshold closer to the default on ties.
        if (
            score > best_score + 1e-12
            or (
                abs(score - best_score) <= 1e-12
                and abs(threshold - default_threshold)
                < abs(best_threshold - default_threshold)
            )
        ):
            best_score = score
            best_threshold = threshold

    return round(best_threshold, 4), best_score



def run_tuning(config=None):
    """Evaluate the configured classification selection procedure on outer folds.

    Parameters:
        config: Optional loaded configuration; omitted reads the root YAML.

    Returns:
        DataFrame: Baseline/tuned outer results; also writes trials, summaries, and
        checkpoints.

    Notes:
        Validates before preparation, caches each inner/outer split, and preserves
        distinct ordinary/constrained/finalist policies. Only explicit
        exploratory_holdout loads the holdout population. Regression and non-F1 search
        are rejected.
    """
    if config is None:
        config = load_config()
    settings = config["hyperparameter_tuning"]
    regularization = settings.get("regularization") if settings.get("regularization_enabled") else None
    finalist_analysis = settings.get("finalist_analysis", False)
    exploratory_holdout = settings.get("exploratory_holdout", False)

    if config["modeling"]["task"] != "classification":
        raise ValueError("This tuning engine supports classification only.")

    if not settings["enabled"]:
        raise ValueError("Hyperparameter tuning is disabled.")

    if not settings["nested_cv"]["enabled"]:
        raise ValueError("Nested CV must be enabled.")

    if settings["scoring"] != "f1":
        raise ValueError("This tuning engine currently supports F1.")

    model_name = settings["model"]
    models = build_models(config)

    if model_name not in models:
        raise ValueError(f"Model not enabled: {model_name}")

    base_model = models[model_name]
    validate_search_space(base_model, settings)

    if exploratory_holdout:
        df = pd.read_csv(PROJECT_ROOT / config["paths"]["train"])
        years = [config["validation"]["holdout_year"]]
    else:
        df = load_development_data(config)
        years = config["validation"]["cv_years"]
    df = prepare_rows(df, config)

    cache = TuningCache()
    version = preprocessing_version()

    timestamp = datetime.now().strftime(
        "%Y-%m-%d_%H-%M-%S-%f"
    )

    prefix = "tuning_regularization" if regularization else "tuning"
    if finalist_analysis:
        prefix = "tuning_finalist_holdout" if exploratory_holdout else "tuning_finalist_analysis"
    output_dir = (
        Path(config["paths"]["results"])
        / f"{prefix}_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    outer_results = []
    all_trials = []

    default_threshold = float(
        config["modeling"]["evaluation"][
            "classification_threshold"
        ]
    )

    outer_folds = temporal_cv(
        df,
        years,
        config["validation"]["target_horizon_days"],
        strategy=config["validation"]["strategy"],
        train_years=config["validation"]
            .get("sliding_window", {})
            .get("train_years"),
    )

    for year, outer_train, outer_val in outer_folds:
        print(f"\n{'=' * 60}")
        print(f"OUTER FOLD {year}")
        print(f"{'=' * 60}")

        # 1. Build and cache INNER fold preprocessing
        inner_folds = make_inner_folds(
            outer_train, config
        )

        prepared_folds = []

        for index, fold in enumerate(inner_folds, start=1):
            matrices = get_cached_matrices(
                cache=cache,
                outer_year=year,
                inner_index=index,
                train=fold["train"],
                val=fold["val"],
                config=config,
                version=version,
            )

            prepared_folds.append(matrices)

        # 2. Select hyperparameters using INNER CV
        best_params, inner_score, trials = search_parameters(
            base_model,
            prepared_folds,
            config,
            year,
        )

        all_trials.extend(trials)

        # 3. Select threshold using INNER CV, except in the fixed-threshold study.
        if regularization:
            best_threshold, threshold_inner_f1 = default_threshold, float("nan")
            if best_params is None:
                print("No eligible inner trial. Evaluating the baseline as fallback.")
        else:
            best_threshold, threshold_inner_f1 = optimize_threshold(
                base_model,
                best_params,
                prepared_folds,
                config,
            )
            print(
                f"\nSelected threshold: {best_threshold:.4f}"
                f" | Inner threshold F1: {threshold_inner_f1:.4f}"
            )

        # 4. Prepare OUTER train and validation
        x_train, x_val, y_train, y_val = get_cached_matrices(
            cache=cache,
            outer_year=year,
            inner_index=0,
            train=outer_train,
            val=outer_val,
            config=config,
            version=version,
        )

        # 5. Fit original fixed-parameter baseline
        baseline_model = clone(base_model)
        baseline_model.fit(x_train, y_train)

        baseline_probabilities = positive_probabilities(baseline_model, x_val)
        baseline_train = positive_probabilities(baseline_model, x_train)

        # 6. Fit the selected candidate, or reuse the fitted fallback.
        if best_params is None:
            tuned_probabilities, tuned_train = baseline_probabilities, baseline_train
        else:
            tuned_model = clone(base_model).set_params(**best_params).fit(x_train, y_train)
            tuned_probabilities = positive_probabilities(tuned_model, x_val)
            tuned_train = positive_probabilities(tuned_model, x_train)

        # 9. Save a separate row for each approach
        common = {
            "outer_year": year,
            "model": model_name,
            "method": settings["method"],
            "inner_folds": len(inner_folds),
            "train_rows": len(outer_train),
            "validation_rows": len(outer_val),
        }
        if finalist_analysis:
            common["selected_new_features"] = json.dumps([
                name for name in regularization["additional_features"]
                if f"numeric__{name}" in x_train.columns
            ])

        experiments = [("baseline", default_threshold, baseline_probabilities, baseline_train)]
        if regularization:
            label = "tuned" if finalist_analysis else "regularized"
            experiments.append((label, default_threshold, tuned_probabilities, tuned_train))
        else:
            experiments.extend([
                ("tuned_fixed_threshold", default_threshold, tuned_probabilities, tuned_train),
                ("tuned_optimized_threshold", best_threshold, tuned_probabilities, tuned_train),
            ])

        for experiment, threshold, probabilities, train_probabilities in experiments:
            metrics = classification_metrics(y_val, probabilities, threshold)
            train_f1 = f1_score(y_train, train_probabilities >= threshold, zero_division=0)
            baseline = experiment == "baseline"
            fallback = not baseline and best_params is None
            row = {
                **common,
                "experiment": experiment,
                "threshold": threshold,
                **metrics,
                "train_f1": train_f1,
                "f1_gap": train_f1 - metrics["f1"],
                "inner_f1": (
                    float("nan")
                    if baseline
                    else inner_score
                ),
                "threshold_inner_f1": (
                    float("nan")
                    if experiment != "tuned_optimized_threshold"
                    else threshold_inner_f1
                ),
                "best_parameters": (
                    repr(base_model.get_params())
                    if baseline or fallback
                    else repr(best_params)
                ),
            }
            if regularization:
                if not finalist_analysis:
                    row["outer_train_ceiling_met"] = train_f1 <= regularization["train_f1_ceiling"]
                row["used_baseline_fallback"] = fallback
                row["selected_trial"] = (
                    next(trial["trial"] for trial in trials if trial["selected"])
                    if not baseline and not fallback else None
                )
            outer_results.append(row)
            print(f"{experiment}: train F1={train_f1:.4f} | validation F1={metrics['f1']:.4f} "
                  f"| gap={row['f1_gap']:+.4f}")

        # 10. Incremental checkpoint
        pd.DataFrame(outer_results).to_csv(
            output_dir / "outer_results.csv",
            index=False,
        )

        pd.DataFrame(all_trials).to_csv(
            output_dir / "trials.csv",
            index=False,
        )

    # 11. Aggregate metrics across outer folds
    results_df = pd.DataFrame(outer_results)

    metrics = [
        "f1", "precision", "recall",
        "pr_auc", "roc_auc", "train_f1", "f1_gap",
    ]

    summary = (
        results_df
        .groupby("experiment", sort=False)[metrics]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    # 12. Human-readable report
    with (
        output_dir / "tuning_summary.txt"
    ).open("w", encoding="utf-8") as file:
        file.write("ETAI GROUP 13 — NESTED CV TUNING\n")
        file.write("=" * 70 + "\n\n")
        file.write(f"Model: {model_name}\n")
        file.write(f"Method: {settings['method']}\n")
        file.write(
            f"Default threshold: {default_threshold}\n\n"
        )

        file.write("CROSS-VALIDATION SUMMARY\n")
        file.write("-" * 70 + "\n")
        file.write(
            summary.round(4).to_string(index=False)
        )

        file.write("\n\nOUTER FOLD RESULTS\n")
        file.write("-" * 70 + "\n")
        file.write(
            results_df.round(4).to_string(index=False)
        )

        file.write("\n\nFULL CONFIGURATION\n")
        file.write("-" * 70 + "\n")
        file.write(pformat(config, sort_dicts=False))
        file.write("\n")

        file.write("\nMETHODOLOGY NOTES\n")
        file.write("-" * 70 + "\n")
        if regularization:
            file.write(
                "Hyperparameters are selected using inner temporal folds only.\n"
                "The classification threshold is fixed across all folds.\n"
            )
        else:
            file.write(
                "Hyperparameters and thresholds are selected using inner temporal folds only.\n"
                "The same inner folds are used for both selections.\n"
            )
        file.write(
            "Inner scores are selection scores, not unbiased "
            "generalization estimates.\n"
            "All preprocessing is fitted within each training fold.\n"
            "The outer fold evaluates the complete selection "
            "procedure on unseen later observations.\n"
        )
        if exploratory_holdout:
            file.write("2024 is an exploratory evaluation. All inner folds precede the holdout.\n")
        else:
            file.write("The 2024 holdout remains excluded.\n")
        if finalist_analysis:
            file.write("The highest mean inner validation F1 selects the trial. "
                       "Training scores and gaps are diagnostic only.\n")
        elif regularization:
            file.write(
                "Regularization uses a fixed threshold and a maximum inner training F1 "
                f"of {regularization['train_f1_ceiling']:.2f} on every inner fold. "
                f"Within {regularization['validation_f1_tolerance']:.3f} validation F1 of the best "
                "eligible trial, selection prefers the smallest mean absolute F1 gap.\n"
            )

    summary.to_csv(
        output_dir / "comparison_summary.csv",
        index=False,
    )

    print("\n=== NESTED CV COMPLETE ===")
    print(summary[["experiment", "f1_mean", "f1_std"]])
    print(f"\nResults: {output_dir.resolve()}")

    return results_df


def run_all_tuning():
    """Run the preserved explicit multi-model sliding-window experiment batch.

    Returns:
        None; invokes run_tuning for eight models and two window lengths.

    Notes:
        Deep-copies configuration per run and uses 15 Optuna trials. This historical
        helper is not the default CLI action and writes separate experiment artifacts.
    """

    import copy

    base_config = load_config()

    models = [
        "random_forest",
        "catboost",
        "xgboost",
        "lightgbm",
        "adaboost",
        "gradient_boosting",
        "hist_gradient_boosting",
        "logistic_regression",
    ]

    windows = [3, 2]

    for years in windows:
        for model_name in models:
            config = copy.deepcopy(base_config)

            # Outer sliding window
            config["validation"]["strategy"] = "sliding_window"
            config["validation"]["sliding_window"]["train_years"] = years

            # Inner sliding window
            config["hyperparameter_tuning"]["nested_cv"]["outer"][
                "strategy"
            ] = "sliding_window"

            config["hyperparameter_tuning"]["nested_cv"]["inner"][
                "strategy"
            ] = "sliding_window"

            # Model and search method
            config["hyperparameter_tuning"]["model"] = model_name
            config["hyperparameter_tuning"]["method"] = "optuna"

            # Small tuning budget
            config["hyperparameter_tuning"]["optuna"]["n_trials"] = 15

            print(f"\n{'#' * 65}")
            print(f"MODEL: {model_name}")
            print(f"SLIDING WINDOW: {years} years")
            print(f"{'#' * 65}\n")

            run_tuning(config)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tune a classifier with nested temporal CV.")
    parser.add_argument("--model", help="Override hyperparameter_tuning.model from config.yaml.")
    parser.add_argument("--regularization", action="store_true", help="Use the constrained regularization search.")
    parser.add_argument("--finalist-analysis", action="store_true",
                        help="Offer all 13 features and select by inner validation F1.")
    parser.add_argument("--exploratory-holdout", action="store_true",
                        help="Evaluate the finalist analysis on the 2024 holdout.")
    args = parser.parse_args()
    config = load_config()
    if args.model:
        config["hyperparameter_tuning"]["model"] = args.model
    if args.exploratory_holdout and not args.finalist_analysis:
        parser.error("--exploratory-holdout requires --finalist-analysis.")
    if args.regularization or args.finalist_analysis:
        try:
            config = configure_regularization(
                config, finalist_analysis=args.finalist_analysis, exploratory_holdout=args.exploratory_holdout,
            )
        except ValueError as error:
            parser.error(str(error))
        with parallel_config(backend="threading"):
            run_tuning(config)
    else:
        run_tuning(config)
