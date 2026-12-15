"""Stage 09 - Estimator construction, fitting, and prediction role.

This module constructs estimators; callers fit/predict. Construction can precede data
loading.

Build configured classification and regression estimators without fitting them.

The oblique classifier bags sparse-projection/tree pipelines. Regression euro/log
comparisons are wrapped separately by with_target_transform during evaluation;
TaskPipeline does not implicitly apply that target transformation.
"""

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier,
    RandomForestClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.ensemble import AdaBoostClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.random_projection import SparseRandomProjection
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

# Regression
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LassoCV, Ridge, RidgeCV
from xgboost import XGBRegressor


def oblique_random_forest(
    n_estimators=100, n_components=10, density="auto", random_state=None,
    n_jobs=None, **tree_params,
):
    """Build bagged sparse-projection/tree pipelines for oblique classification.

    Parameters:
        n_estimators: Number of bagged projection/tree estimators.
        n_components: Projection dimension per estimator.
        density: SparseRandomProjection density setting.
        random_state: Bagging seed propagated through sklearn estimator seeding.
        n_jobs: Bagging worker count.
        **tree_params: DecisionTreeClassifier arguments; max_features defaults to
            sqrt.

    Returns:
        BaggingClassifier: Unfitted ensemble with project and tree pipeline steps.

    Notes:
        The implementation uses projected features; it is not a custom optimizer of
        arbitrary oblique tree splits. Nested tuning keys address estimator__project
        and estimator__tree.
    """
    tree_params.setdefault("max_features", "sqrt")
    tree = Pipeline([
        ("project", SparseRandomProjection(n_components=n_components, density=density)),
        ("tree", DecisionTreeClassifier(**tree_params)),
    ])
    return BaggingClassifier(
        estimator=tree,
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=n_jobs,
    )


# Classification models
MODEL_REGISTRY = {
    "dummy": DummyClassifier,
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "oblique_random_forest": oblique_random_forest,
    "gaussian_naive_bayes": GaussianNB,
    "gradient_boosting": GradientBoostingClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "adaboost": AdaBoostClassifier,
    "xgboost": XGBClassifier,
    "lightgbm": LGBMClassifier,
    "catboost": CatBoostClassifier,
}

# Regression models
REGRESSION_REGISTRY = {
    "dummy_mean": DummyRegressor,      # strategy: mean   (reference for RMSE / R2)
    "dummy_median": DummyRegressor,    # strategy: median (reference for MAE)
    "ridge": Ridge,
    "lasso": Lasso,
    "ridge_cv": RidgeCV,
    "lasso_cv": LassoCV,
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "adaboost": AdaBoostRegressor,
    "xgboost": XGBRegressor,
    "lightgbm": LGBMRegressor,
    "catboost": CatBoostRegressor,
}

TARGET_TRANSFORMS = ("euros", "log")


def build_models(config: dict) -> dict:
    """Construct enabled estimators for the configured prediction task.

    Parameters:
        config: Task, enabled model parameter dictionaries, and default random seed.

    Returns:
        dict[str, estimator]: Unfitted models keyed by configured names.

    Notes:
        Dispatches regression to build_regression_models. For classification adds
        random_state only when supported and not explicitly set; invalid tasks/models
        or no enabled models raise.
    """

    modeling = config["modeling"]

    if modeling["task"] == "regression":
        return build_regression_models(config)

    if modeling["task"] != "classification":
        raise ValueError(
            "modeling.task must be 'classification' or 'regression'."
        )

    models = {}

    for name, settings in modeling["models"].items():
        if not settings.get("enabled", False):
            continue

        if name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unsupported model: {name}"
            )

        model_class = MODEL_REGISTRY[name]
        parameters = settings.get("parameters", {}).copy()

        if (
            "random_state" in model_class().get_params()
            and "random_state" not in parameters
        ):
            parameters["random_state"] = config["random_state"]

        models[name] = model_class(**parameters)

    if not models:
        raise ValueError("No models enabled in config.yaml")

    return models


def build_regression_models(config: dict) -> dict:
    """Construct the enabled conditional-spending estimator candidates.

    Parameters:
        config: modeling.regression_models and default random seed.

    Returns:
        dict[str, estimator]: Unfitted regression candidates, including configured
        references.

    Notes:
        Preserves explicit estimator parameters; target transforms are wrapped
        separately during evaluation. This factory is infrastructure, not a final
        regression selection.
    """

    models = {}

    for name, settings in config["modeling"]["regression_models"].items():
        if not settings.get("enabled", False):
            continue

        if name not in REGRESSION_REGISTRY:
            raise ValueError(
                f"Unsupported regression model: {name}. "
                f"Options: {list(REGRESSION_REGISTRY)}"
            )

        model_class = REGRESSION_REGISTRY[name]
        parameters = settings.get("parameters", {}).copy()

        if (
            "random_state" in model_class().get_params()
            and "random_state" not in parameters
        ):
            parameters["random_state"] = config["random_state"]

        models[name] = model_class(**parameters)

    if not models:
        raise ValueError("No regression models enabled in config.yaml")

    return models


def with_target_transform(model, form: str):
    """Wrap a regressor for euro/log evaluation without changing feature preparation.

    Parameters:
        model: Base regression estimator.
        form: euros for identity or log for log1p/expm1 target transformation.

    Returns:
        estimator: Original model for euros, or TransformedTargetRegressor for log.

    Notes:
        Inverse predictions are in euros. This helper does not clip negative
        predictions; evaluation/prediction callers own that policy.
    """

    if form == "euros":
        return model
    if form == "log":
        return TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1
        )
    raise ValueError(
        f"Invalid target transform: {form}. Options: {TARGET_TRANSFORMS}"
    )
