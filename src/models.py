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
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import Lasso, LassoCV, Ridge, RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from xgboost import XGBRegressor


def oblique_random_forest(
    n_estimators=100, n_components=10, density="auto", random_state=None,
    n_jobs=None, **tree_params,
):
    """Bag trees that each split on a different sparse projection of the features."""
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
    "ridge_cv": RidgeCV,      # alpha chosen by cross-validation inside each training fold
    "lasso_cv": LassoCV,      # alpha path and choice by cross-validation inside each training fold
    "random_forest": RandomForestRegressor,
    "hist_gradient_boosting": HistGradientBoostingRegressor,
    "adaboost": AdaBoostRegressor,
    "xgboost": XGBRegressor,
    "lightgbm": LGBMRegressor,
    "catboost": CatBoostRegressor
}

TARGET_TRANSFORMS = ("euros", "log", "log_clipped", "log_smeared")


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """Fit on log1p(spend) and convert back to euros safely.

    ``clip``: predictions in log space are limited to the range seen in training,
    so expm1 cannot explode (a linear model can predict log-spend of 15 or more).
    ``smearing``: Duan's smearing correction. exp(mean of log) understates the mean of
    a skewed variable, so the back-transformed prediction is multiplied by
    mean(exp(residual)), with residuals from out-of-fold predictions on the training
    data (in-sample residuals of flexible models are too small).
    """

    def __init__(self, regressor, clip=True, smearing=False, smearing_folds=5, random_state=42):
        self.regressor = regressor
        self.clip = clip
        self.smearing = smearing
        self.smearing_folds = smearing_folds
        self.random_state = random_state

    def fit(self, X, y):
        z = np.log1p(np.asarray(y, dtype=float))
        self.low_, self.high_ = float(z.min()), float(z.max())
        self.regressor_ = clone(self.regressor).fit(X, z)
        self.smearing_factor_ = 1.0
        if self.smearing:
            folds = KFold(self.smearing_folds, shuffle=True, random_state=self.random_state)
            out_of_fold = cross_val_predict(clone(self.regressor), X, z, cv=folds)
            residual = z - self._limit(out_of_fold)
            self.smearing_factor_ = float(np.mean(np.exp(residual)))
        return self

    def _limit(self, z):
        return np.clip(z, self.low_, self.high_) if self.clip else z

    def predict(self, X):
        z = self._limit(self.regressor_.predict(X))
        # y + 1 = exp(z) * smearing_factor  ->  y = exp(z) * factor - 1
        return np.maximum(np.exp(z) * self.smearing_factor_ - 1.0, 0.0)


def build_models(config: dict) -> dict:
    """Build enabled models for the task set in modeling.task."""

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
    """Build enabled regression models from modeling.regression_models."""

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
    """Predict spend in euros ('euros') or log1p(spend) converted back to euros.

    'log' keeps the plain expm1 conversion; 'log_clipped' and 'log_smeared' add the
    safeguards of LogTargetRegressor.
    """

    if form == "euros":
        return model
    if form == "log":
        return TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1
        )
    if form == "log_clipped":      # log target, predictions clipped to the training range
        return LogTargetRegressor(model, clip=True, smearing=False)
    if form == "log_smeared":      # clipped and corrected for the bias of exp(mean log)
        return LogTargetRegressor(model, clip=True, smearing=True)
    raise ValueError(
        f"Invalid target transform: {form}. Options: {TARGET_TRANSFORMS}"
    )
