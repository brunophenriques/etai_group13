"""Safe conversion of a log1p target back to euros (regression only)."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from src.models import LogTargetRegressor, build_regression_models, with_target_transform
from src.data_loader import load_config


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = np.exp(0.8 * X[:, 0] + rng.normal(0, 0.7, n)) * 500
    return X, y


def test_clipping_keeps_predictions_inside_the_training_range():
    X, y = _data()
    far = np.full((5, 3), 50.0)                      # far outside the training inputs
    plain = with_target_transform(Ridge(), "log").fit(X, y).predict(far)
    clipped = with_target_transform(Ridge(), "log_clipped").fit(X, y).predict(far)
    assert plain.max() > 10 * y.max()                 # the plain conversion explodes
    assert clipped.max() <= y.max() * 1.0001


def test_smearing_factor_corrects_the_bias_of_exp_mean_log():
    X, y = _data()
    clipped = with_target_transform(Ridge(), "log_clipped").fit(X, y)
    smeared = with_target_transform(Ridge(), "log_smeared").fit(X, y)
    assert smeared.smearing_factor_ > 1.0
    assert abs(smeared.predict(X).mean() - y.mean()) < abs(clipped.predict(X).mean() - y.mean())


def test_predictions_are_never_negative_and_forms_are_validated():
    X, y = _data()
    for form in ("log_clipped", "log_smeared"):
        assert (with_target_transform(Ridge(), form).fit(X, y).predict(X) >= 0).all()
    with pytest.raises(ValueError):
        with_target_transform(Ridge(), "sqrt")


def test_cross_validated_linear_models_are_available():
    models = build_regression_models(load_config())
    X, y = _data()
    for name in ("ridge_cv", "lasso_cv"):
        assert hasattr(models[name].fit(X, y), "alpha_")
