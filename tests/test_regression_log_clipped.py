import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from src.models import LogTargetRegressor, with_target_transform


def test_historical_log_clipped_fit_inverse_and_boundaries():
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.expm1(np.array([0.0, 1.0, 2.0]))
    wrapped = with_target_transform(LinearRegression(), 'log_clipped')
    assert isinstance(wrapped, LogTargetRegressor)
    assert clone(wrapped).get_params()['clip'] is True
    wrapped.fit(X, y)
    np.testing.assert_allclose(wrapped.predict(X), y, rtol=0, atol=1e-12)
    actual = wrapped.predict(np.array([[-2.0], [3.0]]))
    np.testing.assert_allclose(actual, [y.min(), y.max()], rtol=0, atol=1e-12)
    assert wrapped.low_ == pytest.approx(np.log1p(y).min())
    assert wrapped.high_ == pytest.approx(np.log1p(y).max())


def test_existing_target_forms_keep_behavior():
    base = LinearRegression()
    assert with_target_transform(base, 'euros') is base
    transformed = with_target_transform(base, 'log')
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.expm1(np.array([0.0, 1.0, 2.0]))
    transformed.fit(X, y)
    np.testing.assert_allclose(transformed.predict(X), y, rtol=0, atol=1e-12)
    with pytest.raises(ValueError):
        with_target_transform(base, 'unsupported')
