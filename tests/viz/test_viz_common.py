"""Tests for reggraphic.viz.common helpers."""

import numpy as np
import pandas as pd

from reggraphic.viz.common import (
    _hat_matrix_and_p,
    _model_title,
    residual_metrics,
    _to_frame,
    value_count,
)


def test_to_frame_with_dataframe():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert _to_frame(df) is df


def test_to_frame_with_series():
    s = pd.Series([1, 2, 3])
    result = _to_frame(s)
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == [0]
    assert list(result.iloc[0]) == [1]


def test_to_frame_with_array():
    arr = np.array([1, 2, 3])
    result = _to_frame(arr)
    assert isinstance(result, pd.DataFrame)
    assert result.shape == (3, 1)
    assert list(result.iloc[:, 0]) == [1, 2, 3]


def test_model_title_default():
    assert _model_title(None) == "Regression"


def test_model_title_explicit():
    assert _model_title("foo") == "foo"


def test_hat_matrix_and_p_shape():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 3))
    model = type("M", (), {"fit_intercept": True})()
    leverages, p = _hat_matrix_and_p(model=model, X=X)
    assert leverages.shape == (50,)
    assert p == 4  # intercept + 3 features
    assert np.all(leverages >= 0.0)
    assert np.all(leverages <= 1.0)


def test_hat_matrix_and_p_sum_leaves():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((50, 3))
    model = type("M", (), {"fit_intercept": True})()
    leverages, p = _hat_matrix_and_p(model=model, X=X)
    assert np.isclose(np.sum(leverages), p)


def test_hat_matrix_and_p_without_intercept():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((50, 3))
    model = type("M", (), {"fit_intercept": False})()
    leverages, p = _hat_matrix_and_p(model=model, X=X)
    assert p == 3  # no intercept added


def testresidual_metrics_values():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    y_pred = np.array([1.1, 1.9, 3.2, 3.8])
    leverages = np.array([0.1, 0.2, 0.2, 0.1])
    p = 2
    std, cooksd, s = residual_metrics(y, y_pred, leverages, p)
    assert std.shape == (4,)
    assert cooksd.shape == (4,)
    # residual standard error for a near-perfect fit is small.
    assert s > 0.0
    assert np.all(np.isfinite(std))
    assert np.all(np.isfinite(cooksd))


def testresidual_metrics_residucal_zero():
    # Perfect predictions yield zero standardized residuals.
    y = np.array([1.0, 2.0, 3.0])
    leverages = np.array([0.5, 0.5, 0.5])
    std, cooksd, s = residual_metrics(y, y, leverages, 2)
    assert np.allclose(std, 0.0)
    assert np.allclose(cooksd, 0.0)


def test_value_count():
    counts = value_count([1, 1, 2, 3, 3, 3])
    assert counts == {"1": [2], "2": [1], "3": [3]}
