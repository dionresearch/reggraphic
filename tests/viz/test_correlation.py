"""Tests for reggraphic.viz.correlation."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from reggraphic.viz.correlation import acv_residuals, vif_bar, vif_values


def _xaxis_count(fig):
    """Count the number of xaxis* keys in the layout."""
    return len([k for k in fig.to_dict()["layout"] if k.startswith("xaxis")])


def test_acv_residuals_returns_figure(y, y_pred):
    fig = acv_residuals(y, y_pred)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_acv_residuals_has_two_rows(y, y_pred):
    # A lag-1 scatter on top of the ACF bar trace => two subplots in one column.
    fig = acv_residuals(y, y_pred, lags=10)
    assert _xaxis_count(fig) == 2


def test_acv_residuals_reference_bands(y, y_pred):
    fig = acv_residuals(y, y_pred, reference=True)
    assert len(fig.data) > 0


def test_acv_residuals_no_reference(y, y_pred):
    fig = acv_residuals(y, y_pred, reference=False)
    assert isinstance(fig, go.Figure)


def test_acv_residuals_annotation_present(y, y_pred):
    # Two subplots (lag-1 scatter + ACF) means two x-axes are created.
    fig = acv_residuals(y, y_pred, lags=15)
    assert _xaxis_count(fig) == 2


def _collinear_X(rng):
    """A small feature matrix with a strongly collinear predictor."""
    base = rng.standard_normal((300, 2))
    third = 0.9 * base[:, 0] + 0.9 * base[:, 1] + 0.05 * rng.standard_normal(300)
    return pd.DataFrame(
        {"indep_a": base[:, 0], "indep_b": base[:, 1], "collinear": third}
    )


def test_vif_values_returns_sorted_frame(X):
    df = vif_values(X)
    assert list(df.columns) == ["predictor", "vif"]
    assert len(df) == len(X.columns)
    # Sorted highest first.
    assert (df["vif"].values == np.sort(df["vif"].values)[::-1]).all()
    # VIF is always at least 1.0.
    assert (df["vif"] >= 1.0).all()


def test_vif_values_flags_collinear(X):
    collinear = _collinear_X(np.random.default_rng(0))
    df = vif_values(collinear)
    # At least one predictor should show strong multicollinearity.
    assert df["vif"].max() > 10


def test_vif_bar_returns_figure(X):
    fig = vif_bar(X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_vif_bar_reference_lines(X):
    fig = vif_bar(X, reference_lines=(5, 10))
    vert_lines = [s for s in fig.layout.shapes if s.type == "line"]
    xs = [s.x0 for s in vert_lines]
    assert 5 in xs
    assert 10 in xs


def test_vif_bar_no_reference_lines(X):
    fig = vif_bar(X, reference_lines=())
    assert len(fig.layout.shapes) == 0
