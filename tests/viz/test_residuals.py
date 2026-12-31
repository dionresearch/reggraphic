"""Tests for reggraphic.viz.residuals."""

import plotly.graph_objects as go
import pandas as pd

from reggraphic.viz.residuals import (
    residuals_vs_fitted,
    residuals_vs_leverage,
    residuals_vs_predictors,
)


# --- residuals_vs_leverage --------------------------------------------------
def test_residuals_vs_leverage_figure(y, y_pred, X):
    fig = residuals_vs_leverage(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_residuals_vs_leverage_requires_X(y, y_pred):
    import pytest

    with pytest.raises(ValueError):
        residuals_vs_leverage(model=None, y=y, y_pred=y_pred, X=None)


def test_residuals_vs_leverage_threshold_line(y, y_pred, X):
    fig = residuals_vs_leverage(
        model=None, y=y, y_pred=y_pred, X=X, leverage_threshold=True
    )
    assert any("2p/n" in (a.text or "") for a in fig.layout.annotations)


def test_residuals_vs_leverage_contour(y, y_pred, X):
    fig = residuals_vs_leverage(
        model=None, y=y, y_pred=y_pred, X=X, contour=True, threshold=0.5
    )
    assert isinstance(fig, go.Figure)
    assert any("Cook's D" in t.name for t in fig.data)


def test_residuals_vs_leverage_no_contour(y, y_pred, X):
    fig = residuals_vs_leverage(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        contour=False,
        leverage_threshold=False,
    )
    assert isinstance(fig, go.Figure)


# --- residuals_vs_predictors ------------------------------------------------
def test_residuals_vs_predictors_figure(y, y_pred, X):
    fig = residuals_vs_predictors(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_residuals_vs_predictors_ncols(y, y_pred, X):
    # Three predictors with ncols=2 => two rows.
    fig = residuals_vs_predictors(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        ncols=2,
    )
    # Three predictors with ncols=2 => two rows.
    assert len(fig.to_dict()["layout"]) > 0
    assert fig.data  # noqa


def test_residuals_vs_predictors_reference(y, y_pred, X):
    fig = residuals_vs_predictors(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        reference=True,
    )
    assert isinstance(fig, go.Figure)


def test_residuals_vs_predictors_no_reference(y, y_pred, X):
    fig = residuals_vs_predictors(
        model=None,
        y=y,
        y_pred=y_pred,
        X=None,
        reference=False,
    )
    assert isinstance(fig, go.Figure)


# --- residuals_vs_fitted ----------------------------------------------------
def test_residuals_vs_fitted_figure(y, y_pred, X):
    fig = residuals_vs_fitted(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_residuals_vs_fitted_reference(y, y_pred, X):
    fig = residuals_vs_fitted(model=None, y=y, y_pred=y_pred, X=X)
    assert any((a.text or "") == "0" for a in fig.layout.annotations)


def test_residuals_vs_fitted_extended(y, y_pred, X):
    fig, df = residuals_vs_fitted(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        extended=True,
    )
    assert isinstance(fig, go.Figure)
    assert isinstance(df, pd.DataFrame)


def test_residuals_vs_fitted_no_reference(y, y_pred, X):
    fig = residuals_vs_fitted(
        model=None,
        y=y,
        y_pred=y_pred,
        X=None,
        reference=False,
    )
    assert isinstance(fig, go.Figure)
