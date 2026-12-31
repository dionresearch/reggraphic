"""Tests for reggraphic.viz.distribution."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from reggraphic.viz.distribution import (
    residual_histogram,
    residual_density,
)


# --- residual_histogram -----------------------------------------------------
def test_residual_histogram_figure(y, y_pred, X):
    fig = residual_histogram(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_residual_histogram_extended(y, y_pred, X):
    fig, df = residual_histogram(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        extended=True,
    )
    assert isinstance(fig, go.Figure)
    assert isinstance(df, pd.DataFrame)


def test_residual_histogram_bins(y, y_pred, X):
    fig = residual_histogram(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        bins=20,
    )
    assert isinstance(fig, go.Figure)


def test_residual_histogram_reference(y, y_pred, X):
    fig = residual_histogram(model=None, y=y, y_pred=y_pred, X=X)
    assert any("mean" in (a.text or "") for a in fig.layout.annotations)


def test_residual_histogram_no_reference(y, y_pred, X):
    fig = residual_histogram(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        reference=False,
    )
    assert isinstance(fig, go.Figure)


def test_residual_histogram_no_X(y, y_pred):
    # Without X the ordinary residuals are used.
    fig = residual_histogram(model=None, y=y, y_pred=y_pred, X=None)
    assert isinstance(fig, go.Figure)


# --- residual_density -------------------------------------------------------
def test_residual_density_figure(y, y_pred, X):
    fig = residual_density(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_residual_density_kde_adds_trace(y, y_pred, X):
    fig = residual_density(model=None, y=y, y_pred=y_pred, X=X)
    assert any(t.name == "Gaussian KDE" for t in fig.data)


def test_residual_density_no_reference(y, y_pred, X):
    fig = residual_density(
        model=None,
        y=y,
        y_pred=y_pred,
        X=X,
        reference=False,
    )
    assert any(t.name != "Gaussian KDE" for t in fig.data)


def test_residual_density_single_value(y, y_pred):
    # Single unique value => KDE cannot be fitted; the figure must still build.
    fig = residual_density(model=None, y=y, y_pred=np.full_like(y, 0.5))
    assert isinstance(fig, go.Figure)


def test_residual_density_no_X(y, y_pred):
    fig = residual_density(model=None, y=y, y_pred=y_pred, X=None)
    assert isinstance(fig, go.Figure)
