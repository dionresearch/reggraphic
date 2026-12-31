"""Tests for reggraphic.viz.glm."""

import numpy as np
import plotly.graph_objects as go

from reggraphic.viz.glm import glm_quad


def test_glm_diagnostics_figure(model, y, y_pred, X):
    fig = glm_quad(model=model, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_glm_diagnostics_two_by_two_grid(model, y, y_pred, X):
    fig = glm_quad(model=model, y=y, y_pred=y_pred, X=X)
    # 2x2 grid => four columns: xaxis, xaxis2, xaxis3, xaxis4.
    assert len([k for k in fig.to_dict()["layout"] if "xaxis" in k]) == 4


def test_glm_diagnostics_traces_present(model, y, y_pred, X):
    fig = glm_quad(model=model, y=y, y_pred=y_pred, X=X)
    # Residuals vs. Fitted (1) + Normal Q-Q (1) + Scale-Location (1)
    # + Cook's D (1) scatter traces.
    assert len(fig.data) >= 4


def test_glm_diagnostics_title(model, y, y_pred, X):
    fig = glm_quad(model=model, y=y, y_pred=y_pred, X=X)
    assert "<b>LinearRegression() - GLM Quad</b><br><sub>Residuals vs. Fitted" in fig.layout.title.text


def test_glm_diagnostics_no_X(model, y, y_pred):
    fig = glm_quad(
        model=model,
        y=y,
        y_pred=y_pred,
        X=None,
    )
    assert isinstance(fig, go.Figure)
    assert len([k for k in fig.to_dict()["layout"] if "xaxis" in k]) == 4


def test_glm_diagnostics_no_reference_lines(model, y, y_pred, X):
    # The diagnostic grid always builds; ensure reference lines don't break it.
    fig = glm_quad(model=model, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
