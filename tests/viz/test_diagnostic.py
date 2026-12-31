"""Tests for reggraphic.viz.diagnostic."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from reggraphic.viz.diagnostic import (
    cooks_d,
    observed_vs_predicted,
    normal_pp,
    normal_qq,
    scale_location,
)


# --- scale_location ---------------------------------------------------------
def test_scale_location_figure(y, y_pred, X):
    fig = scale_location(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_scale_location_no_reference(y, y_pred, X):
    fig = scale_location(model=None, y=y, y_pred=y_pred, X=X, reference=False)
    assert isinstance(fig, go.Figure)


def test_scale_location_no_X(y, y_pred):
    # When X is None, ordinary residuals are used (p defaults to 2).
    fig = scale_location(model=None, y=y, y_pred=y_pred, X=None)
    assert isinstance(fig, go.Figure)


def test_scale_location_model_title(y, model, y_pred):
    fig = scale_location(model=model, y=y, y_pred=y_pred, X=None)
    assert fig.layout.title.text != ""


# --- normal_qq --------------------------------------------------------------
def test_normal_pp_figure(y, y_pred, X):
    fig = normal_pp(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_normal_pp_extended(y, y_pred, X):
    fig, df = normal_pp(model=None, y=y, y_pred=y_pred, X=X, extended=True)
    assert isinstance(fig, go.Figure)
    assert isinstance(df, pd.DataFrame)


def test_normal_pp_no_reference(y, y_pred, X):
    fig = normal_pp(model=None, y=y, y_pred=y_pred, X=None, reference=False)
    assert isinstance(fig, go.Figure)


# --- normal_qq --------------------------------------------------------------
def test_normal_qq_figure(y, y_pred, X):
    fig = normal_qq(model=None, y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_normal_qq_extended(y, y_pred, X):
    fig, df = normal_qq(model=None, y=y, y_pred=y_pred, X=X, extended=True)
    assert isinstance(fig, go.Figure)
    assert isinstance(df, pd.DataFrame)


def test_normal_qq_no_reference(y, y_pred, X):
    fig = normal_qq(model=None, y=y, y_pred=y_pred, X=None, reference=False)
    assert isinstance(fig, go.Figure)


# --- cooks_d ----------------------------------------------------------------
def test_cooks_d_figure(y, y_pred):
    fig = cooks_d(y=y, y_pred=y_pred)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_cooks_d_with_X(y, y_pred, X):
    fig = cooks_d(y=y, y_pred=y_pred, X=X)
    assert isinstance(fig, go.Figure)


def test_cooks_d_reference_line(y, y_pred):
    fig = cooks_d(y=y, y_pred=y_pred, reference=True)
    assert any("threshold" in (a.text or "") for a in fig.layout.annotations)


# --- observed_vs_predicted --------------------------------------------------
def test_observed_vs_predicted_figure(y, y_pred):
    fig = observed_vs_predicted(model=None, y=y, y_pred=y_pred)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_observed_vs_predicted_diagonal(y, y_pred):
    # With a reference line there should be a diagonal 'y=y_pred' trace.
    fig = observed_vs_predicted(model=None, y=y, y_pred=y_pred, reference=True)
    names = [t.name for t in fig.data]
    assert "y=y_pred" in names


def test_observed_vs_predicted_no_reference(y, y_pred):
    fig = observed_vs_predicted(model=None, y=y, y_pred=y_pred, reference=False)
    names = [t.name for t in fig.data]
    assert "y=y_pred" not in names
