"""Tests for reggraphic.viz.monitoring."""

import numpy as np
import pandas as pd
import pytest
import plotly.graph_objects as go

from reggraphic.viz.monitoring import (
    model_monitor,
    missing,
    view,
    training_curve,
)


# --- model_monitor ----------------------------------------------------------
def test_model_monitor_figure(y, y_pred):
    fig = model_monitor(y=y, y_pred=y_pred)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_model_monitor_with_split(y, y_pred, rng):
    y_test = rng.standard_normal(20)
    y_pred_test = y_test + 0.1
    fig = model_monitor(
        y=y,
        y_pred=y_pred,
        y_test=y_test,
        y_pred_test=y_pred_test,
    )
    assert isinstance(fig, go.Figure)


def test_model_monitor_splits(y, y_pred):
    fig = model_monitor(y=y, y_pred=y_pred, split_labels=("tr", "te"))
    assert fig.layout.title.text != ""


# --- missing ----------------------------------------------------------------
def test_missing_returns_figure():
    df = pd.DataFrame({"a": [1, 2, None], "b": [4, None, 6]})
    fig = missing(df)
    assert isinstance(fig, go.Figure)
    # Heatmap is the sole trace.
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Heatmap)


def test_missing_no_missing():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    fig = missing(df)
    assert isinstance(fig, go.Figure)
    # No annotation added when nothing is missing.
    assert len(fig.layout.annotations) == 0


def test_missing_annotation_added():
    df = pd.DataFrame({"a": [1, None, None], "b": [3, 4, 5]})
    fig = missing(df)
    assert len(fig.layout.annotations) >= 1


def test_missing_empty_frame():
    df = pd.DataFrame({"a": [], "b": []})
    fig = missing(df)
    assert isinstance(fig, go.Figure)


# --- view -------------------------------------------------------------------
def test_view_returns_figure(X, y):
    fig = view(X=X, y=y)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) > 0


def test_view_with_y_pred(X, y, y_pred):
    fig = view(X=X, y=y, y_pred=y_pred)
    assert isinstance(fig, go.Figure)


def test_view_n_limit(X):
    fig = view(X=X, y=None, y_pred=None, n=2)
    assert isinstance(fig, go.Figure)


def test_view_empty_raises(X):
    with pytest.raises(ValueError):
        view(X=X, y=None, y_pred=None, n=0)


# --- training_curve ---------------------------------------------------------
def test_training_curve_figure(y, y_pred):
    fig = training_curve(y=y, y_pred=y_pred)
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1


def test_training_curve_with_split(y, y_pred, rng):
    y_test = rng.standard_normal(20)
    y_pred_test = y_test + 0.1
    fig = training_curve(
        y=y,
        y_pred=y_pred,
        y_test=y_test,
        y_pred_test=y_pred_test,
    )
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 2


def test_training_curve_title(y, y_pred):
    fig = training_curve(y=y, y_pred=y_pred)
    assert "Training Curve" in fig.layout.title.text
