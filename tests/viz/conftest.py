"""Shared pytest fixtures for the viz test suite.

These fixtures build a small, well-conditioned linear-regression dataset so
that the plotting functions have valid inputs without depending on any bundled
dataset. They are auto-discovered by pytest in this directory.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression


@pytest.fixture(scope="session")
def rng():
    """A seeded random generator for reproducible fixtures."""
    return np.random.default_rng(42)


@pytest.fixture
def X(rng):
    """A small feature matrix with three named predictors."""
    df = pd.DataFrame(
        rng.standard_normal((200, 3)),
        columns=["feat_a", "feat_b", "feat_c"],
    )
    return df


@pytest.fixture
def y(rng, X):
    """A linear target with mild noise, consistent with ``X``."""
    weights = np.array([1.5, -2.0, 0.5])
    y_true = X.values @ weights + 3.0
    noise = rng.normal(0.0, 0.1, size=y_true.shape)
    return y_true + noise


@pytest.fixture
def model(X, y):
    """A fitted LinearRegression on the fixture data."""
    return LinearRegression().fit(X, y)


@pytest.fixture
def y_pred(model, X):
    """In-sample predicted values from ``model``."""
    return model.predict(X)
