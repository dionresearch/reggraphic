"""Tests for reggraphic.table."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.datasets import make_regression

from reggraphic.table import (
    mean_absolute_error_table,
    mean_squared_error_table,
    r2_table,
    describe,
    residuals_table,
    table,
    metrics_table
)
from common import _assert_is_figure


@pytest.fixture
def sample_data():
    """Create sample data for testing."""
    # Generate regression data
    X, y = make_regression(n_samples=100, n_features=1, noise=10, random_state=42)
    
    # Fit a model
    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)
    
    return y, y_pred, model


@pytest.fixture
def sample_dataframe():
    """Create a sample dataframe for testing."""
    return pd.DataFrame({
        'A': [1, 2, 3, 4, 5],
        'B': [10, 20, 30, 40, 50],
        'C': ['x', 'y', 'z', 'w', 'v']
    })


def test_mean_absolute_error_table(sample_data):
    """Test mean_absolute_error_table function."""
    y, y_pred, _ = sample_data
    
    # Test basic functionality
    fig = mean_absolute_error_table(y, y_pred)
    _assert_is_figure(fig)

    # Test extended functionality
    fig, df = mean_absolute_error_table(y, y_pred, extended=True)
    _assert_is_figure(fig)
    assert isinstance(df, pd.DataFrame)
    assert 'MAE' in df.columns
    assert len(df) == 1


def test_mean_squared_error_table(sample_data):
    """Test mean_squared_error_table function."""
    y, y_pred, _ = sample_data
    
    # Test basic functionality
    fig = mean_squared_error_table(y, y_pred)
    _assert_is_figure(fig)

    # Test extended functionality
    fig, df = mean_squared_error_table(y, y_pred, extended=True)
    _assert_is_figure(fig)
    assert isinstance(df, pd.DataFrame)
    assert 'MSE' in df.columns
    assert len(df) == 1


def test_r2_table(sample_data):
    """Test r2_table function."""
    y, y_pred, model = sample_data
    
    # Test basic functionality
    fig = r2_table(model, y, y_pred)
    _assert_is_figure(fig)
    
    # Test extended functionality
    fig, df = r2_table(model, y, y_pred, extended=True)
    _assert_is_figure(fig)
    assert isinstance(df, pd.DataFrame)
    assert 'R2' in df.columns
    assert len(df) == 1


def test_describe(sample_dataframe):
    """Test describe function."""
    df = sample_dataframe
    
    # Test basic functionality
    fig = describe(df)
    _assert_is_figure(fig)
    
    # Test transpose functionality
    fig_transposed = describe(df, transpose=True)
    _assert_is_figure(fig_transposed)


def test_residuals_table(sample_data):
    """Test residuals_table function."""
    y, y_pred, _ = sample_data
    
    # Test basic functionality
    fig = residuals_table(y, y_pred)
    _assert_is_figure(fig)
    
    # Test extended functionality
    fig, df = residuals_table(y, y_pred, extended=True)
    _assert_is_figure(fig)
    assert isinstance(df, pd.DataFrame)
    assert 'residuals' in df.columns


def test_table_function():
    """Test generic table function."""
    # Test with simple DataFrame
    df = pd.DataFrame({'A': [1, 2], 'B': [3, 4]})
    
    fig = table(df)
    _assert_is_figure(fig)
    
    # Test with Series
    series = pd.Series([1, 2, 3])
    fig = table(series)
    _assert_is_figure(fig)
    
    # Test with list
    df = table([[1, 2], [3, 4]])
    _assert_is_figure(fig)


def test_metrics_table(sample_data):
    """Test metrics_table function."""
    y, y_pred, _ = sample_data
    
    # Test basic functionality
    fig = metrics_table(y, y_pred)
    _assert_is_figure(fig)
    
    # Test extended functionality
    fig, df = metrics_table(y, y_pred, extended=True)
    _assert_is_figure(fig)
    assert isinstance(df, pd.DataFrame)
    assert 'Metric' in df.columns
    assert 'Value' in df.columns
    assert len(df) >= 5  # Should have at least 5 metrics (MSE, RMSE, MAE, MAPE/sMAPE, R2)


def test_table_with_formatting():
    """Test table function with formatting parameters."""
    df = pd.DataFrame({'A': [1.123456], 'B': [2.789012]})
    
    # Test with format parameter
    fig = table(df, format=['.2f', '.3f'])
    _assert_is_figure(fig)


def test_table_with_colorscale():
    """Test table function with colorscale parameter."""
    df = pd.DataFrame({'A': [1], 'B': [2]})
    
    # Test with colorscale
    fig = table(df, colorscale='Blues')
    _assert_is_figure(fig)


def test_table_with_template():
    """Test table function with template parameter."""
    df = pd.DataFrame({'A': [1], 'B': [2]})
    
    # Test with template
    fig = table(df, template='plotly_white')
    _assert_is_figure(fig)


def test_table_with_title():
    """Test table function with title parameter."""
    df = pd.DataFrame({'A': [1], 'B': [2]})
    
    # Test with title
    fig = table(df, title='Test Title')
    _assert_is_figure(fig)
    assert fig.layout.title.text == 'Test Title'


def test_table_with_kwargs():
    """Test table function with additional kwargs."""
    df = pd.DataFrame({'A': [1], 'B': [2]})
    
    # Test with additional kwargs
    fig = table(df, height=400, width=600)
    _assert_is_figure(fig)
    assert fig.layout.height == 400
    assert fig.layout.width == 600


def test_empty_dataframe():
    """Test table function with empty DataFrame."""
    df = pd.DataFrame()
    
    # Should not raise an error
    fig = table(df)
    _assert_is_figure(fig)


def test_single_column_dataframe():
    """Test table function with single column DataFrame."""
    df = pd.DataFrame({'A': [1, 2, 3]})
    
    fig = table(df)
    _assert_is_figure(fig)