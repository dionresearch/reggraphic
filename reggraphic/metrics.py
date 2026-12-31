"""Regression metrics computation for reggraphic."""

import json
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
    median_absolute_error,
    max_error,
    explained_variance_score,
    mean_squared_log_error,
)
from sklearn.utils.validation import check_consistent_length
from sklearn.linear_model import LinearRegression

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def _adj_r2(y_true, y_pred, n_features):
    """Calculate the Adjusted R-Squared.

    Parameters:
    y_true : array-like
        Ground truth (correct) target values.
    y_pred : array-like
        Estimated target values.
    n_features : int
        Number of independent variables used in the model.

    Returns:
    float : Adjusted R-squared value.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    n = len(y_true)

    # Formula: 1 - [(1 - R2) * (n - 1) / (n - k - 1)]
    adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - n_features - 1))
    return adj_r2


def _evs(y_true, y_pred):
    """Calculate explained variance score.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Explained variance score as float
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = explained_variance_score(y_true, y_pred)
    return res


def _maape(y_true, y_pred):
    """Calculate the MAAPE (Mean Absolute Arctangent Percentage Error).

    Protects against division by zero when y_true includes zeros.
    Scikit-learns' MAPE doesn't handle this.

    Caveat: if y_true is zero and we didn't get it right, prediction is
    heavily penalized.

    Args:
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Ground truth (correct) target values.
        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Estimated target values.

    Returns:
        loss : float
            Returns the value in radians already multiplied by 100 to get an approximation percentage
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = mean_absolute_arctan_percentage_error(y_true, y_pred) * 100
    return res


def _mae(y_true, y_pred):
    """Calculate mean absolute error.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Mean absolute error as float
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = mean_absolute_error(y_true, y_pred)
    return res


def _max_error(y_true, y_pred):
    """Calculate max error.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Max error as float
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = max_error(y_true, y_pred)
    return res


def _mape(y_true, y_pred):
    """Calculate mean absolute percentage error.

    Returns the value as an actual percent (0 to inf) rather than the
    fraction returned by scikit-learn. Raises ValueError if y_true includes
    values that are 0.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Mean absolute percentage error (percent) as float
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    if np.any(y_true == 0):
        raise ValueError("Cannot compute MAPE when y_true includes values that are 0")
    res = mean_absolute_percentage_error(y_true, y_pred) * 100
    return res


def _med_ae(y_true, y_pred):
    """Calculate median absolute error.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Median absolute error as float
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = median_absolute_error(y_true, y_pred)
    return res


def _mse(y_true, y_pred):
    """Calculate mean squared error.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Mean squared error as float
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = mean_squared_error(y_true, y_pred)
    return res


def _msle(y_true, y_pred):
    """Calculate mean squared log error.

    Only valid for non-negative targets.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Mean squared log error as float
    """
    res = mean_squared_log_error(y_true, y_pred)
    return res


def _rmse(y_true, y_pred):
    """Calculate root mean squared error.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        Root mean squared error as float
    """
    res = root_mean_squared_error(y_true, y_pred)
    return res


def _r2(y_true, y_pred):
    """Calculate R-squared.

    Args:
        y_true: True target values
        y_pred: Predicted target values

    Returns:
        R-squared as float
    """
    res = r2_score(y_true, y_pred)
    return res


def _smape(y_true, y_pred, multioutput="uniform_average"):
    """Calculate symmetric mean absolute percentage error (sMAPE).

    Args:
        y_true: True target values
        y_pred: Predicted target values


    Returns
    -------
    loss : float
        For each returned value, sMAPE output is non-negative floating point.
        The best value is 0.0.Already multiplied by 100 to get actual
        percentage,
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    res = symmetric_mean_absolute_percentage_error(y_true, y_pred, multioutput) * 100
    return res


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def psi_statistic(feature_col: pd.Series, train_col: pd.Series, bins: int = 10) -> tuple[float, str]:
    """
    Calculate the Population Stability Index (PSI) for a given feature.

    Args:
        feature_col: The live data column (P_live).
        train_col: The training data column (P_train).
        bins: Number of bins to use for discretization.

    Returns:
        A tuple (PSI score, Interpretation String).
    """
    try:
        # 1. Combine data to define common bin edges
        combined = pd.concat([train_col, feature_col]).dropna()
        breaks = np.linspace(combined.min(), combined.max(), bins + 1)

        # 2. Apply binning
        train_bins = pd.cut(train_col, bins=breaks, include_lowest=True)
        live_bins = pd.cut(feature_col, bins=breaks, include_lowest=True)

        # 3. Calculate the proportion of data points in each bin
        n_train = pd.Series(train_bins).value_counts(normalize=True).sort_index()
        n_live = pd.Series(live_bins).value_counts(normalize=True).sort_index()

        # Align indices (ensure both series cover all bins)
        all_bins = sorted(list(set(n_train.index) | set(n_live.index)))

        # Fill missing bins with 0
        p_train = n_train.reindex(all_bins, fill_value=0)
        p_live = n_live.reindex(all_bins, fill_value=0)

        # Prevent log(0) errors and add smoothing (epsilon)
        epsilon = 1e-6
        p_train = np.clip(p_train, epsilon, 1.0 - epsilon)
        p_live = np.clip(p_live, epsilon, 1.0 - epsilon)

        # 4. Calculate PSI: sum((P_live - P_train) * ln(P_live / P_train))
        psi = np.sum((p_live - p_train) * np.log(p_live / p_train))

        # 5. Interpret
        if psi < 0.1:
            interpretation = "Low: The feature distribution is stable. No action likely required."
        elif 0.1 <= psi < 0.25:
            interpretation = "Moderate: Slight change detected. Monitor closely; model performance may dip slightly."
        else:
            interpretation = "High: Significant distribution shift (drift). Potential model performance degradation. Investigation required."

        return psi, interpretation

    except Exception as e:
        return np.nan, f"PSI Calculation Failed: {e}"


def ks_statistic(feature_col: pd.Series, train_col: pd.Series) -> tuple[float, str]:
    """
    Calculate the Kolmogorov-Smirnov (KS) 2-sample test statistic.

    Args:
        feature_col: The live data column (P_live).
        train_col: The training data column (P_train).

    Returns:
        A tuple (KS statistic, Interpretation String).
    """
    # ks_2samp returns the statistic and a p-value. We use the statistic.
    statistic, p_value = ks_2samp(feature_col, train_col)

    # Interpretation based on typical thresholds
    if statistic < 0.1:
        interpretation = "Low: Distributions are very similar. High stability."
    elif 0.1 <= statistic < 0.2:
        interpretation = "Moderate: Mild change detected. Needs monitoring, but not an immediate panic."
    else:
        interpretation = "High: Significant difference detected. Strong evidence of distribution shift (drift)."

    return statistic, interpretation


def check_schema(train_data: pd.DataFrame, live_data: pd.DataFrame, column=None) -> tuple[dict, str]:
    """
    Perform a structural and data type check for schema drift.

    Args:
        train_data: Representative chunk of the training data.
        live_data: Representative chunk of the live data.

    Returns:
        A tuple (Schema check dict, Interpretation String).
    """
    schema_issues = {}

    # 1. Check for column existence (structural drift)
    train_cols = set(train_data.columns)
    live_cols = set(live_data.columns)

    missing_cols = list(train_cols - live_cols)
    extra_cols = list(live_cols - train_cols)

    if missing_cols or extra_cols:
        schema_issues['Status'] = "CRITICAL"
        schema_issues['Missing Columns'] = missing_cols
        schema_issues['Extra Columns'] = extra_cols
        interpretation = "CRITICAL: Schema drift detected. Missing or extra columns found. Model input is invalid."
    else:
        # 2. Check for data type drift
        type_issues = {}
        if column is None:
            for col in train_data.columns:
                # Using dtype is a proxy check
                if str(train_data[col].dtype) != str(live_data[col].dtype):
                    type_issues[col] = f"Expected: {train_data[col].dtype}, Got: {live_data[col].dtype}"
        elif str(train_data[column].dtype) != str(live_data[column].dtype):
            type_issues[column] = f"Expected: {train_data[column].dtype}, Got: {live_data[column].dtype}"
        if type_issues:
            schema_issues['Status'] = "WARNING"
            schema_issues['Type Mismatch'] = type_issues
            interpretation = "WARNING: Data type mismatch detected in specific columns. Data cleaning pipeline may be needed."
        else:
            schema_issues['Status'] = "OK"
            interpretation = "Schema and data types are consistent with the training data."

    return schema_issues, interpretation


# --- Divergence Measures (Requires Binning/PMFs) ---

def kld_divergence(feature_col: pd.Series, train_col: pd.Series, bins: int = 10) -> tuple[float, str]:
    """
    Calculate the Kullback-Leibler (KL) Divergence between the two distributions.

    Requires binning to create comparable PMFs.

    Args:
        feature_col: The live data column (P_live).
        train_col: The training data column (P_train).
        bins: Number of bins to use for discretization.

    Returns:
        A tuple (KL Divergence score, Interpretation String).
    """
    # 1. Define bins
    combined = pd.concat([train_col, feature_col]).dropna()
    breaks = np.linspace(combined.min(), combined.max(), bins + 1)

    # 2. Create PMFs (Normalized counts per bin)
    train_bins = pd.cut(train_col, bins=breaks, include_lowest=True)
    live_bins = pd.cut(feature_col, bins=breaks, include_lowest=True)

    n_train = pd.Series(train_bins).value_counts(normalize=True).sort_index()
    n_live = pd.Series(live_bins).value_counts(normalize=True).sort_index()

    all_bins = sorted(list(set(n_train.index) | set(n_live.index)))

    p_train = n_train.reindex(all_bins, fill_value=0)
    p_live = n_live.reindex(all_bins, fill_value=0)

    # Prevent log(0) and division by zero
    epsilon = 1e-6
    p_train = np.clip(p_train, epsilon, 1.0 - epsilon)
    p_live = np.clip(p_live, epsilon, 1.0 - epsilon)

    # 3. Calculate KL Divergence: D_{KL}(P || Q) = sum(P * log(P / Q))
    kld = np.sum(p_train * np.log(p_train / p_live))

    # Interpretation
    if kld < 0.1:
        interpretation = "Low: Distributions are close. Minimal change detected."
    elif 0.1 <= kld < 0.5:
        interpretation = "Moderate: Observable difference in distribution. Caution advised."
    else:
        interpretation = "High: Significant distribution shift. Potential model degradation."

    return kld, interpretation


def jsd_divergence(feature_col: pd.Series, train_col: pd.Series, bins: int = 10) -> tuple[float, str]:
    """
    Calculate the Jensen-Shannon Divergence (JSD) between the two distributions.

    JSD is the symmetrized, smoothed version of KL Divergence.

    Args:
        feature_col: The live data column (P_live).
        train_col: The training data column (P_train).
        bins: Number of bins to use for discretization.

    Returns:
        A tuple (JSD score, Interpretation String).
    """
    # 1. Define bins (Same as KL)
    combined = pd.concat([train_col, feature_col]).dropna()
    breaks = np.linspace(combined.min(), combined.max(), bins + 1)

    # 2. Create PMFs (Same as KL)
    train_bins = pd.cut(train_col, bins=breaks, include_lowest=True)
    live_bins = pd.cut(feature_col, bins=breaks, include_lowest=True)

    n_train = pd.Series(train_bins).value_counts(normalize=True).sort_index()
    n_live = pd.Series(live_bins).value_counts(normalize=True).sort_index()

    all_bins = sorted(list(set(n_train.index) | set(n_live.index)))

    p_train = n_train.reindex(all_bins, fill_value=0)
    p_live = n_live.reindex(all_bins, fill_value=0)

    epsilon = 1e-6
    p_train = np.clip(p_train, epsilon, 1.0 - epsilon)
    p_live = np.clip(p_live, epsilon, 1.0 - epsilon)

    # 3. Calculate Mean Distribution M
    p_mean = 0.5 * (p_train + p_live)

    # 4. Calculate JSD: sqrt(0.5 * KL(P||M) + 0.5 * KL(Q||M))
    kl1 = np.sum(p_train * np.log(p_train / p_mean))
    kl2 = np.sum(p_live * np.log(p_live / p_mean))
    jsd = np.sqrt(0.5 * kl1 + 0.5 * kl2)

    # Interpretation
    if jsd < 0.05:
        interpretation = "Low: Distributions are very similar. Highly stable."
    elif 0.05 <= jsd < 0.2:
        interpretation = "Moderate: Noticeable difference in distribution. Needs monitoring."
    else:
        interpretation = "High: Significant distributional difference detected. Review the feature's role."

    return jsd, interpretation


# More robust metrics, not offered in scikit-learn


def adjusted_r2_score(y_true, y_pred, n_features):
    """Calculate the Adjusted R-Squared.

    Parameters:
    y_true : array-like
        Ground truth (correct) target values.
    y_pred : array-like
        Estimated target values.
    n_features : int
        Number of independent variables used in the model.

    Returns:
    float : Adjusted R-squared value.
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    if n_features < 1:
        raise ValueError("n_features must be >= 1")
    res = _adj_r2(y_true, y_pred, n_features)
    return res


def mean_absolute_arctan_percentage_error(y_true, y_pred):
    """Calculate the MAAPE (Mean Absolute Arctangent Percentage Error).

    Protects against division by zero when y_true includes zeros.
    Scikit-learns' MAPE doesn't handle this.

    Caveat: if y_true is zero and we didn't get it right, prediction is
    heavily penalized.

    Args:
        y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Ground truth (correct) target values.
        y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
            Estimated target values.

    Returns:
        loss : float
            Returns the value in radians, multiply by 100 to get an approximation percentage
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    absolute_error = np.abs(y_true - y_pred)
    divisor = np.abs(y_true)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = absolute_error / divisor
    conditions = [
        (y_true == 0) & (y_pred == 0),  # perfect prediction of zeros
        (y_true == 0) & (y_pred != 0),  # was zero but we predicted wrong
    ]
    choices = [
        0.0,  # 0 Angle, no error
        np.pi / 4,  # maybe over-penalizing zeros (free events) that are not guessed
    ]
    angles = np.select(conditions, choices, default=np.arctan(ratio))
    return float(np.mean(angles))


def symmetric_mean_absolute_percentage_error(
    y_true, y_pred, multioutput="uniform_average"
):
    """Calculate symmetric mean absolute percentage error (sMAPE).

    In contrast to the mean absolute percentage error, SMAPE has both
    a lower bound and an upper bound. Normally the formula provides
    a result between 0% and 200%. However a percentage error between
    0% and 100% is much easier to interpret. It is calculated as the average
    of the absolute difference between the predicted and true values, divided
    by the sum of the absolute values of the predicted and true values.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,) or (n_samples, n_outputs)
        Ground truth (correct) target values.
    y_pred : array-like of shape (n_samples,) or (n_samples, n_outputs)
        Estimated target values.
    multioutput: one of "uniform_average" or "raw_values

    Returns
    -------
    loss : float
        For each returned value, sMAPE output is non-negative floating point.
        The best value is 0.0. 1.0 is 100%. Multiply by 100 to get actual
        percentage, to be consistent with sklearn MAPE (0-1.0).
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y_true, y_pred)
    absolute_error = np.abs(y_true - y_pred)
    divisor = np.abs(y_true) + np.abs(y_pred)
    smape = np.divide(
        absolute_error, divisor, out=np.zeros_like(absolute_error), where=divisor != 0
    )
    errors = np.mean(smape, axis=0)
    if multioutput == "raw_values" and y_true.ndim > 1:
        return [float(val) for val in errors]
    elif multioutput == "raw_values":
        return [float(errors)]
    return float(np.mean(smape))


# ---------------------------------------------------------------------------
# Metric registry
# ---------------------------------------------------------------------------


# key: metric reference
# value: (display name, callable, direction, min, max)
REGRESSION_METRICS = {
    "adjusted_r2": (
        "Adjusted R²",
        _adj_r2,
        "higher is better",
        -np.inf,
        1.0,
    ),
    "evs": (
        "Explained variance",
        _evs,
        "higher is better",
        -np.inf,
        1.0,
    ),
    "maape": (
        "MAAPE (radians)",
        _maape,
        "lower is better",
        0.0,
        np.inf,
    ),
    "mae": (
        "MAE",
        _mae,
        "lower is better",
        0.0,
        np.inf,
    ),
    "max_error": (
        "Max error",
        _max_error,
        "lower is better",
        -np.inf,
        np.inf,
    ),
    "mape": (
        "MAPE (%)",
        _mape,
        "lower is better",
        0.0,
        np.inf,
    ),
    "med_ae": (
        "MedAE",
        _med_ae,
        "lower is better",
        0.0,
        np.inf,
    ),
    "mse": (
        "MSE",
        _mse,
        "lower is better",
        0.0,
        np.inf,
    ),
    "msle": (
        "MSLE",
        _msle,
        "lower is better",
        0.0,
        np.inf,
    ),
    "rmse": (
        "RMSE",
        _rmse,
        "lower is better",
        0.0,
        np.inf,
    ),
    "r2": (
        "R²",
        _r2,
        "higher is better",
        -np.inf,
        1.0,
    ),
    "smape": (
        "sMAPE (%)",
        _smape,
        "lower is better",
        0.0,
        100.0,
    ),
}


METRIC_EXPLANATIONS = {
    "adjusted_r2": (
        "Adjusted R² — R-squared penalized for the number of predictors in the<br>"
        "model: 1 - [(1 - R²)(n - 1) / (n - k - 1)], where n is the number of<br>"
        "samples and k the number of features. Unlike R² it can be negative<br>"
        "when the model is worse than a horizontal line. Higher is better."
    ),
    "evs": (
        "Explained Variance — How much of the variance in y_true the model<br>"
        "captures: 1 - Var(y_true - y_pred) / Var(y_true). 1.0 = perfect,<br>"
        "0.0 = predicts the mean; negative = worse than the mean. Higher is better."
    ),
    "maape": (
        "MAAPE — Mean Absolute Arctangent Percentage Error. Computes the mean<br>"
        "of arctan(|error| / |y_true|) in radians, which keeps it finite and<br>"
        "avoids division-by-zero problems when y_true contains zeros. Multiplied<br>"
        "by 100 for an approximate percentage. Lower is better."
    ),
    "mae": (
        "MAE — Mean Absolute Error: mean(|y_true - y_pred|). The average<br>"
        "magnitude of errors without considering their direction. 0.0 = perfect.<br>"
        "Lower is better."
    ),
    "max_error": (
        "Max Error — The largest difference between any true and predicted<br>"
        "value: max(|y_true - y_pred|). Sensitive to outliers. 0.0 = perfect.<br>"
        "Lower is better."
    ),
    "mape": (
        "MAPE — Mean Absolute Percentage Error: mean(|(y_true - y_pred) /<br>"
        "y_true|) × 100, reported as an actual percent. Undefined if y_true<br>"
        "contains zeros. Lower is better."
    ),
    "med_ae": (
        "MedAE — Median Absolute Error: median(|y_true - y_pred|). A robust<br>"
        "alternative to MAE that is much less affected by outliers. 0.0 = perfect.<br>"
        "Lower is better."
    ),
    "mse": (
        "MSE — Mean Squared Error: mean((y_true - y_pred)²). Penalizes larger<br>"
        "errors more than smaller ones by squaring them. 0.0 = perfect.<br>"
        "Lower is better."
    ),
    "msle": (
        "MSLE — Mean Squared Logarithmic Error: mean((ln(1 + y_true) -<br>"
        "ln(1 + y_pred))²). Only valid for non-negative values; penalizes<br>"
        "under/over-prediction proportionally. 0.0 = perfect. Lower is better."
    ),
    "rmse": (
        "RMSE — Mean Squared Root Error: sqrt(mean((y_true - y_pred)²)).<br>"
        "The square root of MSE, returning the error to the original units of<br>"
        "y_true. 0.0 = perfect. Lower is better."
    ),
    "r2": (
        "R² (Coefficient of Determination) — Proportion of variance in y_true<br>"
        "explained by the model: 1 - SS_res / SS_tot. 1.0 = perfect, 0.0 =<br>"
        "predicts the mean; negative = worse than the mean. Higher is better."
    ),
    "smape": (
        "sMAPE — Symmetric Mean Absolute Percentage Error: the mean of<br>"
        "|y_true - y_pred| / (|y_true| + |y_pred|) × 100, a symmetric<br>"
        "percentage error bounded between 0% and 100%. Lower is better."
    ),
}


def compute_metrics(
    model_a, model_b, X, y, y_pred_a, y_pred_b, n_features_a=None, n_features_b=None
):
    """Compute every regression metric, skipping those that raise."""
    # list of dicts: key, label, value_a, value_b, min, max, direction, res
    metrics = []

    if n_features_a is None and X is not None:
        n_features_a = X.shape[1]
    if n_features_b is None and X is not None:
        n_features_b = X.shape[1]

    def _add(key, label, va, vb, vmin, vmax, direction):
        metrics.append(
            {
                "key": key,
                "label": label,
                "value_a": float(va),
                "value_b": float(vb),
                "min": vmin,
                "max": vmax,
                "direction": direction,
            }
        )

    if y_pred_a is not None and y_pred_b is not None:
        for key, (label, func, direction, vmin, vmax) in REGRESSION_METRICS.items():
            try:
                if key == "adjusted_r2":
                    if n_features_a is not None and n_features_b is not None:
                        va = func(y, y_pred_a, n_features_a)
                        vb = func(y, y_pred_b, n_features_b)
                    else:
                        warnings.warn(
                            "to calculate arjusted_r2, n_features_a and n_features_b must be specified, or X must be specified"
                        )
                else:
                    va = func(y, y_pred_a)
                    vb = func(y, y_pred_b)
                _add(key, label, va, vb, vmin, vmax, direction)
            except Exception:
                continue
    return metrics


def compute_metrics_df(
    model_a, model_b, X, y, y_pred_a, y_pred_b, n_features_a=None, n_features_b=None
):
    """Compare regression metrics of two models as a DataFrame."""
    result = compute_metrics(model_a, model_b, X, y, y_pred_a, y_pred_b, n_features_a)
    df = pd.DataFrame(result)
    df = df.set_index(df.columns[0])
    return df


def compute_drift(X_live, X_train, averaged=False):
    """Compute per-column drift statistics between live and training data.

    Statistics: PSI, KS, KLD, JSD per column. If *averaged* is True, return
    summary averages with comments instead of the per-column breakdown.
    """

    def _avg_and_highest_comment(value_list):
        avg_val = sum([value_list for value_list, comment in value_list]) / len(value_list)
        if "High" in str(value_list):
            _, highest_comment = next((t for t in value_list if "High" in t[1]), (None, None))
        elif "Moderate" in str(value_list):
            _, highest_comment = next((t for t in value_list if "Moderate" in t[1]), (None, None))
        elif "Low" in str(value_list):
            _, highest_comment = next((t for t in value_list if "Low" in t[1]), (None, None))
        else:
            _, highest_comment = (None, None)
        return avg_val, highest_comment

    if not isinstance(X_train, (pd.DataFrame, pd.Series)):
        try:
            X_train = pd.DataFrame(X_train, columns=[f"F{i}" for i in range(X_train.shape[1])])
        except IndexError:
            X_train = pd.DataFrame(X_train)
    if not isinstance(X_live, (pd.DataFrame, pd.Series)):
        try:
            X_live = pd.DataFrame(X_live, columns=[f"F{i}" for i in range(X_live.shape[1])])
        except IndexError:
            X_live = pd.DataFrame(X_live)

    schema_status, schema_comment = check_schema(X_train, X_live)
    if schema_status.get("Status") != "OK":
        drift_metrics = {
            'Schema': schema_status.get("Status"),
            'Missing': [str(schema_status.get("Missing Columns"))],
            'Extra': [str(schema_status.get("Extra Columns"))],
            'Comment': schema_comment,
        }
    else:
        drift_metrics = {
            'Column': [],
            'PSI': [],
            'KS Stats': [],
            'KLD': [],
            'JSD': [],
            'Schema': []
        }
        for col in X_live.columns:
            drift_metrics['Column'].append(col)
            drift_metrics['Schema'].append(check_schema(X_train, X_live, col))
            drift_metrics['PSI'].append(psi_statistic(X_live[col], X_train[col]))
            drift_metrics['KS Stats'].append(ks_statistic(X_live[col], X_train[col]))
            drift_metrics['KLD'].append(kld_divergence(X_live[col], X_train[col]))
            drift_metrics['JSD'].append(jsd_divergence(X_live[col], X_train[col]))
        if averaged:
            avg_psi, psi_comment = _avg_and_highest_comment(drift_metrics['PSI'])
            avg_ks, ks_comment = _avg_and_highest_comment(drift_metrics['KS Stats'])
            avg_kld, kld_comment = _avg_and_highest_comment(drift_metrics['KLD'])
            avg_jsd, jsd_comment = _avg_and_highest_comment(drift_metrics['JSD'])

            averaged_metrics = {
                'Measure': ['Avg. PSI', 'Avg. KS Stats', 'Avg. KLD', 'Avg. JSD', 'Schema'],
                'Value': [avg_psi, avg_ks, avg_kld, avg_jsd, schema_status.get("Status", "Unknown")],
                'Comment': [psi_comment, ks_comment, kld_comment, jsd_comment, schema_comment],
            }
            return averaged_metrics
    return drift_metrics


def compute_drift_df(X_live, X_train, averaged=True):
    """Compute drift statistics between live and training data as a DataFrame."""
    result = compute_drift(X_live, X_train, averaged=averaged)
    df = pd.DataFrame(result)
    print(df.head())
    if len(df.columns) > 1:
        df = df.set_index(df.columns[0])
    return df


explanations = {k: v.replace("<br>", "") for k, v in METRIC_EXPLANATIONS.items()}


hover = f"""
(function() {{
    const definitions = {json.dumps(explanations)};
    const gd = document.getElementById('{{plot_id}}');
    if (!gd) return;

    // Create floating tooltip
    let tooltip = document.getElementById('plotly-table-tooltip');
    if (!tooltip) {{
        tooltip = document.createElement('div');
        tooltip.id = 'plotly-table-tooltip';
        Object.assign(tooltip.style, {{
            position: 'fixed',
            display: 'none',
            backgroundColor: '#222',
            color: '#fff',
            padding: '8px 12px',
            borderRadius: '4px',
            fontSize: '13px',
            fontFamily: 'sans-serif',
            maxWidth: '300px',
            zIndex: '99999',
            pointerEvents: 'none',
            boxShadow: '0 2px 8px rgba(0,0,0,0.3)'
        }});
        document.body.appendChild(tooltip);
    }}

    // Helper: Finds the metric text for whichever cell/text element is hovered
    function getHoveredDefinition(target) {{
        // Walk up to the cell container (<g class="column-cell">)
        const cellGroup = target.closest('.column-cell');
        if (!cellGroup) return null;

        // Check direct text inside this cell
        const text = cellGroup.textContent.trim();
        if (definitions[text]) return definitions[text];

        // OPTIONAL: Trigger on the ENTIRE ROW by finding the row index
        const colBlock = cellGroup.closest('.column-block');
        if (colBlock) {{
            const cellsInCol = Array.from(colBlock.querySelectorAll('.column-cell'));
            const rowIndex = cellsInCol.indexOf(cellGroup);
            const firstCol = gd.querySelector('.table .cells .column-block');
            if (firstCol && rowIndex > -1) {{
                const metricCell = firstCol.querySelectorAll('.column-cell')[rowIndex];
                const metricName = metricCell ? metricCell.textContent.trim() : '';
                if (definitions[metricName]) return definitions[metricName];
            }}
        }}
        return null;
    }}

    gd.addEventListener('mouseover', (e) => {{
        const def = getHoveredDefinition(e.target);
        if (def) {{
            tooltip.textContent = def;
            tooltip.style.display = 'block';
            e.target.style.cursor = 'help';
        }}
    }});

    gd.addEventListener('mousemove', (e) => {{
        if (tooltip.style.display === 'block') {{
            tooltip.style.left = (e.clientX + 14) + 'px';
            tooltip.style.top = (e.clientY + 14) + 'px';
        }}
    }});

    gd.addEventListener('mouseout', (e) => {{
        if (!e.relatedTarget || !e.relatedTarget.closest('.column-cell')) {{
            tooltip.style.display = 'none';
        }}
    }});
}})();
"""


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.dummy import DummyRegressor
    from sklearn.model_selection import train_test_split
    from reggraphic.essential import set_default_template

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    # regression (with noise so the demo shows non-trivial metrics)
    X, y = make_regression(n_samples=500, n_features=20, random_state=random_state, noise=50)

    # train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42
    )

    model_a = LinearRegression()
    model_a.fit(X_train, y_train)
    y_pred_a = model_a.predict(X_test)

    model_b = DummyRegressor(strategy="mean")
    model_b.fit(X_train, y_train)
    y_pred_b = model_b.predict(X_test)

    # metrics
    metrics = compute_metrics(model_a, model_b, X, y_test, y_pred_a, y_pred_b)
    print(metrics)

    # Live monitoring metrics

    # --- Example Usage ---

    # 1. Create Dummy Data
    np.random.seed(42)
    N_train = 1000
    N_live = 500

    # Feature 1: Stable (Good for PSI/KS)
    X_train_stable = np.random.normal(loc=10, scale=2, size=N_train)
    X_live_stable = np.random.normal(loc=10.5, scale=2.1, size=N_live)  # Slight, stable drift

    # Feature 2: Drifting (Bad for PSI/KS)
    X_train_drift = np.random.normal(loc=5, scale=1, size=N_train)
    X_live_drift = np.random.normal(loc=8, scale=1.5, size=N_live)  # Significant mean shift

    # Feature 3: Stable (For KL/JSD comparison)
    X_train_discrete = np.random.choice([1, 2, 3, 4], size=N_train, p=[0.4, 0.3, 0.2, 0.1])
    X_live_discrete = np.random.choice([1, 2, 3, 4], size=N_live, p=[0.3, 0.4, 0.2, 0.1])  # Clear shift

    # Create DataFrames for testing
    train_df = pd.DataFrame({'Stable': X_train_stable, 'Drift': X_train_drift, 'Discrete': X_train_discrete})
    live_df = pd.DataFrame({'Stable': X_live_stable, 'Drift': X_live_drift, 'Discrete': X_live_discrete})

    # --- Stable Feature Test ---
    psi_stable, psi_int = psi_statistic(live_df['Stable'], train_df['Stable'])
    print(f"\n[Stable Feature]: PSI = {psi_stable:.4f} | Interpretation: {psi_int}")

    ks_stable, ks_int = ks_statistic(live_df['Stable'], train_df['Stable'])
    print(f"[Stable Feature]: KS Statistic = {ks_stable:.4f} | Interpretation: {ks_int}")

    # --- Drifting Feature Test ---
    psi_drift, psi_int = psi_statistic(live_df['Drift'], train_df['Drift'])
    print(f"\n[Drifting Feature]: PSI = {psi_drift:.4f} | Interpretation: {psi_int}")

    ks_drift, ks_int = ks_statistic(live_df['Drift'], train_df['Drift'])
    print(f"[Drifting Feature]: KS Statistic = {ks_drift:.4f} | Interpretation: {ks_int}")

    # --- KL Divergence Test ---
    kld, kld_int = kld_divergence(live_df['Discrete'], train_df['Discrete'])
    print(f"[Discrete Feature]: KL Divergence = {kld:.4f} | Interpretation: {kld_int}")

    # --- JSD Test ---
    jsd, jsd_int = jsd_divergence(live_df['Discrete'], train_df['Discrete'])
    print(f"[Discrete Feature]: JSD Divergence = {jsd:.4f} | Interpretation: {jsd_int}")

    # Scenario A: Perfect Match
    train_schema_ok = pd.DataFrame({'A': [1, 2], 'B': ['x', 'y']})
    live_schema_ok = pd.DataFrame({'A': [3, 4], 'B': ['z', 'w']})
    schema_issues_ok, schema_int_ok = check_schema(train_schema_ok, live_schema_ok)
    print(f"A. OK Schema: {schema_issues_ok} | Interpretation: {schema_int_ok}")

    # Scenario B: Column Missing/Type Mismatch
    train_schema_bad = pd.DataFrame({'A': [1, 2], 'B': ['x', 'y'], 'C': [True, False]})
    live_schema_bad = pd.DataFrame({'A': [3, 4], 'B': ['z', 'w']})  # C column missing
    schema_issues_bad, schema_int_bad = check_schema(train_schema_bad, live_schema_bad)
    print(f"B. Missing Column Schema: {schema_issues_bad} | Interpretation: {schema_int_bad}")

    drift_results = compute_drift(X_test, X_train)
    print(drift_results)

    pd.set_option('display.max_columns', None)
    stable_df = compute_drift_df(X_test, X_train, averaged=False)
    print(stable_df)

    drift_df = compute_drift_df(X_live_drift, X_train_drift, averaged=True)
    print(drift_df)
