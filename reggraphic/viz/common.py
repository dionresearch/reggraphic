"""Private helpers shared by the reggraphic viz submodules."""

from collections import Counter
import numpy as np
import pandas as pd
import plotly.graph_objects as go

zoom_js = """
var gd = document.getElementById('{plot_id}');
var isAutoZooming = false;

var originalRanges = gd.data[0].dimensions.map(function(d) {
    return d.range ? d.range.slice() : [Math.min(...d.values), Math.max(...d.values)];
});

gd.on('plotly_restyle', function(data) {
    if (isAutoZooming || !data || !data[0]) return;

    var updates = data[0];
    var restylePayload = {};
    var needsZoom = false;

    Object.keys(updates).forEach(function(key) {
        var match = key.match(/^dimensions\\[(\\d+)\\]\\.constraintrange$/);
        if (match && updates[key] && updates[key][0]) {
            var dimIdx = parseInt(match[1], 10);
            var rangeVal = updates[key][0];

            var minVal = Array.isArray(rangeVal[0]) ? Math.min(...rangeVal.map(r => r[0])) : rangeVal[0];
            var maxVal = Array.isArray(rangeVal[0]) ? Math.max(...rangeVal.map(r => r[1])) : rangeVal[1];
            var currentRange = gd.data[0].dimensions[dimIdx].range;

            if (minVal !== undefined && maxVal !== undefined && minVal < maxVal) {
                var eps = (maxVal - minVal) * 0.001;
                if (!currentRange || Math.abs(currentRange[0] - minVal) > eps || Math.abs(currentRange[1] - maxVal) > eps) {
                    restylePayload['dimensions[' + dimIdx + '].range'] = [[minVal, maxVal]];
                    restylePayload['dimensions[' + dimIdx + '].constraintrange'] = [[[minVal - eps, maxVal + eps]]];
                    needsZoom = true;
                }
            }
        }
    });

    if (needsZoom) {
        isAutoZooming = true;
        Plotly.restyle(gd, restylePayload).then(function() {
            isAutoZooming = false;
        });
    }
});

// Keep double-click reset as a convenient shortcut too
gd.on('plotly_doubleclick', function() {
    var resetPayload = {};
    originalRanges.forEach(function(r, i) {
        resetPayload['dimensions[' + i + '].range'] = [r];
        resetPayload['dimensions[' + i + '].constraintrange'] = [null];
    });
    isAutoZooming = true;
    Plotly.restyle(gd, resetPayload).then(function() {
        isAutoZooming = false;
    });
});
"""


def _to_frame(obj):
    """Coerce a series/array into a single column dataframe."""
    if isinstance(obj, pd.DataFrame):
        return obj
    if isinstance(obj, pd.Series):
        return obj.to_frame()
    return pd.DataFrame(np.asarray(obj))


def _model_title(model):
    """Get a display title for a model (or fallback when model is None)."""
    return str(model) if model is not None else "Regression"


def _hat_matrix_and_p(model, X):
    """Compute leverages (hat matrix diagonal) and number of parameters p.

    Args:
        model: a fitted model exposing ``fit_intercept`` (e.g. sklearn
            LinearRegression).
        X (DataFrame or array): feature matrix used to fit the model.

    Returns:
        tuple (leverages, p)
    """
    Xmat = _to_frame(X).values.astype(float)
    fit_intercept = getattr(model, "fit_intercept", True)
    if fit_intercept:
        Xmat = np.column_stack([np.ones(Xmat.shape[0]), Xmat])
    p = Xmat.shape[1]
    XtX_inv = np.linalg.pinv(Xmat.T @ Xmat)
    H = Xmat @ XtX_inv @ Xmat.T
    leverages = np.diag(H)
    leverages = np.clip(leverages, 0.0, 1.0)
    return leverages, p


def residual_metrics(y, y_pred, leverages, p):
    """Standardized residuals, Cook's D, and residual standard error.

    Args:
        y (series or array): actual target values.
        y_pred (series or array): predicted target values.
        leverages (array): hat matrix diagonals. May be ``None`` when the
            hat matrix is unavailable, in which case ordinary (studentized)
            standardized residuals are returned.
        p (int): number of parameters in the model.

    Returns:
        tuple (standardized_residuals, cooksd, s)
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    residual = y - y_pred
    n = y.size
    s = np.sqrt(np.sum(residual**2) / (n - p))
    if s == 0:
        # Perfect fit (or a single point): no variance to standardize by.
        std = np.zeros_like(residual)
        cooksd = np.zeros_like(std)
    elif leverages is None:
        std = residual / s
        cooksd = np.zeros_like(std)
    else:
        std = residual / (s * np.sqrt(1 - leverages))
        cooksd = (std**2 * leverages) / (p * (1 - leverages) ** 2)
    return std, cooksd, s


def value_count(y_list):
    """Get class counts.

    Args:
        y_list (DataFrame or array): usually the target data (y, y_test etc)

    Returns:
        counts (dict)
    """
    count_dict = Counter([str(val) for val in y_list])
    count_dict = {k: [v] for k, v in count_dict.items()}
    return count_dict


if __name__ == "__main__":
    demo = _to_frame(pd.Series([1, 2, 3], name="vals"))
    print("value_count():")
    print(value_count(["a", "a", "b", "b", "b"]))

    # _hat_matrix_and_p + residual_metrics against a fitted model.
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression

    X, y = make_regression(n_samples=100, n_features=4, random_state=0, noise=10)
    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)
    leverages, p = _hat_matrix_and_p(model=model, X=X)
    std, cooksd, s = residual_metrics(y, y_pred, leverages, p)
    print(f"_model_title(): {_model_title(model)}")
    print(f"n leverages: {leverages.shape}, p = {p}")
    print(f"residual std err (s) = {s:.3f}")
    print(f"first 3 standardized residuals: {np.round(std[:3], 3)}")
    print(f"first 3 Cook's D values: {np.round(cooksd[:3], 3)}")
