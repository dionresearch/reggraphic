"""Regression visualizations, in plotly format and some also in pandas format."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from plotly.subplots import make_subplots


from reggraphic.viz.common import (
    _hat_matrix_and_p,
    _model_title,
    residual_metrics,
)


def cooks_d(
        y,
        y_pred,
        X=None,
        threshold=0.5,
        reference=True,
        **kwargs,
):
    """Cook's D leverage/influence diagnostic.

    Plots the Cook's D influence of each observation against its sample index
    (or leverage when `X` is provided). Cook's D measures how much the fitted
    values would change if an observation were removed. Points above the
    threshold line are influential.

    Args:
        y (series or array): actual target values.
        y_pred (series or array): predicted target values.
        X (DataFrame or array): optional feature matrix, used to compute leverages.
        threshold (float): Cook's D threshold. Defaults to the conventional
            0.5; when not provided it is derived from the data.
        reference (bool): add a horizontal reference line at the threshold.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    if X is not None:
        Xmat = pd.DataFrame(X).values.astype(float)
        # Manually construct the design matrix, including intercept (column of ones)
        Xmat_design = np.column_stack([np.ones(Xmat.shape[0]), Xmat])

        # Calculate leverage H = X_design * (X_design.T * X_design)^-1 * X_design.T
        XtX_inv = np.linalg.pinv(Xmat_design.T @ Xmat_design)
        H = Xmat_design @ XtX_inv @ Xmat_design.T
        leverages = np.diag(H)
        p = Xmat_design.shape[1]
    else:
        leverages, p = None, 2
    if leverages is None:
        leverages = np.ones_like(y) / y.size
        p = 2
    std, cooksd_vals, s = residual_metrics(y, y_pred, leverages, p)
    indices = np.arange(1, y.size + 1)

    if threshold is None:
        threshold = 4 / max(y.size, 1)

    df = pd.DataFrame({"observation": indices, "Cook's D": cooksd_vals})
    fig = px.scatter(
        df,
        x="observation",
        y="Cook's D",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))
    if reference:
        fig.add_hline(
            threshold,
            line_dash="dash",
            line_color="red",
            line_width=1,
            annotation_text=f"threshold={threshold:.2f}",
            annotation_position="top right",
        )
    fig.update_layout(
        title="<b>Cook's D</b><br><sub>Influence of each observation</sub>",
        xaxis_title="Observation",
        yaxis_title="Cook's D",
    )
    if threshold > 0:
        influential = df[df["Cook's D"] > threshold]
        if len(influential) > 0:
            fig.add_annotation(
                text=f"{len(influential)} influential "
                     f"observation(s) (Cook's D > {threshold:.2f})",
                xref="paper",
                yref="paper",
                x=0.02,
                y=0.98,
                xanchor="left",
                yanchor="bottom",
                font=dict(size=11),
            )
    return fig


def normal_pp(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    extended=False,
    reference=True,
    **kwargs,
):
    """
    Display a Normal Probability–Probability (P‑P) plot of residuals.

    The horizontal axis shows the theoretical normal CDF, while the vertical
    axis shows the empirical CDF of the (possibly standardized) residuals.
    Points that lie close to the diagonal line indicate a good normal fit.

    Args:
        model (fitted model): optional, for the title.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values. When None, the
            model is expected to expose a `predict` method.
        X (DataFrame or array): optional feature matrix used to compute
            standardized residuals; when None, ordinary residuals are used.
        extended (bool): also return the summary dataframe.
        reference (bool): add a reference line (Theil-Sen).
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure (, Dataframe if extended)
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = (
        np.asarray(y_pred, dtype=float).ravel()
        if y_pred is not None
        else model.predict(X)
    )
    residual = y - y_pred

    leverages = None
    p = 2  # default: intercept + slope (no extra covariates)
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
        residual, _, _ = residual_metrics(y, y_pred, leverages, p)

    n = residual.size
    ranks = np.arange(1, n + 1)
    ecdf = (ranks - 0.5) / n
    tcdf = stats.norm.cdf(residual)

    df = pd.DataFrame(
        {
            "Theoretical CDF": tcdf,
            "Empirical CDF": ecdf,
            "Residual": residual,
        }
    )

    fig = px.scatter(
        df,
        x="Theoretical CDF",
        y="Empirical CDF",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))

    if reference:
        # Diagonal line y = x
        fig.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(color="red", dash="dash", width=2),
                name="Ideal fit",
            )
        )

    fig.update_layout(
        title=f"<b>{_model_title(model)} - Normal P-P</b>"
        "<br><sub>Empirical CDF vs. theoretical normal CDF</sub>",
        xaxis_title="Theoretical CDF",
        yaxis_title="Empirical CDF",
    )
    return (fig, df) if extended else fig


def normal_qq(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    extended=False,
    reference=True,
    **kwargs,
):
    """Display a Normal quantile-quantile (Q-Q) plot of residuals.

    Compares the distribution of residuals to a normal distribution. If the
    residuals are normally distributed, the points fall approximately along a
    straight reference line. Deviations indicate skew, heavy/light tails, or
    outliers.

    Args:
        model (fitted model): optional, for the title.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values. When None, the
            model is expected to expose a `predict` method.
        X (DataFrame or array): optional feature matrix used to compute
            standardized residuals; when None, ordinary residuals are used.
        extended (bool): also return the summary dataframe.
        reference (bool): add a reference line (Theil-Sen).
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure (, Dataframe if extended)
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = (
        np.asarray(y_pred, dtype=float).ravel()
        if y_pred is not None
        else model.predict(X)
    )
    residual = y - y_pred
    leverages = None
    p = 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
        residual, _, _ = residual_metrics(y, y_pred, leverages, p)
    resid_sorted = np.sort(residual)
    n = resid_sorted.size
    theoretical = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)

    df = pd.DataFrame(
        {"theoretical quantiles": theoretical, "sample quantiles": resid_sorted}
    )
    fig = px.scatter(
        df,
        x="theoretical quantiles",
        y="sample quantiles",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))
    if reference:
        # Theil-Sen reference line through the 1st and 3rd sample quartiles.
        q1 = np.percentile(resid_sorted, 25)
        q3 = np.percentile(resid_sorted, 75)
        t1 = stats.norm.ppf(0.25)
        t3 = stats.norm.ppf(0.75)
        slope = (q3 - q1) / (t3 - t1)
        intercept = q1 - slope * t1
        lo, hi = theoretical.min(), theoretical.max()
        fig.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[intercept + slope * lo, intercept + slope * hi],
                mode="lines",
                line=dict(color="red", dash="dash", width=2),
                name="normal",
            )
        )
    fig.update_layout(
        title=f"<b>{_model_title(model)} - Normal Q-Q</b>"
        "<br><sub>Standardized residuals vs. normal</sub>",
        xaxis_title="Theoretical quantiles",
        yaxis_title="Sample quantiles",
    )
    return (fig, df) if extended else fig


def observed_vs_predicted(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    reference=True,
    **kwargs,
):
    """Observed vs. predicted values scatter.

    Plots the actual target values against the values predicted by the model.
    A perfect fit lies exactly on the diagonal ``y = y_pred``. Systematic
    deviations from the diagonal (curves, a fan, or a slope that is not 1)
    reveal bias, heteroscedasticity, or misspecification.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): optional feature matrix (unused for the plot
            other than supplying the title); kept for API consistency.
        reference (bool): add the identity (and a least-squares 1:1) reference.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = (
        np.asarray(y_pred, dtype=float).ravel()
        if y_pred is not None
        else model.predict(X)
    )

    df = pd.DataFrame({"observed": y, "predicted": y_pred})
    fig = px.scatter(
        df,
        x="predicted",
        y="observed",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))
    lo = min(df.min().min(), 0)
    hi = max(df.max().max(), 0)
    extent = max(abs(lo), abs(hi))
    if reference:
        fig.add_trace(
            go.Scatter(
                x=[-extent, extent],
                y=[-extent, extent],
                mode="lines",
                line=dict(color="red", dash="dash", width=2),
                name="y=y_pred",
            )
        )
    fig.update_layout(
        title="<b>Observed vs. Predicted</b>"
        "<br><sub>Actual vs. predicted target values</sub>",
        xaxis_title="Predicted values",
        yaxis_title="Observed values",
    )
    return fig


def scale_location(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    reference=True,
    **kwargs,
):
    """Scale-Location plot.

    Plots the square root of the absolute standardized residuals against the
    fitted values. It helps to check for homoscedasticity (constant variance).
    A flat, evenly-scattered cloud suggests constant variance; a funnel or
    trend indicates heteroscedasticity.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): optional feature matrix for leverages.
        reference (bool): add a smooth reference line.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = (
        np.asarray(y_pred, dtype=float).ravel()
        if y_pred is not None
        else model.predict(X)
    )
    leverages = None
    p = 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
    std, _, _ = residual_metrics(y, y_pred, leverages, p)
    sqrt_std = np.sqrt(np.abs(std))

    df = pd.DataFrame({"fitted": y_pred, "√|Standardized|": sqrt_std})
    fig = px.scatter(
        df,
        x="fitted",
        y="√|Standardized|",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))
    if reference:
        order = np.argsort(y_pred)
        smooth = (
            pd.Series(sqrt_std)[order]
            .rolling(window=15, center=True, min_periods=5)
            .mean()
        )
        fig.add_trace(
            go.Scatter(
                x=y_pred[order],
                y=smooth,
                mode="lines",
                line=dict(color="red", width=2),
                name="smooth",
            )
        )
    fig.update_layout(
        title="<b>Scale-Location</b><br><sub>√|Standardized residuals| vs. Fitted</sub>",
        xaxis_title="Fitted values",
        yaxis_title="√|Standardized residual|",
    )
    return fig


obs_v_pred = observed_vs_predicted


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    from reggraphic.template import set_default_template

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    # Build a regression dataset, fit a model, and demo each diagnostic.
    X, y = make_regression(
        n_samples=300, n_features=5, random_state=random_state, noise=20
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, vertical_spacing=0.1)
    fig.add_trace(
        scale_location(model=model, y=y_test, y_pred=y_pred, X=X_test).data[0], 1, 1
    )
    fig.add_trace(
        normal_qq(model=model, y=y_test, y_pred=y_pred, X=X_test).data[0], 1, 2
    )
    fig.update_layout(
        title="<b>Diagnostic Pair: Scale-Location & Normal Q-Q</b>", height=500
    )
    fig.show()

    fig = normal_pp(model=model, y=y_test, y_pred=y_pred, X=X_test)
    fig.show()

    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1, vertical_spacing=0.1)
    fig.add_trace(cooks_d(y=y_test, y_pred=y_pred, X=X_test).data[0], 1, 1)
    fig.add_trace(
        observed_vs_predicted(model=model, y=y_test, y_pred=y_pred, X=X_test).data[0],
        1,
        2,
    )
    fig.update_layout(
        title="<b>Diagnostic Pair: Cook's D & Observed vs. Predicted</b>", height=500
    )
    fig.show()
