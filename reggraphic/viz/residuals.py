"""Residual visualizations, in plotly format."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from reggraphic.template import set_default_template
from reggraphic.viz.common import (
    _hat_matrix_and_p,
    _model_title,
    residual_metrics,
    _to_frame,
)


def residuals_vs_fitted(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    reference=True,
    extended=False,
    add_sd=False,
    **kwargs,
):
    """Residuals vs. Fitted-values scatter.

    Plots residuals (observed – predicted) against fitted values to detect non-linearity and
    heteroscedasticity. A clear pattern (curve, funnel, fan) indicates the
    linear model may be misspecified.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): optional feature matrix for leverages.
        reference (bool): add smoothed reference lines at 0 and a lowess-ish fit.
        extended (bool): also return the summary dataframe.
        add_sd : bool, default False. If True, adds ±1‑σ bands around the reference line.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure (, Dataframe if extended)
    """
    y = np.asarray(y, dtype=float).ravel()
    if y_pred is not None:
        y_pred = (
            np.asarray(y_pred, dtype=float).ravel()
            if y_pred is not None
            else model.predict(X)
        )
    else:
        if model is None:
            raise ValueError(
                "Either provide a fitted ``model`` or ``y_pred``."
            )
        y_pred = np.asarray(model.predict(X), dtype=float).ravel()

    leverages = None
    p = 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
    std, _, _ = residual_metrics(y, y_pred, leverages, p)

    df = pd.DataFrame({"fitted": y_pred, "Standardized residual": std})
    fig = px.scatter(
        df,
        x="fitted",
        y="Standardized residual",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))
    if reference:
        fig.add_hline(
            0,
            line_dash="dash",
            line_color="red",
            line_width=2,
            annotation_text="0",
        )
        order = np.argsort(df["fitted"].values)
        smooth = (
            df.iloc[order]["Standardized residual"]
            .rolling(window=15, center=True, min_periods=5)
            .mean()
        )
        fig.add_trace(
            go.Scatter(
                x=df["fitted"].values[order],
                y=smooth,
                mode="lines",
                line=dict(color="grey", width=2),
                name="smooth",
            )
        )
        if add_sd:
            residuals = y - y_pred
            lo = min(df.min().min(), 0)
            hi = max(df.max().max(), 0)
            extent = max(abs(lo), abs(hi))
            std = np.std(residuals)
            fig.add_trace(
                go.Scatter(
                    x=[-extent, extent],
                    y=[std, std],
                    mode="lines",
                    line=dict(color="blue", dash="dot", width=1),
                    name="+1σ",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[-extent, extent],
                    y=[-std, -std],
                    mode="lines",
                    line=dict(color="blue", dash="dot", width=1),
                    name="-1σ",
                )
            )
    fig.update_layout(
        title="<b>Residuals vs. Fitted</b>"
        "<br><sub>Standardized residuals vs. Fitted values</sub>",
        xaxis_title="Fitted values",
        yaxis_title="Standardized residual",
    )
    if extended:
        return fig, df
    return fig


def residuals_vs_leverage(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    contour=True,
    threshold=0.5,
    leverage_threshold=True,
    **kwargs,
):
    """Residuals vs. Leverage plot with Cook's distance contours.

    Plots the standardized residuals against the sample leverages (the diagonal
    of the hat matrix). It is a convenient single view that reveals two things
    at once: points with high leverage (far right) and influential observations
    (beyond the Cook's D contour lines). A dashed vertical line marks the
    conventional leverage threshold ``2 * p / n``.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): required feature matrix, used to compute the
            leverage (hat matrix diagonal) and the parameter count ``p``.
        contour (bool): add Cook's D contour lines.
        threshold (float): Cook's D value for the contour lines.
        leverage_threshold (bool): add the vertical ``2 * p / n`` line.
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
    if X is None:
        raise ValueError("X is required to compute leverages.")
    leverages, p = _hat_matrix_and_p(model=model, X=X)
    std, _, _ = residual_metrics(y, y_pred, leverages, p)

    df = pd.DataFrame({"leverage": leverages, "standardized_residual": std})
    fig = px.scatter(
        df,
        x="leverage",
        y="standardized_residual",
        **kwargs,
    )
    fig.update_traces(marker=dict(size=7))
    fig.add_hline(
        0,
        line_dash="dash",
        line_color="grey",
        line_width=1,
    )
    if leverage_threshold:
        lev = 2 * p / max(df.size, 1)
        fig.add_vline(
            lev,
            line_dash="dash",
            line_color="red",
            line_width=1,
            annotation_text=f"2p/n = {lev:.3f}",
            annotation_position="bottom left",
        )
    if contour:
        # Cook's D contour lines solve  std = sqrt(D * p) * (1 - h) / sqrt(h).
        h = np.linspace(1e-3, np.clip(np.max(leverages) * 1.5, 0.5, 0.95), 200)
        for d in (0.25, threshold, 1.0):
            std_contour = np.sqrt(d * p) * (1 - h) / np.sqrt(h)
            fig.add_trace(
                go.Scatter(
                    x=h,
                    y=std_contour,
                    mode="lines",
                    line=dict(color="grey", dash="dot", width=1),
                    name=f"Cook's D = {d}",
                )
            )
    fig.update_layout(
        title="<b>Residuals vs. Leverage</b><br>"
        "<sub>Standardized residuals vs. Leverage</sub>",
        xaxis_title="Leverage",
        yaxis_title="Standardized residual",
    )
    return fig


def residuals_vs_predictors(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    reference=True,
    ncols=2,
    **kwargs,
):
    """Residuals vs. each predictor.

    Produces one scatter of the standardized residuals against each predictor
    column of ``X``. These help spot remaining structure the model failed to
    capture (curves, trends, changing variance). Each panel includes a smoothed
    reference line when ``reference`` is True.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values (needed for residuals).
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): feature matrix; each column is plotted against
            the residuals.
        reference (bool): add smoothed reference lines at 0.
        ncols (int): number of predictor panels per row.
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
    Xm = _to_frame(X) if X is not None else None
    leverages, p = None, 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
    std, _, _ = residual_metrics(y, y_pred, leverages, p)

    df = pd.DataFrame({"standardized_residual": std})
    if Xm is not None:
        Xm = Xm.reset_index(drop=True)
        df = pd.concat([df, Xm], axis=1)

    cols = list(df.columns[1:])
    nrows = max(1, int(np.ceil(len(cols) / ncols)))
    fig = make_subplots(
        rows=nrows,
        cols=ncols,
        horizontal_spacing=0.1,
        vertical_spacing=0.12,
    )
    for i, col in enumerate(cols):
        row = i // ncols + 1
        col_i = i % ncols + 1
        order = np.argsort(df[col].values)
        trace = px.scatter(
            df,
            x=col,
            y="standardized_residual",
        )
        fig.add_trace(trace.data[0], row=row, col=col_i)
        if reference:
            fig.add_hline(
                0,
                row=row,
                col=col_i,
                line_dash="dash",
                line_color="grey",
                line_width=1,
            )
            smooth = (
                df.iloc[order]["standardized_residual"]
                .rolling(
                    window=15,
                    center=True,
                    min_periods=5,
                )
                .mean()
            )
            fig.add_trace(
                go.Scatter(
                    x=df[col].values[order],
                    y=smooth,
                    mode="lines",
                    line=dict(color="red", width=2),
                    name="smooth",
                ),
                row=row,
                col=col_i,
            )
    fig.update_layout(
        title="<b>Residuals vs. Predictors</b>"
        "<br><sub>Standardized residuals vs. each feature</sub>",
        showlegend=False,
    )
    # Set axis titles only on the outer panels.
    for i, col in enumerate(cols):
        row = i // ncols + 1
        col_i = i % ncols + 1
        if row == nrows:
            fig.update_xaxes(title=col, row=row, col=col_i)
        if col_i == 1:
            fig.update_yaxes(title="Standardized residual", row=row, col=col_i)
    return fig


res_v_fit = residuals_vs_fitted
res_v_lev = residuals_vs_leverage
res_v_pred = residuals_vs_predictors


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    # Build a regression dataset, fit a model, and demo each residual plot.
    X, y = make_regression(
        n_samples=300, n_features=5, random_state=random_state, noise=20
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    fig = residuals_vs_fitted(model=model, y=y_test, y_pred=y_pred, X=X_test, add_sd=True)
    fig.show()

    fig = residuals_vs_leverage(model=model, y=y_test, y_pred=y_pred, X=X_test)
    fig.show()

    fig = residuals_vs_predictors(model=model, y=y_test, y_pred=y_pred, X=X_test)
    fig.show()
