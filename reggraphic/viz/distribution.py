"""Residual distribution visualizations, in plotly format."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from reggraphic.viz.common import (
    _hat_matrix_and_p,
    residual_metrics,
)


def residual_density(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    reference=True,
    **kwargs,
):
    """Residual density plot with a Gaussian KDE overlay.

    A smoothed view of the residual distribution (or the standardized residuals
    when ``X`` is provided) alongside a Gaussian kernel density estimate, so the
    symmetry and normality of the residuals can be judged at a glance.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): optional feature matrix, used to compute
            standardized residuals.
        reference (bool): add a KDE (Gaussian) overlay.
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
    residual = y - y_pred
    leverages, p = None, 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
        residual, _, _ = residual_metrics(y, y_pred, leverages, p)

    df = pd.DataFrame({"residual": residual})
    fig = px.histogram(
        df,
        x="residual",
        nbins=min(50, max(10, int(np.sqrt(df.size)))),
        histnorm="probability density",
        **kwargs,
    )
    fig.update_traces(opacity=0.6)
    if reference and df["residual"].nunique() > 1:
        try:
            from scipy import stats

            kde = stats.gaussian_kde(df["residual"].values)
            grid = np.linspace(df["residual"].min(), df["residual"].max(), 300)
            fig.add_trace(
                go.Scatter(
                    x=grid,
                    y=kde.evaluate(grid),
                    mode="lines",
                    line=dict(color="red", width=3),
                    name="Gaussian KDE",
                )
            )
        except (ValueError, ImportError):
            pass
    fig.update_layout(
        title="<b>Residual Density</b>"
        "<br><sub>Residual distribution with Gaussian KDE</sub>",
        xaxis_title="Residual",
        yaxis_title="Density",
        showlegend=False,
    )
    return fig


def residual_histogram(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    bins=None,
    reference=True,
    extended=False,
    **kwargs,
):
    """Histogram of the regression residuals.

    A quick look at the residual distribution. A normal-looking, symmetric,
    bell-shaped histogram supports the Gaussian-residual assumption; skew,
    multimodality, or heavy tails suggest the model could be improved.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): optional feature matrix, used to compute
            standardized residuals.
        bins (int or str): number of histogram bins.
        reference (bool): annotate the mean and normal reference overlay.
        extended (bool): also return the summary dataframe.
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
    leverages, p = None, 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
        std, _, _ = residual_metrics(y, y_pred, leverages, p)
    else:
        std = residual

    df = pd.DataFrame({"standardized_residual": std})
    hist = px.histogram(
        df,
        x="standardized_residual",
        nbins=bins if bins is not None else min(50, max(10, int(np.sqrt(df.size)))),
        **kwargs,
    )
    fig = hist
    fig.update_traces(opacity=0.75)
    if reference:
        fig.add_hline(
            residual.mean(),
            line_dash="dash",
            line_color="red",
            line_width=2,
            annotation_text=f"mean = {residual.mean():.3f}",
        )
    fig.update_layout(
        title="<b>Residual Histogram</b>" "<br><sub>Distribution of residuals</sub>",
        xaxis_title="Residual",
        yaxis_title="Count",
        showlegend=False,
    )
    if extended:
        return fig, df
    return fig


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    from reggraphic.template import set_default_template

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    X, y = make_regression(
        n_samples=300, n_features=5, random_state=random_state, noise=20
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    fig = residual_histogram(model=model, y=y_test, y_pred=y_pred, X=X_test)
    fig.show()

    fig = residual_density(model=model, y=y_test, y_pred=y_pred, X=X_test)
    fig.show()
