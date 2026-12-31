"""GLM diagnostic visualization, in plotly format."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy import stats

from reggraphic.viz.common import (
    _hat_matrix_and_p,
    _model_title,
    residual_metrics,
)


def glm_quad(
    model=None,
    y=None,
    y_pred=None,
    X=None,
    **kwargs,
):
    """Display a standard GLM diagnostic 2x2 grid.

    A compact one-page layout reproducing the classic four plots produced by
    ``statsmodels`` / ``R``'s regression diagnostics:

    1. Residuals vs. Fitted - non-linearity / heteroscedasticity.
    2. Normal Q-Q - normality of residuals.
    3. Scale-Location - constant variance.
    4. Cook's D - influential observations.

    Args:
        model (fitted model): optional, for the title and predictions.
        y (series or array): actual target values.
        y_pred (series or array): optional predicted values.
        X (DataFrame or array): optional feature matrix, used for leverages.

    Returns:
        Figure
    """
    template = kwargs.pop("template", None)
    y = np.asarray(y, dtype=float).ravel()
    y_pred = (
        np.asarray(y_pred, dtype=float).ravel()
        if y_pred is not None
        else model.predict(X)
    )
    leverages, p = None, 2
    if X is not None:
        leverages, p = _hat_matrix_and_p(model=model, X=X)
    std, _, _ = residual_metrics(y, y_pred, leverages, p)
    if leverages is None:
        leverages = np.ones_like(y) / max(y.size, 1)

    df = pd.DataFrame(
        {
            "fitted": y_pred,
            "standardized_residual": std,
            "leverage": (
                leverages if leverages is not None else np.ones_like(y) / max(y.size, 1)
            ),
        }
    )

    # Residuals vs. Fitted
    rvf = px.scatter(
        df,
        x="fitted",
        y="standardized_residual",
    )
    rvf.update_traces(marker=dict(size=6))
    rvf.add_hline(0, line_dash="dash", line_color="grey", line_width=1)
    rvf.update_layout(
        title="<b>Residuals vs. Fitted</b>",
        showlegend=False,
    )
    rvf.update_xaxes(title="Fitted")
    rvf.update_yaxes(title="Standardized residual")

    # Normal Q-Q
    resid_sorted = np.sort(df["standardized_residual"].values)
    n = resid_sorted.size
    theoretical = stats.norm.ppf((np.arange(1, n + 1) - 0.5) / n)
    nqq = px.scatter(
        pd.DataFrame({"theoretical": theoretical, "sample": resid_sorted}),
        x="theoretical",
        y="sample",
    )
    nqq.update_traces(marker=dict(size=6))
    q1 = np.percentile(resid_sorted, 25)
    q3 = np.percentile(resid_sorted, 75)
    t1 = stats.norm.ppf(0.25)
    t3 = stats.norm.ppf(0.75)
    slope = (q3 - q1) / (t3 - t1)
    intercept = q1 - slope * t1
    lo, hi = theoretical.min(), theoretical.max()
    nqq.add_trace(
        go.Scatter(
            x=[lo, hi],
            y=[intercept + slope * lo, intercept + slope * hi],
            mode="lines",
            line=dict(color="red", dash="dash", width=2),
            name="normal",
        )
    )
    nqq.update_layout(title="<b>Normal Q-Q</b>", showlegend=False)
    nqq.update_xaxes(title="Theoretical quantiles")
    nqq.update_yaxes(title="Sample quantiles")

    # Scale-Location
    sqrt_std = np.sqrt(np.abs(df["standardized_residual"].values))
    sl = px.scatter(
        pd.DataFrame({"fitted": df["fitted"], "sqrt_std": sqrt_std}),
        x="fitted",
        y="sqrt_std",
    )
    sl.update_traces(marker=dict(size=6))
    sl.update_layout(title="<b>Scale-Location</b>", showlegend=False)
    sl.update_xaxes(title="Fitted")
    sl.update_yaxes(title="√|Standardized residual|")

    # Cook's D
    cooksd = (std**2 * leverages) / (p * (1 - leverages) ** 2)
    cooks_df = pd.DataFrame(
        {
            "observation": np.arange(1, y.size + 1),
            "Cook's D": cooksd,
        }
    )
    threshold = 4 / max(y.size, 1)
    cd = px.scatter(
        cooks_df,
        x="observation",
        y="Cook's D",
    )
    cd.update_traces(marker=dict(size=6))
    cd.add_hline(
        threshold,
        line_dash="dash",
        line_color="red",
        line_width=1,
    )
    cd.update_layout(title="<b>Cook's D</b>", showlegend=False)
    cd.update_xaxes(title="Observation")
    cd.update_yaxes(title="Cook's D")

    fig = make_subplots(
        rows=2,
        cols=2,
        horizontal_spacing=0.12,
        vertical_spacing=0.12,
    )
    for trace in rvf.data:
        fig.add_trace(trace, row=1, col=1)
    for trace in nqq.data:
        fig.add_trace(trace, row=1, col=2)
    for trace in sl.data:
        fig.add_trace(trace, row=2, col=1)
    for trace in cd.data:
        fig.add_trace(trace, row=2, col=2)
    fig.update_layout(
        title=f"<b>{_model_title(model)} - GLM Quad</b>"
        "<br><sub>Residuals vs. Fitted, Normal Q-Q, Scale-Location, "
        "Cook's D</sub>",
        showlegend=False,
        template="dion" if template is None else template,
    )
    return fig


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split

    from reggraphic.template import set_default_template

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    # Demo GLM 2x2 diagnostics.
    X, y = make_regression(
        n_samples=300, n_features=5, random_state=random_state, noise=20
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_pred = model.predict(X_test)

    fig = glm_quad(model=model, y=y_test, y_pred=y_pred, X=X_test)
    fig.show()
