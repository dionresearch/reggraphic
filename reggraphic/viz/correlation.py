"""Autocorrelation and lag-1 diagnostics of regression residuals."""

import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats
from plotly.subplots import make_subplots

from reggraphic.template import colorway


def acv_residuals(y, y_pred, lags=25, reference=True, **kwargs):
    """Lag plot and autocorrelation of regression residuals.

    A quick way to spot serial correlation in residuals (a violation of the
    independence assumption). The top trace is a lag-1 scatter
    (``residual[t]`` vs ``residual[t-1]``) with the autocorrelation and a
    Box-Ljung test statistic annotated. The bottom trace shows the autocorrelation
    function (ACF) with a 95% confidence band.

    Args:
        y (series or array): actual target values.
        y_pred (series or array): predicted target values.
        lags (int): number of ACF lags to compute (top trace always lags 1).
        reference (bool): add the +/- 1.96/sqrt(n) confidence band to the ACF.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    resid = y - y_pred
    resid = resid - resid.mean()
    n = resid.size
    denom = np.sum(resid**2)
    acf = [0.0]
    acf_vals = []
    for k in range(1, lags + 1):
        c = np.sum(resid[k:] * resid[:-k]) / denom
        acf.append(c)
        acf_vals.append(c)
    # Box-Ljung statistic
    acf_no0 = acf[1:]
    k_arr = np.arange(1, len(acf_no0) + 1)
    Q = n * np.sum((np.array(acf_no0) ** 2) / (n - k_arr))
    box_ljung_p = 1 - stats.chi2.cdf(Q, df=len(acf_no0))
    lag1_acf = acf[1]

    df_scatter = pd.DataFrame({"residual": resid})
    df_scatter["lag1"] = df_scatter["residual"].shift(1)
    df_scatter = df_scatter.dropna()
    lag1_scatter = px.scatter(
        df_scatter,
        x="residual",
        y="lag1",
        opacity=0.4,
        **kwargs,
    )
    lag1_scatter.update_traces(marker=dict(size=6))
    if reference:
        lag1_scatter.add_hline(0, line_dash="dash", line_color="grey", line_width=1)
        lag1_scatter.add_vline(0, line_dash="dash", line_color="grey", line_width=1)
    lag1_scatter.update_layout(
        xaxis_title="Residual(t-1)",
        yaxis_title="Residual(t)",
        showlegend=False,
    )

    lag1_scatter.add_annotation(
        text=f"ACF(1)={lag1_acf:.3f}<br>Box-Ljung Q={Q:.1f}, p={box_ljung_p:.3g}",
        x=0.98,
        y=0.98,
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        xref="paper",
        yref="paper",
        font=dict(size=11),
    )
    df_acf = pd.DataFrame(
        {
            "lag": list(range(0, lags)),
            "acf": np.array(acf[:lags]),
        }
    )
    acf_fig = px.bar(
        df_acf,
        x="lag",
        y="acf",
        color="acf",
    )
    acf_fig.update_layout(
        title="ACF", showlegend=False, xaxis_title="lag", yaxis_title="ACF"
    )
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        row_heights=[0.5, 0.5],
    )
    fig.add_trace(lag1_scatter.data[0], row=1, col=1)
    for ann in lag1_scatter.layout.annotations:
        fig.add_annotation(ann)

    fig.add_annotation(
        text="<b>Residuals vs. lag-1</b>",
        x=0.01,
        y=0.96,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        showarrow=False,
        font=dict(size=13),
    )
    fig.add_annotation(
        text="<b>Autocorrelation with 95% CI</b>",
        x=0.01,
        y=0.46,
        xref="paper",
        yref="paper",
        xanchor="left",
        yanchor="bottom",
        showarrow=False,
        font=dict(size=13),
    )
    fig.add_trace(acf_fig.data[0], row=2, col=1)
    if reference:
        band = 1.96 / np.sqrt(n)
        fig.add_hline(
            band, row=2, col=1, line_dash="dash", line_color="grey", line_width=1
        )
        fig.add_hline(
            -band, row=2, col=1, line_dash="dash", line_color="grey", line_width=1
        )
        fig.add_hline(0, row=2, col=1, line_color="black", line_width=1)
    fig.update_layout(
        title="ACV Residuals",
        showlegend=False,
    )
    fig.update_xaxes(title="Residuals", row=1, col=1)
    fig.update_xaxes(title="Residual lag", row=2, col=1)
    fig.update_yaxes(title="Lag-1 Residuals", row=1, col=1)
    fig.update_yaxes(title="ACF", row=2, col=1)
    return fig


def predictor_correlation_matrix(
    X, y=None, corr_type="pearson", hide_dup=True, **kwargs
):
    """Return a heatmap figure of predictor correlation.

    Args:
        X : array-like or pandas.DataFrame
            Predictor matrix. If a DataFrame, column names are used for labels.
        y : array-like, optional
            Target variable. If supplied, it will be added to the correlation
            matrix for reference.
        corr_type : str, optional. "kendall", "pearson" (default) or "spearman".
            Correlation method passed to ``pandas.DataFrame.corr``.
        hide_dup : bool, optional. If false, also shows the mirrored half and diagonal
        **kwargs : dict
            Additional keyword arguments forwarded to ``plotly.express.imshow``.

    Returns:
        plotly.graph_objects.Figure
            A heatmap of the correlation matrix.
    """
    if isinstance(X, pd.DataFrame):
        df = X
    else:
        df = pd.DataFrame(X).copy()
        df.columns = [f"f{c}" for c in df.columns]
    if y is not None:
        df["target"] = y
    corr = df.corr(method=corr_type)
    if hide_dup:
        mask = np.triu(np.ones_like(corr, dtype=bool))
        corr_masked = corr.mask(mask)
        corr_masked = corr_masked.iloc[1:, :-1]
    else:
        corr_masked = corr

    fig = px.imshow(
        corr_masked,
        text_auto=".3f",
        aspect="auto",
        zmin=-1,
        zmax=1,
        color_continuous_scale=[[0, colorway[1]], [0.499, "white"], [1, colorway[2]]],
        **kwargs,
    )
    fig.update_layout(title="Predictor Correlation Matrix")

    return fig


def vif_values(X, **kwargs):
    """Compute variance inflation factors (VIF) for each predictor.

    The VIF for a predictor is ``1 / (1 - R**2)``, where ``R**2`` comes from
    regressing that predictor on every other predictor. High values indicate
    that a predictor is well explained by the others (multicollinearity).

    Args:
        X (array-like or pandas.DataFrame): predictor matrix. Column names, if
            available, are preserved and used as labels.
        **kwargs: not used; accepted for consistency with the other viz
            functions.

    Returns:
        pandas.DataFrame: two columns, ``predictor`` and ``vif``, sorted by
        ``vif`` in descending order.
    """
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    # Drop the constant/intercept column if present; it is uncorrelated with
    # everything else and would otherwise have a defined VIF of 1.0.
    numeric = X.select_dtypes(include="number")
    numeric = numeric.loc[:, numeric.std(ddof=0) > 0]
    names = list(numeric.columns)
    if len(names) == 0:
        return pd.DataFrame(columns=["predictor", "vif"])
    corr = numeric.corr()
    r_squared = 1.0 - (1.0 / np.diag(np.linalg.pinv(corr.values)))
    r_squared = np.clip(r_squared, 0.0, 1.0)
    vif = 1.0 / (1.0 - r_squared)
    vif = np.where(np.isinf(vif), np.nan, vif)
    df = pd.DataFrame({"predictor": names, "vif": vif}).sort_values(
        "vif", ascending=False
    )
    return df.reset_index(drop=True)


def vif_bar(X, reference_lines=(5, 10), color=None, **kwargs):
    """Horizontal bar chart of VIF values, ranked highest first.

    VIF (variance inflation factor) flags multicollinearity: predictors with
    VIF above a threshold are hard to interpret in isolation. Because the bars
    run horizontally, reference lines (the classic 5 and 10 cut-offs) cut
    straight across, making it easy to spot problem variables at a glance.

    Args:
        X (array-like or pandas.DataFrame): predictor matrix.
        reference_lines (tuple of float): horizontal reference levels to draw,
            e.g. ``(5, 10)`` to flag moderate/severe multicollinearity. Pass an
            empty tuple to omit them.
        color (str, optional): bar color. Defaults to ``colorway[0]``.
        **kwargs: additional keyword arguments forwarded to
            ``plotly.express.bar``.

    Returns:
        plotly.graph_objects.Figure
    """
    if color is None:
        color = colorway[0]
    df = vif_values(X)
    if len(df) == 0:
        raise ValueError(
            "No numeric predictors with variance available to compute VIF."
        )
    fig = px.bar(
        df,
        y="predictor",
        x="vif",
        orientation="h",
        **kwargs,
    )
    fig.update_traces(marker=dict(color=color))
    for level in reference_lines:
        fig.add_vline(
            level,
            line_dash="dash",
            line_color="grey",
            line_width=1,
        )
    fig.update_layout(
        title="<b>Variance Inflation Factors (VIF)</b><br><sub>Ranked highest "
        "first &#8212; bars past the reference lines flag multicollinearity</sub>",
        xaxis_title="VIF",
        yaxis_title="Predictor",
        showlegend=False,
    )
    fig.update_xaxes(range=[0, None])
    return fig


#: aliases
acv = acv_residuals
pcm = predictor_correlation_matrix


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression

    from reggraphic.template import set_default_template

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    # Build a regression dataset, fit a model, and demo the diagnostic.
    X, y = make_regression(
        n_samples=300, n_features=5, random_state=random_state, noise=20
    )

    cf = predictor_correlation_matrix(X, y, hide_dup=False)
    cf.show()

    X_df = pd.DataFrame(X, columns=["F1", "F2", "F3", "F4", "F5"])
    cf = predictor_correlation_matrix(X_df, y)
    cf.show()

    vif = vif_values(X)
    print(vif)

    fig = vif_bar(X, reference_lines=(5, 10))
    fig.show()

    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)

    fig = acv_residuals(y, y_pred, lags=25, reference=True)
    fig.show()
