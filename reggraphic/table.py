"""Regression tables, in plotly and pandas format."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from reggraphic.common import complementary_hex_color, heatmap_colorscale


def drift_table(X_live, X_train, extended=False, colorscale=None, format=None, template=None, averaged=True, filter_low=False, **kwargs):
    """Drift indicators table.

    Calculates PSI, KS, KLD, JSD and validates schema data types.

    Args:
        X_live (DataFrame): live data
        X_train (DataFrame): training data
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale
        format (list): format string(s) for plotly `go.Table`
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        averaged (bool): averaged indicators instead of per feature
        filter_low (bool): filter out low issues, will show only moderate and high comments
        **kwargs: any Plotly kwargs for `go.Table`

    Returns:
        Figure (, Dataframe if extended)
    """
    from reggraphic.metrics import compute_drift_df

    if format is None:
        format = [None, ".3~f"]
    df = compute_drift_df(X_live, X_train, averaged=averaged)
    print(df.columns)
    if "Comment" in df.columns:
        df["Comment"] = "<sup>" + df["Comment"] + "</sup>"
        if filter_low:
            df["Comment"] = df["Comment"].replace(
                to_replace=r'^Low.*',
                value='',
                regex=True
            )
    else:
        regular_cols = ['Column']
        tuple_cols = ['PSI', 'KS Stats', 'KLD', 'JSD']

        expanded = pd.concat(
            {col: pd.DataFrame(df[col].tolist(), index=df.index, columns=['value', 'comment'])
             for col in tuple_cols},
            axis=1
        )

        if 'Column' in df:
            regular_df = df[regular_cols].copy()
            regular_df.columns = pd.MultiIndex.from_tuples([(c, '') for c in regular_cols])
            df = pd.concat([regular_df, expanded], axis=1)
        else:
            df = expanded
        idx = pd.IndexSlice
        df.loc[:, idx[:, 'comment']] = '<sup>' + df.loc[:, idx[:, 'comment']].astype(str) + '</sup>'
        df.loc[:, idx[:, 'comment']] = df.loc[:, idx[:, 'comment']].astype(str).replace(
            to_replace=r'^<sup>Low.*',
            value='',
            regex=True)
    title = f"<b>{'Averaged' if averaged else ''} Drift Indicators</b>"
    fig = table(
        df,
        title,
        colorscale=colorscale,
        template=template,
        format=format,
        named_index=True,
        multi_index=True,
        **kwargs,
    )
    if extended:
        return fig, df
    return fig


def mean_absolute_error_table(
    y, y_pred, extended=False, colorscale=None, format=None, template=None, **kwargs
):
    """Mean Absolute Error (MAE) table.

    Given actual `y` and predicted `y_pred` values, this returns the MAE metric as a table.

    Args:
        y (Series or array): actual target values
        y_pred (Series or array): predicted target values
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        format (list): format string(s) for plotly `go.Table` (e.g. `[None, ".2~f"]`). If None, the default `[None, ".2~f"]` is used.
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for `go.Table`

    Returns:
        Figure (, Dataframe if extended)
    """
    mae = mean_absolute_error(y, y_pred)
    df = pd.DataFrame({"MAE": [mae], "Value": [mae]})
    title = f"<b>Mean Absolute Error</b><br><sub>MAE: {mae:.2f}</sub>"
    fig = table(
        df,
        title,
        colorscale=colorscale,
        format=format if format is not None else [None, ".2~f"],
        template=template,
        named_index=False,
        **kwargs,
    )
    if extended:
        return fig, df
    return fig


def mean_squared_error_table(
    y, y_pred, extended=False, colorscale=None, format=None, template=None, **kwargs
):
    """Mean Squared Error (MSE) table.

    Given actual `y` and predicted `y_pred` values, this returns the MSE metric as a table.

    Args:
        y (Series or array): actual target values
        y_pred (Series or array): predicted target values
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        format (list): format string(s) for plotly `go.Table` (e.g. `[None, ".2~f"]`). If None, the default `[None, ".2~f"]` is used.
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for `go.Table`

    Returns:
        Figure (, Dataframe if extended)
    """
    mse = mean_squared_error(y, y_pred)
    df = pd.DataFrame({"MSE": [mse], "Value": [mse]})
    title = f"<b>Mean Squared Error</b><br><sub>MSE: {mse:.2f}</sub>"
    fig = table(
        df,
        title,
        colorscale=colorscale,
        format=format if format is not None else [None, ".2~f"],
        template=template,
        named_index=False,
        **kwargs,
    )
    if extended:
        return fig, df
    return fig


def r2_table(
    model,
    y,
    y_pred,
    extended=False,
    colorscale=None,
    format=None,
    template=None,
    **kwargs,
):
    """R-squared (coefficient of determination) table.

    Given a fitted regression model, actual `y` and predicted `y_pred` values, this returns the R-squared
    metric as a table.

    Args:
        model: scikit-learn regression model (for the title)
        y (Series or array): actual target values
        y_pred (Series or array): predicted target values
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        format (list): format string(s) for plotly `go.Table` (e.g. `[None, ".2~f"]`). If None, the default `[None, ".2~f"]` is used.
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for `go.Table`

    Returns:
        Figure (, Dataframe if extended)
    """
    r2 = r2_score(y, y_pred)
    df = pd.DataFrame({"R2": [r2], "Value": [r2]})
    title = f"<b>{model} - R-squared</b><br><sub>R2: {r2:.2f}</sub>"
    fig = table(
        df,
        title,
        colorscale=colorscale,
        format=format if format is not None else [None, ".2~f"],
        template=template,
        named_index=False,
        **kwargs,
    )
    if extended:
        return fig, df
    return fig


def describe(X, colorscale=None, format=None, template=None, transpose=False, **kwargs):
    """Dataframe description table.

    This is equivalent to pandas `df.describe()`, with extra quantiles and non numerical feature
    stats, such as top and frequency.

    Args:
        X (dataframe or array): tabular data
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        format (list): format string(s) for plotly `go.Table`. If None, the default `None` (raw values) is used.
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        transpose (bool): columns become rows, rows become columns
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure (table)
    """
    if type(X) is pd.DataFrame:
        df = X
    elif type(X) is pd.Series:
        df = X.to_frame()
    else:
        df = pd.DataFrame(X)

    try:
        stats = df.describe(
            percentiles=[0.01, 0.25, 0.5, 0.75, 0.99],
            include="all",
            datetime_is_numeric=True,
        ).T
    except TypeError:  # pandas 2.x
        stats = df.describe(percentiles=[0.01, 0.25, 0.5, 0.75, 0.99], include="all").T
    stats.rename(
        columns={"25%": "25% (Q1)", "50%": "50% (median)", "75%": "75% (Q3)"},
    )
    stats = stats.fillna("")
    stats.index.name = "variable"
    if transpose:
        stats = stats.T
    title = f"<b>Statistics</b><br><sub>Dimensions: {df.shape}</sub>"
    tab = table(
        stats.reset_index(),
        title,
        colorscale=colorscale,
        format=format,
        template=template,
        **kwargs,
    )
    return tab


def residuals_table(
    y, y_pred, extended=False, colorscale=None, format=None, template=None, **kwargs
):
    """Residuals table.

    Given actual `y` and predicted `y_pred` values, this returns a table of the residuals
    (actual - predicted) as a table.

    Args:
        y (Series or array): actual target values
        y_pred (Series or array): predicted target values
        extended (bool): return a dataframe, besides the Plotly table figure
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        format (list): format string(s) for plotly `go.Table`. If None, the default `None` (raw values) is used.
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for `go.Table`

    Returns:
        Figure (, Dataframe if extended)
    """
    df = pd.DataFrame({"residuals": np.asarray(y).ravel() - np.asarray(y_pred).ravel()})
    title = f"<b>Residuals</b><br><sub>Dimensions: {df.shape}</sub>"
    tab = table(
        df,
        title,
        colorscale=colorscale,
        format=format,
        template=template,
        named_index=False,
        **kwargs,
    )
    if extended:
        return tab, df
    return tab


def table(
    df,
    title=None,
    colorscale=None,
    format=None,
    template=None,
    named_index=True,
    multi_index=False,
    **kwargs,
):
    """Build generic plotly table.

    Args:
        df (dataframe): tabular data
        title (str): title for the table. Can use <b></b>, <sub></sub>, <br> etc. Font size is defined by the template.
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        format (list): format string(s) for plotly `go.Table`. If None, the default `None` (raw values) is used.
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        named_index (bool): include the index in the table
        multi_index (bool): handle headers from a multiindex dataframe.
        **kwargs: any Plotly kwargs for `go.Figure`

    Returns:
        Figure (table)
    """
    if type(df) is pd.Series:
        df = df.to_frame()
    elif type(df) is not pd.DataFrame:
        df = pd.DataFrame(df)

    if multi_index:
        df = df.reset_index()
        header = [[name, ""] for name in df.index.names] + [list(col) for col in df.columns]
        header = [f"<b>{' '.join(val)}</b>" for val in header if None not in val]
    else:
        header = [f"<b>{col}</b>" for col in df.columns.values]

    if len(df.columns) == 1:
        named_index = False
    colorscale_list = heatmap_colorscale(colorscale, template)

    # plot
    header_color = colorscale_list[3][1]
    index_color = colorscale_list[2][1]
    row_even_color = colorscale_list[1][1]
    row_odd_color = colorscale_list[0][1]
    row_text_color = complementary_hex_color(row_even_color)

    if named_index:
        row_fill_color = [
            index_color,
            [
                row_odd_color,
                row_even_color,
            ]
            * int((df.shape[0] / 2) + 1),
        ]
        font_size = [14] + [13] * (len(df.columns) - 1)
    else:
        row_fill_color = [
            [
                row_odd_color,
                row_even_color,
            ]
            * int((df.shape[0] / 2) + 1)
        ]
        font_size = [13] * len(df.columns)
    cell_formats = [
        format if pd.api.types.is_numeric_dtype(df[col]) else None
        for col in df.columns
    ]
    data = [
        go.Table(
            header=dict(
                values=header,
                line_color="black",
                fill_color=[header_color],
                align=["left", "center"],
                font=dict(color="white", size=14),
            ),
            cells=dict(
                values=[df[col] for col in df.columns.values],
                # line_color='darkslategray',
                fill_color=row_fill_color,
                align=["left", "center"],
                font=dict(color=row_text_color, size=font_size),
                format=cell_formats,
            ),
        )
    ]
    layout = {
        "title": title,
    }

    # Handle height and width parameters properly for plotly
    if "height" in kwargs or "width" in kwargs:
        if "layout" not in kwargs:
            kwargs["layout"] = {}
        if "height" in kwargs:
            kwargs["layout"]["height"] = kwargs.pop("height")
        if "width" in kwargs:
            kwargs["layout"]["width"] = kwargs.pop("width")

    # Merge the layout with any layout kwargs
    if "layout" in kwargs:
        layout.update(kwargs["layout"])
        del kwargs["layout"]

    fig = go.Figure(data=data, layout=layout, **kwargs)
    return fig


def metrics_table(
    y, y_pred, extended=False, format=None, colorscale=None, template=None, **kwargs
):
    """Regression metrics table.

    Given actual `y` and predicted `y_pred` values, this returns a table of the main regression
    metrics: MAE, MSE, RMSE, MAPE, sMAPE, and R-squared.

    Args:
        y (Series or array): actual target values
        y_pred (Series or array): predicted target values
        extended (bool): return a dataframe, besides the Plotly table figure
        format (list): format string(s) for plotly `go.Table` (e.g. `[None, ".2~f"]`). If None, the default `[None, ".2~f"]` is used.
        colorscale (str or list): plotly named colorscale (`blues`, `burgyl_r`...) or 2d list mapping
        template (str): template name to use - uses heatmap `colorscale`, not table colors to provide alternating colors
        **kwargs: any Plotly kwargs for `go.Table`

    Returns:
        Figure (, Dataframe if extended)
    """
    from reggraphic.metrics import _mape, _maape, _smape
    from sklearn.utils.validation import check_consistent_length

    y = np.asarray(y, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    check_consistent_length(y, y_pred)

    y = np.asarray(y)
    y_pred = np.asarray(y_pred)
    mse = mean_squared_error(y, y_pred)
    mae = mean_absolute_error(y, y_pred)
    r2 = r2_score(y, y_pred)
    if np.any(y == 0):
        mape = _maape(y, y_pred)
        mape_str = "MAAPE (%)"
    else:
        mape = _mape(y, y_pred)
        mape_str = "MAPE (%)"
    smape = _smape(y, y_pred)

    df = pd.DataFrame(
        {
            "Metric": [
                "MSE",
                "RMSE",
                "MAE",
                mape_str,
                "sMAPE (%)",
                "R2",
            ],
            "Value": [mse, np.sqrt(mse), mae, mape, smape, r2],
        }
    )

    title = "<b>Regression Metrics</b><br><sub>Metrics summary</sub>"
    fig = table(
        df,
        title,
        format=format if format is not None else [None, ".2~f"],
        colorscale=colorscale,
        template=template,
        named_index=True,
        **kwargs,
    )
    if extended:
        return fig, df
    return fig


if __name__ == "__main__":
    from sklearn.datasets import make_regression
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    from reggraphic.essential import set_default_template

    set_default_template()
    random_state = 42
    np.random.seed(random_state)

    # regression (with noise so the demo shows non-trivial metrics)
    X, y = make_regression(n_samples=500, random_state=random_state, noise=50)

    # train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.5, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # drift
    drift = drift_table(X_test, X_train)   # X_test in lieu of X_live
    drift.show()

    X_live_unmatched = np.random.choice([1, 2, 3, 4], size=100, p=[0.3, 0.4, 0.2, 0.1])
    drift = drift_table(X_live_unmatched, X_train)  # unmatched features
    drift.show()

    drift = drift_table(X_test, X_train, averaged=False, filter_low=True)  # X_test in lieu of X_live
    drift.show()

    # metrics
    metrics = metrics_table(y_test, y_pred)
    metrics.show()

    # MAE
    ct = mean_absolute_error_table(y_test, y_pred)
    ct.show()

    # MSE
    fig = mean_squared_error_table(y_test, y_pred)
    fig.show()

    df = pd.DataFrame(X)

    # dataframe stats
    tab = describe(df)
    tab.show()

    # Fit the model
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_pred = lr_model.predict(X_test)

    # residuals
    tab = residuals_table(y_test, y_pred)
    tab.show()

    # predictions
    tab = residuals_table(y_test, y_pred)
    tab.show()

    # metrics
    tab, cl_df = metrics_table(y_test, y_pred, extended=True)
    tab.show()
    print(cl_df)

    # metrics
    tab, cm_df = metrics_table(y_test, y_pred, extended=True, template="plotly_white")
    tab.show()
    print(cm_df)
