"""Monitoring visualizations, in plotly format."""

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def missing(X, warning: bool = True, **kwargs):
    """Missing-data heatmap.

    A 2D heatmap of the input frame with samples on the y-axis and columns on
    the x-axis; each cell is colored by whether that entry is missing. This
    makes patterns in the missing data easy to spot. Missing is defined here as
    NaN on numerical data types.

    Args:
        X (DataFrame or numpy array): the data to inspect.
        warning (bool): Issue a warning if there are some missing values.
        **kwargs: any Plotly kwargs for the imshow figure.

    Returns:
        Figure
    """
    from reggraphic.common import missing_matrix

    data = missing_matrix(X)

    if type(data) is pd.DataFrame:
        missing_count = int(data.sum().sum())
    else:
        missing_count = int(sum(data.flatten()))

    missing_text = f"missing: {missing_count}"

    # plot
    if missing_count:
        try:
            missing_array = data.to_numpy(dtype=int)
            fig = px.imshow(
                missing_array,
                x=data.columns.astype(str),
                aspect="auto",
                labels=dict(color="Missing Value (1 = True)"),
                **kwargs,
            )
        except AttributeError:
            # already an array, no column names
            missing_array = data
            fig = px.imshow(
                missing_array,
                aspect="auto",
                labels=dict(color="Missing Value (1 = True)"),
                **kwargs,
            )
        missing_cols = np.any(data, axis=0).sum()
        missing_rows = np.any(data, axis=1).sum()
        if missing_rows.any():
            fig.add_annotation(
                text=f"{int(missing_rows)} of {data.shape[0]} sample{'s' if data.shape[0] > 1 else ''} have "
                     f"missing data; {int(missing_cols)} columns "
                     f"have at least one missing value.",
                xref="paper",
                yref="paper",
                x=0.01,
                y=0.01,
                xanchor="left",
                yanchor="top",
                showarrow=False,
                font=dict(size=11),
            )
        if warning:
            warnings.warn("The dataset has missing (None or NaN) values.")
    else:
        fig = px.imshow(
            data,
            zmin=0,
            zmax=1,
            aspect="auto",
            labels=dict(color="Missing Value"),
            **kwargs,
        )
    fig.update_coloraxes(showscale=False)
    fig.update_layout(
        title="<b>Missing Data Heatmap</b>"
        f"<br><sub>Dark cells mark missing values. {missing_text}</sub>",
        xaxis_title="Column",
        yaxis_title="Sample",
    )
    return fig


def model_monitor(
    y,
    y_pred,
    y_test=None,
    y_pred_test=None,
    split_labels=("training", "test"),
    show_dev_bands=True,
    **kwargs,
):
    """Regression metrics over time, grouped by train/test split.

    Plots the actual vs. predicted values over sample index for each split
    (training and, optionally, test). It is a good monitoring view for
    detecting drift or degradation across the data collection timeline.

    Note:

    Args:
        y (series or array): actual target values.
        y_pred (series or array): predicted values for the same rows as ``y``.
        y_test (series or array): optional actual test target values.
        y_pred_test (series or array): optional predicted test values.
        split_labels (tuple[str, str]): labels for the two panels / traces.
        show_dev_bands (bool): If True, plots a +/- 1 sigma reference band.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    idx = np.arange(y.size)

    df = pd.DataFrame(
        {
            "index": idx,
            "observed": y,
            "predicted": y_pred,
            "split": split_labels[0],
        }
    )
    if y_test is not None and y_pred_test is not None:
        y_test = np.asarray(y_test, dtype=float).ravel()
        y_pred_test = np.asarray(y_pred_test, dtype=float).ravel()
        idx_test = np.arange(y.size, y.size + y_test.size)
        df_test = pd.DataFrame(
            {
                "index": idx_test,
                "observed": y_test,
                "predicted": y_pred_test,
                "split": split_labels[1],
            }
        )
        df = pd.concat([df, df_test], ignore_index=True)
    else:
        df["split"] = split_labels[0]

    fig = go.Figure()
    for label in split_labels:
        fig.add_trace(
            go.Scatter(
                x=df[df["split"] == label]["index"],
                y=df[df["split"] == label]["observed"],
                mode="markers+lines",
                name=f"{label} (Observed)",
                line=dict(width=1),
                marker=dict(size=5),
                showlegend=True,
                legendgroup=f"{label} (Observed)",
                hovertemplate=f"{label}<extra></extra>",
                **kwargs,
            )
        )
        if y_test is not None and y_pred_test is not None:
            fig.add_trace(
                go.Scatter(
                    x=df[df["split"] == label]["index"],
                    y=df[df["split"] == label]["predicted"],
                    mode="markers+lines",
                    name=f"{label} (Predicted)",
                    line=dict(width=2),
                    marker=dict(size=5),
                    legendgroup=f"{label} (Predicted)",
                    hovertemplate=f"{label}<extra></extra>",
                    **kwargs,
                )
            )

        if show_dev_bands:
            sel = df[df["split"] == label]

            std_dev = np.std(sel["observed"].values)

            # Calculate mean (for reference line)
            mean_val = np.mean(sel["observed"].values)

            # Define the X range
            x_range = np.linspace(sel["index"].min(), sel["index"].max(), 100)

            # Define the Y boundaries: Mean - StdDev and Mean + StdDev
            y_minus = mean_val - std_dev
            y_plus = mean_val + std_dev

            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=np.full_like(x_range, y_plus),
                    mode="lines",
                    line=dict(width=1, dash="dash"),
                    name=f"{label} (Observed)",
                    showlegend=False,
                    legendgroup=f"{label} (Observed)",
                    hovertemplate=f"{label} +1$\\sigma$<extra></extra>",
                    **kwargs
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=x_range,
                    y=np.full_like(x_range, y_minus),
                    mode="lines",
                    line=dict(width=1, dash="dash"),
                    name=f"{label} (Observed)",
                    showlegend=False,
                    legendgroup=f"{label} (Observed)",
                    hovertemplate=f"{label} -1$\\sigma$<extra></extra>",
                    **kwargs
                )
            )

    metrics = []
    for label in split_labels:
        sel = df[df["split"] == label]
        if len(sel) > 0:
            y_true = sel["observed"].values
            y_hat = sel["predicted"].values
            metrics.append(
                {
                    "split": label,
                    "R2": r2_score(y_true, y_hat),
                    "RMSE": np.sqrt(mean_squared_error(y_true, y_hat)),
                    "MAE": mean_absolute_error(y_true, y_hat),
                }
            )
    metrics_df = pd.DataFrame(metrics)
    legend = "<br>".join(
        f"{m['split']}: R2={m['R2']:.3f}, " f"RMSE={m['RMSE']:.3f}, MAE={m['MAE']:.3f}"
        for _, m in metrics_df.iterrows()
    )
    fig.add_annotation(
        text=legend,
        xref="paper",
        yref="paper",
        x=0.95,
        y=0.99,
        xanchor="right",
        yanchor="bottom",
        showarrow=False,
        font=dict(size=11),
    )
    fig.update_layout(
        title="<b>Model Monitor</b><br><sub>Observed vs. Predicted over time</sub>",
        xaxis_title="Index",
        yaxis_title="Value",
    )
    return fig


def training_curve(
    model=None,
    y=None,
    y_pred=None,
    y_test=None,
    y_pred_test=None,
    split_labels=("training", "test"),
    metric=None,
    **kwargs,
):
    """Learning / training-curve plot.

    Shows the model's error (RMSE) as a function of the number of training
    examples in each split. Useful for diagnosing bias/variance: high training
    and validation error suggests underfitting; a wide gap between the two
    suggests overfitting.

    Args:
        model (fitted model): optional, for the title.
        y (series or array): actual training target values.
        y_pred (series or array): predicted training values.
        y_test (series or array): optional actual test target values.
        y_pred_test (series or array): optional predicted test values.
        split_labels (tuple[str, str]): labels for the two splits.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    y = np.asarray(y, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    n = y.size

    errors = np.sqrt((y - y_pred) ** 2)
    training_err = np.cumsum(errors) / np.arange(1, n + 1)

    xs = list(range(1, n + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=training_err,
            mode="lines",
            name=split_labels[0],
            line=dict(color="#1f77b4", width=2),
        )
    )
    fig.update_traces(marker=dict(size=5))

    if y_test is not None and y_pred_test is not None:
        y_test = np.asarray(y_test, dtype=float).ravel()
        y_pred_test = np.asarray(y_pred_test, dtype=float).ravel()
        errors_test = np.sqrt((y_test - y_pred_test) ** 2)
        n_test = y_test.size
        test_err = np.cumsum(errors_test) / np.arange(1, n_test + 1)
        xs_test = list(range(1, n_test + 1))
        fig.add_trace(
            go.Scatter(
                x=xs_test,
                y=test_err,
                mode="lines",
                name=split_labels[1],
                line=dict(color="firebrick", width=2),
            )
        )

    fig.update_layout(
        title=f"<b>{_model_title(model)} - Training Curve</b>"
        "<br><sub>RMSE vs. number of training examples</sub>",
        xaxis_title="Training examples",
        yaxis_title="RMSE",
    )
    return fig


def _model_title(model):
    """Get a display title for a model (or fallback when model is None)."""
    return str(model) if model is not None else "Regression"


def view(
    X=None,
    y=None,
    y_pred=None,
    n=12,
    color=None,
    color_discrete_map=None,
    **kwargs,
):
    """Scatter view of the feature space.

    A small multiples grid of pairwise scatter plots for the first ``n``
    predictors, colored by the target ``y`` (for the observed value) and by the
    predicted value. Useful for getting a quick overview of the shape of the
    feature space and where the target / prediction sits within it.

    Args:
        X (DataFrame or array): the feature matrix.
        y (series or array): optional actual target values, used as the color
            scale.
        y_pred (series or array): optional predicted values.
        n (int): number of predictors to display.
        color (str): optional column name to color by (overrides y).
        color_discrete_map (dict): optional mapping of values to colors.
        **kwargs: any Plotly kwargs for the figure.

    Returns:
        Figure
    """
    Xm = pd.DataFrame(np.asarray(X, dtype=float)) if X is not None else pd.DataFrame(X)
    if y is not None:
        y = np.asarray(y, dtype=float).ravel()
        Xm["_y"] = y
    if y_pred is not None:
        y_pred = np.asarray(y_pred, dtype=float).ravel()
        Xm["_y_pred"] = y_pred

    cols = [c for c in Xm.columns if c not in ("_y", "_y_pred")]
    cols = cols[:n]

    if color is not None:
        color_var = color
    elif y is not None:
        color_var = "_y"
    else:
        color_var = None

    var_name = color_var if color_var is not None else (cols[0] if cols else None)
    if var_name is None:
        raise ValueError("Provide X columns to visualize or y / y_pred to color by.")

    fig = px.scatter_matrix(
        Xm,
        dimensions=cols,
        color=var_name,
        color_discrete_map=color_discrete_map,
        **kwargs,
    )
    fig.update_layout(
        title="<b>Scatter View</b>"
        "<br><sub>Pairwise feature space, colored by "
        f"{var_name}</sub>",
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

    # Build a dataset with a train/test split and demo each monitoring plot.
    X, y = make_regression(
        n_samples=300, n_features=5, random_state=random_state, noise=20
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    model = LinearRegression().fit(X_train, y_train)
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    fig = model_monitor(
        y=y_train,
        y_pred=y_train_pred,
        y_test=y_test,
        y_pred_test=y_test_pred,
    )
    fig.show()

    fig = training_curve(
        y=y_train,
        y_pred=y_train_pred,
        y_test=y_test,
        y_pred_test=y_test_pred,
    )
    fig.show()

    fig = view(X=X_train, y=y_train, y_pred=y_train_pred)
    fig.show()

    # Missing-data heatmap on a frame with a few injected missing values.
    df = pd.DataFrame(X_train, columns=["feat_%d" % i for i in range(X_train.shape[1])])
    df.iloc[3, 1] = np.nan
    df.iloc[3, 2] = np.nan
    df.iloc[10, 0] = np.nan
    fig = missing(df)
    fig.show()

    df.iloc[12, 4] = np.nan
    fig = missing(df.to_numpy())
    fig.show()
