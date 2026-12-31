"""parallel coordinates plot."""

import pandas as pd
import plotly.graph_objects as go
from typing import Union, Optional

# Dynamic palette retrieval from the active Plotly template
import plotly.io as pio

from reggraphic.viz.common import zoom_js


# Fallback palette
QUALITATIVE_PALETTE = [
    "#636efa",
    "#ef553b",
    "#00cc96",
    "#ab63fa",
    "#19d3f3",
    "#e763fa",
    "#fec42c",
    "#ffa15a",
    "#ff6692",
    "#bb86fc",
    "#d4a6ff",
    "#ffa15a",
    "#ffd633",
    "#ffb3ba",
    "#c3b0d7",
    "#f3d7d7",
    "#ffa15a",
    "#ffd633",
    "#ffb3ba",
    "#c3b0d7",
]


def _get_colorway(n_colors: int) -> list:
    """Return a list of *n_colors* from the active Plotly template.

    If the template provides fewer colors than requested, the list is cycled.
    """
    palette = pio.templates[pio.templates.default].layout.colorway or []
    if not palette:
        # Fallback to the default built‑in qualitative palette
        palette = QUALITATIVE_PALETTE
    # Cycle the palette if it is shorter than needed, trim if longer
    if len(palette) < n_colors:
        repeats = (n_colors + len(palette) - 1) // len(palette)
        palette = palette * repeats
    return palette[:n_colors]


def _categorical_color_mapping(series: pd.Series) -> (pd.Series, list):
    """Map a categorical series to integer codes and build a colorscale.

    Uses the active template’s colorway.
    """
    categories = sorted(series.dropna().unique(), key=str)
    code_map = {cat: i for i, cat in enumerate(categories)}
    codes = series.map(code_map)
    palette = _get_colorway(len(categories))
    # Guard against a single category (denominator would be zero).
    denom = max(len(categories) - 1, 1)
    colorscale = [[i / denom, col] for i, col in enumerate(palette)]
    return codes, colorscale


def parallel_coords(
    X: pd.DataFrame,
    y: Union[str, pd.Series, pd.DataFrame],
    dimension: str,
    dimension_sort: Optional[str] = None,
    by: str = "value",
    text: Optional[str] = None,
    text_tick: bool = True,
    compact_legend: bool = False,
    title: str = None,
    width: int = None,
    height: int = None,
    **kwargs,
) -> go.Figure:
    """
    Build a Plotly Parallel‑Coordinates figure and overlay optional text labels.

    Args:
        X : pd.DataFrame
            Source data. Must contain *dimension* and the target column (if *y* is a column name).
        y : str | pd.Series | pd.DataFrame
            Target values.  If string → column name in X.  If Series/DataFrame → merged under a temporary column.
        dimension : str
            Column whose unique values become the dimensions (e.g. “Year”).
        dimension_sort : {"alpha","numerical","alpha_r","numerical_r"} | None
            Order of the dimension values.  None keeps original order.
        by : {"value","rank"}
            Use raw values or their rank within each dimension.
        text : str | None
            Column name whose values are displayed as text for each line.
        text_tick : bool
            If True, the text appears only on the first dimension, right‑aligned.
        compact_legend : bool
            If True and >20 colors, split legend into two columns.
        title: str
        width:
        height:
        **kwargs: Extra arguments forwarded to `go.Figure`

    Returns:
        plotly.graph_objects.Figure

    Example:
        >>> import pandas as pd
        >>> df = pd.read_csv("pop_long.csv")
        >>> fig = parallel_coords(
        ...     X=df,
        ...     y="Population",
        ...     dimension="Year",
        ...     by="rank",
        ...     text="Code",
        ...     text_tick=True,
        ...     compact_legend=True,
        ...     color="Name",
        ...     title="Population per Country (Ranked)",
        ... )
        >>> fig.show()
    """
    # ---------------------------------------------------------------
    # 1. Resolve target column / Series
    # ---------------------------------------------------------------
    if isinstance(y, str):
        if y not in X.columns:
            raise ValueError(f"Column '{y}' not found in X.")
        y_col = y
    else:
        y_col = "_temp_y"
        X = X.copy()
        if isinstance(y, pd.Series):
            X[y_col] = y
        else:  # DataFrame
            if y.shape[0] != X.shape[0]:
                raise ValueError("y DataFrame must match X rows.")
            X[y_col] = y.iloc[:, 0]

    # ---------------------------------------------------------------
    # 2. Pivot to wide format
    # ---------------------------------------------------------------
    index_cols = [c for c in ["Name", "Code"] if c in X.columns]
    if not index_cols:
        X = X.reset_index()
        index_cols = ["index"]

    wide = X.pivot(index=index_cols, columns=dimension, values=y_col)
    wide.columns = wide.columns.astype(str)
    wide = wide.reset_index()

    # Drop any rows with NaN in any dimension
    dim_cols = wide.columns.difference(index_cols)
    wide = wide.dropna(subset=dim_cols, how="any")

    # ---------------------------------------------------------------
    # 3. Sort dimension values
    # ---------------------------------------------------------------
    if dimension_sort is None:
        sorted_vals = X[dimension].drop_duplicates().tolist()
    else:
        uniq_vals = X[dimension].unique().tolist()
        if dimension_sort == "alpha":
            sorted_vals = sorted(uniq_vals, key=lambda x: str(x))
        elif dimension_sort == "alpha_r":
            sorted_vals = sorted(uniq_vals, key=lambda x: str(x), reverse=True)
        elif dimension_sort == "numerical":
            try:
                sorted_vals = sorted(uniq_vals, key=lambda x: float(x))
            except Exception:
                sorted_vals = sorted(
                    uniq_vals, key=lambda x: float(str(x).replace(".", ""))
                )
        elif dimension_sort == "numerical_r":
            try:
                sorted_vals = sorted(uniq_vals, key=lambda x: float(x), reverse=True)
            except Exception:
                sorted_vals = sorted(
                    uniq_vals,
                    key=lambda x: float(str(x).replace(".", "")),
                    reverse=True,
                )
        else:
            raise ValueError(
                "dimension_sort must be one of 'alpha', 'numerical', 'alpha_r', 'numerical_r', or None."
            )

    # ---------------------------------------------------------------
    # 4. Build dimension list for go.Parcoords
    # ---------------------------------------------------------------
    dim_list = []
    text_series = None
    if text and text in wide.columns:
        text_series = wide[text]
    elif text:
        # fallback: try original X
        if text in X.columns:
            text_series = X[text].iloc[wide.index]

    reset_args = {}
    for i, val in enumerate(sorted_vals):
        col_name = str(val)
        if col_name not in wide.columns:
            continue
        values = wide[col_name]
        if by == "rank":
            values = values.rank(method="average", ascending=True)
        elif by != "value":
            raise ValueError("by must be 'value' or 'rank'")
        dim = {
            "label": col_name,
            "values": values,
            "range": [wide[col_name].min(), wide[col_name].max()],
        }
        if text_series is not None:
            if i == 0 and text_tick:
                dim["ticktext"] = text_series
                dim["tickvals"] = values
                # dim["tickfont"] = dict(size=10)
            else:
                dim["ticktext"] = text_series
                dim["tickvals"] = None if not text_tick else []
        reset_args[f"dimensions[{i}].range"] = [dim["range"]]
        reset_args[f"dimensions[{i}].constraintrange"] = [None]
        dim_list.append(dim)

    # ---------------------------------------------------------------
    # 5. Line / color configuration
    # ---------------------------------------------------------------
    line_kwargs = {}
    color_col = kwargs.pop("color", None)

    if color_col:
        if color_col not in wide.columns:
            raise ValueError(f"Color column '{color_col}' not found.")
        col_series = wide[color_col]

        if col_series.dtype.kind in ("O", "S", "U"):  # categorical / object
            codes, colorscale = _categorical_color_mapping(col_series)
            line_kwargs["color"] = codes
            line_kwargs["showscale"] = True
            line_kwargs["colorscale"] = colorscale
        else:  # numeric
            line_kwargs["color"] = col_series
            line_kwargs["showscale"] = True
    else:
        # Let Plotly pick its default continuous color scheme
        line_kwargs["showscale"] = False

    # ---------------------------------------------------------------
    # 6. Compact legend (split into two columns if >20 categories)
    # ---------------------------------------------------------------
    if compact_legend and isinstance(line_kwargs.get("color"), pd.Series):
        unique_vals = line_kwargs["color"].nunique()
        if unique_vals > 20:
            line_kwargs["showscale"] = True
            line_kwargs["colorbar"] = dict(
                title=color_col,
                x=0.95,
                y=0.5,
                len=0.5,
                thickness=15,
            )

    # ---------------------------------------------------------------
    # 7. Create the figure
    # ---------------------------------------------------------------
    fig = go.Figure(
        data=[
            go.Parcoords(
                dimensions=dim_list,
                line=line_kwargs,
                unselected=dict(line=dict(color="lightgray", opacity=0.15)),
            )
        ],
        layout={
            "title": {"text": title},
            "width": width,
            "height": height,
        },
        **kwargs,
    )
    fig.update_yaxes(
        tickfont=dict(
            family="'Twemoji Mozilla', 'Noto Color Emoji', Arial, sans-serif", size=10
        )
    )
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                direction="left",
                x=1.0,
                xanchor="right",
                y=1.15,
                yanchor="top",
                showactive=False,
                buttons=[dict(label="Reset Zoom", method="restyle", args=[reset_args])],
            )
        ],
    )
    return fig


if __name__ == "__main__":
    df_long = pd.read_csv("../../data/pop_long.csv")
    df_long["label"] = df_long["Flag"] + df_long["Code"]

    # Create the parallel‑coordinates plot
    fig = parallel_coords(
        X=df_long.head(600),
        y="Population",
        dimension="Year",
        # by="rank",
        text="Code",
        text_tick=True,
        # compact_legend=True,
        color="Name",
        title="Population per Country",
        # height=700,
        # width=1200,
    )

    fig.show(post_script=zoom_js)
