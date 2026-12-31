"""Tests for reggraphic.viz.parallel."""

import base64

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

from reggraphic.viz.parallel import (
    _categorical_color_mapping,
    _get_colorway,
    parallel_coords,
)


@pytest.fixture
def long_df():
    """A long-format panel with Name/Code identifiers and three years."""
    years = [2000, 2005, 2010]
    codes = ["ALPHA", "BETA", "GAMMA"]
    values = {
        "ALPHA": [10.0, 12.0, 15.0],
        "BETA": [20.0, 18.0, 25.0],
        "GAMMA": [5.0, 7.0, 9.0],
    }
    rows = [
        {"Name": code.title(), "Code": code, "Year": year, "Population": val}
        for code, vals in values.items()
        for year, val in zip(years, vals)
    ]
    return pd.DataFrame(rows)


def _parcoords_dict(fig):
    """The serialized Parcoords trace data."""
    return fig.to_dict()["data"][0]


def _dimension_labels(fig):
    return [d["label"] for d in _parcoords_dict(fig)["dimensions"]]


def _line_kwargs(fig):
    return _parcoords_dict(fig)["line"]


def _dim_values(dim):
    """Return a dimension's values as a plain list.

    Plotly serializes float64 pandas Series as base64 ``bdata``; decode them
    so the values can be compared directly.
    """
    values = dim["values"]
    if isinstance(values, dict) and "bdata" in values:
        dtype = np.dtype("<" + values.get("dtype", "f8"))
        return np.frombuffer(base64.b64decode(values["bdata"]), dtype=dtype).tolist()
    return list(values)


# ---------------------------------------------------------------------------
# _get_colorway
# ---------------------------------------------------------------------------


def test_get_colorway_length():
    colors = _get_colorway(5)
    assert len(colors) == 5


def test_get_colorway_cycles_short_palette():
    # The default template palette has fewer than 25 colors, so it cycles.
    palette = _get_colorway(25)
    assert len(palette) == 25
    base = _get_colorway(10)
    # Cycled list must repeat the base palette in order.
    assert palette[:10] == base


# ---------------------------------------------------------------------------
# _categorical_color_mapping
# ---------------------------------------------------------------------------


def test_categorical_color_mapping_codes():
    series = pd.Series(["b", "a", "c", "a"])
    codes, colorscale = _categorical_color_mapping(series)
    # Categories are sorted by their string representation: a=0, b=1, c=2.
    assert codes.tolist() == [1, 0, 2, 0]
    assert len(colorscale) == 3
    # Colorscale positions span [0, 1] in sorted category order.
    assert colorscale[0][0] == 0.0
    assert colorscale[-1][0] == 1.0


def test_categorical_color_mapping_nan_is_na():
    series = pd.Series(["x", None, "y"])
    codes, _ = _categorical_color_mapping(series)
    assert codes.iloc[0] == 0
    assert pd.isna(codes.iloc[1])
    assert codes.iloc[2] == 1


def test_categorical_color_mapping_single_category():
    series = pd.Series(["only", "only", "only"])
    codes, colorscale = _categorical_color_mapping(series)
    assert codes.tolist() == [0, 0, 0]
    # No ZeroDivisionError; one color at position 0.
    assert colorscale == [[0.0, colorscale[0][1]]]


def test_categorical_color_mapping_all_nan():
    series = pd.Series([None, None])
    codes, colorscale = _categorical_color_mapping(series)
    assert codes.isna().all()
    assert colorscale == []


# ---------------------------------------------------------------------------
# parallel_coords: basic structure
# ---------------------------------------------------------------------------


def test_parallel_coords_returns_figure(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year")
    assert isinstance(fig, go.Figure)
    assert len(fig.data) == 1
    assert isinstance(fig.data[0], go.Parcoords)


def test_parallel_coords_dimension_order_unsorted(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year")
    # dimension_sort=None keeps the original order of appearance.
    assert _dimension_labels(fig) == ["2000", "2005", "2010"]


def test_parallel_coords_dimension_values(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year")
    dims = _parcoords_dict(fig)["dimensions"]
    # One column of three values per dimension (one per Code).
    assert all(len(_dim_values(d)) == 3 for d in dims)
    # Ranges match the raw min/max of the column.
    assert dims[0]["range"][0] == 5.0
    assert dims[2]["range"][1] == 25.0


def test_parallel_coords_title_and_size(long_df):
    fig = parallel_coords(
        X=long_df, y="Population", dimension="Year",
        title="My plot", width=800, height=400,
    )
    assert fig.layout.title.text == "My plot"
    assert fig.layout.width == 800
    assert fig.layout.height == 400


def test_parallel_coords_reset_button_present(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year")
    menus = fig.layout.updatemenus
    assert len(menus) == 1
    button = menus[0].buttons[0]
    assert button.label == "Reset Zoom"
    # Reset args must cover every dimension's range/constraintrange.
    reset_args = button.args[0]
    assert "dimensions[0].range" in reset_args
    assert "dimensions[0].constraintrange" in reset_args
    assert "dimensions[2].range" in reset_args


# ---------------------------------------------------------------------------
# parallel_coords: y resolution
# ---------------------------------------------------------------------------


def test_parallel_coords_y_missing_column(long_df):
    with pytest.raises(ValueError, match="not found"):
        parallel_coords(X=long_df, y="Nope", dimension="Year")


def test_parallel_coords_y_series(long_df):
    y = long_df["Population"] * 2
    fig = parallel_coords(X=long_df, y=y, dimension="Year")
    dims = _parcoords_dict(fig)["dimensions"]
    # Values should come from the doubled Series.
    assert dims[0]["range"][0] == 10.0  # 5.0 * 2
    assert dims[0]["range"][1] == 40.0  # 20.0 * 2


def test_parallel_coords_y_dataframe(long_df):
    y = long_df[["Population"]].rename(columns={"Population": "Pop"})
    fig = parallel_coords(X=long_df, y=y, dimension="Year")
    assert isinstance(fig, go.Figure)


def test_parallel_coords_y_dataframe_row_mismatch(long_df):
    y = long_df[["Population"]].iloc[:5]
    with pytest.raises(ValueError, match="must match X rows"):
        parallel_coords(X=long_df, y=y, dimension="Year")


def test_parallel_coords_without_identifier_columns():
    # No Name/Code columns => pivot falls back to the (duplicated) row index.
    df = pd.DataFrame(
        {"Year": [2000, 2001, 2000, 2001], "Pop": [1.0, 2.0, 3.0, 4.0]},
        index=[0, 0, 1, 1],
    )
    fig = parallel_coords(X=df, y="Pop", dimension="Year")
    dims = _parcoords_dict(fig)["dimensions"]
    assert all(len(_dim_values(d)) == 2 for d in dims)


def test_parallel_coords_drops_nan_rows(long_df):
    long_df.loc[long_df.index[0], "Population"] = np.nan
    fig = parallel_coords(X=long_df, y="Population", dimension="Year")
    dims = _parcoords_dict(fig)["dimensions"]
    # The row with NaN was dropped, leaving two values per dimension.
    assert all(len(_dim_values(d)) == 2 for d in dims)


# ---------------------------------------------------------------------------
# parallel_coords: dimension_sort
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode, expected",
    [
        ("alpha", ["2000", "2005", "2010"]),
        ("alpha_r", ["2010", "2005", "2000"]),
        ("numerical", ["2000", "2005", "2010"]),
        ("numerical_r", ["2010", "2005", "2000"]),
    ],
)
def test_parallel_coords_dimension_sort(long_df, mode, expected):
    fig = parallel_coords(
        X=long_df, y="Population", dimension="Year", dimension_sort=mode
    )
    assert _dimension_labels(fig) == expected


def test_parallel_coords_dimension_sort_invalid(long_df):
    with pytest.raises(ValueError, match="dimension_sort"):
        parallel_coords(
            X=long_df, y="Population", dimension="Year", dimension_sort="random"
        )


# ---------------------------------------------------------------------------
# parallel_coords: by (value vs rank)
# ---------------------------------------------------------------------------


def test_parallel_coords_by_rank(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year", by="rank")
    dims = _parcoords_dict(fig)["dimensions"]
    first_dim = _dim_values(dims[0])
    # Ranks of {10, 20, 5} are {2, 3, 1}.
    assert sorted(first_dim) == [1.0, 2.0, 3.0]


def test_parallel_coords_by_invalid(long_df):
    with pytest.raises(ValueError, match="by must be"):
        parallel_coords(X=long_df, y="Population", dimension="Year", by="zscore")


# ---------------------------------------------------------------------------
# parallel_coords: text overlays
# ---------------------------------------------------------------------------


def test_parallel_coords_text_tick(long_df):
    fig = parallel_coords(
        X=long_df, y="Population", dimension="Year", text="Code", text_tick=True
    )
    dims = _parcoords_dict(fig)["dimensions"]
    # Only the first dimension gets visible tick values.
    assert dims[0].get("ticktext") is not None
    assert dims[0].get("tickvals") is not None
    for dim in dims[1:]:
        assert dim.get("ticktext") is not None
        assert not dim.get("tickvals")


def test_parallel_coords_text_missing_column_falls_back(long_df):
    # "Code" is an index column and thus absent from the pivoted frame;
    # the fallback should pull it from the original X without failing.
    fig = parallel_coords(
        X=long_df, y="Population", dimension="Year", text="Code"
    )
    assert isinstance(fig, go.Figure)
    assert len(_parcoords_dict(fig)["dimensions"]) == 3


# ---------------------------------------------------------------------------
# parallel_coords: coloring
# ---------------------------------------------------------------------------


def test_parallel_coords_no_color(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year")
    line = _line_kwargs(fig)
    assert line.get("showscale") is False
    assert "color" not in line or line["color"] is None


def test_parallel_coords_color_numeric():
    # Without Name/Code columns the pivot keeps an integer "index" column,
    # which exercises the numeric coloring branch.
    df = pd.DataFrame(
        {"Year": [2000, 2001, 2000, 2001], "Pop": [1.0, 2.0, 3.0, 4.0]},
        index=[0, 0, 1, 1],
    )
    fig = parallel_coords(X=df, y="Pop", dimension="Year", color="index")
    line = _line_kwargs(fig)
    assert line["showscale"] is True
    assert "colorscale" not in line  # numeric => Plotly default scheme


def test_parallel_coords_color_categorical(long_df):
    fig = parallel_coords(X=long_df, y="Population", dimension="Year", color="Code")
    line = _line_kwargs(fig)
    assert line["showscale"] is True
    # Categorical colors use an explicit colorscale built from the palette.
    assert "colorscale" in line
    assert len(line["colorscale"]) == 3  # one entry per category


def test_parallel_coords_color_single_category(long_df):
    # A color column with one unique value must not crash the figure build.
    df = long_df.copy()
    df["Code"] = "SAME"
    fig = parallel_coords(X=df, y="Population", dimension="Year", color="Code")
    line = _line_kwargs(fig)
    assert line["showscale"] is True
    assert len(line["colorscale"]) == 1


def test_parallel_coords_color_missing_column(long_df):
    with pytest.raises(ValueError, match="Color column"):
        parallel_coords(X=long_df, y="Population", dimension="Year", color="Nope")


def test_parallel_coords_compact_legend(long_df):
    # Build a wide-enough dataset to exceed the 20-category threshold.
    n = 25
    names = [f"C{i:02d}" for i in range(n)]
    df = pd.DataFrame(
        {
            "Name": names + names,
            "Year": [2000] * n + [2001] * n,
            "Value": np.arange(2 * n, dtype=float),
        }
    )
    fig = parallel_coords(
        X=df, y="Value", dimension="Year", color="Name", compact_legend=True
    )
    line = _line_kwargs(fig)
    assert "colorbar" in line
    assert line["colorbar"]["title"]["text"] == "Name"

    # Without compact_legend there is no custom colorbar dict.
    fig_plain = parallel_coords(
        X=df, y="Value", dimension="Year", color="Name", compact_legend=False
    )
    assert "colorbar" not in _line_kwargs(fig_plain)