"""Common functions for tests"""

def _assert_is_figure(fig):
    """Assert that fig is a plotly Figure."""
    assert type(fig).__name__.startswith("Figure")
    assert len(fig.data) == 1
    return fig.data[0]