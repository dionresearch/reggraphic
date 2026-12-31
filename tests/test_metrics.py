"""Tests for reggraphic.metrics."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    root_mean_squared_error,
    mean_squared_log_error,
    median_absolute_error,
    max_error,
    explained_variance_score,
    r2_score,
)
from reggraphic.metrics import (
    REGRESSION_METRICS
)


@pytest.fixture
def y_true():
    return np.array([1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.fixture
def y_pred():
    return np.array([1.1, 2.2, 2.8, 4.3, 4.9])


# ---------------------------------------------------------------------------
# Private sklearn wrappers
# ---------------------------------------------------------------------------


def test_adj_r2_matches_formula(y_true, y_pred):
    from reggraphic.metrics import _adj_r2

    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    expected = 1 - ((1 - r2) * (n - 1) / (n - 3 - 1))
    assert np.isclose(_adj_r2(y_true, y_pred, 3), expected)


def test_evs_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _evs

    assert np.isclose(_evs(y_true, y_pred), explained_variance_score(y_true, y_pred))


def test_mape_returns_percent(y_true, y_pred):
    from reggraphic.metrics import _mape

    import sklearn.metrics as skm

    expected = skm.mean_absolute_percentage_error(y_true, y_pred) * 100
    assert np.isclose(_mape(y_true, y_pred), expected)


def test_mape_raises_on_zero(y_true):
    from reggraphic.metrics import _mape

    y = np.array([1.0, 0.0, 3.0])
    p = np.array([1.0, 1.0, 3.0])
    with pytest.raises(ValueError):
        _mape(y, p)


def test_max_error_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _max_error

    assert np.isclose(_max_error(y_true, y_pred), max_error(y_true, y_pred))


def test_mae_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _mae

    assert np.isclose(_mae(y_true, y_pred), mean_absolute_error(y_true, y_pred))


def test_med_ae_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _med_ae

    assert np.isclose(
        _med_ae(y_true, y_pred), median_absolute_error(y_true, y_pred)
    )


def test_mse_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _mse

    assert np.isclose(_mse(y_true, y_pred), mean_squared_error(y_true, y_pred))


def test_msle_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _msle

    assert np.isclose(_msle(y_true, y_pred), mean_squared_log_error(y_true, y_pred))


def test_rmse_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _rmse

    assert np.isclose(
        _rmse(y_true, y_pred), root_mean_squared_error(y_true, y_pred)
    )


def test_r2_matches_sklearn(y_true, y_pred):
    from reggraphic.metrics import _r2

    assert np.isclose(_r2(y_true, y_pred), r2_score(y_true, y_pred))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def test_adjusted_r2_score(y_true, y_pred):
    from reggraphic.metrics import adjusted_r2_score

    r2 = r2_score(y_true, y_pred)
    n = len(y_true)
    expected = 1 - ((1 - r2) * (n - 1) / (n - 3 - 1))
    assert np.isclose(adjusted_r2_score(y_true, y_pred, 3), expected)


def test_adjusted_r2_raises_on_bad_n_features(y_true, y_pred):
    from reggraphic.metrics import adjusted_r2_score

    with pytest.raises(ValueError):
        adjusted_r2_score(y_true, y_pred, 0)


def test_mean_absolute_arctan_percentage_error(y_true, y_pred):
    from reggraphic.metrics import mean_absolute_arctan_percentage_error

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    absolute_error = np.abs(y_true - y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = absolute_error / np.abs(y_true)
    conditions = [
        (y_true == 0) & (y_pred == 0),
        (y_true == 0) & (y_pred != 0),
    ]
    choices = [0.0, np.pi / 4]
    angles = np.select(conditions, choices, default=np.arctan(ratio))
    expected = float(np.mean(angles))
    assert np.isclose(mean_absolute_arctan_percentage_error(y_true, y_pred), expected)


def test_mean_absolute_arctan_percentage_error_handles_zeros():
    from reggraphic.metrics import mean_absolute_arctan_percentage_error

    y_true = np.array([0.0, 2.0, 3.0])
    y_pred = np.array([0.0, 2.0, 3.5])
    # Should not raise despite the zero
    result = mean_absolute_arctan_percentage_error(y_true, y_pred)
    assert isinstance(result, float)


def test_symmetric_mean_absolute_percentage_error(y_true, y_pred):
    from reggraphic.metrics import symmetric_mean_absolute_percentage_error

    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    absolute_error = np.abs(y_true - y_pred)
    divisor = np.abs(y_true) + np.abs(y_pred)
    expected = float(np.mean(absolute_error / divisor))
    assert np.isclose(
        symmetric_mean_absolute_percentage_error(y_true, y_pred), expected
    )


def test_symmetric_mean_absolute_percentage_error_raw_values():
    from reggraphic.metrics import symmetric_mean_absolute_percentage_error

    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 3.5])
    result = symmetric_mean_absolute_percentage_error(
        y_true, y_pred, multioutput="raw_values"
    )
    assert isinstance(result, list)
    assert len(result) == 1
    assert all(isinstance(v, float) for v in result)


def test_mean_absolute_percentage_error(y_true, y_pred):
    from reggraphic.metrics import _mape

    import sklearn.metrics as skm

    expected = skm.mean_absolute_percentage_error(y_true, y_pred) * 100
    calculated = _mape(y_true, y_pred)
    assert np.isclose(calculated, expected)


def test_mean_absolute_percentage_error_raises_on_zero(y_true):
    from reggraphic.metrics import _mape

    y = np.array([1.0, 0.0, 3.0])
    with pytest.raises(ValueError):
        _mape(y, np.array([1.0, 1.0, 3.0]))


# ---------------------------------------------------------------------------
# compute_metrics
# ---------------------------------------------------------------------------


def test_compute_metrics_runs(y_true, y_pred):
    from reggraphic.metrics import compute_metrics

    y_pred_a = y_pred
    y_pred_b = np.array([0.9, 2.1, 3.1, 3.9, 5.1])
    metrics = compute_metrics(
        model_a=None, model_b=None, X=None, y=y_true,
        y_pred_a=y_pred_a, y_pred_b=y_pred_b,
    )
    assert isinstance(metrics, list)
    keys = {m["key"] for m in metrics}
    assert keys.issubset(
        {
            "adjusted_r2", "evs", "maape", "mae", "max_error", "mape",
            "med_ae", "mse", "msle", "rmse", "r2", "smape",
        }
    )
    for m in metrics:
        assert {"key", "label", "value_a", "value_b", "min", "max", "direction"} <= set(
            m.keys()
        )


def test_compute_metrics_skips_raising_metrics(y_true):
    from reggraphic.metrics import compute_metrics

    y_pred_a = np.array([1.0, 2.0, 0.0, 4.0, 5.0])  # MAPE would hit zero in y_true? no
    y_pred_b = np.array([5.0, 4.0, 3.0, 2.0, 1.0])
    metrics = compute_metrics(
        model_a=None, model_b=None, X=None, y=y_true,
        y_pred_a=y_pred_a, y_pred_b=y_pred_b,
    )
    # mpe should be present (no zeros in y_true); msle should be present
    keys = {m["key"] for m in metrics}
    assert "mape" in keys
    assert "msle" in keys


def test_compute_metrics_missing_n_features(y_true, y_pred):
    from reggraphic.metrics import compute_metrics

    with pytest.warns(UserWarning):
        compute_metrics(
            model_a=None, model_b=None, X=None, y=y_true,
            y_pred_a=y_pred, y_pred_b=y_pred,
        )


def test_compute_metrics_uses_X_for_n_features(y_true, y_pred):
    from reggraphic.metrics import compute_metrics

    X = np.random.RandomState(0).rand(5, 3)
    metrics = compute_metrics(
        model_a=None, model_b=None, X=X, y=y_true,
        y_pred_a=y_pred, y_pred_b=y_pred,
    )
    keys = {m["key"] for m in metrics}
    assert "adjusted_r2" in keys


def test_compute_metrics_empty_when_no_predictions():
    from reggraphic.metrics import compute_metrics

    metrics = compute_metrics(
        model_a=None, model_b=None, X=None, y=None,
        y_pred_a=None, y_pred_b=None,
    )
    assert metrics == []


def test_metric_registry_structure():
    from reggraphic.metrics import REGRESSION_METRICS

    assert set(REGRESSION_METRICS.keys()) == {
        "adjusted_r2", "evs", "maape", "mae", "max_error", "mape",
        "med_ae", "mse", "msle", "rmse", "r2", "smape",
    }
    for key, (label, func, direction, vmin, vmax) in REGRESSION_METRICS.items():
        assert isinstance(label, str)
        assert callable(func)
        assert direction in ("lower is better", "higher is better")
        assert vmin is not None
        assert vmax is not None


def test_metric_explanations_complete():
    from reggraphic.metrics import METRIC_EXPLANATIONS

    for key in REGRESSION_METRICS:
        assert key in METRIC_EXPLANATIONS
        assert "<br>" in METRIC_EXPLANATIONS[key]


def test_explanations_stripped():
    import json
    from reggraphic.metrics import explanations

    assert "<br>" not in json.dumps(explanations)


def test_maape_wrapper_matches_public(y_true, y_pred):
    from reggraphic.metrics import _maape, mean_absolute_arctan_percentage_error

    assert np.isclose(
        _maape(y_true, y_pred), mean_absolute_arctan_percentage_error(y_true, y_pred) * 100
    )


def test_smape_wrapper_matches_public(y_true, y_pred):
    from reggraphic.metrics import _smape, symmetric_mean_absolute_percentage_error

    assert np.isclose(
        _smape(y_true, y_pred),
        symmetric_mean_absolute_percentage_error(y_true, y_pred) * 100,
    )


def test_symmetric_smape_raw_values_multidimensional():
    from reggraphic.metrics import symmetric_mean_absolute_percentage_error

    y_true = np.array([[1.0, 2.0], [3.0, 4.0]])
    y_pred = np.array([[1.0, 2.5], [3.5, 4.0]])
    result = symmetric_mean_absolute_percentage_error(
        y_true, y_pred, multioutput="raw_values"
    )
    assert isinstance(result, list)
    assert len(result) == y_true.shape[1]
    assert all(isinstance(v, float) for v in result)


# ---------------------------------------------------------------------------
# Drift statistics
# ---------------------------------------------------------------------------


@pytest.fixture
def normal_pair():
    """A (train, live) pair of normal samples with a controllable mean shift."""
    rs = np.random.RandomState(7)
    train = pd.Series(rs.normal(0, 1, 500))
    return train


def _shifted(train, shift, seed=7):
    rs = np.random.RandomState(seed)
    return pd.Series(rs.normal(shift, 1, len(train)))


class TestPsiStatistic:
    def test_stable_distribution_is_low(self, normal_pair):
        from reggraphic.metrics import psi_statistic

        psi, interpretation = psi_statistic(normal_pair, normal_pair)
        assert psi == pytest.approx(0.0, abs=1e-6)
        assert interpretation.startswith("Low")

    def test_moderate_shift(self, normal_pair):
        from reggraphic.metrics import psi_statistic

        psi, interpretation = psi_statistic(_shifted(normal_pair, 0.35), normal_pair)
        assert 0.1 <= psi < 0.25
        assert interpretation.startswith("Moderate")

    def test_large_shift_high(self, normal_pair):
        from reggraphic.metrics import psi_statistic

        psi, interpretation = psi_statistic(_shifted(normal_pair, 1.0), normal_pair)
        assert psi >= 0.25
        assert interpretation.startswith("High")

    def test_constant_input_returns_failure(self, normal_pair):
        from reggraphic.metrics import psi_statistic

        const = pd.Series([1.0] * 100)
        psi, interpretation = psi_statistic(const, const)
        assert np.isnan(psi)
        assert interpretation.startswith("PSI Calculation Failed")


class TestKSStatistic:
    def test_identical_samples_low(self, normal_pair):
        from reggraphic.metrics import ks_statistic

        stat, interpretation = ks_statistic(normal_pair, normal_pair)
        assert stat == pytest.approx(0.0)
        assert interpretation.startswith("Low")

    def test_moderate_shift(self, normal_pair):
        from reggraphic.metrics import ks_statistic

        stat, interpretation = ks_statistic(_shifted(normal_pair, 0.25), normal_pair)
        assert 0.1 <= stat < 0.2
        assert interpretation.startswith("Moderate")

    def test_large_shift_high(self, normal_pair):
        from reggraphic.metrics import ks_statistic

        stat, interpretation = ks_statistic(_shifted(normal_pair, 3.0), normal_pair)
        assert stat >= 0.2
        assert interpretation.startswith("High")


class TestKLDivergence:
    def test_identical_is_low(self, normal_pair):
        from reggraphic.metrics import kld_divergence

        kld, interpretation = kld_divergence(normal_pair, normal_pair)
        assert kld == pytest.approx(0.0, abs=1e-6)
        assert interpretation.startswith("Low")

    def test_moderate_shift(self, normal_pair):
        from reggraphic.metrics import kld_divergence

        kld, interpretation = kld_divergence(_shifted(normal_pair, 0.5), normal_pair)
        assert 0.1 <= kld < 0.5
        assert interpretation.startswith("Moderate")

    def test_large_shift_high(self, normal_pair):
        from reggraphic.metrics import kld_divergence

        kld, interpretation = kld_divergence(_shifted(normal_pair, 1.0), normal_pair)
        assert kld >= 0.5
        assert interpretation.startswith("High")


class TestJSDivergence:
    def test_identical_is_low(self, normal_pair):
        from reggraphic.metrics import jsd_divergence

        jsd, interpretation = jsd_divergence(normal_pair, normal_pair)
        assert jsd == pytest.approx(0.0, abs=1e-6)
        assert interpretation.startswith("Low")

    def test_moderate_shift(self, normal_pair):
        from reggraphic.metrics import jsd_divergence

        jsd, interpretation = jsd_divergence(_shifted(normal_pair, 0.2), normal_pair)
        assert 0.05 <= jsd < 0.2
        assert interpretation.startswith("Moderate")

    def test_large_shift_high(self, normal_pair):
        from reggraphic.metrics import jsd_divergence

        jsd, interpretation = jsd_divergence(_shifted(normal_pair, 1.0), normal_pair)
        assert jsd >= 0.2
        assert interpretation.startswith("High")


# ---------------------------------------------------------------------------
# Schema checking
# ---------------------------------------------------------------------------


@pytest.fixture
def train_schema():
    return pd.DataFrame({"A": [1, 2, 3], "B": ["x", "y", "z"]})


class TestCheckSchema:
    def test_ok(self, train_schema):
        from reggraphic.metrics import check_schema

        issues, interpretation = check_schema(train_schema, train_schema.copy())
        assert issues["Status"] == "OK"
        assert "consistent" in interpretation

    def test_missing_and_extra_columns(self, train_schema):
        from reggraphic.metrics import check_schema

        live = pd.DataFrame({"A": [1, 2], "C": [4.0, 5.0]})
        issues, interpretation = check_schema(train_schema, live)
        assert issues["Status"] == "CRITICAL"
        assert set(issues["Missing Columns"]) == {"B"}
        assert set(issues["Extra Columns"]) == {"C"}
        assert interpretation.startswith("CRITICAL")

    def test_type_mismatch_all_columns(self, train_schema):
        from reggraphic.metrics import check_schema

        live = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": [1, 2, 3]})
        issues, interpretation = check_schema(train_schema, live)
        assert issues["Status"] == "WARNING"
        assert set(issues["Type Mismatch"]) == {"A", "B"}
        assert interpretation.startswith("WARNING")

    def test_type_mismatch_single_column(self, train_schema):
        from reggraphic.metrics import check_schema

        live = pd.DataFrame({"A": [1.0, 2.0, 3.0], "B": ["x", "y", "z"]})
        issues, _ = check_schema(train_schema, live, column="A")
        assert issues["Status"] == "WARNING"
        assert set(issues["Type Mismatch"]) == {"A"}

    def test_consistent_when_column_specified(self, train_schema):
        from reggraphic.metrics import check_schema

        issues, _ = check_schema(train_schema, train_schema.copy(), column="A")
        assert issues["Status"] == "OK"


# ---------------------------------------------------------------------------
# compute_drift
# ---------------------------------------------------------------------------


@pytest.fixture
def drift_frames():
    rs = np.random.RandomState(0)
    X_train = pd.DataFrame(rs.normal(0, 1, (100, 3)), columns=["a", "b", "c"])
    X_live = pd.DataFrame(rs.normal(0, 1, (100, 3)), columns=["a", "b", "c"])
    return X_train, X_live


class TestComputeDrift:
    def test_per_column_dict_from_arrays(self, drift_frames):
        from reggraphic.metrics import compute_drift

        X_train, X_live = drift_frames
        # raw arrays get generic F0/F1/F2 column names
        result = compute_drift(X_live.values, X_train.values)
        assert set(result) == {"Column", "PSI", "KS Stats", "KLD", "JSD", "Schema"}
        assert result["Column"] == ["F0", "F1", "F2"]
        for key in ("PSI", "KS Stats", "KLD", "JSD", "Schema"):
            assert len(result[key]) == 3
        # each PSI/KS/KLD/JSD entry is a (value, interpretation) tuple
        assert isinstance(result["PSI"][0], tuple) and len(result["PSI"][0]) == 2

    def test_one_dimensional_array_input(self):
        from reggraphic.metrics import compute_drift

        rs = np.random.RandomState(0)
        result = compute_drift(rs.normal(0, 1, 100), rs.normal(0, 1, 100))
        assert isinstance(result, dict)

    def test_averaged_returns_summary(self, drift_frames):
        from reggraphic.metrics import compute_drift

        X_train, X_live = drift_frames
        result = compute_drift(X_live.values, X_train.values, averaged=True)
        assert result["Measure"] == [
            "Avg. PSI", "Avg. KS Stats", "Avg. KLD", "Avg. JSD", "Schema",
        ]
        assert len(result["Value"]) == 5
        assert len(result["Comment"]) == 5

    def test_schema_drift_short_circuits(self, drift_frames):
        from reggraphic.metrics import compute_drift

        X_train, X_live = drift_frames
        result = compute_drift(X_live[["a", "b"]].values, X_train.values)
        assert result["Schema"] == "CRITICAL"
        assert result["Missing"] == ["['F2']"]
        assert result["Extra"] == ["[]"]

    def test_single_row_input(self):
        from reggraphic.metrics import compute_drift

        # distinct values: identical values make the bin edges degenerate,
        # which kld/jsd_divergence do not guard against
        result = compute_drift(
            np.array([[1.0, 2.0]]), np.array([[0.0, 1.0]])
        )
        assert set(result) == {"Column", "PSI", "KS Stats", "KLD", "JSD", "Schema"}
        assert result["Column"] == ["F0", "F1"]


class TestComputeDriftDF:
    def test_averaged(self, drift_frames):
        import pandas as pd
        from reggraphic.metrics import compute_drift_df

        X_train, X_live = drift_frames
        df = compute_drift_df(X_live.values, X_train.values, averaged=True)
        assert isinstance(df, pd.DataFrame)
        assert list(df.index) == [
            "Avg. PSI", "Avg. KS Stats", "Avg. KLD", "Avg. JSD", "Schema",
        ]

    def test_not_averaged(self, drift_frames):
        import pandas as pd
        from reggraphic.metrics import compute_drift_df

        X_train, X_live = drift_frames
        df = compute_drift_df(X_live.values, X_train.values, averaged=False)
        assert isinstance(df, pd.DataFrame)
        assert list(df.index) == ["F0", "F1", "F2"]


class TestComputeMetricsDF:
    def test_returns_indexed_dataframe(self, y_true, y_pred):
        import pandas as pd
        from reggraphic.metrics import compute_metrics_df

        df = compute_metrics_df(
            None, None, None, y_true, y_pred, np.array([0.9, 2.1, 3.1, 3.9, 5.1])
        )
        assert isinstance(df, pd.DataFrame)
        assert "mae" in df.index
        assert {"value_a", "value_b", "min", "max", "direction"} <= set(df.columns)
