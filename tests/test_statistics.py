import numpy as np
import pandas as pd
import pytest
from scipy import stats

from kerteriz import Model, simulate
from kerteriz import statistics as st

MODEL = {
    "name": "stats",
    "inputs": {
        "cost": {"type": "lognormal", "mu": 4, "sigma": 0.5},
        "delay": {"type": "poisson", "rate": 3},
        "rate": 10,
    },
    "outputs": {"total": "cost + delay * rate", "late": "delay > 4"},
}


@pytest.fixture(scope="module")
def result():
    return simulate(Model.from_dict(MODEL), n=20_000, seed=123)


# -- summary ------------------------------------------------------------------------------


def test_summary_matches_numpy_and_scipy(result):
    table = result.summary()
    assert list(table.index) == ["cost", "delay", "total", "late"]
    assert list(table.columns) == [
        "mean", "std", "min", "max", "skewness", "kurtosis", "sem",
        "p5", "p10", "p25", "p50", "p75", "p90", "p95",
    ]  # fmt: skip
    for name in table.index:
        x = result.samples[name].to_numpy().astype(float)
        row = table.loc[name]
        assert row["mean"] == pytest.approx(np.mean(x))
        assert row["std"] == pytest.approx(np.std(x, ddof=1))
        assert row["min"] == np.min(x)
        assert row["max"] == np.max(x)
        assert row["skewness"] == pytest.approx(stats.skew(x, bias=False))
        assert row["kurtosis"] == pytest.approx(stats.kurtosis(x, fisher=True, bias=False))
        assert row["sem"] == pytest.approx(stats.sem(x))
        for q in (5, 10, 25, 50, 75, 90, 95):
            assert row[f"p{q}"] == pytest.approx(np.percentile(x, q))


def test_summary_custom_percentiles(result):
    table = result.summary(percentiles=(2.5, 97.5))
    assert list(table.columns)[-2:] == ["p2.5", "p97.5"]
    x = result.samples["total"].to_numpy()
    assert table.loc["total", "p97.5"] == pytest.approx(np.percentile(x, 97.5))
    assert "p50" not in result.summary(percentiles=()).columns


def test_boolean_mean_is_probability(result):
    late = result.samples["late"]
    assert late.dtype == bool
    p = result.summary().loc["late", "mean"]
    assert p == pytest.approx(late.sum() / len(late))
    assert p == result.probability("late")
    assert p == result.probability("delay > 4")
    # Poisson(3): P(X > 4) = 1 - cdf(4)
    assert p == pytest.approx(stats.poisson.sf(4, 3), abs=0.01)


def test_summary_of_constant_column_has_nan_shape_stats():
    table = st.summarize(pd.DataFrame({"c": [2.0] * 10}))
    assert table.loc["c", "std"] == 0
    assert np.isnan(table.loc["c", "skewness"]) and np.isnan(table.loc["c", "kurtosis"])


# -- single variable statistics --------------------------------------------------------


def test_percentile_and_value_at(result):
    x = result.samples["total"].to_numpy()
    assert result.percentile("total", 90) == pytest.approx(np.percentile(x, 90))
    np.testing.assert_allclose(result.percentile("total", [10, 50]), np.percentile(x, [10, 50]))
    assert result.value_at("total", 0.9) == pytest.approx(np.percentile(x, 90))
    np.testing.assert_allclose(result.value_at("total", [0.1, 0.5]), np.percentile(x, [10, 50]))
    assert isinstance(result.percentile("total", 50), float)
    with pytest.raises(ValueError, match="between 0 and 100"):
        result.percentile("total", 101)
    with pytest.raises(ValueError, match="between 0 and 1"):
        result.value_at("total", 1.5)


def test_confidence_interval_matches_scipy(result):
    x = result.samples["total"].to_numpy()
    for level in (0.9, 0.95, 0.99):
        low, high = result.confidence_interval("total", level)
        exp_low, exp_high = stats.t.interval(level, len(x) - 1, loc=np.mean(x), scale=stats.sem(x))
        assert low == pytest.approx(exp_low)
        assert high == pytest.approx(exp_high)
    with pytest.raises(ValueError, match="level"):
        result.confidence_interval("total", 1.0)
    assert st.confidence_interval([3.0, 3.0, 3.0]) == (3.0, 3.0)


def test_histogram_matches_numpy(result):
    x = result.samples["total"].to_numpy()
    h = result.histogram("total", bins=30)
    counts, edges = np.histogram(x, bins=30)
    np.testing.assert_array_equal(h.counts, counts)
    np.testing.assert_allclose(h.edges, edges)
    edges, counts = result.histogram("total")  # unpacks; default 50 bins
    assert len(edges) == 51 and len(counts) == 50 and counts.sum() == len(x)
    with pytest.raises(ValueError, match="bins"):
        result.histogram("total", bins=0)


def test_cdf(result):
    x = result.samples["cost"].to_numpy()
    values, probs = result.cdf("cost")
    np.testing.assert_array_equal(values, np.sort(x))
    np.testing.assert_allclose(probs, np.arange(1, len(x) + 1) / len(x))
    assert probs[-1] == 1.0
    # the empirical cdf agrees with scipy's ecdf at the sample points
    ecdf = stats.ecdf(x).cdf.evaluate(values)
    np.testing.assert_allclose(probs, ecdf)


# -- probability ---------------------------------------------------------------------------


def test_probability_against_hand_count(result):
    s = result.samples
    assert result.probability("total > 120") == pytest.approx((s["total"] > 120).sum() / len(s))
    both = ((s["total"] > 120) & (s["delay"] >= 3)).sum() / len(s)
    assert result.probability("total > 120 and delay >= 3") == pytest.approx(both)
    either = ((s["cost"] < 40) | (s["delay"] == 0)).sum() / len(s)
    assert result.probability("cost < 40 or delay == 0") == pytest.approx(either)
    chain = ((s["cost"] > 40) & (s["cost"] < 60)).sum() / len(s)
    assert result.probability("40 < cost < 60") == pytest.approx(chain)
    # constants are available too
    assert result.probability("delay * rate > 30") == pytest.approx((s["delay"] > 3).mean())


def test_probability_on_tiny_hand_built_sample():
    env = {"a": np.array([1.0, 5.0, 7.0, 9.0]), "b": np.array([0.0, 1.0, 0.0, 1.0])}
    assert st.probability("a > 4", env) == 0.75
    assert st.probability("a > 4 and b == 1", env) == 0.5
    assert st.probability("not (a > 4)", env) == 0.25


@pytest.mark.parametrize(
    ("expression", "match"),
    [
        ("total.__class__", "attribute access is not allowed"),
        ("__import__('os').system('echo hi')", "not allowed|unknown function"),
        ("total[0] > 1", "subscript is not allowed"),
        ("(lambda: 1)() > 0", "not allowed"),
        ("total", "must give true/false values"),
        ("nope > 1", "unknown name"),
        ("", "must not be empty"),
    ],
)
def test_probability_rejects_bad_or_unsafe_expressions(result, expression, match):
    with pytest.raises(ValueError, match=match):
        result.probability(expression)


# -- convergence ----------------------------------------------------------------------------


def test_convergence_table_shape_and_values(result):
    x = result.samples["total"].to_numpy()
    table = result.convergence("total", steps=20)
    assert list(table.columns) == ["n", "value"]
    assert len(table) == 20
    np.testing.assert_array_equal(table["n"], np.arange(1, 21) * 1000)
    for k, v in zip(table["n"], table["value"], strict=True):
        assert v == pytest.approx(np.mean(x[:k]))
    assert table["value"].iloc[-1] == pytest.approx(np.mean(x))


@pytest.mark.parametrize(
    ("statistic", "fn"),
    [
        ("std", lambda a: np.std(a, ddof=1)),
        ("p90", lambda a: np.percentile(a, 90)),
        ("p2.5", lambda a: np.percentile(a, 2.5)),
    ],
)
def test_convergence_other_statistics(result, statistic, fn):
    x = result.samples["cost"].to_numpy()
    table = result.convergence("cost", statistic=statistic, steps=8)
    assert len(table) == 8
    for k, v in zip(table["n"], table["value"], strict=True):
        assert v == pytest.approx(fn(x[:k]))


def test_convergence_small_run_has_unique_counts():
    table = st.convergence(np.arange(10.0), steps=20)
    assert table["n"].tolist() == list(range(2, 11))


def test_convergence_rejects_bad_statistic(result):
    for bad in ("median", "p101", "p", 5):
        with pytest.raises(ValueError, match="statistic must be"):
            result.convergence("total", statistic=bad)


def test_is_converged_large_and_tiny_runs():
    m = Model.from_dict(MODEL)
    large = simulate(m, n=50_000, seed=1)
    assert large.is_converged("total")
    assert large.is_converged("total", statistic="p90", tolerance=0.01)
    tiny = simulate(m, n=12, method="mc", seed=1)
    assert not tiny.is_converged("total", tolerance=1e-6)


def test_is_converged_rule_on_hand_built_series():
    # running mean is flat: converged even with zero tolerance
    assert st.is_converged(np.full(100, 100.0), tolerance=0.0)
    # running mean over the last quarter (n = 75 .. 100) goes from 100 to 120: a 1/6 change
    x = np.concatenate([np.full(80, 100.0), np.full(20, 200.0)])
    assert st.is_converged(x, tolerance=0.17)
    assert not st.is_converged(x, tolerance=0.16)
    z = np.concatenate([np.full(80, 0.0), np.full(20, 0.0)])
    assert st.is_converged(z, tolerance=0.0)  # final value 0: absolute change
