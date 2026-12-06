import numpy as np
import pytest
from scipy import stats

from kerteriz import PERT, Correlation, Gamma, Normal, Triangular, nearest_correlation, sample
from kerteriz.correlation import (
    build_matrix,
    factor,
    is_valid,
    pearson_to_spearman,
    spearman_to_pearson,
)

METHODS = ["iman_conover", "gaussian_copula", "t_copula"]
INPUTS = {
    "a": PERT(80, 100, 150),
    "b": Normal(50, 5),
    "c": Gamma(2, 3),
    "free": Triangular(0, 1, 4),
}


def corr(names, pairs, method="iman_conover", **kwargs):
    df = 5 if method == "t_copula" else None
    return Correlation.from_pairs(names, pairs, method=method, df=df, **kwargs)


def spearman(x, y):
    return stats.spearmanr(x, y).statistic


# -- build_matrix ---------------------------------------------------------------------------


def test_build_matrix_fills_symmetric_matrix_with_zeros_elsewhere():
    m = build_matrix(
        ["a", "b", "c"],
        [{"between": ["a", "b"], "value": 0.6}, ("c", "a", -0.3)],
    )
    expected = np.array([[1, 0.6, -0.3], [0.6, 1, 0], [-0.3, 0, 1]])
    np.testing.assert_array_equal(m, expected)


@pytest.mark.parametrize(
    ("pairs", "match"),
    [
        ([("a", "x", 0.5)], "unknown input 'x'"),
        ([("a", "a", 0.5)], "cannot be paired with itself"),
        ([("a", "b", 0.5), ("b", "a", 0.2)], "b-a is given more than once"),
        ([("a", "b", 1.5)], r"within \[-1, 1\]"),
        ([("a", "b", -1.01)], r"within \[-1, 1\]"),
        ([("a", "b", True)], "must be a number"),
        ([("a", "b", "0.5")], "must be a number"),
        ([{"between": ["a"], "value": 0.5}], "must name two inputs"),
        ([{"between": ["a", "b"]}], "'value' is missing"),
        (["ab"], "correlation pair must be"),
    ],
)
def test_build_matrix_errors(pairs, match):
    with pytest.raises(ValueError, match=match):
        build_matrix(["a", "b", "c"], pairs)


def test_build_matrix_rejects_duplicate_names():
    with pytest.raises(ValueError, match="unique"):
        build_matrix(["a", "a"], [])


# -- validity and nearest matrix ---------------------------------------------------------


def test_is_valid():
    assert is_valid(np.eye(3))
    assert is_valid([[1, 1], [1, 1]])  # semidefinite is fine
    assert not is_valid([[1, 0.5], [0.4, 1]])  # not symmetric
    assert not is_valid([[2, 0], [0, 1]])  # diagonal
    assert not is_valid(build_matrix("abc", [("a", "b", 0.9), ("a", "c", 0.9), ("b", "c", -0.9)]))


def test_nearest_correlation_is_valid_with_unit_diagonal():
    bad = build_matrix("abc", [("a", "b", 0.9), ("a", "c", 0.9), ("b", "c", -0.9)])
    near = nearest_correlation(bad)
    assert is_valid(near)
    np.testing.assert_array_equal(np.diag(near), 1.0)
    np.testing.assert_allclose(near, near.T)
    assert np.linalg.eigvalsh(near).min() > 0
    np.linalg.cholesky(near)  # factorizable


def test_nearest_correlation_matches_published_example():
    # Higham (2002), section 4: nearest correlation matrix to a tridiagonal matrix
    a = np.array([[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -1], [0, 0, -1, 2.0]])
    expected = np.array(
        [
            [1.0000, -0.8084, 0.1916, 0.1068],
            [-0.8084, 1.0000, -0.6562, 0.1916],
            [0.1916, -0.6562, 1.0000, -0.8084],
            [0.1068, 0.1916, -0.8084, 1.0000],
        ]
    )
    np.testing.assert_allclose(nearest_correlation(a), expected, atol=1e-4)


def test_nearest_correlation_keeps_valid_matrix():
    m = build_matrix("abc", [("a", "b", 0.6), ("a", "c", 0.3)])
    np.testing.assert_allclose(nearest_correlation(m), m)


def test_conversion_round_trip():
    rho = np.linspace(-1, 1, 21)
    np.testing.assert_allclose(pearson_to_spearman(spearman_to_pearson(rho)), rho, atol=1e-12)
    assert spearman_to_pearson(1.0) == pytest.approx(1.0)
    assert spearman_to_pearson(0.0) == 0.0


def test_factor_of_semidefinite_matrix():
    m = np.array([[1.0, 1.0], [1.0, 1.0]])
    f = factor(m)
    np.testing.assert_allclose(f @ f.T, m, atol=1e-12)


def _nan_cholesky(m):
    # what NumPy in Pyodide returns for a singular matrix instead of raising
    return np.full(np.shape(m), np.nan)


def test_factor_falls_back_when_cholesky_returns_nan(monkeypatch):
    monkeypatch.setattr(np.linalg, "cholesky", _nan_cholesky)
    for m in (np.array([[1.0, 1.0], [1.0, 1.0]]), np.array([[1.0, 0.5], [0.5, 1.0]])):
        f = factor(m)
        assert np.isfinite(f).all()
        np.testing.assert_allclose(f @ f.T, m, atol=1e-12)


def test_correlated_sample_is_finite_when_cholesky_returns_nan(monkeypatch):
    monkeypatch.setattr(np.linalg, "cholesky", _nan_cholesky)
    corr = Correlation.from_pairs(["a", "b"], [("a", "b", 0.6)])
    s = sample({"a": Normal(0, 1), "b": Normal(0, 1)}, 2000, seed=3, correlation=corr)
    assert np.isfinite(s["a"]).all() and np.isfinite(s["b"]).all()
    assert stats.spearmanr(s["a"], s["b"])[0] == pytest.approx(0.6, abs=0.05)


# -- Correlation object ------------------------------------------------------------------


def test_invalid_matrix_raises_and_mentions_adjust():
    pairs = [("a", "b", 0.9), ("a", "c", 0.9), ("b", "c", -0.9)]
    with pytest.raises(ValueError, match="not positive semidefinite.*adjust: true"):
        Correlation.from_pairs(["a", "b", "c"], pairs)


@pytest.mark.parametrize("method", METHODS)
def test_adjust_uses_nearest_and_keeps_both(method):
    pairs = [("a", "b", 0.9), ("a", "c", 0.9), ("b", "c", -0.9)]
    c = corr(["a", "b", "c"], pairs, method=method, adjust=True)
    assert c.adjusted
    np.testing.assert_array_equal(c.requested, build_matrix("abc", pairs))
    assert is_valid(c.matrix)
    assert is_valid(c.dependence_matrix())
    d = c.to_dict()
    assert d["adjusted"] is True
    assert d["requested"] == c.requested.tolist()
    assert d["used"] == c.matrix.tolist()


def test_valid_matrix_is_not_adjusted():
    c = Correlation.from_pairs(["a", "b"], [("a", "b", 0.5)], adjust=True)
    assert not c.adjusted
    np.testing.assert_array_equal(c.matrix, c.requested)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"method": "copula"}, "method must be one of"),
        ({"method": "t_copula"}, "needs 'df'"),
        ({"method": "t_copula", "df": 0}, "positive number"),
        ({"method": "t_copula", "df": float("inf")}, "finite"),
        ({"method": "gaussian_copula", "df": 4}, "applies to .t_copula. only"),
    ],
)
def test_method_and_df_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Correlation.from_pairs(["a", "b"], [("a", "b", 0.5)], **kwargs)


def test_direct_construction_is_validated():
    with pytest.raises(ValueError, match="2 names"):
        Correlation(("a", "b"), np.eye(3))
    with pytest.raises(ValueError, match="not positive semidefinite"):
        Correlation(("a", "b", "c"), build_matrix("abc", [("a", "b", 0.9), ("a", "c", 0.9),
                                                          ("b", "c", -0.9)]))  # fmt: skip
    c = Correlation(("a", "b"), [[1, 0.4], [0.4, 1]])
    assert c == Correlation.from_pairs(["a", "b"], [("a", "b", 0.4)])
    with pytest.raises(ValueError):  # read only
        c.matrix[0, 1] = 0.9


# -- sampling ---------------------------------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("rho", [0.6, -0.5])
def test_achieved_spearman_two_inputs(method, rho):
    c = corr(["a", "b"], [("a", "b", rho)], method=method)
    s = sample(INPUTS, 20_000, seed=7, correlation=c)
    assert spearman(s["a"], s["b"]) == pytest.approx(rho, abs=0.02)


@pytest.mark.parametrize("method", METHODS)
def test_achieved_spearman_three_inputs(method):
    pairs = [("a", "b", 0.7), ("a", "c", -0.4), ("b", "c", -0.2)]
    c = corr(["a", "b", "c"], pairs, method=method)
    s = sample(INPUTS, 20_000, seed=11, correlation=c)
    for x, y, rho in pairs:
        assert spearman(s[x], s[y]) == pytest.approx(rho, abs=0.02), (x, y)
    assert abs(spearman(s["a"], s["free"])) < 0.03


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sampling", ["lhs", "mc"])
def test_marginals_unchanged(method, sampling):
    c = corr(["a", "b", "c"], [("a", "b", 0.6), ("b", "c", 0.3)], method=method)
    plain = sample(INPUTS, 5000, method=sampling, seed=3)
    correlated = sample(INPUTS, 5000, method=sampling, seed=3, correlation=c)
    for name in INPUTS:
        np.testing.assert_array_equal(np.sort(correlated[name]), np.sort(plain[name]))


@pytest.mark.parametrize("method", METHODS)
def test_lhs_stratification_survives_reordering(method):
    n = 997
    c = corr(["a", "b", "c"], [("a", "b", 0.8), ("a", "c", -0.5)], method=method)
    s = sample(INPUTS, n, method="lhs", seed=5, correlation=c)
    for name, dist in INPUTS.items():
        bins = np.floor(dist.cdf(s[name]) * n).astype(int)
        np.testing.assert_array_equal(np.sort(bins), np.arange(n), err_msg=name)


@pytest.mark.parametrize("method", METHODS)
def test_uncorrelated_inputs_are_unchanged(method):
    c = corr(["a", "c"], [("a", "c", 0.5)], method=method)
    plain = sample(INPUTS, 2000, seed=9)
    correlated = sample(INPUTS, 2000, seed=9, correlation=c)
    np.testing.assert_array_equal(correlated["b"], plain["b"])
    np.testing.assert_array_equal(correlated["free"], plain["free"])
    assert not np.array_equal(correlated["a"], plain["a"])


@pytest.mark.parametrize("method", METHODS)
def test_correlated_sampling_is_reproducible(method):
    c = corr(["a", "b"], [("a", "b", 0.6)], method=method)
    x = sample(INPUTS, 3000, seed=21, correlation=c)
    y = sample(INPUTS, 3000, seed=21, correlation=c)
    for name in INPUTS:
        np.testing.assert_array_equal(x[name], y[name])
    z = sample(INPUTS, 3000, seed=22, correlation=c)
    assert not np.array_equal(x["a"], z["a"])


def test_generator_seed_with_correlation():
    c = corr(["a", "b"], [("a", "b", 0.6)])
    x = sample(INPUTS, 1000, seed=np.random.default_rng(4), correlation=c)
    y = sample(INPUTS, 1000, seed=np.random.default_rng(4), correlation=c)
    np.testing.assert_array_equal(x["a"], y["a"])


def test_perfect_correlation_is_comonotonic():
    c = corr(["a", "b"], [("a", "b", 1.0)])
    s = sample(INPUTS, 1000, seed=1, correlation=c)
    assert spearman(s["a"], s["b"]) == pytest.approx(1.0)


def test_t_copula_has_more_joint_tail_events_than_gaussian():
    n, rho = 200_000, 0.5
    inputs = {"x": Normal(0, 1), "y": Normal(0, 1)}
    counts = {}
    for method, df in [("gaussian_copula", None), ("t_copula", 3)]:
        c = Correlation.from_pairs(["x", "y"], [("x", "y", rho)], method=method, df=df)
        s = sample(inputs, n, method="mc", seed=2024, correlation=c)
        qx, qy = np.percentile(s["x"], 99), np.percentile(s["y"], 99)
        counts[method] = int(np.sum((s["x"] > qx) & (s["y"] > qy)))
    assert counts["t_copula"] > 1.5 * counts["gaussian_copula"], counts


def test_sample_rejects_bad_correlation():
    with pytest.raises(ValueError, match="not being sampled"):
        sample(INPUTS, 10, correlation=corr(["a", "zzz"], [("a", "zzz", 0.5)]))
    with pytest.raises(ValueError, match="kerteriz Correlation"):
        sample(INPUTS, 10, correlation=np.eye(2))


# -- estimate from data ------------------------------------------------------------------


def _table():
    rng = np.random.default_rng(3)
    x = rng.normal(size=200)
    import pandas as pd

    frame = pd.DataFrame(
        {"x": x, "y": x + rng.normal(size=200), "z": -x + 2 * rng.normal(size=200)}
    )
    frame.loc[[4, 9], "y"] = np.nan
    frame.loc[[9, 17], "z"] = np.nan
    frame["label"] = "a"
    return frame


def test_from_data_matches_scipy_and_drops_rows():
    from kerteriz.correlation import from_data

    frame = _table()
    est = from_data(frame, ["x", "y", "z"])
    assert est.rows_dropped == 3  # rows 4, 9 and 17
    assert est.rows_used == 197
    complete = frame[["x", "y", "z"]].dropna()
    expected = stats.spearmanr(complete).statistic
    np.testing.assert_allclose(est.matrix.to_numpy(), expected)
    assert [p["between"] for p in est.pairs] == [["x", "y"], ["x", "z"], ["y", "z"]]
    assert est.pairs[0]["value"] == pytest.approx(expected[0, 1])
    assert est.pairs[1]["value"] == pytest.approx(expected[0, 2])
    assert est.pairs[2]["value"] == pytest.approx(expected[1, 2])


def test_from_data_pairs_feed_a_correlation_and_round():
    from kerteriz.correlation import from_data

    est = from_data(_table(), ["x", "z"], decimals=2)
    assert est.rows_dropped == 2
    value = est.pairs[0]["value"]
    assert value == round(value, 2)
    c = Correlation.from_pairs(["x", "z"], est.pairs)
    assert c.matrix[0, 1] == value


def test_from_data_accepts_a_mapping():
    from kerteriz.correlation import from_data

    est = from_data({"a": [1, 2, 3, 4], "b": [2, 1, 4, 3]}, ["a", "b"])
    assert est.pairs[0]["value"] == pytest.approx(stats.spearmanr([1, 2, 3, 4], [2, 1, 4, 3])[0])
    assert est.rows_dropped == 0


@pytest.mark.parametrize(
    ("columns", "match"),
    [
        (["x"], "at least two columns"),
        (["x", "x"], "must not repeat"),
        (["x", "nope"], "'nope' not found"),
        (["x", "label"], "'label' is not numeric"),
    ],
)
def test_from_data_errors(columns, match):
    from kerteriz.correlation import from_data

    with pytest.raises(ValueError, match=match):
        from_data(_table(), columns)


def test_from_data_too_few_rows_and_constant_column():
    from kerteriz.correlation import from_data

    with pytest.raises(ValueError, match="at least 3 complete rows, got 2 \\(2 dropped"):
        from_data({"a": [1, 2, np.nan, 4], "b": [1, np.nan, 3, 5]}, ["a", "b"])
    with pytest.raises(ValueError, match="'b' have a single value"):
        from_data({"a": [1, 2, 3, 4], "b": [1, 1, 1, 1]}, ["a", "b"])


def test_iman_conover_with_a_tiny_sample_does_not_fail():
    # with n = 3 two columns can draw the same permutation, so the scores' own
    # correlation is singular and cannot be decorrelated
    from kerteriz.sampling import dependence_sample

    c = Correlation(("a", "b"), np.array([[1.0, 0.5], [0.5, 1.0]]))
    for seed in range(50):
        out = dependence_sample(c, 3, np.random.default_rng(seed))
        assert np.isfinite(out).all()
