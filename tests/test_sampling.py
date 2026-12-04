import numpy as np
import pytest

from kerteriz import PERT, Discrete, Normal, Triangular, Uniform, sample, uniforms

INPUTS = {
    "demand": Normal(100, 15),
    "price": Triangular(8, 10, 15),
    "cost": PERT(2, 4, 9),
    "unit": Uniform(0, 1),
}

METHODS = ["mc", "lhs"]


@pytest.mark.parametrize("method", METHODS)
def test_output_shape_and_order(method):
    out = sample(INPUTS, 100, method=method, seed=1)
    assert list(out) == list(INPUTS)
    for x in out.values():
        assert isinstance(x, np.ndarray)
        assert x.shape == (100,)
        assert x.dtype == np.float64


@pytest.mark.parametrize("method", METHODS)
def test_same_seed_is_reproducible(method):
    a = sample(INPUTS, 500, method=method, seed=42)
    b = sample(INPUTS, 500, method=method, seed=42)
    for name in INPUTS:
        np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("method", METHODS)
def test_different_seeds_differ(method):
    a = sample(INPUTS, 500, method=method, seed=1)
    b = sample(INPUTS, 500, method=method, seed=2)
    for name in INPUTS:
        assert not np.array_equal(a[name], b[name])


def test_methods_differ():
    a = sample(INPUTS, 500, method="mc", seed=1)
    b = sample(INPUTS, 500, method="lhs", seed=1)
    assert not np.array_equal(a["demand"], b["demand"])


def test_default_method_is_lhs():
    a = sample(INPUTS, 200, seed=3)
    b = sample(INPUTS, 200, method="lhs", seed=3)
    for name in INPUTS:
        np.testing.assert_array_equal(a[name], b[name])


def test_input_order_sets_columns():
    u = uniforms(50, 2, method="lhs", seed=9)
    out = sample({"b": Uniform(0, 1), "a": Uniform(0, 1)}, 50, method="lhs", seed=9)
    np.testing.assert_allclose(out["b"], u[:, 0])
    np.testing.assert_allclose(out["a"], u[:, 1])


@pytest.mark.parametrize("n", [1, 10, 997])
def test_lhs_stratification(n):
    out = sample(INPUTS, n, method="lhs", seed=123)
    for name, dist in INPUTS.items():
        bins = np.floor(dist.cdf(out[name]) * n).astype(int)
        np.testing.assert_array_equal(np.sort(bins), np.arange(n), err_msg=name)


def test_lhs_uniforms_are_stratified():
    n, d = 250, 5
    u = uniforms(n, d, method="lhs", seed=0)
    assert u.shape == (n, d)
    for j in range(d):
        np.testing.assert_array_equal(np.sort(np.floor(u[:, j] * n)), np.arange(n))


@pytest.mark.parametrize("method", METHODS)
def test_sample_mean_within_tolerance(method):
    n = 20000
    out = sample(INPUTS, n, method=method, seed=2024)
    for name, dist in INPUTS.items():
        se = dist.std() / np.sqrt(n)
        assert abs(out[name].mean() - dist.mean()) < 4 * se, name
        assert out[name].std() == pytest.approx(dist.std(), rel=0.03), name


def test_discrete_sample_frequencies():
    d = Discrete([1, 2, 3], [0.2, 0.5, 0.3])
    x = sample({"d": d}, 20000, method="lhs", seed=5)["d"]
    freq = [np.mean(x == v) for v in (1, 2, 3)]
    np.testing.assert_allclose(freq, [0.2, 0.5, 0.3], atol=1e-3)


def test_generator_seed_is_accepted():
    a = sample(INPUTS, 10, method="mc", seed=np.random.default_rng(7))
    b = sample(INPUTS, 10, method="mc", seed=np.random.default_rng(7))
    np.testing.assert_array_equal(a["demand"], b["demand"])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"inputs": {}, "n": 10},
        {"inputs": {"x": 1.0}, "n": 10},
        {"inputs": INPUTS, "n": 0},
        {"inputs": INPUTS, "n": 2.5},
        {"inputs": INPUTS, "n": True},
        {"inputs": INPUTS, "n": 10, "method": "sobol"},
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        sample(**kwargs)


# -- correlated inputs ---------------------------------------------------------------------


def test_correlation_none_is_the_default():
    a = sample(INPUTS, 300, seed=8)
    b = sample(INPUTS, 300, seed=8, correlation=None)
    for name in INPUTS:
        np.testing.assert_array_equal(a[name], b[name])


@pytest.mark.parametrize("method", METHODS)
def test_correlated_sampling_keeps_marginals_and_other_columns(method):
    from scipy import stats

    from kerteriz import Correlation

    c = Correlation.from_pairs(["demand", "cost"], [("demand", "cost", -0.6)])
    plain = sample(INPUTS, 20_000, method=method, seed=13)
    out = sample(INPUTS, 20_000, method=method, seed=13, correlation=c)
    for name in INPUTS:
        np.testing.assert_array_equal(np.sort(out[name]), np.sort(plain[name]))
    for name in ("price", "unit"):
        np.testing.assert_array_equal(out[name], plain[name])
    assert stats.spearmanr(out["demand"], out["cost"]).statistic == pytest.approx(-0.6, abs=0.02)
