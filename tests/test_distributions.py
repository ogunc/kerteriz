import json
import math

import numpy as np
import pytest
from scipy import stats

from kerteriz import (
    PERT,
    Bernoulli,
    Beta,
    Binomial,
    Discrete,
    Distribution,
    Empirical,
    Exponential,
    Gamma,
    LogNormal,
    Normal,
    Poisson,
    Triangular,
    Uniform,
    Weibull,
    from_dict,
    sample,
)


def _pert_moments(low, mode, high, shape=4.0):
    width = high - low
    a = 1 + shape * (mode - low) / width
    b = 1 + shape * (high - mode) / width
    mean = low + width * a / (a + b)
    var = width**2 * a * b / ((a + b) ** 2 * (a + b + 1))
    return mean, math.sqrt(var)


def _weibull_moments(k, lam):
    g1 = math.gamma(1 + 1 / k)
    g2 = math.gamma(1 + 2 / k)
    return lam * g1, lam * math.sqrt(g2 - g1**2)


def _triangular_std(a, c, b):
    return math.sqrt((a * a + b * b + c * c - a * b - a * c - b * c) / 18)


_LN_MU, _LN_SIGMA = 0.5, 0.4

# (distribution, analytical mean, analytical std)
CASES = [
    (Normal(10, 2), 10.0, 2.0),
    (
        LogNormal(_LN_MU, _LN_SIGMA),
        math.exp(_LN_MU + _LN_SIGMA**2 / 2),
        math.sqrt((math.exp(_LN_SIGMA**2) - 1) * math.exp(2 * _LN_MU + _LN_SIGMA**2)),
    ),
    (LogNormal.from_mean_std(100, 20), 100.0, 20.0),
    (Uniform(2, 8), 5.0, 6 / math.sqrt(12)),
    (Triangular(1, 3, 8), 4.0, _triangular_std(1, 3, 8)),
    (PERT(1, 3, 8), *_pert_moments(1, 3, 8)),
    (PERT(0, 2, 10, shape=6), *_pert_moments(0, 2, 10, 6)),
    (Beta(2, 5, low=10, high=20), 10 + 10 * 2 / 7, 10 * math.sqrt(2 * 5 / (49 * 8))),
    (Gamma(3, 2), 6.0, math.sqrt(3) * 2),
    (Exponential(4), 4.0, 4.0),
    (Weibull(1.5, 2), *_weibull_moments(1.5, 2)),
    (Discrete([5, 1, 2], [0.3, 0.2, 0.5]), 2.7, math.sqrt(9.7 - 2.7**2)),
    (Bernoulli(0.3), 0.3, math.sqrt(0.3 * 0.7)),
    (Binomial(10, 0.4), 4.0, math.sqrt(10 * 0.4 * 0.6)),
    (Poisson(3.5), 3.5, math.sqrt(3.5)),
    (Empirical([3, 1, 2, 2, 5]), 2.6, math.sqrt(np.var([3, 1, 2, 2, 5]))),
]

IDS = [repr(case[0]) for case in CASES]
DISTS = [case[0] for case in CASES]

TRUNCATED = [
    Normal(0, 1, lower=-0.5, upper=1.5),
    Normal(100, 15, lower=90),
    LogNormal(0, 1, upper=3),
    Gamma(2, 1, lower=1, upper=4),
    Triangular(0, 5, 10, lower=2),
    Exponential(4, upper=6),
]

U = np.linspace(0.005, 0.995, 41)


@pytest.mark.parametrize(("dist", "mean", "std"), CASES, ids=IDS)
def test_mean_and_std_match_analytical(dist, mean, std):
    assert dist.mean() == pytest.approx(mean, rel=1e-9, abs=1e-12)
    assert dist.std() == pytest.approx(std, rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("dist", DISTS + TRUNCATED, ids=repr)
def test_ppf_cdf_round_trip(dist):
    x = dist.ppf(U)
    assert x.shape == U.shape
    np.testing.assert_allclose(dist.ppf(dist.cdf(x)), x, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("dist", DISTS + TRUNCATED, ids=repr)
def test_cdf_is_vectorized_and_monotone(dist):
    x = dist.ppf(U)
    f = dist.cdf(x)
    assert f.shape == U.shape
    assert np.all(np.diff(f) >= 0)
    assert np.all((f >= 0) & (f <= 1))


@pytest.mark.parametrize("dist", DISTS + TRUNCATED, ids=repr)
def test_dict_round_trip(dist):
    d = dist.to_dict()
    assert isinstance(d["type"], str)
    rebuilt = from_dict(json.loads(json.dumps(d)))
    assert type(rebuilt) is type(dist)
    assert rebuilt == dist
    assert rebuilt.to_dict() == d
    np.testing.assert_array_equal(rebuilt.ppf(U), dist.ppf(U))


def test_pert_mean_formula():
    for low, mode, high in [(1, 3, 8), (0, 0, 10), (-5, 4, 6), (2, 7, 7)]:
        assert PERT(low, mode, high).mean() == pytest.approx((low + 4 * mode + high) / 6)


def test_lognormal_from_mean_std_parameters():
    d = LogNormal.from_mean_std(50, 10)
    assert d.params["sigma"] == pytest.approx(math.sqrt(math.log(1 + 0.04)))
    assert np.median(d.ppf(np.array([0.5]))) == pytest.approx(math.exp(d.params["mu"]))


def test_discrete_ppf_returns_values():
    d = Discrete(["10", 20, 30.5], [0.25, 0.25, 0.5])
    assert set(np.unique(d.ppf(U))) == {10.0, 20.0, 30.5}
    assert d.ppf(0.0) == 10.0
    assert d.ppf(1.0) == 30.5
    assert d.ppf(0.25) == 10.0
    assert d.ppf(0.26) == 20.0


def test_empirical_quantiles_and_cdf():
    d = Empirical([3, 1, 2, 2, 5])
    np.testing.assert_array_equal(
        d.ppf(np.array([0.0, 0.2, 0.21, 0.6, 0.61, 1.0])), [1, 1, 2, 2, 3, 5]
    )
    np.testing.assert_allclose(d.cdf(np.array([0.5, 1, 2, 4, 5, 9])), [0, 0.2, 0.6, 0.8, 1, 1])
    assert d.cdf(2) == pytest.approx(0.6)
    np.testing.assert_array_equal(d.values, [3, 1, 2, 2, 5])
    assert d.to_dict() == {"type": "empirical", "values": [3.0, 1.0, 2.0, 2.0, 5.0]}


def test_empirical_samples_are_observed_values():
    data = [0.5, 1.5, 4.0, 4.0, 9.25]
    x = sample({"d": Empirical(data)}, 1000, seed=3)["d"]
    assert set(np.unique(x)) <= set(data)


@pytest.mark.parametrize(
    "values", [[], [1.0, float("nan")], [float("inf")], ["a", "b"], [[1, 2], [3]]]
)
def test_empirical_invalid_values(values):
    with pytest.raises(ValueError):
        Empirical(values)


def test_empirical_non_finite_message():
    with pytest.raises(ValueError, match="non-finite.*position 1"):
        Empirical([1.0, float("nan"), 2.0])


def test_discrete_ppf_at_zero_stays_in_support():
    assert Bernoulli(0.5).ppf(0.0) == 0.0
    assert Binomial(5, 0.5).ppf(0.0) == 0.0
    assert Poisson(2).ppf(0.0) == 0.0


@pytest.mark.parametrize("dist", TRUNCATED, ids=repr)
def test_truncated_samples_inside_bounds(dist):
    for method in ("mc", "lhs"):
        x = sample({"x": dist}, 5000, method=method, seed=7)["x"]
        lo = -np.inf if dist.lower is None else dist.lower
        hi = np.inf if dist.upper is None else dist.upper
        assert np.all(x >= lo)
        assert np.all(x <= hi)
    assert dist.ppf(0.0) >= (-np.inf if dist.lower is None else dist.lower)
    assert dist.ppf(1.0) <= (np.inf if dist.upper is None else dist.upper)


def test_truncated_normal_moments_match_scipy():
    d = Normal(0, 1, lower=-0.5, upper=1.5)
    ref = stats.truncnorm(-0.5, 1.5)
    assert d.mean() == pytest.approx(ref.mean(), rel=1e-7)
    assert d.std() == pytest.approx(ref.std(), rel=1e-7)
    np.testing.assert_allclose(d.ppf(U), ref.ppf(U), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(d.cdf(d.ppf(U)), U, rtol=1e-9)


def test_truncated_cdf_outside_bounds():
    d = Normal(0, 1, lower=-1, upper=1)
    np.testing.assert_array_equal(d.cdf(np.array([-5.0, 5.0])), [0.0, 1.0])


def test_untruncated_has_no_bounds_in_dict():
    d = Normal(0, 1).to_dict()
    assert "lower" not in d and "upper" not in d


def test_all_types_are_distributions():
    for dist in DISTS:
        assert isinstance(dist, Distribution)


INVALID = [
    lambda: Normal(0, -1),
    lambda: Normal(0, 0),
    lambda: Normal(float("nan"), 1),
    lambda: Normal(0, 1, lower=2, upper=1),
    lambda: Normal(0, 1, lower=50, upper=60),
    lambda: LogNormal(0, 0),
    lambda: LogNormal.from_mean_std(-1, 1),
    lambda: LogNormal.from_mean_std(1, -1),
    lambda: Uniform(5, 5),
    lambda: Uniform(6, 5),
    lambda: Uniform("a", 5),
    lambda: Triangular(0, 11, 10),
    lambda: Triangular(10, 10, 10),
    lambda: PERT(0, -1, 10),
    lambda: PERT(0, 5, 10, shape=0),
    lambda: Beta(0, 1),
    lambda: Beta(1, 1, low=1, high=0),
    lambda: Gamma(-1, 1),
    lambda: Gamma(1, 0),
    lambda: Exponential(0),
    lambda: Weibull(1, -2),
    lambda: Discrete([1, 2], [0.5, 0.4]),
    lambda: Discrete([1, 2], [0.5]),
    lambda: Discrete([], []),
    lambda: Discrete([1, 1], [0.5, 0.5]),
    lambda: Discrete([1, 2], [1.5, -0.5]),
    lambda: Bernoulli(1.5),
    lambda: Binomial(-1, 0.5),
    lambda: Binomial(2.5, 0.5),
    lambda: Binomial(5, -0.1),
    lambda: Poisson(0),
    lambda: from_dict({"mean": 0, "std": 1}),
    lambda: from_dict({"type": "nope"}),
    lambda: from_dict({"type": "normal", "mean": 0}),
    lambda: from_dict({"type": "normal", "mean": 0, "std": 1, "extra": 2}),
]


@pytest.mark.parametrize("make", INVALID, ids=range(len(INVALID)))
def test_invalid_parameters_raise(make):
    with pytest.raises(ValueError):
        make()


def test_error_messages_are_clear():
    with pytest.raises(ValueError, match="low must be < high"):
        Uniform(3, 1)
    with pytest.raises(ValueError, match="std must be > 0"):
        Normal(0, -1)
    with pytest.raises(ValueError, match="sum to 1"):
        Discrete([1, 2], [0.2, 0.2])
