import json
import math

import numpy as np
import pytest
from scipy import stats

from kerteriz import NegativeBinomial, Poisson, fit, from_dict, sample


def draw(dist, n=5000, seed=1):
    return np.asarray(dist.ppf(np.random.default_rng(seed).random(n)), dtype=float)


@pytest.mark.parametrize(("mean", "dispersion"), [(2.5, 1.2), (10.0, 0.5), (0.3, 4.0)])
def test_mean_and_std_match_formulas(mean, dispersion):
    d = NegativeBinomial(mean, dispersion)
    assert d.mean() == pytest.approx(mean)
    assert d.std() == pytest.approx(math.sqrt(mean + mean**2 / dispersion))
    assert d.discrete


def test_matches_scipy_parameterisation():
    d = NegativeBinomial(4.0, 2.0)
    ref = stats.nbinom(2.0, 2.0 / 6.0)
    k = np.arange(0, 30)
    np.testing.assert_allclose(d.cdf(k), ref.cdf(k))
    u = np.linspace(0.01, 0.99, 50)
    np.testing.assert_array_equal(d.ppf(u), ref.ppf(u))
    assert d.ppf(0.0) == 0  # clamped to the support


def test_samples_are_non_negative_integers():
    x = sample({"n": NegativeBinomial(3, 0.8)}, 2000, seed=3)["n"]
    assert np.all(x >= 0) and np.all(x == np.round(x))


def test_dict_round_trip():
    d = NegativeBinomial(2.5, 1.5)
    assert d.to_dict() == {"type": "negative_binomial", "mean": 2.5, "dispersion": 1.5}
    assert from_dict(json.loads(json.dumps(d.to_dict()))) == d
    assert repr(d) == "NegativeBinomial(mean=2.5, dispersion=1.5)"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"mean": 0, "dispersion": 1}, "mean must be > 0"),
        ({"mean": 2, "dispersion": -1}, "dispersion must be > 0"),
        ({"mean": float("nan"), "dispersion": 1}, "mean must be finite"),
    ],
)
def test_invalid_parameters(kwargs, match):
    with pytest.raises(ValueError, match=match):
        NegativeBinomial(**kwargs)


def test_fit_recovers_parameters():
    truth = NegativeBinomial(6.0, 1.5)
    x = draw(truth, n=5000, seed=11)
    result = fit(x, candidates=["negative_binomial"])
    got = result.best.params
    assert result.best_name == "negative_binomial"
    assert got["mean"] == pytest.approx(np.mean(x))  # maximum likelihood mean
    assert got["mean"] == pytest.approx(6.0, rel=0.05)
    assert got["dispersion"] == pytest.approx(1.5, rel=0.1)
    row = result.table.loc["negative_binomial"]
    assert row["k"] == 2 and row["test"] == "chi2" and row["skipped"] is None


def test_fit_is_the_likelihood_maximum():
    x = draw(NegativeBinomial(3.0, 2.0), n=800, seed=4)
    best = fit(x, candidates=["negative_binomial"]).best.params

    def ll(mean, r):
        return np.sum(stats.nbinom.logpmf(x, r, r / (r + mean)))

    top = ll(best["mean"], best["dispersion"])
    for dm, dr in [(0.02, 0), (-0.02, 0), (0, 0.05), (0, -0.05)]:
        assert top >= ll(best["mean"] + dm, best["dispersion"] + dr)


def test_skipped_on_underdispersed_data():
    x = np.array([2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3], dtype=float)  # variance < mean
    result = fit(x)
    reason = result.table.loc["negative_binomial", "skipped"]
    assert reason.startswith("needs a sample variance larger than the mean")
    assert "mean is 2.5" in reason
    assert result.best_name == "poisson"
    with pytest.raises(KeyError, match="skipped: needs a sample variance"):
        result.distribution("negative_binomial")


def test_skipped_on_non_integer_data():
    result = fit([0.5, 1, 2, 3, 7, 9], candidates=["normal", "negative_binomial"])
    assert result.table.loc["negative_binomial", "skipped"] == "needs integer values"


@pytest.mark.parametrize("criterion", ["aic", "bic"])
def test_overdispersed_counts_rank_above_poisson(criterion):
    x = draw(NegativeBinomial(4.0, 1.0), n=2000, seed=7)
    result = fit(x, criterion=criterion)
    assert list(result.table.index[:2]) == ["negative_binomial", "poisson"]
    nb, po = result.table.loc["negative_binomial"], result.table.loc["poisson"]
    assert nb[criterion] < po[criterion]


def test_poisson_counts_keep_poisson_first_by_bic():
    x = draw(Poisson(4.0), n=2000, seed=9)
    assert fit(x, criterion="bic").best_name == "poisson"
