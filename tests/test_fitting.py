import numpy as np
import pandas as pd
import pytest

from kerteriz import (
    PERT,
    Bernoulli,
    Beta,
    Exponential,
    FitResult,
    Gamma,
    LogNormal,
    Normal,
    Poisson,
    Triangular,
    Uniform,
    Weibull,
    fit,
    fit_percentiles,
)
from kerteriz.fitting import CONTINUOUS_FAMILIES


def draw(dist, n=5000, seed=1):
    return np.asarray(dist.ppf(np.random.default_rng(seed).random(n)), dtype=float)


# -- parameter recovery ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "dist", "rel"),
    [
        ("normal", Normal(10, 2), 0.03),
        ("lognormal", LogNormal(1, 0.5), 0.03),
        ("uniform", Uniform(2, 8), 0.01),
        ("triangular", Triangular(1, 3, 8), 0.05),
        ("beta", Beta(2, 5, 10, 20), 0.1),
        ("gamma", Gamma(3, 2), 0.05),
        ("exponential", Exponential(4), 0.03),
        ("weibull", Weibull(1.5, 2), 0.03),
        ("poisson", Poisson(3.5), 0.03),
        ("bernoulli", Bernoulli(0.3), 0.05),
    ],
)
def test_recovers_known_parameters(family, dist, rel):
    result = fit(draw(dist), candidates=[family])
    assert result.best_name == family
    assert type(result.best) is type(dist)
    for key, value in dist.params.items():
        assert result.best.params[key] == pytest.approx(value, rel=rel, abs=0.02), key
    row = result.table.loc[family]
    assert row["rank"] == 1 and row["skipped"] is None


def test_table_values_match_definitions():
    x = draw(Gamma(3, 2), n=800)
    result = fit(x, candidates=["gamma", "normal"])
    from scipy import stats

    g = result.best.params
    ll = float(np.sum(stats.gamma.logpdf(x, g["shape"], scale=g["scale"])))
    row = result.table.loc["gamma"]
    assert row["k"] == 2
    assert row["log_likelihood"] == pytest.approx(ll)
    assert row["aic"] == pytest.approx(2 * 2 - 2 * ll)
    assert row["bic"] == pytest.approx(2 * np.log(x.size) - 2 * ll)
    ks = stats.kstest(x, stats.gamma(g["shape"], scale=g["scale"]).cdf)
    assert row["ks"] == pytest.approx(ks.statistic)
    assert row["p_value"] == pytest.approx(ks.pvalue)
    assert row["test"] == "ks"
    assert row["parameters"] == g


# -- ranking ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("family", "dist"),
    [("lognormal", LogNormal(1, 0.6)), ("normal", Normal(50, 5)), ("uniform", Uniform(2, 8))],
)
def test_clear_samples_rank_their_own_family_first(family, dist):
    result = fit(draw(dist, n=2000, seed=3), criterion="bic")
    assert result.best_name == family
    assert list(result.table.index[: len(CONTINUOUS_FAMILIES)]).count(family) == 1


def test_lognormal_wins_on_aic_too():
    assert fit(draw(LogNormal(1, 0.6), n=2000, seed=4)).best_name == "lognormal"


@pytest.mark.parametrize("criterion", ["aic", "bic", "ks"])
def test_each_criterion_orders_by_its_own_column(criterion):
    result = fit(draw(Gamma(2, 3), n=1000, seed=2), criterion=criterion)
    assert result.criterion == criterion
    fitted = result.table[result.table["skipped"].isna()]
    assert fitted[criterion].is_monotonic_increasing
    assert fitted["rank"].tolist() == list(range(1, len(fitted) + 1))
    assert result.best_name == fitted.index[0]


def test_default_candidates_are_continuous():
    result = fit(draw(Normal(5, 1), n=300) + 10)
    assert set(result.table.index) == set(CONTINUOUS_FAMILIES)


def test_non_positive_values_skip_families_with_reasons():
    x = draw(Normal(0, 1), n=500)
    result = fit(x)
    skipped = result.table[result.table["skipped"].notna()]
    assert set(skipped.index) == {"lognormal", "gamma", "exponential", "weibull"}
    assert list(result.table.index[-4:]) == list(skipped.index)  # listed last
    for reason in skipped["skipped"]:
        assert "needs values > 0" in reason
    assert skipped["rank"].isna().all()
    assert skipped["aic"].isna().all()
    with pytest.raises(KeyError, match="skipped: needs values > 0"):
        result.distribution("gamma")


def test_failed_fit_is_recorded_not_raised(monkeypatch):
    from kerteriz import fitting

    family = fitting._FAMILIES["weibull"]

    def broken(x):
        raise RuntimeError("did not converge")

    monkeypatch.setitem(fitting._FAMILIES, "weibull", family.__class__(
        family.name, family.k, family.discrete, family.check, broken))  # fmt: skip
    result = fit(draw(Gamma(2, 2), n=300))
    assert result.table.loc["weibull", "skipped"] == "fit failed: did not converge"
    assert result.best_name != "weibull"


def test_integer_data_uses_discrete_candidates():
    counts = draw(Poisson(3), n=1000)
    result = fit(counts)
    assert list(result.table.index)[0] == "poisson"
    assert set(result.table.index) == {"poisson", "negative_binomial"}
    assert result.best.params["rate"] == pytest.approx(np.mean(counts))
    row = result.table.loc["poisson"]
    assert row["test"] == "chi2"
    assert 0 <= row["p_value"] <= 1 and row["statistic"] >= 0

    flags = draw(Bernoulli(0.4), n=1000)
    result = fit(flags)
    assert set(result.table.index) == {"poisson", "negative_binomial", "bernoulli"}
    assert result.best_name == "bernoulli"
    assert result.best.params["p"] == pytest.approx(np.mean(flags))


def test_integer_data_with_explicit_continuous_candidates():
    counts = draw(Poisson(20), n=1000)
    result = fit(counts, candidates=["normal", "poisson", "bernoulli"])
    assert result.table.loc["bernoulli", "skipped"] == "needs values that are all 0 or 1"
    assert set(result.table.index[:2]) == {"normal", "poisson"}


def test_discrete_candidates_skip_non_integer_data():
    result = fit(draw(Normal(5, 1), n=100), candidates=["normal", "poisson"])
    assert result.table.loc["poisson", "skipped"] == "needs integer values"


def test_no_family_fits_raises():
    with pytest.raises(ValueError, match="no candidate family could be fitted.*gamma: needs"):
        fit([-1.0, 2, 3, 4, 5], candidates=["gamma"])


# -- result access ---------------------------------------------------------------------------


def test_distribution_and_qq():
    x = draw(LogNormal(1, 0.5), n=400)
    result = fit(x)
    assert isinstance(result, FitResult)
    assert result.distribution("normal") == Normal(*fit(x, ["normal"]).best.params.values())
    qq = result.qq("lognormal")
    assert qq.theoretical.shape == qq.sample.shape == (400,)
    assert np.all(np.diff(qq.theoretical) > 0)
    assert np.all(np.diff(qq.sample) >= 0)
    np.testing.assert_array_equal(qq.sample, np.sort(x))
    expected = result.best.ppf((np.arange(1, 401) - 0.5) / 400)
    np.testing.assert_allclose(result.qq().theoretical, expected)
    with pytest.raises(KeyError, match="not a candidate"):
        result.qq("poisson")
    assert "lognormal" in repr(result)


# -- errors -----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "kwargs", "match"),
    [
        ([1.0, 2, 3, 4], {}, "at least 5 values, got 4"),
        ([1.0, 2, np.nan, 4, 5, 6], {}, "non-finite value.*position 2"),
        ([1.0, 2, np.inf, 4, 5, 6], {}, "non-finite"),
        ([3.0] * 10, {}, "zero variance"),
        (["a", "b"], {}, "must be numbers"),
        ([1.0, 2, 3, 4, 5.5], {"candidates": ["normal", "gauss"]}, "unknown candidate.*'gauss'"),
        ([1.0, 2, 3, 4, 5.5], {"candidates": []}, "must not be empty"),
        ([1.0, 2, 3, 4, 5.5], {"criterion": "r2"}, "criterion must be one of"),
    ],
)
def test_fit_errors(values, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fit(values, **kwargs)


def test_fit_accepts_series_and_single_candidate_name():
    result = fit(pd.Series(draw(Normal(5, 1), n=50)), candidates="normal")
    assert list(result.table.index) == ["normal"]


# -- fitting from percentiles -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dist", "kwargs"),
    [
        (Normal(100, 15), {}),
        (LogNormal(4.6, 0.3), {}),
        (Triangular(80, 100, 150), {}),
        (PERT(80, 100, 150), {}),
        (Gamma(3, 2), {}),
        (Weibull(1.5, 2), {}),
        (Weibull(0.6, 10), {}),
        (Beta(2, 5, 10, 20), {"low": 10, "high": 20}),
    ],
)
@pytest.mark.parametrize("percentiles", [(10, 50, 90), (5, 25, 50, 75, 95)])
def test_fit_percentiles_recovers_distribution(dist, kwargs, percentiles):
    points = {q: float(dist.ppf(q / 100)) for q in percentiles}
    got = fit_percentiles(points, dist.type_name, **kwargs)
    assert type(got) is type(dist)
    for key, value in dist.params.items():
        assert got.params[key] == pytest.approx(value, rel=1e-4, abs=1e-6), key


def test_fit_percentiles_two_points_for_two_parameters():
    d = LogNormal(2, 0.4)
    got = fit_percentiles({10: float(d.ppf(0.1)), 90: float(d.ppf(0.9))}, "lognormal")
    assert got.params == pytest.approx(d.params)


def test_fit_percentiles_least_squares_compromise_within_tolerance():
    d = Normal(100, 15)
    points = {q: float(d.ppf(q / 100)) for q in (10, 50, 90)}
    points[50] += 0.3  # a small inconsistency
    got = fit_percentiles(points, "normal")
    assert got.params["mean"] == pytest.approx(100.1, abs=0.05)


@pytest.mark.parametrize(
    ("points", "kind", "kwargs", "match"),
    [
        ({10: 80, 50: 100}, "triangular", {}, "needs at least 3 points, got 2"),
        ({50: 100}, "normal", {}, "needs at least 2 points, got 1"),
        ({0: 80, 50: 100, 90: 150}, "normal", {}, "strictly between 0 and 100, got 0"),
        ({10: 80, 50: 100, 100: 150}, "normal", {}, "strictly between 0 and 100, got 100"),
        ({10: 80, 50: 70, 90: 150}, "normal", {}, "must increase with the percentile"),
        ({10: 80, 50: 80, 90: 150}, "normal", {}, "must increase with the percentile"),
        ({10: 80, 50: 100, 90: 150}, "cauchy", {}, "type must be one of"),
        ({10: 0.2, 90: 0.8}, "beta", {}, "needs both 'low' and 'high'"),
        ({10: 0.2, 90: 0.8}, "beta", {"low": 1, "high": 0}, "low < high"),
        ({10: 0.2, 90: 1.8}, "beta", {"low": 0, "high": 1}, "strictly between low"),
        ({10: 80, 90: 150}, "normal", {"low": 0}, "apply to beta only"),
        ({10: -5, 90: 150}, "gamma", {}, "needs values > 0"),
        ({10: "a", 90: 150}, "normal", {}, "must be numbers"),
        ({}, "normal", {}, "non-empty"),
    ],
)
def test_fit_percentiles_errors(points, kind, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fit_percentiles(points, kind, **kwargs)


def test_fit_percentiles_reports_achieved_percentiles_when_it_cannot_match():
    with pytest.raises(ValueError) as info:
        fit_percentiles({10: 80, 50: 100, 90: 300}, "normal")
    message = str(info.value)
    assert "cannot match the points" in message
    assert "p10: wanted 80, got" in message
    assert "p90: wanted 300, got" in message


def test_degenerate_beta_fit_is_skipped():
    # many values at the minimum: beta would put its bound there with a < 1 and an infinite
    # density, so its likelihood is unbounded and it must not win
    x = np.concatenate([np.zeros(12), draw(Exponential(4), n=40, seed=6)]) + 0.5
    result = fit(x)
    assert result.table.loc["beta", "skipped"].startswith("fit failed: degenerate")
    assert result.best_name != "beta"
    assert np.isfinite(result.table["aic"].iloc[0])
