import json
import math

import numpy as np
import pytest

from kerteriz import LogNormal, Metalog, Normal, fit, fit_percentiles, from_dict, sample

LN9 = math.log(9.0)
LN3 = math.log(3.0)


def draw(dist, n=5000, seed=1):
    return np.asarray(dist.ppf(np.random.default_rng(seed).random(n)), dtype=float)


# -- distribution ------------------------------------------------------------------------------


def test_three_term_ppf_against_hand_computed_values():
    # M(y) = 10 + 2 L + 1 (y - 0.5) L with L = ln(y / (1 - y))
    d = Metalog([10, 2, 1])
    assert d.ppf(0.5) == pytest.approx(10.0)
    assert d.ppf(0.9) == pytest.approx(10 + 2 * LN9 + 0.4 * LN9)  # 15.27334
    assert d.ppf(0.1) == pytest.approx(10 - 2 * LN9 + 0.4 * LN9)  # 6.48444
    assert d.ppf(0.75) == pytest.approx(10 + 2 * LN3 + 0.25 * LN3)  # 12.47188
    assert d.ppf(0.9) == pytest.approx(15.273339, abs=1e-6)
    np.testing.assert_allclose(d.ppf([0.1, 0.5, 0.9]), [6.484441, 10.0, 15.273339], atol=1e-6)
    assert d.ppf(0.0) == -np.inf and d.ppf(1.0) == np.inf


def test_five_term_ppf_against_hand_computed_value():
    # y = 0.8: L = ln 4, y - 0.5 = 0.3
    d = Metalog([1, 0.5, 0.2, 0.4, 0.3])
    want = 1 + 0.5 * math.log(4) + 0.2 * 0.3 * math.log(4) + 0.4 * 0.3 + 0.3 * 0.09
    assert d.ppf(0.8) == pytest.approx(want)


def test_bounded_forms_against_hand_computed_values():
    m = 1 + 0.5 * LN9  # M(0.9) for coefficients [1, 0.5]
    assert Metalog([1, 0.5], lower=2).ppf(0.9) == pytest.approx(2 + math.exp(m))
    assert Metalog([1, 0.5], upper=2).ppf(0.9) == pytest.approx(2 - math.exp(-m))
    both = Metalog([1, 0.5], lower=2, upper=7).ppf(0.9)
    assert both == pytest.approx((2 + 7 * math.exp(m)) / (1 + math.exp(m)))


CASES = [
    Metalog([10, 2, 1]),
    Metalog([0, 1, 0.3, 0.2, 0.1]),
    Metalog([4.6, 0.14, 0.1], lower=0),
    Metalog([0, 1, 0.3, 0.2], lower=-5, upper=5),
    Metalog([1, 0.2], upper=5),
]


@pytest.mark.parametrize("d", CASES, ids=repr)
def test_cdf_inverts_ppf(d):
    u = np.random.default_rng(2).random(5000)
    np.testing.assert_allclose(d.cdf(d.ppf(u)), u, atol=1e-10)
    assert d.cdf(float(d.ppf(0.3))) == pytest.approx(0.3, abs=1e-12)
    x = np.linspace(float(d.ppf(0.01)), float(d.ppf(0.99)), 50)
    np.testing.assert_allclose(d.ppf(d.cdf(x)), x, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("d", CASES, ids=repr)
def test_mean_and_std_against_a_large_sample(d):
    x = draw(d, n=400_000, seed=5)
    assert d.mean() == pytest.approx(x.mean(), abs=4 * x.std() / math.sqrt(x.size))
    assert d.std() == pytest.approx(x.std(), rel=0.01)


@pytest.mark.parametrize("d", CASES, ids=repr)
def test_density_integrates_to_one(d):
    from scipy import integrate

    lo, hi = float(d.ppf(1e-9)), float(d.ppf(1 - 1e-9))
    total, _ = integrate.quad(lambda t: float(d.pdf(t)), lo, hi, limit=400)
    assert total == pytest.approx(1.0, abs=1e-5)


def test_heavy_exponential_tails_give_infinite_moments():
    assert Metalog([0, 1.2], lower=0).mean() == math.inf
    assert Metalog([0, 0.6], lower=0).std() == math.inf
    assert math.isfinite(Metalog([0, 0.6], lower=0).mean())
    assert Metalog([0, 1.5], upper=0).mean() == -math.inf


@pytest.mark.parametrize(
    ("d", "lo", "hi"),
    [
        (Metalog([4.6, 0.14, 0.1], lower=0), 0, np.inf),
        (Metalog([0, 1, 0.3, 0.2], lower=-5, upper=5), -5, 5),
        (Metalog([1, 0.2], upper=5), -np.inf, 5),
    ],
)
def test_bounded_forms_stay_inside_the_bounds(d, lo, hi):
    x = sample({"x": d}, 50_000, method="mc", seed=1)["x"]
    assert np.all(x >= lo) and np.all(x <= hi)
    assert d.ppf(0.0) == lo and d.ppf(1.0) == hi
    edge = [lo - 1, lo] if math.isfinite(lo) else [hi, hi + 1]
    want = [0.0, 0.0] if math.isfinite(lo) else [1.0, 1.0]
    np.testing.assert_array_equal(d.cdf(edge), want)
    if math.isfinite(lo):
        assert d.logpdf(lo - 1) == -np.inf


@pytest.mark.parametrize(
    ("coefficients", "kwargs"),
    [
        ([0, -1], {}),  # decreasing everywhere
        ([0, 0], {}),  # flat
        ([100, -212.4, 17.07, 1254.5], {}),  # falls in the middle
        ([0, 1, 3], {"lower": 0}),  # a3 > 2 a2: falls in the lower tail
    ],
)
def test_infeasible_coefficients_raise(coefficients, kwargs):
    with pytest.raises(
        ValueError, match="infeasible metalog coefficients.*not strictly increasing"
    ):
        Metalog(coefficients, **kwargs)


@pytest.mark.parametrize(
    ("args", "kwargs", "match"),
    [
        (([1],), {}, "2 to 5 coefficients, got 1"),
        (([1, 1, 0, 0, 0, 0],), {}, "2 to 5 coefficients, got 6"),
        (("12",), {}, "list of numbers"),
        (([1, float("inf")],), {}, "coefficients must be finite"),
        (([0, 1],), {"lower": 3, "upper": 3}, "lower must be < upper"),
    ],
)
def test_invalid_parameters(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        Metalog(*args, **kwargs)


def test_truncation_is_not_supported():
    d = Metalog([0, 1], lower=0)
    assert not d.truncated  # lower and upper are bounds of the metalog itself
    with pytest.raises(ValueError, match="invalid parameters for 'metalog'"):
        from_dict({"type": "metalog", "coefficients": [0, 1], "truncate": [0, 1]})


@pytest.mark.parametrize("d", CASES, ids=repr)
def test_dict_round_trip(d):
    back = from_dict(json.loads(json.dumps(d.to_dict())))
    assert back == d
    assert back.to_dict()["type"] == "metalog"
    np.testing.assert_array_equal(back.ppf([0.2, 0.7]), d.ppf([0.2, 0.7]))


def test_dict_form_lists_bounds_only_when_set():
    assert Metalog([1, 2]).to_dict() == {"type": "metalog", "coefficients": [1.0, 2.0]}
    assert Metalog([1, 2], upper=5).to_dict() == {
        "type": "metalog",
        "coefficients": [1.0, 2.0],
        "upper": 5.0,
    }


# -- fitting from percentiles --------------------------------------------------------------------


@pytest.mark.parametrize(
    "points",
    [
        {10: 80, 50: 100, 90: 150},
        {10: 80, 50: 100, 75: 120, 90: 150},
        {5: 70, 25: 88, 50: 100, 75: 120, 95: 170},
    ],
)
@pytest.mark.parametrize("bounds", [{}, {"lower": 0}, {"lower": 0, "upper": 400}])
def test_fit_percentiles_reproduces_the_points(points, bounds):
    d = fit_percentiles(points, "metalog", **bounds)
    assert isinstance(d, Metalog)
    assert d.terms == len(points)
    assert d.lower == bounds.get("lower") and d.upper == bounds.get("upper")
    p = np.array(list(points)) / 100
    np.testing.assert_allclose(d.ppf(p), list(points.values()), rtol=1e-9)


@pytest.mark.parametrize("bounds", [{}, {"lower": 0}])
def test_the_skewed_estimate_works_with_metalog(bounds):
    points = {10: 80, 50: 100, 90: 150}
    with pytest.raises(ValueError, match="try type 'metalog'"):
        fit_percentiles(points, "lognormal")
    d = fit_percentiles(points, "metalog", **bounds)
    np.testing.assert_allclose(d.ppf([0.1, 0.5, 0.9]), [80, 100, 150], rtol=1e-9)
    assert 100 < d.mean() < 115 and d.std() > 0
    if bounds:
        assert d.ppf(0.0) == 0.0


def test_two_points_give_two_terms_and_more_than_five_are_least_squares():
    two = fit_percentiles({25: 90, 75: 110}, "metalog")
    assert two.terms == 2
    assert two.ppf(0.5) == pytest.approx(100.0)
    truth = Normal(100, 10)
    points = {q: float(truth.ppf(q / 100)) for q in (5, 10, 25, 50, 75, 90, 95)}
    seven = fit_percentiles(points, "metalog")
    assert seven.terms == 5
    with pytest.raises(ValueError, match="5 term least squares fit misses a point"):
        fit_percentiles(points, "metalog", tolerance=1e-6)


def test_infeasible_points_raise():
    with pytest.raises(ValueError, match="4 term metalog through these points is infeasible"):
        fit_percentiles({10: 80, 50: 100, 60: 140, 90: 150}, "metalog")


@pytest.mark.parametrize(
    ("points", "kwargs", "match"),
    [
        ({50: 100}, {}, "at least 2 points, got 1"),
        ({10: 80, 90: 150}, {"lower": 90}, r"strictly inside its bounds \(lower=90\)"),
        ({10: 80, 90: 150}, {"upper": 150}, r"strictly inside its bounds \(upper=150\)"),
        ({10: 80, 90: 150}, {"lower": 5, "upper": 1}, "lower < upper"),
        ({10: 80, 90: 150}, {"low": 0, "high": 200}, "not 'low' and 'high'"),
        ({10: 80, 90: 150}, {"tolerance": 0}, "tolerance must be > 0"),
    ],
)
def test_fit_percentiles_metalog_errors(points, kwargs, match):
    with pytest.raises(ValueError, match=match):
        fit_percentiles(points, "metalog", **kwargs)


def test_lower_and_upper_apply_to_metalog_only():
    with pytest.raises(ValueError, match="apply to metalog only"):
        fit_percentiles({10: 80, 90: 150}, "normal", lower=0)


# -- fitting to data ---------------------------------------------------------------------------


def test_metalog_is_not_a_default_candidate():
    assert "metalog" not in fit(draw(Normal(5, 1), n=200)).table.index


def test_fit_to_lognormal_data_gives_percentiles_close_to_the_truth():
    truth = LogNormal(3, 0.3)
    x = draw(truth, n=5000, seed=12)
    result = fit(x, candidates=["normal", "lognormal", "metalog"])
    d = result.distribution("metalog")
    assert isinstance(d, Metalog) and d.terms == 4 and d.lower is None and d.upper is None
    q = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    np.testing.assert_allclose(d.ppf(q), truth.ppf(q), rtol=0.03)
    assert result.best_name == "lognormal"  # the true family still wins


def test_metalog_row_has_the_same_columns():
    x = draw(LogNormal(3, 0.3), n=1000, seed=3)
    result = fit(x, candidates=["lognormal", "metalog"])
    row = result.table.loc["metalog"]
    assert row["k"] == 4 and row["test"] == "ks" and row["skipped"] is None
    d = result.distribution("metalog")
    assert row["parameters"] == d.params
    ll = float(np.sum(d.logpdf(x)))
    assert row["log_likelihood"] == pytest.approx(ll)
    assert row["aic"] == pytest.approx(2 * 4 - 2 * ll)
    assert row["bic"] == pytest.approx(4 * math.log(x.size) - 2 * ll)
    assert result.table.loc["metalog"].index.equals(result.table.loc["lognormal"].index)
    assert result.qq("metalog").theoretical.shape == (1000,)


def test_infeasible_metalog_fit_is_skipped_not_raised():
    # two tight clusters far apart: a 4 term metalog cannot follow the gap
    x = np.concatenate([np.full(50, 0.0), np.full(50, 100.0)]) + draw(Normal(0, 0.01), n=100)
    result = fit(x, candidates=["normal", "metalog"])
    reason = result.table.loc["metalog", "skipped"]
    assert reason.startswith("fit failed: infeasible metalog coefficients")
    assert result.best_name == "normal"


def test_metalog_least_squares_rejects_non_finite_coefficients(monkeypatch):
    # NumPy in Pyodide can return NaN where native NumPy raises LinAlgError; the Metalog
    # coefficient check turns that into the usual infeasible fit error
    from kerteriz.fitting import _metalog_least_squares

    def nan_lstsq(a, b, rcond=None):
        return np.full(np.shape(a)[1], np.nan), None, 0, None

    monkeypatch.setattr(np.linalg, "lstsq", nan_lstsq)
    p = np.array([0.1, 0.5, 0.9])
    with pytest.raises(ValueError):
        _metalog_least_squares(p, np.array([1.0, 2.0, 4.0]), 3, None, None)
