"""Distribution candidates from percentile estimates: candidates_from_percentiles and the
estimate_input command the web app's estimate panel uses."""

import math

import pytest

from kerteriz import (
    PERT,
    Beta,
    Gamma,
    LogNormal,
    Metalog,
    Normal,
    Triangular,
    Weibull,
    candidates_from_percentiles,
    commands,
)
from kerteriz.commands import CommandError
from kerteriz.fitting import CLOSE_TOLERANCE, NOT_OFFERED_KINDS, PERCENTILE_TYPES

SKEWED = {10: 80, 50: 100, 90: 150}


def points_of(dist, percentiles=(10, 50, 90)):
    return {q: float(dist.ppf(q / 100)) for q in percentiles}


def by_family(result):
    return {c.family: c for c in result.matches + result.close + result.not_offered}


@pytest.mark.parametrize(
    ("dist", "limits"),
    [
        (Normal(100, 15), {}),
        (LogNormal(4.6, 0.3), {}),
        (Triangular(80, 100, 150), {}),
        (PERT(80, 100, 150), {}),
        (Gamma(3, 2), {}),
        (Weibull(1.5, 2), {}),
        (Beta(2, 5, 10, 20), {"lower": 10, "upper": 20}),
        (Metalog([100, 15, 17]), {}),
        (Metalog([4.6, 0.14, 0.1], lower=0), {"lower": 0}),
    ],
)
def test_each_family_is_recovered_from_its_own_percentiles(dist, limits):
    result = candidates_from_percentiles(points_of(dist), **limits)
    found = {c.family: c for c in result.matches}
    assert dist.type_name in found, by_family(result)[dist.type_name].reason
    got = found[dist.type_name]
    assert type(got.distribution) is type(dist)
    for key, value in dist.params.items():
        assert got.distribution.params[key] == pytest.approx(value, rel=1e-4, abs=1e-6), key
    assert got.miss < 1e-6
    assert got.achieved == pytest.approx(list(points_of(dist).values()), rel=1e-6)


def test_every_family_is_either_a_match_or_has_a_reason():
    result = candidates_from_percentiles(points_of(Normal(100, 15)))
    assert sorted(by_family(result)) == sorted(PERCENTILE_TYPES)
    for c in result.matches + result.close:
        assert c.matches and c.reason is None and c.kind is None
    for c in result.not_offered:
        assert c.distribution is None and c.kind in NOT_OFFERED_KINDS and c.reason


def test_normal_percentiles_offer_normal_first():
    result = candidates_from_percentiles(points_of(Normal(100, 15)))
    assert result.matches[0].family == "normal"
    assert result.best == result.matches[0].distribution


def test_skewed_estimates_match_metalog_with_pert_close_and_say_why_not_the_others():
    result = candidates_from_percentiles(SKEWED)
    assert [c.family for c in result.matches] == ["metalog"]
    metalog = result.matches[0]
    assert metalog.achieved == pytest.approx([80, 100, 150], abs=1e-9)
    assert metalog.distribution.params["coefficients"] == pytest.approx(
        [100.0, 15.929186, 17.066985], rel=1e-6
    )
    [pert] = result.close
    assert pert.family == "pert" and isinstance(pert.distribution, PERT)
    assert 0.01 < pert.miss <= CLOSE_TOLERANCE
    assert pert.achieved == pytest.approx(list(pert.distribution.ppf([0.1, 0.5, 0.9])))
    assert pert.miss == pytest.approx(
        max(abs(a - b) for a, b in zip(pert.achieved, (80, 100, 150), strict=True)) / 70
    )
    reasons = {c.family: c for c in result.not_offered}
    assert "pert" not in reasons
    for family in ("normal", "lognormal", "triangular", "gamma", "weibull"):
        c = reasons[family]
        assert c.kind == "no_match"
        assert c.miss > CLOSE_TOLERANCE
        assert len(c.achieved) == 3
        assert f"the closest {family} misses by" in c.reason
        assert "p90 wanted 150, got" in c.reason
    assert reasons["beta"].kind == "limits"
    assert "both limits" in reasons["beta"].reason


def test_skewed_estimates_with_a_lower_limit_of_zero():
    result = candidates_from_percentiles(SKEWED, lower=0)
    assert [c.family for c in result.matches] == ["metalog"]
    dist = result.matches[0].distribution
    assert dist.params["lower"] == 0
    assert dist.params["coefficients"] == pytest.approx([4.605170, 0.143046, 0.103723], rel=1e-5)
    assert by_family(result)["normal"].kind == "limits"


def test_matches_are_ordered_classic_first_then_parameters_then_miss():
    # lognormal (2 parameters) matches exactly, triangular and pert (3) too, metalog last
    result = candidates_from_percentiles({10: 80, 50: 100, 90: 125})
    families = [c.family for c in result.matches]
    assert families[0] == "lognormal"
    assert families[-1] == "metalog"
    keys = [(c.family == "metalog", c.parameters, c.miss) for c in result.matches]
    assert keys == sorted(keys)


@pytest.mark.parametrize(
    ("points", "limits"),
    [
        ({10: 20, 50: 40, 90: 70}, {"lower": 0}),
        ({10: 20, 50: 40, 90: 70}, {"lower": 15}),
        ({10: 20, 50: 40, 90: 70}, {"upper": 100}),
        ({10: 20, 50: 40, 90: 70}, {"lower": 0, "upper": 100}),
        ({10: 20, 50: 40, 90: 70}, {"lower": 19, "upper": 71}),
        ({10: 0.2, 50: 0.3, 90: 0.6}, {"lower": 0, "upper": 1}),
        ({5: -10, 50: 0, 95: 30}, {"upper": 40}),
    ],
)
def test_every_returned_distribution_respects_the_limits(points, limits):
    result = candidates_from_percentiles(points, **limits)
    assert result.matches, [c.reason for c in result.not_offered]
    for c in result.matches:
        lo, hi = c.distribution.support()
        if "lower" in limits:
            assert lo >= limits["lower"], c.family
        if "upper" in limits:
            assert hi <= limits["upper"], c.family
    for c in result.not_offered:
        assert c.reason


def test_limits_rule_out_families_that_cannot_respect_them():
    result = candidates_from_percentiles({10: 20, 50: 40, 90: 70}, lower=15)
    reasons = by_family(result)
    assert reasons["normal"].kind == "limits"
    assert "below lower 15" in reasons["lognormal"].reason
    result = candidates_from_percentiles({10: 20, 50: 40, 90: 70}, upper=100)
    assert "unbounded above" in by_family(result)["gamma"].reason
    # a triangular that fits leaves the narrow limits: not offered, with its fitted range
    result = candidates_from_percentiles(points_of(Triangular(0, 10, 100)), lower=1, upper=99)
    triangular = by_family(result)["triangular"]
    assert triangular.kind == "limits" and "fitted range starts at" in triangular.reason


def test_positive_families_need_positive_values():
    result = candidates_from_percentiles({10: -5, 50: 0, 90: 5})
    for family in ("lognormal", "gamma", "weibull"):
        c = by_family(result)[family]
        assert c.kind == "limits" and "positive values only" in c.reason
    assert result.matches[0].family == "normal"


def test_two_points_skip_the_three_parameter_families():
    result = candidates_from_percentiles({10: 80, 90: 120})
    for family in ("triangular", "pert"):
        c = by_family(result)[family]
        assert c.kind == "points"
        assert c.reason == f"{family} needs at least 3 points, got 2"
    assert result.matches[0].family == "normal"
    assert by_family(result)["metalog"].parameters == 2


def test_points_as_pairs():
    result = candidates_from_percentiles([(90, 150), (10, 80), (50, 100)])
    assert result.percentiles == (10, 50, 90)
    assert result.values == (80, 100, 150)


@pytest.mark.parametrize(
    ("points", "limits", "match"),
    [
        ({50: 100}, {}, "at least 2 points"),
        ({}, {}, "at least 2 points"),
        ({0: 80, 50: 100}, {}, "strictly between 0 and 100, got 0"),
        ({10: 80, 100: 150}, {}, "strictly between 0 and 100, got 100"),
        ({10: 80, 50: 70, 90: 150}, {}, "must increase with the percentile"),
        ({10: 80, 50: 80}, {}, "must increase with the percentile"),
        ({10: 80, "10.0": 90}, {}, "percentile 10 is given more than once"),
        ({"a": 80, 50: 100}, {}, "percentiles must be numbers"),
        ({10: 80, 50: "b"}, {}, "must be numbers"),
        ({10: 80, 90: 150}, {"lower": 80}, "lower must be below every value"),
        ({10: 80, 90: 150}, {"lower": 100}, "lower is 100, the smallest value 80"),
        ({10: 80, 90: 150}, {"upper": 150}, "upper must be above every value"),
        ({10: 80, 90: 150}, {"upper": "x"}, "upper must be a number"),
        ({10: 80, 90: 150}, {"lower": math.inf}, "lower must be finite"),
        ([(10, 80, 1)], {}, "pair of percentile and value"),
        ("10: 80", {}, "must map percentiles to values"),
    ],
)
def test_validation_errors(points, limits, match):
    with pytest.raises(ValueError, match=match):
        candidates_from_percentiles(points, **limits)


def test_close_band_lies_between_the_tolerance_and_the_close_tolerance():
    loose = candidates_from_percentiles(SKEWED, tolerance=0.02)
    assert "pert" in [c.family for c in loose.matches]
    assert "pert" not in [c.family for c in loose.close]
    strict = candidates_from_percentiles(SKEWED, tolerance=0.001)
    for c in strict.close:
        assert 0.001 < c.miss <= CLOSE_TOLERANCE
    assert strict.close_tolerance == CLOSE_TOLERANCE
    keys = [(c.family == "metalog", c.parameters, c.miss) for c in strict.close]
    assert keys == sorted(keys)


def test_close_matches_respect_the_limits():
    result = candidates_from_percentiles(SKEWED, lower=79.5)
    for c in result.matches + result.close:
        assert c.distribution.support()[0] >= 79.5, c.family


def test_tolerance_must_be_positive():
    with pytest.raises(ValueError, match="tolerance must be > 0"):
        candidates_from_percentiles(SKEWED, tolerance=0)


# -- the estimate_input command -----------------------------------------------------------------


def estimate(**kwargs):
    return commands.execute("estimate_input", **kwargs)


def test_command_gives_matches_with_previews():
    document = estimate(points={"10": 80, "50": 100, "90": 150}, lower=0)
    assert document["command"] == "estimate_input"
    assert document["points"] == [
        {"percentile": 10, "value": 80},
        {"percentile": 50, "value": 100},
        {"percentile": 90, "value": 150},
    ]
    assert document["lower"] == 0 and document["upper"] is None
    [match] = document["matches"]
    assert match["family"] == "metalog"
    assert match["parameters"] == 3
    assert match["achieved"] == pytest.approx([80, 100, 150])
    assert match["preview"] == commands.preview_distribution(match["distribution"])
    kinds = {c["family"]: c["kind"] for c in document["not_offered"]}
    assert kinds["normal"] == "limits" and kinds["triangular"] == "no_match"
    [pert] = document["close"]
    assert pert["family"] == "pert"
    assert len(pert["achieved"]) == 3 and 0.01 < pert["miss"] <= document["close_tolerance"]
    assert pert["preview"] == commands.preview_distribution(pert["distribution"])
    assert commands.dumps(document)  # plain JSON


def test_command_takes_pairs_and_orders_like_the_library():
    points = points_of(Normal(100, 15))
    document = estimate(points=[[q, v] for q, v in points.items()])
    library = candidates_from_percentiles(points)
    assert [m["family"] for m in document["matches"]] == [c.family for c in library.matches]
    assert document["matches"][0]["family"] == "normal"


def test_command_reports_invalid_estimates():
    with pytest.raises(CommandError, match="lower must be below every value") as info:
        estimate(points={10: 80, 90: 150}, lower=90)
    assert info.value.code == commands.EXIT_INVALID


def test_command_is_not_on_the_command_line():
    from kerteriz import cli

    help_text = cli.build_parser().format_help()
    assert "estimate_input" not in help_text and "estimate-input" not in help_text
