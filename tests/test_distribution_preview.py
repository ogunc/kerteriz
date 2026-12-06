"""The shape of a distribution: Distribution.chart and the preview_distribution command the web
app's form shows next to each input."""

import math
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from kerteriz import commands, distribution_catalog, from_dict
from kerteriz.commands import CommandError

NS = "{http://www.w3.org/2000/svg}"
CATALOG = distribution_catalog()
TYPES = [entry["type"] for entry in CATALOG]


def example(name):
    return next(entry["example"] for entry in CATALOG if entry["type"] == name)


def preview(distribution):
    return commands.execute("preview_distribution", distribution=distribution)


def check_svg(svg, title=None):
    """Valid XML with an SVG title, as the chart tests check every chart."""
    root = ET.fromstring(svg)
    assert root.tag == NS + "svg"
    found = root.find(NS + "title")
    assert found is not None and found.text
    if title is not None:
        assert found.text == title
    return root


def marker_texts(root):
    return [e.text for e in root.iter(NS + "text") if (e.text or "").startswith("P")]


@pytest.mark.parametrize("name", TYPES)
def test_preview_numbers_are_the_distributions_own(name):
    spec = example(name)
    dist = from_dict(dict(spec))
    document = preview(spec)
    assert document["command"] == "preview_distribution"
    assert document["type"] == name
    assert document["mean"] == pytest.approx(dist.mean(), rel=1e-12)
    assert document["std"] == pytest.approx(dist.std(), rel=1e-12)
    for key, q in (("p5", 0.05), ("p50", 0.5), ("p95", 0.95)):
        assert document[key] == pytest.approx(float(dist.ppf(q)), rel=1e-12)
    assert document["p5"] <= document["p50"] <= document["p95"]
    lo, hi = dist.support()
    support = document["support"]
    assert support["lower"] == (lo if math.isfinite(lo) else None)
    assert support["upper"] == (hi if math.isfinite(hi) else None)
    assert document["infinite"] == {}
    root = check_svg(document["svg"])
    assert marker_texts(root) == ["P5", "P50", "P95"]
    assert commands.dumps(document)  # plain JSON, no NaN or infinity


@pytest.mark.parametrize("name", TYPES)
def test_chart_draws_a_curve_or_bars(name):
    dist = from_dict(dict(example(name)))
    for compact in (False, True):
        chart = dist.chart(compact=compact)
        root = check_svg(chart.svg, chart.title)
        assert chart.kind == "distribution"
        assert len(chart.data)
        texts = [e.text for e in root.iter(NS + "text")]
        if compact:
            assert chart.title not in texts
            assert "Density" not in texts and "Probability" not in texts
            assert float(root.get("width")) <= 240
        else:
            assert chart.title in texts
            assert ("Probability" if dist.discrete else "Density") in texts
        bars = [e for e in root.iter(NS + "rect") if e.get("class") == "f0"]
        curves = list(root.iter(NS + "polyline"))
        if dist.discrete:
            assert bars and not curves
            assert chart.data["probability"].sum() == pytest.approx(1, abs=1e-3)
        else:
            assert curves and not bars
            area = np.trapezoid(chart.data["density"], chart.data["x"])
            assert area == pytest.approx(1, abs=0.02)
        assert set(chart.data.attrs["percentiles"]) == {5.0, 50.0, 95.0}


def test_truncated_and_unbounded_support():
    unbounded = preview({"type": "normal", "mean": 10, "std": 2})
    assert unbounded["support"] == {"lower": None, "upper": None}
    truncated = preview({"type": "normal", "mean": 10, "std": 2, "lower": 9, "upper": 15})
    assert truncated["support"] == {"lower": 9, "upper": 15}
    dist = from_dict({"type": "normal", "mean": 10, "std": 2, "lower": 9, "upper": 15})
    assert truncated["mean"] == pytest.approx(dist.mean())
    assert truncated["mean"] > 10 and truncated["p5"] >= 9
    chart = dist.chart()
    assert chart.data["x"].min() >= 9 and chart.data["x"].max() <= 15
    half = preview({"type": "lognormal", "mu": 1, "sigma": 0.5, "upper": 4})
    assert half["support"] == {"lower": 0, "upper": 4}
    counts = preview({"type": "poisson", "rate": 3})
    assert counts["support"] == {"lower": 0, "upper": None}


def test_infinite_mean_is_reported_as_such():
    # a log metalog whose upper tail is too heavy for a mean: exp(s L) with s = a2 + a3 / 2 > 1
    spec = {"type": "metalog", "coefficients": [0, 1.5], "lower": 0}
    dist = from_dict(spec)
    assert math.isinf(dist.mean())
    document = preview(spec)
    assert document["mean"] is None and document["std"] is None
    assert document["infinite"] == {"mean": "inf", "std": "inf"}
    assert document["p50"] == pytest.approx(float(dist.ppf(0.5)))
    check_svg(document["svg"])
    assert "mean infinite" in ET.fromstring(document["svg"]).find(NS + "desc").text
    commands.dumps(document)


def test_many_distinct_values_are_grouped_in_bins():
    values = np.random.default_rng(1).normal(size=1000).tolist()
    chart = from_dict({"type": "empirical", "values": values}).chart(compact=True)
    assert len(chart.data) == 40
    assert chart.data["probability"].sum() == pytest.approx(1)


@pytest.mark.parametrize(
    ("spec", "text"),
    [
        ({"type": "pert", "low": 5, "mode": 1, "high": 9}, "mode"),
        ({"type": "normal", "mean": 1, "std": -1}, "std"),
        ({"type": "pert", "low": 1, "mode": 2}, "high"),
        ({"type": "nope"}, "unknown distribution type"),
        ({"low": 1}, "type"),
    ],
)
def test_invalid_parameters_give_the_error_document(spec, text):
    with pytest.raises(CommandError) as caught:
        preview(spec)
    code, kind, message = commands.classify(caught.value)
    assert code == commands.EXIT_INVALID
    assert kind == "ValueError"
    assert text in message


def test_not_a_mapping():
    with pytest.raises(CommandError, match="must be a mapping"):
        preview([1, 2])


def test_command_is_not_on_the_command_line():
    from kerteriz import cli

    assert "preview_distribution" not in cli.build_parser().format_help()
