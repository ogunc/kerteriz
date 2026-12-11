"""Charts: valid SVG with titles, the expected marks, the numbers drawn, geometry,
determinism, size and escaping."""

import hashlib
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kerteriz as kz
from kerteriz import charts
from kerteriz.charts import Chart, format_number, nice_ticks

REPO = Path(__file__).resolve().parent.parent
EXAMPLES = REPO / "examples"
NS = "{http://www.w3.org/2000/svg}"
HOSTILE = '<script>alert("x")</script> & <b onload="y">'


def tree_of(chart: Chart) -> ET.Element:
    return ET.fromstring(chart.svg)


def elements(chart: Chart, tag: str, cls: str | None = None) -> list[ET.Element]:
    found = tree_of(chart).iter(NS + tag)
    if cls is None:
        return list(found)
    return [e for e in found if cls in (e.get("class") or "").split()]


def texts(chart: Chart) -> list[str]:
    return [e.text or "" for e in elements(chart, "text")]


def check_basics(chart: Chart, *titles: str) -> None:
    """Valid XML, an SVG title, the visible title and the axis titles."""
    root = tree_of(chart)
    assert root.tag == NS + "svg"
    title = root.find(NS + "title")
    assert title is not None and title.text == chart.title
    shown = texts(chart)
    assert chart.title in shown
    for t in titles:
        assert t in shown, f"{t!r} not among the texts of {chart.kind}"
    assert isinstance(chart.data, pd.DataFrame) and len(chart.data)


def plain_bars(chart: Chart) -> list[ET.Element]:
    """Solid bars drawn in the plot (legend swatches sit above the plot, at y < 70)."""
    return [
        e for e in elements(chart, "rect") if e.get("class") == "f0" and float(e.get("y", 0)) > 70
    ]


def hatched_bars(chart: Chart) -> list[ET.Element]:
    """Hatched bars drawn in the plot."""
    return [
        e
        for e in elements(chart, "rect")
        if (e.get("fill") or "").startswith("url(#") and float(e.get("y", 0)) > 70
    ]


# ---------------------------------------------------------------------------
# Fixtures: the repository examples, small and seeded
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def result():
    model = kz.Model.from_yaml(EXAMPLES / "project_cost" / "model.yaml")
    return kz.simulate(model, 2000, seed=1)


@pytest.fixture(scope="module")
def schedule_run():
    plan = kz.Schedule.from_yaml(EXAMPLES / "small_build" / "schedule.yaml")
    return plan.simulate(1000, seed=1)


@pytest.fixture(scope="module")
def tree():
    return kz.DecisionTree.from_yaml(EXAMPLES / "drill_or_not" / "tree.yaml")


@pytest.fixture(scope="module")
def diagram():
    return kz.InfluenceDiagram.from_yaml(EXAMPLES / "drill_or_not" / "diagram.yaml")


@pytest.fixture(scope="module")
def forecast():
    return kz.forecast(EXAMPLES / "monthly_demand" / "data.csv", "demand", time="month", seed=7)


@pytest.fixture(scope="module")
def order_model():
    return kz.Model.from_yaml(EXAMPLES / "order_quantity" / "model.yaml")


@pytest.fixture(scope="module")
def optimization(order_model):
    return kz.optimize(order_model, seed=1)


@pytest.fixture(scope="module")
def site():
    return pd.read_csv(EXAMPLES / "site_productivity" / "data.csv")


@pytest.fixture(scope="module")
def predictor(site):
    return kz.train(site, "output_m2", seed=1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def test_nice_ticks_and_numbers():
    assert nice_ticks(0.1, 0.73) == [0.0, 0.2, 0.4, 0.6, 0.8]
    assert nice_ticks(1234, 98765) == [0.0, 20000.0, 40000.0, 60000.0, 80000.0, 100000.0]
    assert nice_ticks(5, 5)[0] < 5 < nice_ticks(5, 5)[-1]
    assert format_number(1234567.8) == "1,234,568"
    assert format_number(12.3456) == "12.35"
    assert format_number(0.30000000000000004) == "0.3"
    assert format_number(-0.0) == "0"
    assert format_number(float("nan")) == "n/a"


def test_chart_object(tmp_path, result):
    chart = result.chart("total")
    path = chart.save(tmp_path / "c.svg")
    assert path.read_text(encoding="utf-8") == chart.svg
    assert chart._repr_svg_() == chart.svg
    assert "bytes" in repr(chart)


def test_palette_is_css_variables_with_a_dark_variant(result):
    svg = result.chart("total").svg
    assert "--kz-c0:#0E2A47" in svg and "--kz-c1:#F5A524" in svg
    assert "@media (prefers-color-scheme:dark)" in svg
    assert "font-family:system-ui,sans-serif" in svg
    # colours come from classes, never from fixed fill or stroke colours of the marks
    body = svg.split("</style>", 1)[1]
    assert "#" not in body.replace("url(#", "")


# ---------------------------------------------------------------------------
# Simulation results
# ---------------------------------------------------------------------------


def test_histogram_bars_are_proportional_to_counts(result):
    chart = result.chart("total", bins=20, percentiles=[50])
    check_basics(chart, "total", "Share of samples")
    counts, edges = np.histogram(result.values("total"), bins=20)
    assert chart.data["count"].tolist() == counts.tolist()
    assert np.allclose(chart.data["left"], edges[:-1])
    bars = plain_bars(chart)
    assert len(bars) == int((counts > 0).sum())
    heights = np.array([float(b.get("height")) for b in bars])
    nonzero = counts[counts > 0]
    ratio = heights / nonzero
    assert np.allclose(ratio, ratio[0], rtol=0.02, atol=0.2 / nonzero.min())


def test_percentile_marker_sits_at_its_value(result):
    chart = result.chart("total", bins=20, percentiles=[50])
    bars = plain_bars(chart)
    x0 = float(bars[0].get("x"))
    x1 = float(bars[-1].get("x")) + float(bars[-1].get("width"))
    lo, hi = chart.data["left"].iloc[0], chart.data["right"].iloc[-1]
    p50 = float(np.percentile(result.values("total"), 50))
    expected = x0 + (p50 - lo) / (hi - lo) * (x1 - x0)
    markers = [e for e in elements(chart, "line", "rf") if e.get("stroke-dasharray") == "4 3"]
    assert len(markers) == 1
    assert float(markers[0].get("x1")) == pytest.approx(expected, abs=0.6)
    assert f"P50 {format_number(p50)}" in texts(chart)


def test_histogram_target_shows_both_probabilities(result):
    chart = result.chart("total", target=200)
    below = float(np.mean(result.values("total") <= 200))
    assert chart.data.attrs["below"] == pytest.approx(below)
    shown = " ".join(texts(chart))
    assert charts.format_percent(below) in shown and charts.format_percent(1 - below) in shown
    assert 'fill="url(#' in chart.svg  # bars above the target are hatched, not only coloured


def test_cumulative(result):
    chart = result.chart("total", kind="cumulative")
    check_basics(chart, "total", "Probability of a value at or below")
    assert np.allclose(chart.data["value"], np.percentile(result.values("total"), range(101)))
    assert len(elements(chart, "polyline")) == 1
    assert len(elements(chart, "circle", "f1")) == 3


def test_overlay_of_variables_and_results(result):
    other = result.rerun()
    chart = result.chart("total", kind="overlay", compare=[other])
    check_basics(chart, "total")
    assert sorted(set(chart.data["series"])) == ["total (run 2)", "total (seed 1)"]
    lines = elements(chart, "polyline")
    assert len(lines) == 2
    assert {line.get("stroke-dasharray") for line in lines} == {None, charts.DASHES[1]}
    chart = result.chart("labour", kind="overlay", compare=["material"], style="histogram")
    assert set(chart.data["series"]) == {"labour", "material"}


def test_convergence(result):
    chart = result.chart("total", kind="convergence")
    check_basics(chart, "Samples", "mean of total")
    expected = result.convergence("total")
    assert chart.data["value"].tolist() == expected["value"].tolist()
    assert len(elements(chart, "circle", "f0")) == len(expected)


def test_tornado_bars_are_ordered_by_swing(result):
    chart = result.chart("total", kind="tornado")
    check_basics(chart, "total")
    table = result.tornado("total")
    assert chart.data["swing"].tolist() == pytest.approx(table["swing"].tolist())
    labels = [e for e in elements(chart, "text") if e.get("text-anchor") == "end"]
    labels = [e for e in labels if e.text in set(table["input"])]
    order = [e.text for e in sorted(labels, key=lambda e: float(e.get("y")))]
    swings = dict(zip(table["input"], table["swing"].abs(), strict=True))
    assert order == sorted(order, key=lambda n: -swings[n])
    assert len(plain_bars(chart)) == len(table)  # a solid bar to the low side per input
    assert len(hatched_bars(chart)) == len(table)  # and a hatched bar to the high side


def test_tornado_one_at_a_time_and_spider(result):
    chart = result.chart("total", kind="tornado", method="one_at_a_time")
    assert "one input at a time" in texts(chart)
    assert {"input_low", "input_high"} <= set(chart.data.columns)
    spider = result.chart("total", kind="spider")
    check_basics(spider, "Percentile of the input", "total")
    inputs = set(spider.data["input"])
    assert len(elements(spider, "polyline")) == len(inputs)


def test_contribution(result):
    chart = result.chart("total", kind="contribution")
    table = result.sensitivity("total")
    assert chart.data.set_index("input")["contribution"].to_dict() == pytest.approx(
        table.set_index("input")["contribution"].to_dict()
    )
    check_basics(chart, "Share of the output variance (rank regression)")


def test_scatter_is_binned_with_the_achieved_correlation(result):
    chart = result.chart("labour", kind="scatter", y="material")
    check_basics(chart, "labour", "material")
    rho = result.correlation("spearman", ["labour", "material"]).iloc[0, 1]
    assert chart.data.attrs["correlation"] == pytest.approx(rho)
    assert chart.data["count"].sum() == result.n
    assert format_number(rho, 3) in " ".join(texts(chart))


def test_unknown_kind_and_name(result):
    with pytest.raises(ValueError, match="kind must be one of"):
        result.chart("total", kind="pie")
    with pytest.raises(KeyError):
        result.chart("nope")


# ---------------------------------------------------------------------------
# Other analyses
# ---------------------------------------------------------------------------


def test_sobol(order_model):
    pytest.importorskip("SALib")
    from kerteriz import sobol

    model = order_model.with_decisions({"order_quantity": 500})
    s = sobol(model, "profit", n=64, seed=1)
    chart = s.chart()
    check_basics(chart, "Sobol index (share of the output variance)")
    assert chart.data["total"].tolist() == pytest.approx(s.table["total"].tolist())
    # a first order bar (solid) and a total bar (hatched) per input
    assert len(plain_bars(chart)) == len(s.table)
    assert len(hatched_bars(chart)) == len(s.table)


def test_fit_density_and_quantile():
    values = np.random.default_rng(3).gamma(3, 2, size=800)
    fit = kz.fit(values, ["gamma", "normal", "lognormal"])
    chart = fit.chart(name="hours")
    check_basics(chart, "hours", "Density")
    assert set(chart.data["series"]) == {"data", *fit.table.index[:3]}
    assert len(elements(chart, "polyline")) == 3
    q = fit.chart("quantile", name="hours")
    check_basics(q, "Quantile of the data (hours)")
    assert np.allclose(q.data["sample"], np.percentile(values, np.arange(1, 100)))
    assert len(elements(q, "circle", "f0")) == 99 + 1  # the points and the legend dot


def test_optimization_history_and_frontier(optimization, order_model):
    chart = optimization.chart()
    check_basics(chart, "Evaluations")
    assert len(chart.data) == len(optimization.history)
    front = kz.frontier(order_model, "std(profit)", 3, seed=1, max_evaluations=300)
    chart = front.chart()
    check_basics(chart, "Risk: std(profit)")
    assert chart.data["risk"].tolist() == pytest.approx(front.table["risk"].tolist())
    dominated = int(front.table["dominated"].sum())
    assert len([c for c in elements(chart, "circle") if "fb" in c.get("class")]) == dominated + 1


def test_tree_diagram_has_one_node_per_tree_node(tree):
    solution = tree.solve()
    chart = tree.chart()
    check_basics(chart)
    shapes = [e for tag in ("rect", "circle", "polygon") for e in elements(chart, tag, "nd")]
    assert len(shapes) == len(solution.nodes)
    assert len(chart.data) == len(solution.nodes)
    thick = [e for e in elements(chart, "polyline") if "th" in (e.get("class") or "").split()]
    assert len(thick) == len(solution.policy)  # one chosen branch per decision node
    assert format_number(solution.value) in " ".join(texts(chart))


def test_risk_profile(tree):
    profile = tree.solve().risk_profile()
    chart = tree.chart("risk_profile")
    check_basics(chart, "End value")
    assert chart.data["cumulative"].tolist() == pytest.approx(profile["cumulative"].tolist())
    assert len(elements(chart, "circle", "f0")) == len(profile)


def test_influence_diagram_shapes_and_arcs(diagram):
    chart = diagram.chart()
    check_basics(chart)
    assert len(elements(chart, "rect", "nd")) == len(diagram.nodes("decision"))
    assert len(elements(chart, "ellipse", "nd")) == len(diagram.nodes("chance"))
    assert len(elements(chart, "polygon", "nd")) == len(diagram.nodes("value"))
    arcs = chart.data.attrs["arcs"]
    drawn = [e for tag in ("line", "path") for e in elements(chart, tag, "arc")]
    assert len(drawn) == len(arcs)
    dashed = [e for e in drawn if e.get("stroke-dasharray")]
    assert len(dashed) == int((arcs["kind"] == "information").sum())
    assert diagram.chart("tree").kind == "tree"


def test_schedule_charts(schedule_run):
    chart = schedule_run.chart()
    check_basics(chart, "Date")
    gantt = schedule_run.gantt(80)
    assert chart.data["p80_finish"].tolist() == pytest.approx(gantt["p80_finish"].tolist())
    milestones = int(chart.data["milestone"].sum())
    diamonds = [
        p
        for p in elements(chart, "polygon")
        if float(p.get("points").split()[0].split(",")[1]) > 90
    ]
    assert len(diamonds) == 2 * milestones
    critical = set(schedule_run.baseline.critical_tasks)
    assert sum(t.endswith("(critical)") for t in texts(chart)) == len(critical)
    crit = schedule_run.chart("criticality")
    check_basics(crit, "Share of samples on the critical path")
    assert crit.data["criticality"].sum() == pytest.approx(schedule_run.tasks["criticality"].sum())
    finish = schedule_run.chart("finish")
    check_basics(finish, "Finish date")
    assert finish.data.attrs["baseline_probability"] == schedule_run.baseline_probability


def test_plan_chart_draws_the_baseline_without_simulating():
    plan = kz.Schedule.from_yaml(EXAMPLES / "small_build" / "schedule.yaml")
    cp = plan.critical_path()
    chart = plan.chart()
    check_basics(chart, "Date")
    assert chart.kind == "plan"
    assert chart.data["task"].tolist() == list(cp.table.index)
    assert chart.data["early_finish"].tolist() == pytest.approx(cp.table["early_finish"].tolist())
    assert chart.data.attrs["duration"] == pytest.approx(cp.duration)
    assert chart.data.attrs["critical_tasks"] == cp.critical_tasks
    critical = set(cp.critical_tasks)
    marked = [t.removesuffix(" (critical)") for t in texts(chart) if t.endswith("(critical)")]
    assert set(marked) == critical
    rows = chart.data.set_index("task")
    milestones = int(rows["milestone"].sum())
    bars = rows[~rows["milestone"]]
    assert len(hatched_bars(chart)) == int(bars["critical"].sum())
    assert len(plain_bars(chart)) == int((~bars["critical"]).sum())
    diamonds = [
        p
        for p in elements(chart, "polygon")
        if float(p.get("points").split()[0].split(",")[1]) > 70
    ]
    assert len(diamonds) == milestones
    # a float line for each task with float, a tick at its end
    with_float = int((cp.table["total_float"] > 0).sum())
    dotted = [e for e in elements(chart, "line") if e.get("stroke-dasharray") == "2 2"]
    assert len(dotted) == with_float + 1  # and the legend sample
    assert "104.5 working days, finish 2027-07-26" in " ".join(texts(chart))
    handover = rows.loc["handover"]
    assert handover["milestone"] and handover["start_date"] == handover["finish_date"]
    assert rows.loc["design", "start_date"].isoformat() == "2027-03-01"


def test_plan_chart_in_working_days_and_escaped():
    plan = kz.Schedule.from_dict(
        {
            "name": "undated",
            "tasks": {
                "a": {"duration": 4, "label": HOSTILE},
                "b": {"duration": 2},
                "c": {"duration": 3, "after": ["a", "b"]},
                "done": {"duration": 0, "after": ["c"]},
            },
        }
    )
    chart = plan.chart(title="Undated plan")
    check_basics(chart, "Working days from the start", "Undated plan")
    assert "<script>" not in chart.svg
    assert "start_date" not in chart.data.columns
    assert chart.data.set_index("task").loc["b", "total_float"] == pytest.approx(2)
    assert "working day 7" in " ".join(texts(chart))
    assert plan.chart().svg == plan.chart().svg


def test_forecast_and_holdout(forecast):
    chart = forecast.chart()
    check_basics(chart, "Time", "demand")
    future = chart.data[chart.data["part"] == "forecast"]
    assert future["value"].tolist() == pytest.approx(forecast.table["mean"].tolist())
    holdout = forecast.chart("holdout")
    check_basics(holdout, "Time")
    assert len(holdout.data) == forecast.holdout
    assert holdout.data["actual"].tolist() == pytest.approx(
        list(forecast.series.values[-forecast.holdout :])
    )


def test_regression_coefficients(site):
    pytest.importorskip("statsmodels")
    reg = kz.regress(site, "output_m2", ["crew_size", "experience_years", "shift"])
    chart = reg.chart()
    check_basics(chart, "Coefficient")
    expected = reg.coefficients.drop(index="intercept")
    assert chart.data["estimate"].tolist() == pytest.approx(expected["estimate"].tolist())
    dots = elements(chart, "circle", "f0")
    assert len(dots) == len(expected) + 1  # and the legend dot


def test_predictor_importance_and_comparison(predictor):
    chart = predictor.chart()
    check_basics(chart)
    assert len(plain_bars(chart)) == len(predictor.features)
    comparison = predictor.chart("comparison")
    check_basics(comparison)
    assert f"{predictor.chosen} (chosen)" in texts(comparison)
    assert len(comparison.data) == len(predictor.comparison)


# ---------------------------------------------------------------------------
# Determinism, size, escaping
# ---------------------------------------------------------------------------

# sha256 of the SVG of fixed inputs; the same on every platform and Python version
EXPECTED = {
    "histogram": "43404b161e16560042f91eb971a05dd8d58fd78f7017059ed2ee408183c08537",
    "tornado": "d520706ff5aa39ef8dd15811e6930d9fab578de85fce5c07075d7723924d16cb",
}


def fixed_charts() -> dict[str, Chart]:
    rng = np.random.default_rng(0)
    values = rng.normal(100, 15, size=5000)
    table = pd.DataFrame(
        {
            "input": ["a", "b", "c"],
            "low_value": [80.25, 90.5, 95.125],
            "high_value": [120.75, 111.0, 104.0],
            "base": [100.0, 100.0, 100.0],
            "swing": [40.5, 20.5, 8.875],
            "note": [None, None, None],
        }
    )
    table.attrs.update(output="y", statistic="mean", low=10, high=90)
    return {
        "histogram": charts.histogram_chart(values, "x", target=110),
        "tornado": charts.tornado_chart(table),
    }


def test_same_input_gives_byte_identical_svg(result):
    first = fixed_charts()
    second = fixed_charts()
    for kind in first:
        assert first[kind].svg == second[kind].svg
    assert result.chart("total").svg == result.chart("total").svg


def test_svg_is_the_same_on_every_platform():
    digests = {k: hashlib.sha256(c.svg.encode()).hexdigest() for k, c in fixed_charts().items()}
    assert digests == EXPECTED


def test_coordinates_are_rounded():
    svg = fixed_charts()["histogram"].svg
    numbers = [float(x) for x in re.findall(r'(?:x|y|width|height)="(-?[\d.]+)"', svg)]
    assert numbers and all(math.isclose(v * 10, round(v * 10)) for v in numbers)


def test_size_does_not_grow_with_samples():
    rng = np.random.default_rng(5)
    small = rng.uniform(size=1_000)
    big = rng.uniform(size=1_000_000)
    # the same range, so the same bins and ticks: only the bar heights differ
    small[:2] = big[:2] = 0.0, 1.0
    a = charts.histogram_chart(small, "x")
    b = charts.histogram_chart(big, "x")
    assert len(elements(a, "rect")) == len(elements(b, "rect"))
    assert len(b.svg) <= len(a.svg)
    s = charts.scatter_chart(big[:200_000], big[200_000:400_000], "x", "y")
    assert len(s.svg) < 40_000


def test_hostile_names_are_escaped():
    values = np.arange(100.0)
    chart = charts.histogram_chart(values, HOSTILE, title=HOSTILE)
    root = ET.fromstring(chart.svg)  # still valid XML
    assert not any(e.tag == NS + "script" for e in root.iter())
    assert all(not k.startswith("on") for e in root.iter() for k in e.attrib)
    assert HOSTILE in texts(chart)
    assert "<script>" not in chart.svg and "&lt;script&gt;" in chart.svg
    control = charts.histogram_chart(values, "a\x00b\x07c")
    ET.fromstring(control.svg)
    table = pd.DataFrame(
        {"input": [HOSTILE], "low_value": [1.0], "high_value": [2.0], "base": [1.5],
         "swing": [1.0], "note": [None]}
    )  # fmt: skip
    tornado = charts.tornado_chart(table)
    ET.fromstring(tornado.svg)
    assert "<script>" not in tornado.svg
