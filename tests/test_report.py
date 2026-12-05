"""HTML reports: content per kind, escaping and the offline guarantee."""

import importlib.util
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
import pytest

import kerteriz as kz
from kerteriz import DecisionTree, Model, simulate
from kerteriz.report import build_report, chart_count

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
HOSTILE = '<script>alert("x")</script>&<b onload="y">'


class _Collect(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.tags: list[str] = []
        self.attrs: list[tuple[str, str | None]] = []

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs.extend(attrs)


def parse(text: str) -> _Collect:
    parser = _Collect()
    parser.feed(text)
    parser.close()
    return parser


def offline_problems(text: str) -> list[str]:
    """Everything that would make a report load or run something."""
    rest = text.replace('xmlns="http://www.w3.org/2000/svg"', "")
    found = [w for w in ("http", "//", "<script", "javascript:") if w in rest.lower()]
    found += [name for name, _ in parse(text).attrs if name.lower().startswith("on")]
    found += [v for _, v in parse(text).attrs if v and "javascript:" in v.lower()]
    return found


def test_markup_in_names_is_escaped():
    model = Model.from_dict(
        {
            "name": HOSTILE,
            "inputs": {"a": {"type": "normal", "mean": 10, "std": 2}},
            "outputs": {"total": "a * 2"},
        }
    )
    text = build_report(simulate(model, 500, seed=1), title=HOSTILE)
    assert "<script" not in text
    assert "&lt;script&gt;" in text
    assert offline_problems(text) == []
    assert "script" not in parse(text).tags


def test_tree_with_markup_in_branch_names():
    tree = DecisionTree.from_dict(
        {
            "name": "t<i>",
            "objective": "maximize",
            "tree": {
                "type": "decision",
                "name": "choose <b>",
                "branches": [
                    {"name": HOSTILE, "value": 5},
                    {"name": "b&c", "value": 3},
                ],
            },
        }
    )
    text = build_report(tree)
    assert "<b onload" not in text and "<script" not in text
    assert offline_problems(text) == []
    assert chart_count(text) == 2


# The geometry of the mark must stay that of the brand file.
GEOMETRY = ("cx", "cy", "r", "x1", "y1", "x2", "y2", "points")


def _shapes(svg_text: str) -> list[tuple]:
    import xml.etree.ElementTree as ET

    root = ET.fromstring(f'<svg xmlns="http://www.w3.org/2000/svg">{svg_text}</svg>')
    return [
        (el.tag.split("}")[1], tuple(el.get(a) for a in GEOMETRY))
        for el in root.iter()
        if el is not root
    ]


def test_mark_matches_brand_file():
    from kerteriz.report import MARK

    brand = (ROOT / "assets" / "brand" / "kerteriz-mark.svg").read_text(encoding="utf-8")
    inner = brand.split(">", 1)[1].rsplit("</svg>", 1)[0]
    assert _shapes(MARK) == _shapes(inner)


@pytest.fixture(scope="module")
def sources(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("saved")
    result = simulate(Model.from_yaml(EXAMPLES / "project_cost" / "model.yaml"), 2000, seed=1)
    result.save(tmp / "sim")
    orders = Model.from_yaml(EXAMPLES / "order_quantity" / "model.yaml")
    best = kz.optimize(orders, n=500, seed=1)
    best.save(tmp / "opt")
    data = pd.read_csv(EXAMPLES / "site_productivity" / "data.csv")
    found = {
        "simulation": result,
        "simulation_folder": tmp / "sim",
        "optimization": best,
        "optimization_folder": tmp / "opt",
        "frontier": kz.frontier(orders, "std(profit)", 3, n=500, seed=1),
        "tree": DecisionTree.from_yaml(EXAMPLES / "drill_or_not" / "tree.yaml"),
        "diagram": kz.InfluenceDiagram.from_yaml(EXAMPLES / "drill_or_not" / "diagram.yaml"),
        "schedule": kz.Schedule.from_yaml(EXAMPLES / "small_build" / "schedule.yaml").simulate(
            1000, seed=1
        ),
        "forecast": kz.forecast(
            EXAMPLES / "monthly_demand" / "data.csv", "demand", time="month", seed=7
        ),
        "fit": kz.fit(
            pd.read_csv(EXAMPLES / "project_cost" / "data" / "history.csv")["delay_days"]
        ),
    }
    if importlib.util.find_spec("statsmodels"):
        found["regression"] = kz.regress(
            data, "output_m2", ["crew_size", "experience_years", "shift"]
        )
    if importlib.util.find_spec("sklearn"):
        predictor = kz.train(data, "output_m2", seed=1)
        predictor.save(tmp / "pred")
        found["predictor"] = predictor
        found["predictor_folder"] = tmp / "pred"
    return found


# kind: (report kind, charts, sections)
CASES = {
    "simulation": ("simulation", 6, "run key charts tables file"),
    "simulation_folder": ("simulation", 6, "run key charts tables file"),
    "optimization": ("optimization", 1, "run key charts tables file"),
    "optimization_folder": ("optimization", 1, "run key charts tables file"),
    "frontier": ("frontier", 1, "run key charts tables file"),
    "tree": ("tree", 2, "run key charts tables file"),
    "diagram": ("diagram", 3, "run key charts tables file"),
    "schedule": ("schedule", 4, "run key charts tables file"),
    "forecast": ("forecast", 2, "run key charts tables"),
    "fit": ("fit", 2, "run key charts tables"),
    "regression": ("regression", 1, "run key charts tables"),
    "predictor": ("predictor", 2, "run key charts tables"),
    "predictor_folder": ("predictor", 1, "run key charts tables"),
}


@pytest.mark.parametrize("case", list(CASES))
def test_report_for_each_kind(sources, case):
    if case not in sources:
        pytest.skip("optional dependency not installed")
    kind, charts, sections = CASES[case]
    text = build_report(sources[case])
    collected = parse(text)
    ids = [value for name, value in collected.attrs if name == "id"]
    assert [i for i in ids if not i.startswith("kz")] == sections.split()  # kz: hatch ids
    assert f"kerteriz report · {kind}" in text
    assert chart_count(text) == charts
    assert collected.tags.count("svg") == charts + 1  # and the mark
    assert offline_problems(text) == []
    assert "script" not in collected.tags
    assert text.startswith("<!DOCTYPE html>") and text.rstrip().endswith("</html>")


def test_title_and_bad_sources(tmp_path):
    tree = DecisionTree.from_yaml(EXAMPLES / "drill_or_not" / "tree.yaml")
    assert "<h1>My title</h1>" in build_report(tree, title="My title")
    with pytest.raises(TypeError, match="build_report takes"):
        build_report(42)
    with pytest.raises(ValueError, match="not a saved result folder"):
        build_report(tmp_path / "missing")
    with pytest.raises(ValueError, match="holds no saved result"):
        build_report(tmp_path)
