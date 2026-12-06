"""Write the chart gallery of docs/reports.md: one SVG per chart family, in docs/images.

Every chart comes from the repository's examples with fixed seeds, so the files only change
when the charts or the examples change. Run it from the repository root after such a change:

    uv run python scripts/make_gallery.py           # write docs/images/*.svg
    uv run python scripts/make_gallery.py --check   # exit 1 when an image is out of date

tests/test_gallery.py runs the check.
"""

from __future__ import annotations

import re
import runpy
import sys
from collections.abc import Callable
from pathlib import Path

# pin the OpenBLAS kernel the tests pin, before NumPy loads, so the neural network in the
# prediction charts trains as it does in the tests (the reason is in tests/conftest.py)
runpy.run_path(str(Path(__file__).resolve().parents[1] / "tests" / "conftest.py"))

import pandas as pd  # noqa: E402

import kerteriz as kz  # noqa: E402
from kerteriz.charts import Chart  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
IMAGES = ROOT / "docs" / "images"
SAMPLES = 5000


def gallery() -> dict[str, Chart]:
    """The gallery's charts by file name (without .svg)."""
    from kerteriz.sensitivity import sobol

    model = kz.Model.from_yaml(EXAMPLES / "project_cost" / "model.yaml")
    result = kz.simulate(model, SAMPLES, seed=1)
    orders = kz.Model.from_yaml(EXAMPLES / "order_quantity" / "model.yaml")
    tree = kz.DecisionTree.from_yaml(EXAMPLES / "drill_or_not" / "tree.yaml")
    diagram = kz.InfluenceDiagram.from_yaml(EXAMPLES / "drill_or_not" / "diagram.yaml")
    schedule = kz.Schedule.from_yaml(EXAMPLES / "small_build" / "schedule.yaml")
    plan = schedule.simulate(SAMPLES, seed=1)
    history = pd.read_csv(EXAMPLES / "project_cost" / "data" / "history.csv")
    site = pd.read_csv(EXAMPLES / "site_productivity" / "data.csv")
    demand = kz.forecast(EXAMPLES / "monthly_demand" / "data.csv", "demand", time="month", seed=7)
    fit = kz.fit(history["delay_days"])
    predictor = kz.train(site, "output_m2", seed=1)
    makers: dict[str, Callable[[], Chart]] = {
        "histogram": lambda: result.chart("total", target=250),
        "cumulative": lambda: result.chart("total", kind="cumulative"),
        "overlay": lambda: result.chart(
            "total", kind="overlay", compare=[kz.simulate(model, SAMPLES, seed=2, method="mc")]
        ),
        "convergence": lambda: result.chart("total", kind="convergence"),
        "scatter": lambda: result.chart("labour", kind="scatter", y="total"),
        "tornado": lambda: result.chart("total", kind="tornado"),
        "contribution": lambda: result.chart("total", kind="contribution"),
        "spider": lambda: result.chart("total", kind="spider"),
        "sobol": lambda: sobol(
            orders.with_decisions({"order_quantity": 500}), "profit", n=256, seed=1
        ).chart(),
        "fit_density": lambda: fit.chart(name="delay_days"),
        "fit_quantile": lambda: fit.chart("quantile", name="delay_days"),
        "optimization_history": lambda: kz.optimize(orders, n=1000, seed=1).chart(),
        "frontier": lambda: kz.frontier(orders, "std(profit)", 5, n=1000, seed=1).chart(),
        "tree": lambda: tree.chart(),
        "risk_profile": lambda: tree.chart("risk_profile"),
        "diagram": lambda: diagram.chart(),
        "schedule_bars": lambda: plan.chart("bars"),
        "schedule_criticality": lambda: plan.chart("criticality"),
        "schedule_finish": lambda: plan.chart("finish"),
        "forecast": lambda: demand.chart(),
        "forecast_holdout": lambda: demand.chart("holdout"),
        "regression": lambda: kz.regress(
            site, "output_m2", ["crew_size", "experience_years", "temperature_c", "shift"]
        ).chart(),
        "importance": lambda: predictor.chart(),
        "model_comparison": lambda: predictor.chart("comparison"),
    }
    return {name: make() for name, make in makers.items()}


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def same(old: str, new: str, tolerance: float = 0.5) -> bool:
    """``old`` and ``new`` are the same chart, numbers allowed to differ by ``tolerance``.

    Charts round coordinates to 0.1, but a model fit by a numerical optimizer can move a point
    by a hair between platforms or library builds; text and structure must match exactly.
    """
    if old == new:
        return True
    if NUMBER.sub("#", old) != NUMBER.sub("#", new):
        return False
    pairs = zip(NUMBER.findall(old), NUMBER.findall(new), strict=True)
    return all(abs(float(a) - float(b)) <= tolerance for a, b in pairs)


def stale(images: Path = IMAGES) -> list[str]:
    """The gallery files that are missing, out of date or no longer made."""
    charts = gallery()
    found = []
    for name, chart in charts.items():
        path = images / f"{name}.svg"
        if not path.is_file() or not same(path.read_text(encoding="utf-8"), chart.svg):
            found.append(path.name)
    made = {f"{name}.svg" for name in charts}
    found += sorted(p.name for p in images.glob("*.svg") if p.name not in made)
    return found


def main(argv: list[str]) -> int:
    if argv == ["--check"]:
        found = stale()
        for name in found:
            print(f"out of date: docs/images/{name}")
        if found:
            print("run: uv run python scripts/make_gallery.py")
        return 1 if found else 0
    if argv:
        print(__doc__)
        return 2
    IMAGES.mkdir(parents=True, exist_ok=True)
    charts = gallery()
    for old in IMAGES.glob("*.svg"):
        if old.stem not in charts:
            old.unlink()
    for name, chart in charts.items():
        chart.save(IMAGES / f"{name}.svg")
        print(f"docs/images/{name}.svg  {len(chart.svg.encode('utf-8')) / 1024:.1f} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
