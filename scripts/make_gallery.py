"""Write the chart gallery of docs/reports.md: one SVG per chart family, in docs/images.

Every chart comes from the repository's examples with fixed seeds, so the files only change
when the charts or the examples change. Run it from the repository root after such a change:

    uv run python scripts/make_gallery.py           # write docs/images/*.svg
    uv run python scripts/make_gallery.py --check   # exit 1 when an image is out of date

tests/test_gallery.py runs the check.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Collection
from functools import cache
from pathlib import Path

import pandas as pd

import kerteriz as kz
from kerteriz.charts import Chart

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
IMAGES = ROOT / "docs" / "images"
SAMPLES = 5000


def gallery(names: Collection[str] | None = None) -> dict[str, Chart]:
    """The gallery's charts by file name (without .svg); only those in ``names`` if given.

    What the charts are drawn from is made when a chart first needs it, so a subset that
    leaves out the forecast and prediction charts fits no forecasting or prediction model."""
    from kerteriz.sensitivity import sobol

    @cache
    def result():
        return kz.simulate(model(), SAMPLES, seed=1)

    @cache
    def model():
        return kz.Model.from_yaml(EXAMPLES / "project_cost" / "model.yaml")

    @cache
    def orders():
        return kz.Model.from_yaml(EXAMPLES / "order_quantity" / "model.yaml")

    @cache
    def tree():
        return kz.DecisionTree.from_yaml(EXAMPLES / "drill_or_not" / "tree.yaml")

    @cache
    def plan():
        schedule = kz.Schedule.from_yaml(EXAMPLES / "small_build" / "schedule.yaml")
        return schedule.simulate(SAMPLES, seed=1)

    @cache
    def site():
        return pd.read_csv(EXAMPLES / "site_productivity" / "data.csv")

    @cache
    def demand():
        data = EXAMPLES / "monthly_demand" / "data.csv"
        return kz.forecast(data, "demand", time="month", seed=7)

    @cache
    def fit():
        history = pd.read_csv(EXAMPLES / "project_cost" / "data" / "history.csv")
        return kz.fit(history["delay_days"])

    @cache
    def predictor():
        return kz.train(site(), "output_m2", seed=1)

    makers: dict[str, Callable[[], Chart]] = {
        "histogram": lambda: result().chart("total", target=250),
        "cumulative": lambda: result().chart("total", kind="cumulative"),
        "overlay": lambda: result().chart(
            "total", kind="overlay", compare=[kz.simulate(model(), SAMPLES, seed=2, method="mc")]
        ),
        "convergence": lambda: result().chart("total", kind="convergence"),
        "scatter": lambda: result().chart("labour", kind="scatter", y="total"),
        "tornado": lambda: result().chart("total", kind="tornado"),
        "contribution": lambda: result().chart("total", kind="contribution"),
        "spider": lambda: result().chart("total", kind="spider"),
        "sobol": lambda: sobol(
            orders().with_decisions({"order_quantity": 500}), "profit", n=256, seed=1
        ).chart(),
        "fit_density": lambda: fit().chart(name="delay_days"),
        "fit_quantile": lambda: fit().chart("quantile", name="delay_days"),
        "optimization_history": lambda: kz.optimize(orders(), n=1000, seed=1).chart(),
        "frontier": lambda: kz.frontier(orders(), "std(profit)", 5, n=1000, seed=1).chart(),
        "tree": lambda: tree().chart(),
        "risk_profile": lambda: tree().chart("risk_profile"),
        "diagram": lambda: kz.InfluenceDiagram.from_yaml(
            EXAMPLES / "drill_or_not" / "diagram.yaml"
        ).chart(),
        "schedule_plan": lambda: plan().schedule.chart(),
        "schedule_bars": lambda: plan().chart("bars"),
        "schedule_criticality": lambda: plan().chart("criticality"),
        "schedule_finish": lambda: plan().chart("finish"),
        "forecast": lambda: demand().chart(),
        "forecast_holdout": lambda: demand().chart("holdout"),
        "regression": lambda: kz.regress(
            site(), "output_m2", ["crew_size", "experience_years", "temperature_c", "shift"]
        ).chart(),
        "importance": lambda: predictor().chart(),
        "model_comparison": lambda: predictor().chart("comparison"),
    }
    if names is not None:
        unknown = set(names) - set(makers)
        if unknown:
            raise ValueError(f"no such gallery chart: {', '.join(sorted(unknown))}")
    return {name: make() for name, make in makers.items() if names is None or name in names}


NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# the prefix of a chart's ids (hatch patterns), a hash of the chart's content (kerteriz.charts)
ID_PREFIX = re.compile(r"\bkz[0-9a-f]{8}(?=h\d)")


def same(old: str, new: str, tolerance: float = 0.5, relative: float = 0.0) -> bool:
    """``old`` and ``new`` are the same chart, numbers allowed to differ by ``tolerance``, or
    by ``relative`` times the larger of the two.

    Charts round coordinates to 0.1, but a model fit by a numerical optimizer can move a point
    by a hair between platforms or library builds; text and structure must match exactly.
    The id prefix is a hash of the content, so it changes with any number and is not compared.
    """
    if old == new:
        return True
    old, new = ID_PREFIX.sub("kzID", old), ID_PREFIX.sub("kzID", new)
    if NUMBER.sub("#", old) != NUMBER.sub("#", new):
        return False
    pairs = zip(NUMBER.findall(old), NUMBER.findall(new), strict=True)
    return all(
        abs(float(a) - float(b)) <= max(tolerance, relative * max(abs(float(a)), abs(float(b))))
        for a, b in pairs
    )


# Relative tolerance per chart, on top of the absolute one of same(). model_comparison draws the
# cross validated scores of the prediction example, and its neural network's scores differ by up
# to about 1e-2 relative between OpenBLAS kernels (see tests/test_docs_cli.py, PREDICT_REL_TOL).
RELATIVE_TOLERANCE = {"model_comparison": 1e-2}


def same_chart(name: str, old: str, new: str) -> bool:
    """:func:`same`, with the chart's relative tolerance where it has one."""
    rel = RELATIVE_TOLERANCE.get(name)
    if rel is None:
        return same(old, new)
    return same(old, new, relative=rel)


def stale(images: Path = IMAGES, names: Collection[str] | None = None) -> list[str]:
    """The gallery files that are missing, out of date or no longer made; with ``names``,
    only those charts are checked, and files no longer made are not looked for."""
    charts = gallery(names)
    found = []
    for name, chart in charts.items():
        path = images / f"{name}.svg"
        if not path.is_file() or not same_chart(name, path.read_text(encoding="utf-8"), chart.svg):
            found.append(path.name)
    made = {f"{name}.svg" for name in charts}
    if names is None:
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
