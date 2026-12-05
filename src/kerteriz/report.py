"""Self contained HTML reports of kerteriz results.

:func:`build_report` turns a saved result folder or an analysis object into one HTML file:
inline CSS and inline SVG charts, no script, no external address of any kind and no web
font, so it opens anywhere, offline. It follows the reader's light or dark setting, reads on
a phone and prints with each section on a new page.

A report holds a header with the kerteriz mark and the title, a "what was run" box, the key
numbers, the charts with a one sentence caption each, the full tables and the text of the
model, tree, diagram or schedule file in a collapsed block. Everything that comes from a
user's file is escaped. A saved predictor is described from its ``info.json`` only; its
pickled file is never loaded.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import Any

import pandas as pd

from kerteriz import __version__
from kerteriz.charts import DARK, LIGHT, Chart, _esc, format_number, format_percent

__all__ = ["REPORT_KINDS", "Report", "build_report", "mark_svg"]

REPORT_KINDS = (
    "simulation",
    "optimization",
    "frontier",
    "tree",
    "diagram",
    "schedule",
    "forecast",
    "fit",
    "regression",
    "predictor",
)
MAX_OUTPUT_CHARTS = 4  # histograms of at most this many outputs
MAX_KEY_ROWS = 8

# The kerteriz mark (assets/brand/kerteriz-mark.svg) with its colours as classes, so that it
# follows the light and dark palette; tests/test_report.py checks it against the file.
MARK = (
    '<circle cx="64" cy="64" r="44.00" class="mk mt"/>'
    '<line x1="64.00" y1="25.00" x2="64.00" y2="15.00" class="mk mt"/>'
    '<line x1="103.00" y1="64.00" x2="113.00" y2="64.00" class="mk mt"/>'
    '<line x1="64.00" y1="103.00" x2="64.00" y2="113.00" class="mk mt"/>'
    '<line x1="25.00" y1="64.00" x2="15.00" y2="64.00" class="mk mt"/>'
    '<line x1="20.00" y1="63.35" x2="82.48" y2="74.37" class="mk mw"/>'
    '<circle cx="20.00" cy="63.35" r="5.20" class="mf"/>'
    '<line x1="84.33" y1="24.98" x2="45.38" y2="74.83" class="mk mw"/>'
    '<circle cx="84.33" cy="24.98" r="5.20" class="mf"/>'
    '<line x1="86.33" y1="101.91" x2="62.53" y2="43.02" class="mk mw"/>'
    '<circle cx="86.33" cy="101.91" r="5.20" class="mf"/>'
    '<polygon points="50.20,68.67 65.16,49.52 74.64,72.98" class="ma"/>'
    '<circle cx="63.33" cy="63.73" r="2.60" class="mc"/>'
)


def mark_svg(size: int = 44) -> str:
    """The kerteriz mark as inline SVG of ``size`` pixels, coloured by the page's CSS."""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 128 128" class="mark" aria-hidden="true">{MARK}</svg>'
    )


def _variables(palette: Mapping[str, str]) -> str:
    return ";".join(f"--kz-{k}:{v}" for k, v in palette.items())


CSS = f"""\
:root{{{_variables(LIGHT)};--kz-panel:#f4f6f9;--kz-line:#d9dee5;color-scheme:light dark}}
@media (prefers-color-scheme:dark){{:root{{{_variables(DARK)};--kz-panel:#17212c;\
--kz-line:#2c3846}}}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--kz-bg);color:var(--kz-fg);\
font:15px/1.5 system-ui,sans-serif}}
header,main,footer{{max-width:980px;margin:0 auto;padding:0 16px}}
header{{display:flex;align-items:center;gap:14px;padding-top:20px;padding-bottom:8px;\
border-bottom:3px solid var(--kz-c1)}}
header p{{margin:0;color:var(--kz-mu);font-size:13px;letter-spacing:.04em}}
h1{{margin:0;font-size:24px;line-height:1.25;overflow-wrap:anywhere}}
h2{{font-size:19px;margin:28px 0 10px;padding-bottom:4px;border-bottom:1px solid var(--kz-line)}}
h3{{font-size:16px;margin:18px 0 6px}}
.mark .mk{{fill:none;stroke:var(--kz-c0);stroke-linecap:round}}
.mark .mt{{stroke-width:2.2px;stroke-opacity:.45}}
.mark .mw{{stroke-width:4.4px}}
.mark .mf{{fill:var(--kz-c0)}}
.mark .ma{{fill:var(--kz-c1);fill-opacity:.9;stroke:var(--kz-c1);stroke-width:1.6px;\
stroke-linejoin:round}}
.mark .mc{{fill:#0E2A47}}
.run{{background:var(--kz-panel);border-left:4px solid var(--kz-c0);padding:10px 14px;\
margin-top:18px}}
.run dl{{display:grid;grid-template-columns:max-content 1fr;gap:2px 14px;margin:0}}
.run dt{{color:var(--kz-mu)}}
.run dd{{margin:0;overflow-wrap:anywhere}}
.scroll{{overflow-x:auto;max-width:100%}}
table{{border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}}
th,td{{padding:4px 10px;border-bottom:1px solid var(--kz-line);text-align:right;\
vertical-align:top;white-space:nowrap}}
.key td{{white-space:normal}}
th{{background:var(--kz-panel)}}
th:first-child,td:first-child{{text-align:left}}
td.t{{text-align:left}}
.key td:first-child{{color:var(--kz-mu)}}
figure{{margin:16px 0 22px;break-inside:avoid;page-break-inside:avoid}}
figure svg{{max-width:100%;height:auto;display:block}}
figcaption{{color:var(--kz-mu);font-size:13px;margin-top:4px}}
details{{background:var(--kz-panel);padding:8px 12px}}
summary{{cursor:pointer;font-weight:600}}
pre{{overflow-x:auto;font-size:12px;line-height:1.45;margin:8px 0 0}}
.note{{color:var(--kz-mu);font-size:13px}}
footer{{color:var(--kz-mu);font-size:12px;margin-top:30px;padding-top:10px;\
padding-bottom:24px;border-top:1px solid var(--kz-line)}}
@media (max-width:600px){{body{{font-size:14px}}h1{{font-size:20px}}}}
@media print{{body{{font-size:11pt}}header,main,footer{{max-width:none}}\
main>section{{break-before:page;page-break-before:always}}\
main>section:first-child{{break-before:auto;page-break-before:auto}}\
details pre{{white-space:pre-wrap}}}}
"""


# ---------------------------------------------------------------------------
# The report model: what goes in, before it is written as HTML
# ---------------------------------------------------------------------------


@dataclass
class Report:
    """The content of a report: a kind, a title, the run information, the key numbers, the
    charts with their captions, the tables and the file text. :meth:`html` writes it."""

    kind: str
    title: str
    run: dict[str, Any] = field(default_factory=dict)
    key: list[tuple[str, str]] = field(default_factory=list)
    charts: list[tuple[Chart, str]] = field(default_factory=list)
    tables: list[tuple[str, pd.DataFrame]] = field(default_factory=list)
    file_name: str | None = None
    file_text: str | None = None
    notes: list[str] = field(default_factory=list)

    def chart(self, chart: Chart, caption: str) -> None:
        self.charts.append((chart, caption))

    def table(self, title: str, frame: pd.DataFrame | None) -> None:
        if frame is not None and len(frame):
            self.tables.append((title, frame))

    def html(self) -> str:
        """The report as one HTML document."""
        parts = [
            "<!DOCTYPE html>",
            '<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width,initial-scale=1">',
            '<meta name="color-scheme" content="light dark">',
            f'<meta name="generator" content="kerteriz {_esc(__version__)}">',
            f"<title>{_esc(self.title)}</title><style>{CSS}</style></head><body>",
            f"<header>{mark_svg()}<div><p>kerteriz report · {_esc(self.kind)}</p>",
            f"<h1>{_esc(self.title)}</h1></div></header><main>",
            '<section class="run" id="run"><h2>What was run</h2><dl>',
        ]
        for label, value in self.run.items():
            if value is None or value == "":
                continue
            parts.append(f"<dt>{_esc(label)}</dt><dd>{_esc(_text(value))}</dd>")
        parts.append("</dl></section>")
        if self.key:
            parts.append('<section id="key"><h2>Key numbers</h2><div class="scroll">')
            parts.append('<table class="key"><tbody>')
            parts += [f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>" for k, v in self.key]
            parts.append("</tbody></table></div>")
            parts += [f'<p class="note">{_esc(n)}</p>' for n in self.notes]
            parts.append("</section>")
        if self.charts:
            parts.append('<section id="charts"><h2>Charts</h2>')
            for chart, caption in self.charts:
                parts.append(f"<figure>{_inline(chart.svg)}<figcaption>{_esc(caption)}")
                parts.append("</figcaption></figure>")
            parts.append("</section>")
        if self.tables:
            parts.append('<section id="tables"><h2>Tables</h2>')
            for title, frame in self.tables:
                parts.append(f"<h3>{_esc(title)}</h3>{html_table(frame)}")
            parts.append("</section>")
        if self.file_text is not None:
            name = self.file_name or "file"
            parts.append(
                f'<section id="file"><h2>File</h2><details><summary>{_esc(name)}</summary>'
                f"<pre>{_esc(self.file_text)}</pre></details></section>"
            )
        parts.append(
            f"</main><footer>Made with kerteriz {_esc(__version__)}. This file is complete in "
            "itself: it loads nothing from a network and runs no script.</footer></body>"
            "</html>\n"
        )
        return "\n".join(parts)


def _inline(svg: str) -> str:
    """An SVG chart for inline use in HTML: the same text without its trailing newline."""
    return svg.rstrip("\n")


def _text(value: Any) -> str:
    if isinstance(value, float | int) and not isinstance(value, bool):
        return format_number(value, 6) if isinstance(value, float) else f"{value:,}"
    if isinstance(value, Mapping):
        return ", ".join(f"{k} = {_text(v)}" for k, v in value.items())
    if isinstance(value, list | tuple):
        return ", ".join(_text(v) for v in value)
    return str(value)


def _cell(value: Any) -> tuple[str, bool]:
    """A table cell as text, and whether it is text (left aligned) rather than a number."""
    from kerteriz.commands import number

    if value is None:
        return "", True
    if isinstance(value, bool):
        return str(value), True
    if isinstance(value, int | float):
        return number(value), False
    try:
        import numpy as np

        if isinstance(value, np.bool_):
            return str(bool(value)), True
        if isinstance(value, np.integer | np.floating):
            return number(value), False
    except ImportError:  # pragma: no cover - numpy is a dependency
        pass
    if isinstance(value, pd.Timestamp | dt.date):
        return value.isoformat()[:10] if _is_day(value) else value.isoformat(), True
    if value is pd.NaT:
        return "", True
    if isinstance(value, Mapping):
        return ", ".join(f"{k} {_cell(v)[0]}" for k, v in value.items()), True
    if isinstance(value, list | tuple):
        return ", ".join(_cell(v)[0] for v in value), True
    return str(value), True


def _is_day(value: Any) -> bool:
    if isinstance(value, pd.Timestamp):
        return value == value.normalize()
    return not isinstance(value, dt.datetime) or value.time() == dt.time()


def html_table(frame: pd.DataFrame) -> str:
    """A DataFrame as an HTML table inside a horizontally scrolling box; every header and
    cell escaped, numbers with six significant digits."""
    index = frame.index
    default = isinstance(index, pd.RangeIndex) and index.start == 0 and index.name is None
    head = [] if default else [str(index.name or "")]
    head += [str(c) for c in frame.columns]
    out = ['<div class="scroll"><table><thead><tr>']
    out += [f"<th>{_esc(h)}</th>" for h in head]
    out.append("</tr></thead><tbody>")
    for label, row in zip(index, frame.itertuples(index=False, name=None), strict=True):
        out.append("<tr>")
        values = ([] if default else [label]) + list(row)
        for value in values:
            text, is_text = _cell(value)
            if isinstance(value, float) and math.isnan(value):
                text, is_text = "n/a", False
            out.append(f'<td class="t">{_esc(text)}</td>' if is_text else f"<td>{_esc(text)}</td>")
        out.append("</tr>")
    out.append("</tbody></table></div>")
    return "".join(out)


# ---------------------------------------------------------------------------
# Building the content of each kind
# ---------------------------------------------------------------------------


def _percentile_words(qs: Sequence[float]) -> str:
    words = [f"{q:g}th" for q in qs]
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def _run_box(info: Mapping[str, Any], file: str | None, kind: str) -> dict[str, Any]:
    return {
        "file": file,
        "kind": kind,
        "model": info.get("model"),
        "samples": info.get("n"),
        "method": info.get("method"),
        "seed": info.get("seed"),
        "kerteriz version": info.get("kerteriz_version") or __version__,
        "time": info.get("timestamp") or _now(),
    }


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds") + " (report made)"


def _numeric_outputs(result: Any) -> list[str]:
    out = []
    for name in result.output_names:
        if str(result.samples[name].dtype) != "bool" and result.samples[name].nunique() > 1:
            out.append(name)
    return out


def _simulation(report: Report, result: Any) -> None:
    """Key numbers, charts and tables of a simulation result."""
    info = result.info
    summary = result.summary()
    n = result.n
    for name in result.output_names[:MAX_KEY_ROWS]:
        row = summary.loc[name]
        if str(result.samples[name].dtype) == "bool":
            report.key.append((f"P({name})", format_percent(float(row["mean"]))))
        else:
            report.key.append(
                (
                    name,
                    f"mean {format_number(row['mean'])}, P10 {format_number(row['p10'])}, "
                    f"P50 {format_number(row['p50'])}, P90 {format_number(row['p90'])}",
                )
            )
    outputs = _numeric_outputs(result)
    for name in outputs[:MAX_OUTPUT_CHARTS]:
        report.chart(
            result.chart(name),
            f"Histogram of {name} over {n:,} samples, with the 10th, 50th and 90th "
            "percentiles marked.",
        )
    if outputs:
        first = outputs[0]
        report.chart(
            result.chart(first, kind="cumulative"),
            f"Cumulative probability of {first}: the share of samples at or below each value.",
        )
        report.chart(
            result.chart(first, kind="convergence"),
            f"Running mean of {first} as the number of samples grows, with the final value "
            "and a band of 1% around it.",
        )
        varying = [i for i in result.input_names if result.samples[i].nunique() > 1]
        if varying:
            tornado = result.tornado(first)
            report.chart(
                result.chart(first, kind="tornado"),
                f"Mean of {first} over the samples where each input is at or below its 10th "
                "percentile and at or above its 90th, inputs ordered by the swing between "
                "the two.",
            )
            report.chart(
                result.chart(first, kind="contribution"),
                f"Share of the variance of {first} attributed to each input by a regression "
                "on ranks, with the direction of its effect.",
            )
            sensitivity = result.sensitivity(first)
            report.table(f"Sensitivity of {first}", sensitivity)
            report.table(f"Tornado of {first} (from the samples)", tornado)
        pair = _strongest_pair(info.get("correlation"), result.samples.columns)
        if pair is not None:
            a, b = pair
            report.chart(
                result.chart(a, kind="scatter", y=b),
                f"Samples of {a} and {b} counted in a grid of cells, with their achieved "
                "rank correlation.",
            )
    report.tables.insert(0, ("Summary", summary))
    if info.get("correlation"):
        names = list(info["correlation"].get("names") or [])
        names = [x for x in names if x in result.samples]
        if len(names) > 1:
            report.table("Achieved rank correlation", result.correlation("spearman", names))


def _strongest_pair(correlation: Any, columns: Any) -> tuple[str, str] | None:
    """The pair of sampled inputs with the strongest requested correlation, if any."""
    if not isinstance(correlation, Mapping):
        return None
    names = list(correlation.get("names") or [])
    matrix = correlation.get("requested") or []
    best: tuple[float, str, str] | None = None
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            try:
                value = abs(float(matrix[i][j]))
            except (IndexError, TypeError, ValueError):
                continue
            if value > 0 and a in columns and b in columns and (best is None or value > best[0]):
                best = (value, a, b)
    return None if best is None else (best[1], best[2])


def _from_result(result: Any, file: str | None, report_kind: str | None = None) -> Report:
    info = result.info
    if result.schedule is not None:
        simulation = result.schedule.simulate(result.n, result.method, result.seed)
        return _from_schedule(simulation, file, text=None)
    kind = "decision tree simulation" if info.get("kind") == "decision_tree" else "simulation"
    report = Report("simulation", f"Simulation of {info.get('model')}")
    report.run = _run_box(info, file, kind)
    if info.get("kind") == "decision_tree":
        report.run["mode"] = info.get("mode")
    _simulation(report, result)
    if result.tree is not None:
        solution = result.tree.solve()
        report.chart(
            result.tree.chart(solution=solution),
            f"The tree {result.tree.name} solved with its base parameter values: values, "
            "probabilities and chosen branches.",
        )
    if result.model is not None:
        try:
            report.file_text = result.model.to_yaml()
            report.file_name = "model.yaml"
        except Exception:  # noqa: BLE001 - a model with Python callables has no YAML
            report.notes.append("The model has Python callable outputs and no file text.")
    elif result.tree is not None:
        report.file_text, report.file_name = result.tree.to_yaml(), "tree.yaml"
    return report


def _from_schedule(simulation: Any, file: str | None, text: str | None) -> Report:
    result = simulation.result
    plan = simulation.schedule
    base = simulation.baseline
    report = Report("schedule", f"Schedule risk of {plan.name}")
    report.run = _run_box(result.info, file, "schedule simulation")
    report.run["model"] = plan.name
    report.run["start"] = plan.start.isoformat() if plan.start else "none (working days)"
    report.key.append(("baseline duration", f"{format_number(base.duration)} working days"))
    if base.finish_date is not None:
        report.key.append(("baseline finish", base.finish_date.isoformat()))
    report.key.append(
        ("probability of finishing within the baseline",
         format_percent(simulation.baseline_probability))
    )  # fmt: skip
    durations = result.percentile("duration", [50, 80, 90])
    report.key.append(
        ("duration P50, P80, P90",
         ", ".join(format_number(v) for v in durations) + " working days")
    )  # fmt: skip
    if plan.start is not None:
        dates = simulation.finish_dates([50, 80, 90])
        report.key.append(("finish P50, P80, P90", ", ".join(d.isoformat() for d in dates)))
    report.key.append(("baseline cost", format_number(base.cost)))
    cost = result.percentile("cost", [50, 80])
    report.key.append(("cost P50, P80", ", ".join(format_number(v) for v in cost)))
    report.key.append(("critical path", " → ".join(base.critical_tasks)))
    report.chart(
        simulation.chart("bars"),
        "Baseline and 80th percentile start and finish of each task, with the tasks critical "
        "in the baseline hatched and milestones as diamonds.",
    )
    report.chart(
        simulation.chart("criticality"),
        f"Share of the {result.n:,} samples in which each task is on the critical path.",
    )
    report.chart(
        simulation.chart("finish"),
        "Cumulative probability of the project finish, with the baseline finish marked.",
    )
    if result.samples["cost"].nunique() > 1:
        report.chart(
            result.chart("cost"),
            f"Histogram of the project cost over {result.n:,} samples, with the 10th, 50th "
            "and 90th percentiles marked.",
        )
    report.table("Tasks", simulation.tasks)
    report.table("Start and finish per task (P80)", simulation.gantt(80))
    report.table("Baseline critical path", base.table)
    report.table("Summary", result.summary())
    report.file_text = text if text is not None else plan.to_yaml()
    report.file_name = "schedule.yaml"
    return report


def _from_tree(obj: Any, file: str | None, diagram: bool) -> Report:
    if diagram:
        solution, tree = obj.solve()
    else:
        tree, solution = obj, obj.solve()
    kind = "diagram" if diagram else "tree"
    report = Report(kind, f"{'Influence diagram' if diagram else 'Decision tree'} {obj.name}")
    report.run = {
        "file": file,
        "kind": "influence diagram" if diagram else "decision tree",
        "model": obj.name,
        "objective": obj.objective,
        "method": "roll back of expected values",
        "kerteriz version": __version__,
        "time": _now(),
    }
    what = "certainty equivalent" if solution.utility else "expected value"
    report.key.append((what, format_number(solution.value, 6)))
    for path, node, choice in zip(
        solution.policy["path"], solution.policy["node"], solution.policy["choice"], strict=True
    ):
        report.key.append((f"decision {node}" if path == node else f"decision {path}", choice))
    if diagram:
        report.chart(
            obj.chart(),
            "The diagram's decisions, chance and value nodes, with dependence arcs solid and "
            "information arcs dashed.",
        )
    report.chart(
        tree.chart(solution=solution),
        "The tree rolled back: each node's value, each branch's probability and value, and "
        "the chosen decision branches drawn thick.",
    )
    report.chart(
        solution.chart(title=f"Risk profile of {obj.name}"),
        "Cumulative probability of the end values reached under the chosen policy.",
    )
    policy = solution.policy.copy()
    report.table("Policy", policy)
    report.table("Nodes", solution.nodes)
    report.table("Risk profile", solution.risk_profile())
    report.file_text = obj.to_yaml()
    report.file_name = "diagram.yaml" if diagram else "tree.yaml"
    return report


def _from_optimization(info: Mapping[str, Any], file: str | None, model_text: str | None) -> Report:
    objective = info.get("objective") or {}
    label = objective.get("label") or objective.get("output") or "objective"
    report = Report("optimization", f"Optimization of {info.get('model')}")
    report.run = _run_box(info, file, "optimization")
    report.run["samples"] = info.get("n")
    report.key.append(
        (f"{label} ({objective.get('goal')})", format_number(objective.get("value"), 6))
    )
    if objective.get("value_out_of_sample") is not None:
        report.key.append(
            (f"{label} on fresh samples", format_number(objective["value_out_of_sample"], 6))
        )
    report.key.append(("feasible", str(info.get("feasible"))))
    report.key.append(("evaluations", f"{info.get('evaluations'):,}"))
    for name, value in (info.get("decisions") or {}).items():
        report.key.append((f"decision {name}", _text(value)))
    history = pd.DataFrame(info.get("history") or [])
    if len(history) and {"evaluations", "objective"} <= set(history.columns):
        from kerteriz.charts import history_chart

        report.chart(
            history_chart(history, objective=str(label)),
            f"Best feasible {label} found so far against the number of evaluations, with "
            "the start of each stage of the search marked.",
        )
    report.table(
        "Decisions", pd.DataFrame({"decision": list(info.get("decisions") or {}),
                                   "value": list((info.get("decisions") or {}).values())})
    )  # fmt: skip
    report.table("Constraints", pd.DataFrame(info.get("constraints") or []))
    report.table("Search history", history)
    report.file_text, report.file_name = model_text, "model.yaml"
    return report


def _from_frontier(front: Any, file: str | None) -> Report:
    table = front.table
    report = Report("frontier", f"Efficient frontier of {table.attrs.get('objective')}")
    first = front.results[0] if front.results else None
    report.run = {
        "file": file,
        "kind": "efficient frontier",
        "model": first.model.name if first is not None else None,
        "risk": table.attrs.get("risk"),
        "objective": table.attrs.get("objective"),
        "method": first.method if first is not None else None,
        "seed": first.seed if first is not None else None,
        "kerteriz version": __version__,
        "time": first.timestamp if first is not None else _now(),
    }
    report.key.append(("points", str(len(table))))
    report.key.append(
        ("efficient points", str(int((table["feasible"] & ~table["dominated"]).sum())))
    )
    report.chart(
        front.chart(),
        "Objective against the risk measure at each point of the frontier, efficient points "
        "joined, dominated points hollow and infeasible points crossed.",
    )
    report.table("Frontier", table)
    if first is not None:
        try:
            report.file_text, report.file_name = first.model.to_yaml(), "model.yaml"
        except Exception:  # noqa: BLE001 - a model with Python callables has no YAML
            pass
    return report


def _from_forecast(f: Any, file: str | None) -> Report:
    s = f.series
    report = Report("forecast", f"Forecast of {s.name}")
    report.run = {
        "file": file,
        "kind": "forecast",
        "model": s.name,
        "samples": f"{len(s)} values" + (f", {s.frequency}" if s.frequency else ""),
        "method": f"{f.chosen}, {f.model}" + (" (chosen on the holdout)" if f.auto else ""),
        "seed": f.seed,
        "kerteriz version": __version__,
        "time": _now(),
    }
    acc = f.accuracy.loc[f.chosen]
    report.key.append(("method", f"{f.chosen} ({f.model})"))
    report.key.append(
        (f"scaled error on the last {f.holdout} values", format_number(acc["mase"], 3))
    )
    for _, row in f.table.iloc[[0, -1]].iterrows():
        when = f" ({str(row['time'])[:10]})" if "time" in f.table else ""
        report.key.append(
            (f"step {int(row['step'])}{when}",
             f"{format_number(row['mean'])}, {format_percent(f.level)} interval "
             f"{format_number(row['lower'])} to {format_number(row['upper'])}")
        )  # fmt: skip
    report.chart(
        f.chart(),
        f"The series, the forecast mean {f.horizon} steps ahead and its "
        f"{format_percent(f.level)} interval.",
    )
    report.chart(
        f.chart("holdout"),
        f"The last {f.holdout} values against the forecast of {f.chosen} fitted without them.",
    )
    report.table("Forecast", f.table)
    report.table("Accuracy on the holdout", f.accuracy)
    report.notes.append(f.text())
    return report


def _from_fit(fit: Any, file: str | None) -> Report:
    report = Report("fit", f"Distribution fit, best {fit.best_name}")
    report.run = {
        "file": file,
        "kind": "distribution fit",
        "samples": f"{fit.values.size:,} values",
        "method": f"maximum likelihood, ranked by {fit.criterion}",
        "kerteriz version": __version__,
        "time": _now(),
    }
    report.key.append(("best family", fit.best_name))
    report.key.append(("parameters", _text(fit.best.params)))
    report.key.append(("criterion", fit.criterion))
    report.chart(
        fit.chart(),
        "Histogram of the values as a density, with the density of the best ranked fitted "
        "families.",
    )
    report.chart(
        fit.chart("quantile"),
        f"Quantiles of the values against those of the fitted {fit.best_name}, from 1% to "
        "99%, with the line where they are equal.",
    )
    report.table("Ranking", fit.table)
    return report


def _from_regression(reg: Any, file: str | None) -> Report:
    report = Report("regression", f"{reg.kind.capitalize()} regression of {reg.y}")
    report.run = {
        "file": file,
        "kind": f"{reg.kind} regression",
        "model": f"{reg.y} from {', '.join(reg.x)}",
        "samples": f"{reg.n:,} rows ({reg.dropped} dropped)",
        "kerteriz version": __version__,
        "time": _now(),
    }
    for name, value in reg.fit.items():
        report.key.append((str(name), format_number(value, 4)))
    report.chart(
        reg.chart(),
        f"Each coefficient's estimate with its {format_percent(reg.level)} confidence "
        "interval, and a line at zero.",
    )
    report.table("Coefficients", reg.coefficients)
    report.table("Fit", reg.fit.to_frame("value"))
    if len(reg.vif):
        report.table("Variance inflation", reg.vif.to_frame("vif"))
    return report


def _from_predictor(p: Any, file: str | None) -> Report:
    report = Report("predictor", f"Prediction of {p.target}")
    report.run = {
        "file": file,
        "kind": f"predictor ({p.kind})",
        "model": f"{p.target} from {', '.join(map(str, p.features))}",
        "method": p.chosen,
        "seed": p.seed,
        "kerteriz version": __version__,
        "time": _now(),
    }
    for k, v in p.test.items():
        if k != "confusion":
            report.key.append((f"test {k}", format_number(v, 4)))
    report.chart(
        p.chart("comparison"),
        f"Cross validated {p.metric} of each method, lower is better, with the chosen method "
        "marked.",
    )
    report.chart(
        p.chart("importance"),
        "Increase in the test error when each feature is shuffled, with one standard "
        "deviation over the repeats.",
    )
    report.table("Method comparison", p.comparison)
    report.table("Importance", p.importance())
    if "confusion" in p.test:
        report.table("Confusion (actual by row, predicted by column)", p.test["confusion"])
    report.notes.append(p.text())
    return report


def _from_predictor_info(info: Mapping[str, Any], file: str | None) -> Report:
    from kerteriz.charts import comparison_chart

    report = Report("predictor", f"Prediction of {info.get('target')}")
    report.run = {
        "file": file,
        "kind": f"predictor ({info.get('kind')}), from info.json; the predictor is not loaded",
        "model": f"{info.get('target')} from {', '.join(map(str, info.get('features') or []))}",
        "method": info.get("chosen"),
        "seed": info.get("seed"),
        "kerteriz version": info.get("kerteriz") or __version__,
        "time": _now(),
    }
    for k, v in (info.get("test") or {}).items():
        report.key.append((f"test {k}", format_number(v, 4)))
    cv = info.get("cross_validation") or {}
    if cv:
        table = pd.DataFrame({"cv_mean": [float(v) for v in cv.values()]},
                             index=pd.Index([str(k) for k in cv], name="method"))  # fmt: skip
        metric = "log loss" if info.get("kind") == "classification" else "root mean squared error"
        report.chart(
            comparison_chart(table, metric=metric, chosen=str(info.get("chosen"))),
            "Cross validated score of each method, lower is better, with the chosen method marked.",
        )
        report.table("Cross validation", table)
    report.table("Test", pd.DataFrame({"value": info.get("test") or {}}))
    return report


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _folder(path: Path, title: str | None) -> Report:
    if (path / "samples.parquet").is_file():
        from kerteriz.simulation import Result

        result = Result.load(path)
        report = _from_result(result, str(path))
        for name in ("model.yaml", "tree.yaml", "schedule.yaml"):
            if (path / name).is_file():
                report.file_text = (path / name).read_text(encoding="utf-8")
                report.file_name = name
        return report
    if (path / "run.json").is_file():
        run = json.loads((path / "run.json").read_text(encoding="utf-8"))
        info = run["run"]
        model = path / "model.yaml"
        text = model.read_text(encoding="utf-8") if model.is_file() else None
        return _from_optimization(info, str(path), text)
    if (path / "info.json").is_file():
        info = json.loads((path / "info.json").read_text(encoding="utf-8"))
        return _from_predictor_info(info, str(path))
    raise ValueError(f"{path} holds no saved result (samples.parquet, run.json or info.json)")


def content(source: Any, *, file: str | None = None, text: str | None = None) -> Report:
    """The :class:`Report` of ``source`` (see :func:`build_report`), before it is written."""
    from kerteriz.decision_tree import DecisionTree, TreeSimulation
    from kerteriz.fitting import FitResult
    from kerteriz.forecasting import Forecast
    from kerteriz.influence_diagram import InfluenceDiagram
    from kerteriz.optimization import Frontier, OptimizationResult
    from kerteriz.regression import Regression
    from kerteriz.schedule import ScheduleSimulation
    from kerteriz.simulation import Result

    if isinstance(source, str | PathLike):
        path = Path(source)
        if not path.is_dir():
            raise ValueError(
                f"{path} is not a saved result folder; run a model, tree, diagram or schedule "
                "file with `kerteriz report FILE`, or pass the analysis object"
            )
        report = _folder(path, None)
    elif isinstance(source, TreeSimulation):
        report = _from_result(source.result, file)
    elif isinstance(source, Result):
        report = _from_result(source, file)
    elif isinstance(source, ScheduleSimulation):
        report = _from_schedule(source, file, text)
    elif isinstance(source, OptimizationResult):
        try:
            model_text = source.model.to_yaml()
        except Exception:  # noqa: BLE001 - a model with Python callables has no YAML
            model_text = None
        report = _from_optimization(source.info, file, model_text)
    elif isinstance(source, Frontier):
        report = _from_frontier(source, file)
    elif isinstance(source, DecisionTree):
        report = _from_tree(source, file, diagram=False)
    elif isinstance(source, InfluenceDiagram):
        report = _from_tree(source, file, diagram=True)
    elif isinstance(source, Forecast):
        report = _from_forecast(source, file)
    elif isinstance(source, FitResult):
        report = _from_fit(source, file)
    elif isinstance(source, Regression):
        report = _from_regression(source, file)
    elif type(source).__name__ == "Predictor":
        report = _from_predictor(source, file)
    else:
        raise TypeError(
            "build_report takes a saved result folder or a kerteriz result: Result, "
            "TreeSimulation, OptimizationResult, Frontier, DecisionTree, InfluenceDiagram, "
            f"ScheduleSimulation, Forecast, FitResult, Regression or Predictor; got "
            f"{type(source).__name__}"
        )
    if text is not None:
        report.file_text = text
        if file is not None:
            report.file_name = Path(file).name
    return report


def build_report(
    source: Any, title: str | None = None, *, file: str | None = None, text: str | None = None
) -> str:
    """The HTML text of a self contained report of ``source``.

    ``source`` is a folder saved by ``save`` (a simulation, optimization or predictor) or an
    analysis object: a :class:`kerteriz.Result` or ``TreeSimulation``, an
    ``OptimizationResult`` or ``Frontier``, a ``DecisionTree`` or ``InfluenceDiagram``
    (solved with its file values), a ``ScheduleSimulation``, a ``Forecast``, a ``FitResult``,
    a ``Regression`` or a ``Predictor``. ``title`` replaces the default title; ``file`` names
    the file that was run and ``text`` gives its text for the report's file block.

    The HTML has inline CSS and inline SVG, no script, no external address and no web font.
    Write it with ``Path("report.html").write_text(html, encoding="utf-8")``.
    """
    report = content(source, file=file, text=text)
    if title is not None:
        report.title = str(title)
    return report.html()


def chart_count(html_text: str) -> int:
    """The number of charts in a report's HTML."""
    return len(re.findall(r"<figure>", html_text))
