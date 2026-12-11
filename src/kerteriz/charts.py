"""Charts as SVG text, written by kerteriz itself: no plotting library, no script.

Every chart is a :class:`Chart`: the SVG text, ``save(path)``, ``_repr_svg_`` for notebooks
and ``data``, the numbers it drew as a DataFrame. Charts are drawn from binned or summarized
data (histogram counts, percentiles, tables), never from raw samples, so a chart stays small
whatever the sample size.

Colours and the font come from CSS variables inside the SVG, with a light and a dark palette
chosen by ``prefers-color-scheme``. The primary colour is the brand navy and the accent the
brand amber. The categorical colours stay apart for the common forms of colour blindness,
and the key distinction of every chart is also carried by a label, a dash pattern, a hatch or
a shape. Every text is escaped, and coordinates are rounded to a tenth of a pixel, so the
same input gives byte identical SVG on every platform.

The functions below take plain data (arrays and tables). The analysis objects call them
through one ``chart`` method each, such as ``result.chart("total", kind="histogram")``.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import html
import math
import re
from collections.abc import Iterable, Mapping, Sequence
from os import PathLike
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

__all__ = [
    "Chart",
    "coefficient_chart",
    "column_chart",
    "comparison_chart",
    "contribution_chart",
    "convergence_chart",
    "criticality_chart",
    "cumulative_chart",
    "diagram_chart",
    "distribution_chart",
    "finish_chart",
    "fit_chart",
    "fit_result_chart",
    "forecast_chart",
    "format_number",
    "format_percent",
    "frequency_chart",
    "frontier_chart",
    "histogram_chart",
    "history_chart",
    "holdout_chart",
    "importance_chart",
    "nice_ticks",
    "overlay_chart",
    "plan_chart",
    "predictor_chart",
    "quantile_chart",
    "result_chart",
    "risk_profile_chart",
    "scatter_chart",
    "schedule_chart",
    "schedule_simulation_chart",
    "sobol_chart",
    "spider_chart",
    "tornado_chart",
    "tree_chart",
    "tree_solution_chart",
]

WIDTH = 640
HEIGHT = 360
DEFAULT_BINS = 40
SERIES = 6  # categorical colours and dash patterns before they repeat
DASHES = ("", "6 3", "2 3", "8 3 2 3", "1 2", "10 4")
FONT_SIZE = 12
CHAR_WIDTH = 0.6  # average glyph width of the sans serif font, in font sizes
MAX_LABEL = 28  # characters of a category label before it is shortened

NAVY = "#0E2A47"
AMBER = "#F5A524"

# light palette, then the dark palette for prefers-color-scheme: dark
LIGHT = {
    "bg": "#ffffff",
    "fg": "#1b2430",
    "mu": "#5a6676",
    "gr": "#e4e8ee",
    "ax": "#8a96a3",
    "c0": NAVY,
    "c1": AMBER,
    "c2": "#009E73",
    "c3": "#D55E00",
    "c4": "#CC79A7",
    "c5": "#56B4E9",
}
DARK = {
    "bg": "#0f1720",
    "fg": "#e8eef5",
    "mu": "#a7b3c0",
    "gr": "#26313d",
    "ax": "#6b7785",
    "c0": "#a9c7ea",
    "c1": AMBER,
    "c2": "#3fc1a0",
    "c3": "#f07f3c",
    "c4": "#e39bc5",
    "c5": "#56B4E9",
}


def _variables(palette: Mapping[str, str]) -> str:
    return ";".join(f"--kz-{k}:{v}" for k, v in palette.items())


STYLE = (
    f".kz{{{_variables(LIGHT)};font-family:system-ui,sans-serif}}"
    f"@media (prefers-color-scheme:dark){{.kz{{{_variables(DARK)}}}}}"
    ".kz text{fill:var(--kz-fg);font-size:12px}"
    ".kz .mu{fill:var(--kz-mu)}"
    ".kz .ti{font-size:15px;font-weight:600}"
    ".kz .sm{font-size:11px}"
    ".kz .b{font-weight:600}"
    ".kz .ha{paint-order:stroke;stroke:var(--kz-bg);stroke-width:3px;stroke-linejoin:round}"
    ".kz .bg{fill:var(--kz-bg)}"
    ".kz .gr{stroke:var(--kz-gr);stroke-width:1}"
    ".kz .ax{stroke:var(--kz-ax);stroke-width:1}"
    ".kz .rf{stroke:var(--kz-fg);stroke-width:1.5;fill:none}"
    ".kz .rm{stroke:var(--kz-mu);stroke-width:1;fill:none}"
    ".kz .fb{fill:var(--kz-bg)}"
    ".kz .ff{fill:var(--kz-fg)}"
    ".kz .hl{stroke:var(--kz-bg);stroke-width:2}"
    ".kz .ln{fill:none;stroke-width:2}"
    ".kz .th{stroke-width:3.5}"
    ".kz .tn{stroke-width:1.2}"
    ".kz .op{fill-opacity:.2}"
    + "".join(
        f".kz .f{i}{{fill:var(--kz-c{i})}}.kz .s{i}{{stroke:var(--kz-c{i})}}" for i in range(SERIES)
    )
)

_ID = "\x00"  # placeholder for the chart's own id prefix; never in escaped text
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------


class Chart:
    """One chart: ``svg`` (the SVG text), ``data`` (the numbers drawn, a DataFrame), ``kind``
    and ``title``. ``save(path)`` writes the SVG file; in a notebook the chart shows itself."""

    def __init__(self, svg: str, data: pd.DataFrame, kind: str, title: str) -> None:
        self.svg = svg
        self.data = data
        self.kind = kind
        self.title = title

    def save(self, path: str | PathLike[str]) -> Path:
        """Write the SVG text to ``path`` (UTF-8) and return the path."""
        out = Path(path)
        out.write_text(self.svg, encoding="utf-8")
        return out

    def _repr_svg_(self) -> str:
        return self.svg

    def __str__(self) -> str:
        return self.svg

    def __repr__(self) -> str:
        return f"Chart(kind={self.kind!r}, title={self.title!r}, {len(self.svg)} bytes)"


# ---------------------------------------------------------------------------
# Numbers and text
# ---------------------------------------------------------------------------


def _c(value: float) -> str:
    """A coordinate: rounded to a tenth, without a trailing ``.0`` or a negative zero."""
    text = f"{round(float(value), 1) + 0.0:.1f}"
    return text[:-2] if text.endswith(".0") else text


def format_number(value: Any, digits: int = 4) -> str:
    """A number for a label: ``digits`` significant digits, thousands separated by commas,
    no long decimals; ``n/a`` for a missing value."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(x):
        return "n/a"
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1e15 or a < 1e-4:
        return f"{x:.{digits - 1}e}"
    if a >= 10 ** (digits - 1):
        return f"{round(x):,}"
    decimals = max(0, digits - 1 - math.floor(math.log10(a)))
    text = f"{x + 0.0:.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def format_percent(share: float) -> str:
    """A share (0 to 1) as a percentage label with at most one decimal."""
    if not math.isfinite(share):
        return "n/a"
    p = 100 * share
    text = f"{p:.0f}" if abs(p - round(p)) < 0.05 or abs(p) >= 10 else f"{p:.1f}"
    return f"{'0' if text == '-0' else text}%"


def _clean(text: Any) -> str:
    return _CONTROL.sub(" ", str(text))


def _esc(text: Any) -> str:
    """Text escaped for SVG and HTML, control characters (not allowed in XML) as spaces."""
    return html.escape(_clean(text), quote=True)


def _short(text: Any, limit: int = MAX_LABEL) -> str:
    s = _clean(text)
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _width(text: str, size: float = FONT_SIZE) -> float:
    return len(text) * size * CHAR_WIDTH


def _finite(values: Iterable[Any]) -> list[float]:
    out = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out.append(f)
    return out


# ---------------------------------------------------------------------------
# Scales
# ---------------------------------------------------------------------------


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick values (1, 2 or 5 times a power of ten apart) covering ``low`` to
    ``high`` with about ``count`` intervals."""
    lo, hi = float(low), float(high)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"tick range must be finite, got {low!r} to {high!r}")
    if hi < lo:
        lo, hi = hi, lo
    if hi == lo:
        pad = abs(lo) * 0.1 or 1.0
        lo, hi = lo - pad, hi + pad
    raw = (hi - lo) / max(1, count)
    magnitude = 10 ** math.floor(math.log10(raw))
    step = magnitude
    for m in (1, 2, 5, 10):
        step = m * magnitude
        if (hi - lo) / step <= count + 1e-9:
            break
    start = math.floor(lo / step + 1e-9)
    end = math.ceil(hi / step - 1e-9)
    decimals = max(0, -math.floor(math.log10(step) + 1e-12)) + 1
    return [round(k * step, decimals) + 0.0 for k in range(start, end + 1)]


def _tick_text(value: float, ticks: Sequence[float]) -> str:
    step = abs(ticks[1] - ticks[0]) if len(ticks) > 1 else abs(value) or 1.0
    decimals = max(0, -math.floor(math.log10(step) + 1e-12))
    big = max(abs(t) for t in ticks)
    if big >= 1e15 or (big < 1e-4 and big > 0):
        return f"{value:.2e}"
    text = f"{value + 0.0:,.{decimals}f}"
    return "0" if text.strip("-0.,") == "" else text


class _Linear:
    """A linear axis: tick values over a domain, mapped to pixels once the frame is known."""

    def __init__(
        self,
        values: Iterable[float],
        title: str,
        *,
        zero: bool = False,
        nice: bool = True,
        percent: bool = False,
        count: int = 5,
        pad: float = 0.0,
    ) -> None:
        data = _finite(values)
        if zero:
            data.append(0.0)
        if not data:
            data = [0.0, 1.0]
        lo, hi = min(data), max(data)
        if pad and hi > lo:
            lo, hi = lo - pad * (hi - lo), hi + pad * (hi - lo)
        self.ticks = nice_ticks(lo, hi, count)
        if nice:
            self.lo, self.hi = self.ticks[0], self.ticks[-1]
        else:
            self.lo, self.hi = (lo, hi) if hi > lo else (self.ticks[0], self.ticks[-1])
            self.ticks = [t for t in self.ticks if self.lo - 1e-12 <= t <= self.hi + 1e-12]
        self.title = title
        self.percent = percent
        self.r0 = 0.0
        self.r1 = 1.0

    def labels(self) -> list[str]:
        if self.percent:
            return [format_percent(t) for t in self.ticks]
        return [_tick_text(t, self.ticks) for t in self.ticks]

    def __call__(self, value: float) -> float:
        span = self.hi - self.lo or 1.0
        return self.r0 + (float(value) - self.lo) / span * (self.r1 - self.r0)


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


class _Dates(_Linear):
    """A date axis: values are day numbers (``date.toordinal()``), ticks at whole days,
    months or years."""

    def __init__(self, values: Iterable[float], title: str, count: int = 6) -> None:
        data = _finite(values) or [dt.date.today().toordinal()]
        lo, hi = math.floor(min(data)), math.ceil(max(data))
        if hi <= lo:
            hi = lo + 1
        span = hi - lo
        self.lo, self.hi = float(lo), float(hi)
        self.title = title
        self.percent = False
        self.r0, self.r1 = 0.0, 1.0
        first, last = dt.date.fromordinal(lo), dt.date.fromordinal(hi)
        ticks: list[dt.date] = []
        if span <= 7 * count * 2:
            step = next(s for s in (1, 2, 7, 14) if span / s <= count) if span > count else 1
            d = first
            if step >= 7:  # weekly ticks on Mondays
                d = first + dt.timedelta(days=(7 - first.weekday()) % 7)
            while d <= last:
                ticks.append(d)
                d += dt.timedelta(days=step)
            self._format = "day"
        elif span <= 366 * count:
            months = span / 30.44
            step = next((s for s in (1, 2, 3, 6, 12) if months / s <= count), 12)
            y, m = first.year, first.month
            if first.day != 1:
                m += 1
            while True:
                y, m = y + (m - 1) // 12, (m - 1) % 12 + 1
                d = dt.date(y, m, 1)
                if d > last:
                    break
                if (m - 1) % step == 0:
                    ticks.append(d)
                m += 1
            self._format = "month"
        else:
            years = span / 365.25
            step = next((s for s in (1, 2, 5, 10, 20, 50, 100) if years / s <= count), 100)
            y = first.year + (0 if (first.month, first.day) == (1, 1) else 1)
            y += (-y) % step
            while dt.date(y, 1, 1) <= last:
                ticks.append(dt.date(y, 1, 1))
                y += step
            self._format = "year"
        self.dates = ticks
        self.ticks = [float(d.toordinal()) for d in ticks]

    def labels(self) -> list[str]:
        if self._format == "day":
            return [
                f"{_MONTHS[d.month - 1]} {d.day}" + (f" {d.year}" if i == 0 else "")
                for i, d in enumerate(self.dates)
            ]
        if self._format == "month":
            names = [_MONTHS[d.month - 1] for d in self.dates]
            return [
                f"{name} {d.year}" if d.month == 1 or i == 0 else name
                for i, (name, d) in enumerate(zip(names, self.dates, strict=True))
            ]
        return [str(d.year) for d in self.dates]


def _ordinal(value: Any) -> float:
    if isinstance(value, pd.Timestamp):
        value = value.to_pydatetime()
    if isinstance(value, dt.datetime):
        seconds = value.hour * 3600 + value.minute * 60 + value.second
        return value.toordinal() + seconds / 86400
    if isinstance(value, dt.date):
        return float(value.toordinal())
    if isinstance(value, np.datetime64):
        return _ordinal(pd.Timestamp(value))
    return float(value)


# ---------------------------------------------------------------------------
# SVG writer
# ---------------------------------------------------------------------------


class _Svg:
    """SVG elements collected in order; :meth:`text` escapes every string it places."""

    def __init__(self, width: float, height: float) -> None:
        self.width = width
        self.height = height
        self.parts: list[str] = []
        self.hatches: set[int] = set()

    def add(self, element: str) -> None:
        self.parts.append(element)

    @staticmethod
    def _attrs(cls: str | None, dash: str | None, extra: str = "") -> str:
        out = f' class="{cls}"' if cls else ""
        if dash:
            out += f' stroke-dasharray="{dash}"'
        return out + extra

    def line(
        self, x1: float, y1: float, x2: float, y2: float, cls: str, dash: str | None = None
    ) -> None:
        self.add(
            f'<line x1="{_c(x1)}" y1="{_c(y1)}" x2="{_c(x2)}" y2="{_c(y2)}"'
            f"{self._attrs(cls, dash)}/>"
        )

    def rect(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        cls: str | None = None,
        *,
        hatch: int | None = None,
        opacity: float | None = None,
    ) -> None:
        if w < 0:
            x, w = x + w, -w
        if h < 0:
            y, h = y + h, -h
        extra = ""
        if hatch is not None:
            self.hatches.add(hatch)
            extra += f' fill="url(#{_ID}h{hatch})"'
        if opacity is not None:
            extra += f' fill-opacity="{opacity:.2f}"'
        self.add(
            f'<rect x="{_c(x)}" y="{_c(y)}" width="{_c(w)}" height="{_c(h)}"'
            f"{self._attrs(cls, None, extra)}/>"
        )

    def polyline(
        self, points: Sequence[tuple[float, float]], cls: str, dash: str | None = None
    ) -> None:
        if len(points) < 2:
            return
        coords = " ".join(f"{_c(x)},{_c(y)}" for x, y in points)
        self.add(f'<polyline points="{coords}"{self._attrs(cls, dash)}/>')

    def polygon(
        self,
        points: Sequence[tuple[float, float]],
        cls: str,
        *,
        hatch: int | None = None,
        dash: str | None = None,
    ) -> None:
        coords = " ".join(f"{_c(x)},{_c(y)}" for x, y in points)
        extra = ""
        if hatch is not None:
            self.hatches.add(hatch)
            extra = f' fill="url(#{_ID}h{hatch})"'
        self.add(f'<polygon points="{coords}"{self._attrs(cls, dash, extra)}/>')

    def circle(self, cx: float, cy: float, r: float, cls: str) -> None:
        self.add(f'<circle cx="{_c(cx)}" cy="{_c(cy)}" r="{_c(r)}" class="{cls}"/>')

    def ellipse(self, cx: float, cy: float, rx: float, ry: float, cls: str) -> None:
        self.add(
            f'<ellipse cx="{_c(cx)}" cy="{_c(cy)}" rx="{_c(rx)}" ry="{_c(ry)}" class="{cls}"/>'
        )

    def text(
        self,
        x: float,
        y: float,
        text: Any,
        cls: str | None = None,
        anchor: str = "start",
        rotate: bool = False,
    ) -> None:
        attrs = f' x="{_c(x)}" y="{_c(y)}"'
        if anchor != "start":
            attrs += f' text-anchor="{anchor}"'
        if rotate:
            attrs += f' transform="rotate(-90 {_c(x)} {_c(y)})"'
        if cls:
            attrs += f' class="{cls}"'
        self.add(f"<text{attrs}>{_esc(text)}</text>")

    def finish(self, title: str, description: str = "") -> str:
        body = "".join(self.parts)
        defs = ""
        if self.hatches:
            patterns = "".join(
                f'<pattern id="{_ID}h{i}" patternUnits="userSpaceOnUse" width="6" height="6" '
                f'patternTransform="rotate(45)"><rect width="6" height="6" class="f{i}"/>'
                f'<line x1="0" y1="0" x2="0" y2="6" class="hl"/></pattern>'
                for i in sorted(self.hatches)
            )
            defs = f"<defs>{patterns}</defs>"
        desc = f"<desc>{_esc(description)}</desc>" if description else ""
        head = (
            f'<svg xmlns="http://www.w3.org/2000/svg" class="kz" width="{_c(self.width)}" '
            f'height="{_c(self.height)}" viewBox="0 0 {_c(self.width)} {_c(self.height)}" '
            f'role="img"><title>{_esc(title)}</title>{desc}<style>{STYLE}</style>{defs}'
            f'<rect width="100%" height="100%" class="bg"/>'
        )
        svg = head + body + "</svg>\n"
        prefix = "kz" + hashlib.sha256(svg.encode("utf-8")).hexdigest()[:8]
        return svg.replace(_ID, prefix)


# ---------------------------------------------------------------------------
# Frame: title, legend, axes and the plot area
# ---------------------------------------------------------------------------


class _Legend:
    """Legend entries: a label and how its sample is drawn."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, str, int, str]] = []

    def add(self, label: str, kind: str, color: int = 0, dash: str = "") -> None:
        """``kind`` is ``line``, ``box``, ``hatch``, ``dot``, ``ring``, ``cross``,
        ``diamond``, ``outline``, ``band`` or ``ref`` (reference line)."""
        self.entries.append((label, kind, color, dash))

    def __len__(self) -> int:
        return len(self.entries)


def _swatch(svg: _Svg, x: float, y: float, kind: str, color: int, dash: str) -> None:
    if kind == "line":
        svg.line(x, y, x + 18, y, f"ln s{color}", dash or None)
    elif kind == "ref":
        svg.line(x, y, x + 18, y, "rf", dash or None)
    elif kind == "box":
        svg.rect(x + 2, y - 5, 14, 10, f"f{color}")
    elif kind == "hatch":
        svg.rect(x + 2, y - 5, 14, 10, None, hatch=color)
    elif kind == "outline":
        svg.rect(x + 2, y - 5, 14, 10, f"fb s{color} tn")
    elif kind == "band":
        svg.rect(x + 2, y - 5, 14, 10, f"f{color} op")
    elif kind == "dot":
        svg.circle(x + 9, y, 4, f"f{color}")
    elif kind == "ring":
        svg.circle(x + 9, y, 4, f"fb s{color} tn")
    elif kind == "cross":
        svg.line(x + 5, y - 4, x + 13, y + 4, f"s{color} ln")
        svg.line(x + 5, y + 4, x + 13, y - 4, f"s{color} ln")
    elif kind == "diamond":
        svg.polygon([(x + 9, y - 6), (x + 15, y), (x + 9, y + 6), (x + 3, y)], f"f{color}")


class _Frame:
    """An x-y chart: SVG canvas with a title, a legend under it, axes with gridlines and
    titles, and a plot area mapped by the two axes."""

    def __init__(
        self,
        title: str,
        x: _Linear | None,
        y: _Linear | None,
        *,
        subtitle: str = "",
        legend: _Legend | None = None,
        categories: Sequence[str] | None = None,
        row: float = 26.0,
        width: float = WIDTH,
        height: float = HEIGHT,
        right: float = 20.0,
        x_grid: bool = True,
        y_grid: bool = True,
    ) -> None:
        self.title = title
        self.x = x
        self.y = y
        self.categories = [_short(c) for c in categories] if categories is not None else None
        self.legend = legend or _Legend()
        self.width = width
        legend_rows = self._legend_rows(width)
        first_legend = 62.0 if subtitle else 44.0
        top = first_legend + 18 * len(legend_rows) if legend_rows else first_legend - 8
        top += 6
        if self.categories is not None:
            left = 14 + max([_width(c) for c in self.categories] + [20])
            height = top + row * len(self.categories) + 50
        else:
            labels = y.labels() if y is not None else []
            left = 30 + max([_width(t) for t in labels] + [10])
        self.height = height
        self.left, self.top = left, top
        if x is not None and x.ticks:
            right = max(right, _width(x.labels()[-1], 11) / 2 + 6)
        self.right = width - right
        self.bottom = height - 46
        self.svg = _Svg(width, height)
        self.row = row
        self.svg.text(12, 22, title, "ti")
        if subtitle:
            self.svg.text(12, 40, subtitle, "mu")
        self._draw_legend(legend_rows, first_legend)
        if x is not None:
            x.r0, x.r1 = self.left, self.right
        if y is not None and self.categories is None:
            y.r0, y.r1 = self.bottom, self.top
        self._axes(x_grid, y_grid)

    def _legend_rows(self, width: float) -> list[list[tuple[str, str, int, str]]]:
        rows: list[list[tuple[str, str, int, str]]] = []
        used = width
        for entry in self.legend.entries:
            w = 26 + _width(_short(entry[0], 40)) + 14
            if not rows or used + w > width - 12:
                rows.append([])
                used = 12.0
            rows[-1].append(entry)
            used += w
        return rows

    def _draw_legend(self, rows: list[list[tuple[str, str, int, str]]], y0: float) -> None:
        for r, entries in enumerate(rows):
            x = 12.0
            y = y0 + 18 * r
            for label, kind, color, dash in entries:
                _swatch(self.svg, x, y - 4, kind, color, dash)
                text = _short(label, 40)
                self.svg.text(x + 23, y, text, "sm")
                x += 26 + _width(text) + 14

    def band(self, i: int) -> tuple[float, float]:
        """Top and height of the band of category ``i``."""
        return self.top + i * self.row, self.row

    def _axes(self, x_grid: bool, y_grid: bool) -> None:
        svg = self.svg
        if self.x is not None:
            for t, label in zip(self.x.ticks, self.x.labels(), strict=True):
                px = self.x(t)
                if x_grid:
                    svg.line(px, self.top, px, self.bottom, "gr")
                svg.text(px, self.bottom + 16, label, "mu sm", "middle")
            svg.text((self.left + self.right) / 2, self.height - 10, self.x.title, None, "middle")
        if self.categories is not None:
            for i, label in enumerate(self.categories):
                top, h = self.band(i)
                svg.text(self.left - 8, top + h / 2 + 4, label, None, "end")
        elif self.y is not None:
            for t, label in zip(self.y.ticks, self.y.labels(), strict=True):
                py = self.y(t)
                if y_grid:
                    svg.line(self.left, py, self.right, py, "gr")
                svg.text(self.left - 6, py + 4, label, "mu sm", "end")
            svg.text(14, (self.top + self.bottom) / 2, self.y.title, None, "middle", rotate=True)
        svg.line(self.left, self.bottom, self.right, self.bottom, "ax")
        svg.line(self.left, self.top, self.left, self.bottom, "ax")

    def finish(self, description: str = "") -> str:
        return self.svg.finish(self.title, description)


def _chart(frame: _Frame, data: pd.DataFrame, kind: str, description: str = "") -> Chart:
    return Chart(frame.finish(description), data.reset_index(drop=True), kind, frame.title)


# ---------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------


def _values(values: Any, what: str = "values") -> np.ndarray:
    x = np.asarray(values, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        raise ValueError(f"{what}: no finite values to chart")
    return x


def _percentiles(qs: Sequence[float] | None) -> list[float]:
    out = [float(q) for q in (qs or ())]
    for q in out:
        if not 0 <= q <= 100:
            raise ValueError(f"percentiles must be between 0 and 100, got {q:g}")
    return out


def _label_rows(positions: Sequence[float], widths: Sequence[float], rows: int = 3) -> list[int]:
    """A row for each label so that labels in one row do not overlap (greedy)."""
    ends = [-math.inf] * rows
    out = []
    for x, w in zip(positions, widths, strict=True):
        for r in range(rows):
            if x - w / 2 > ends[r] + 4:
                ends[r] = x + w / 2
                out.append(r)
                break
        else:
            out.append(rows - 1)
    return out


def _bins(x: np.ndarray, bins: int) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(bins, bool) or not isinstance(bins, int | np.integer) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    counts, edges = np.histogram(x, bins=int(bins))
    return edges, counts


def _check_kind(kind: str, kinds: Sequence[str], what: str) -> None:
    if kind not in kinds:
        raise ValueError(f"{what}: kind must be one of {', '.join(kinds)}, got {kind!r}")


QUANTILE_STEPS = np.linspace(0, 100, 101)
SHADES = 8  # shade levels of a binned scatter


# ---------------------------------------------------------------------------
# Simulation results
# ---------------------------------------------------------------------------


def histogram_chart(
    values: Any,
    name: str,
    *,
    bins: int = DEFAULT_BINS,
    percentiles: Sequence[float] | None = (10, 50, 90),
    target: float | None = None,
    title: str | None = None,
    unit: str = "samples",
) -> Chart:
    """Histogram of ``values`` with a marker at each of ``percentiles`` and, with ``target``,
    a line at that value and the probability on each side of it. Bars below the target are
    solid, bars above it hatched. ``unit`` names what the values are (``samples`` of a
    simulation, ``values`` of a data column) in the subtitle and the axis title."""
    x = _values(values, name)
    edges, counts = _bins(x, bins)
    n = x.size
    share = counts / n
    qs = _percentiles(percentiles)
    marks = [float(v) for v in np.percentile(x, qs)] if qs else []
    xs = _Linear([edges[0], edges[-1], *([target] if target is not None else [])], name)
    ys = _Linear([0, float(share.max())], f"Share of {unit}", zero=True, percent=True)
    legend = _Legend()
    below = above = None
    subtitle = f"{n:,} {unit}, {len(counts)} bins"
    if target is not None:
        target = float(target)
        below = float(np.mean(x <= target))
        above = 1 - below
        legend.add(f"at or below {format_number(target)}", "box", 0)
        legend.add(f"above {format_number(target)}", "hatch", 0)
    frame = _Frame(title or f"Distribution of {name}", xs, ys, subtitle=subtitle, legend=legend)
    svg = frame.svg
    y0 = ys(0)
    for left, right, s in zip(edges[:-1], edges[1:], share, strict=True):
        if s <= 0:
            continue
        top = ys(s)
        if target is None or right <= target:
            svg.rect(xs(left), top, xs(right) - xs(left), y0 - top, "f0")
        elif left >= target:
            svg.rect(xs(left), top, xs(right) - xs(left), y0 - top, None, hatch=0)
        else:
            svg.rect(xs(left), top, xs(target) - xs(left), y0 - top, "f0")
            svg.rect(xs(target), top, xs(right) - xs(target), y0 - top, None, hatch=0)
    labels = [f"P{q:g} {format_number(v)}" for q, v in zip(qs, marks, strict=True)]
    rows = _label_rows([xs(v) for v in marks], [_width(t, 11) for t in labels])
    for v, text, r in zip(marks, labels, rows, strict=True):
        px = xs(v)
        svg.line(px, frame.top + 4 + 14 * r, px, y0, "rf", "4 3")
        svg.text(px, frame.top + 14 * r, text, "sm ha", "middle")
    if target is not None:
        px = xs(target)
        svg.line(px, frame.top, px, y0, "ln s1 th")
        y = frame.top + 14 * (max(rows, default=-1) + 1) + 12
        svg.text(px - 6, y, f"P(≤) {format_percent(below)}", "b ha", "end")
        svg.text(px + 6, y, f"P(>) {format_percent(above)}", "b ha")
    data = pd.DataFrame({"left": edges[:-1], "right": edges[1:], "count": counts, "share": share})
    data.attrs.update(n=n, percentiles=dict(zip(qs, marks, strict=True)))
    if target is not None:
        data.attrs.update(target=target, below=below, above=above)
    return _chart(frame, data, "histogram", f"histogram of {n} values of {name}")


DEFAULT_TOP = 15  # bars of a frequency chart


def frequency_chart(
    values: Any, name: str, *, top: int = DEFAULT_TOP, title: str | None = None
) -> Chart:
    """Bars of the ``top`` most frequent values of ``values`` (missing values left out), the
    most frequent on top and ties in sort order, each labelled with its count and share. The
    subtitle gives how many values and distinct values there are and how many are shown."""
    if isinstance(top, bool) or not isinstance(top, int | np.integer) or top < 1:
        raise ValueError(f"top must be a positive integer, got {top!r}")
    present = pd.Series(values).dropna()
    if present.empty:
        raise ValueError(f"{name}: no values to chart")
    counts = present.astype(str).value_counts()
    order = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    shown = order[: int(top)]
    labels = [label for label, _ in shown]
    count = np.array([c for _, c in shown], dtype=float)
    n = int(present.size)
    share = count / n
    xs = _bar_axis([*count, 1], "Count of values")
    subtitle = f"{n:,} values, {len(order):,} distinct" + (
        f"; the {len(shown)} most frequent shown" if len(shown) < len(order) else ""
    )
    frame = _Frame(
        title or f"Most frequent values of {name}", xs, None, subtitle=subtitle, right=86,
        categories=labels,
    )  # fmt: skip
    for i, (c, s) in enumerate(zip(count, share, strict=True)):
        top_y, h = frame.band(i)
        frame.svg.rect(xs(0), top_y + 5, xs(c) - xs(0), h - 10, "f0")
        text = f"{int(c):,} ({format_percent(s)})"
        frame.svg.text(xs(c) + 5, top_y + h / 2 + 4, text, "sm ha")
    data = pd.DataFrame({"value": labels, "count": count.astype(int), "share": share})
    data.attrs.update(n=n, distinct=len(order))
    return _chart(frame, data, "frequency", f"the most frequent values of {name}")


def column_chart(
    values: Any,
    name: str,
    *,
    bins: int = DEFAULT_BINS,
    top: int = DEFAULT_TOP,
    title: str | None = None,
) -> Chart:
    """The chart of one column of a table: a histogram of its values for a numeric column
    (booleans excepted), else the bars of its most frequent values."""
    series = pd.Series(values)
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if numeric:
        return histogram_chart(series.to_numpy(dtype=float), name, bins=bins, title=title,
                               unit="values")  # fmt: skip
    return frequency_chart(series, name, top=top, title=title)


def _quantiles(x: np.ndarray) -> np.ndarray:
    return np.percentile(x, QUANTILE_STEPS)


def cumulative_chart(
    values: Any,
    name: str,
    *,
    percentiles: Sequence[float] | None = (10, 50, 90),
    target: float | None = None,
    title: str | None = None,
) -> Chart:
    """Cumulative probability of ``values``, drawn through its 101 percentiles, with a
    labelled point at each of ``percentiles`` and, with ``target``, a line at that value and
    the probability on each side of it."""
    x = _values(values, name)
    q = _quantiles(x)
    xs = _Linear([*q, *([float(target)] if target is not None else [])], name)
    ys = _Linear([0, 1], "Probability of a value at or below", percent=True)
    frame = _Frame(title or f"Cumulative distribution of {name}", xs, ys)
    svg = frame.svg
    svg.polyline([(xs(v), ys(p / 100)) for v, p in zip(q, QUANTILE_STEPS, strict=True)], "ln s0")
    qs = _percentiles(percentiles)
    marks = [float(v) for v in np.percentile(x, qs)] if qs else []
    for p, v in zip(qs, marks, strict=True):
        svg.circle(xs(v), ys(p / 100), 4, "f1")
        svg.text(xs(v) + 7, ys(p / 100) + 4, f"P{p:g} {format_number(v)}", "sm ha")
    data = pd.DataFrame({"percentile": QUANTILE_STEPS, "value": q})
    data.attrs.update(n=x.size, percentiles=dict(zip(qs, marks, strict=True)))
    if target is not None:
        target = float(target)
        below = float(np.mean(x <= target))
        px = xs(target)
        svg.line(px, frame.top, px, ys(0), "ln s1 th")
        svg.text(px - 6, frame.top + 12, f"P(≤) {format_percent(below)}", "b ha", "end")
        svg.text(px + 6, frame.top + 12, f"P(>) {format_percent(1 - below)}", "b ha")
        data.attrs.update(target=target, below=below, above=1 - below)
    return _chart(frame, data, "cumulative", f"cumulative distribution of {name}")


def overlay_chart(
    series: Mapping[str, Any],
    *,
    kind: str = "cumulative",
    bins: int = DEFAULT_BINS,
    title: str | None = None,
    x_title: str = "Value",
) -> Chart:
    """Two or more variables or results on one chart: their cumulative curves
    (``kind="cumulative"``) or their histograms as outlines over common bins
    (``kind="histogram"``). Each series has its own colour and dash pattern."""
    _check_kind(kind, ("cumulative", "histogram"), "overlay")
    arrays = {str(k): _values(v, str(k)) for k, v in series.items()}
    if len(arrays) < 2:
        raise ValueError("an overlay needs at least two series")
    legend = _Legend()
    for i, label in enumerate(arrays):
        legend.add(label, "line", i % SERIES, DASHES[i % SERIES])
    rows = []
    if kind == "cumulative":
        quantiles = {k: _quantiles(v) for k, v in arrays.items()}
        xs = _Linear(np.concatenate(list(quantiles.values())), x_title)
        ys = _Linear([0, 1], "Probability of a value at or below", percent=True)
        frame = _Frame(title or "Cumulative distributions", xs, ys, legend=legend)
        for i, (label, q) in enumerate(quantiles.items()):
            points = [(xs(v), ys(p / 100)) for v, p in zip(q, QUANTILE_STEPS, strict=True)]
            frame.svg.polyline(points, f"ln s{i % SERIES}", DASHES[i % SERIES] or None)
            rows += [(label, p, v) for p, v in zip(QUANTILE_STEPS, q, strict=True)]
        data = pd.DataFrame(rows, columns=["series", "percentile", "value"])
    else:
        everything = np.concatenate(list(arrays.values()))
        edges = np.histogram_bin_edges(everything, bins=int(bins))
        shares = {k: np.histogram(v, bins=edges)[0] / v.size for k, v in arrays.items()}
        xs = _Linear([edges[0], edges[-1]], x_title)
        top = max(float(s.max()) for s in shares.values())
        ys = _Linear([0, top], "Share of samples", zero=True, percent=True)
        frame = _Frame(title or "Distributions", xs, ys, legend=legend)
        for i, (label, s) in enumerate(shares.items()):
            points = [(xs(edges[0]), ys(0))]
            for left, right, v in zip(edges[:-1], edges[1:], s, strict=True):
                points += [(xs(left), ys(v)), (xs(right), ys(v))]
            points.append((xs(edges[-1]), ys(0)))
            frame.svg.polyline(points, f"ln s{i % SERIES}", DASHES[i % SERIES] or None)
            rows += [(label, a, b, v) for a, b, v in zip(edges[:-1], edges[1:], s, strict=True)]
        data = pd.DataFrame(rows, columns=["series", "left", "right", "share"])
    return _chart(frame, data, "overlay", f"overlay of {', '.join(arrays)}")


def convergence_chart(
    table: pd.DataFrame,
    name: str,
    *,
    statistic: str = "mean",
    tolerance: float = 0.01,
    title: str | None = None,
) -> Chart:
    """Running ``statistic`` against the number of samples (a table with columns ``n`` and
    ``value``), with the final value and a band of ``tolerance`` around it."""
    n = table["n"].to_numpy(dtype=float)
    v = table["value"].to_numpy(dtype=float)
    final = float(v[-1])
    half = abs(final) * tolerance if final else tolerance
    xs = _Linear([0, *n], "Samples", zero=True)
    ys = _Linear([*v, final - half, final + half], f"{statistic} of {name}", nice=True)
    legend = _Legend()
    legend.add(f"running {statistic}", "line", 0)
    legend.add(f"final value {format_number(final)}", "ref", 0, "4 3")
    legend.add(f"within {format_percent(tolerance)} of the final value", "band", 1)
    frame = _Frame(title or f"Convergence of the {statistic} of {name}", xs, ys, legend=legend)
    svg = frame.svg
    svg.rect(frame.left, ys(final + half), frame.right - frame.left,
             ys(final - half) - ys(final + half), "f1 op")  # fmt: skip
    svg.line(frame.left, ys(final), frame.right, ys(final), "rf", "4 3")
    svg.polyline([(xs(a), ys(b)) for a, b in zip(n, v, strict=True)], "ln s0")
    for a, b in zip(n, v, strict=True):
        svg.circle(xs(a), ys(b), 2.5, "f0")
    data = pd.DataFrame({"n": n.astype(int), "value": v})
    data.attrs.update(final=final, tolerance=tolerance)
    return _chart(frame, data, "convergence", f"running {statistic} of {name}")


def scatter_chart(
    x: Any,
    y: Any,
    x_name: str,
    y_name: str,
    *,
    bins: int = 24,
    correlation: float | None = None,
    title: str | None = None,
) -> Chart:
    """Two variables as a binned density: a ``bins`` by ``bins`` grid of cells, darker where
    more samples fall, with the achieved rank (Spearman) correlation in the subtitle."""
    a = np.asarray(x, dtype=float).ravel()
    b = np.asarray(y, dtype=float).ravel()
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if a.size == 0:
        raise ValueError("scatter: no finite pairs to chart")
    if correlation is None:
        correlation = float(pd.Series(a).corr(pd.Series(b), method="spearman"))
    counts, xe, ye = np.histogram2d(a, b, bins=int(bins))
    xs = _Linear([xe[0], xe[-1]], x_name)
    ys = _Linear([ye[0], ye[-1]], y_name)
    subtitle = (
        f"{a.size:,} samples in {int(bins)} × {int(bins)} cells; achieved rank "
        f"correlation {format_number(correlation, 3)}"
    )
    legend = _Legend()
    legend.add("darker cells hold more samples", "box", 0)
    frame = _Frame(title or f"{x_name} and {y_name}", xs, ys, subtitle=subtitle, legend=legend)
    top = counts.max() or 1.0
    rows = []
    shades: dict[int, list[str]] = {}  # shade level (1 to 8) -> cells as path pieces
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            c = counts[i, j]
            if c <= 0:
                continue
            level = max(1, math.ceil(math.sqrt(c / top) * SHADES))
            x0, x1, y0, y1 = xs(xe[i]), xs(xe[i + 1]), ys(ye[j]), ys(ye[j + 1])
            shades.setdefault(level, []).append(
                f"M{_c(x0)} {_c(y1)}h{_c(x1 - x0)}v{_c(y0 - y1)}h{_c(x0 - x1)}z"
            )
            rows.append((xe[i], xe[i + 1], ye[j], ye[j + 1], int(c)))
    for level in sorted(shades):
        frame.svg.add(
            f'<path d="{"".join(shades[level])}" class="f0" fill-opacity="{level / SHADES:.3f}"/>'
        )
    data = pd.DataFrame(rows, columns=["x_low", "x_high", "y_low", "y_high", "count"])
    data.attrs.update(correlation=correlation, n=a.size)
    return _chart(frame, data, "scatter", f"binned density of {x_name} and {y_name}")


# ---------------------------------------------------------------------------
# Sensitivity
# ---------------------------------------------------------------------------


def _bar_axis(values: Iterable[float], title: str, **options: Any) -> _Linear:
    return _Linear(values, title, zero=True, **options)


def tornado_chart(table: pd.DataFrame, *, title: str | None = None) -> Chart:
    """Tornado of a table with ``input``, ``low_value``, ``high_value`` and ``base`` (from
    :meth:`kerteriz.Result.tornado` or :func:`kerteriz.sensitivity.tornado`): one row per
    input, largest swing on top, a solid bar to the output with the input low and a hatched
    bar to the output with the input high, each labelled with its value."""
    rows = table.reset_index(drop=True)
    output = rows.attrs.get("output") or table.attrs.get("output") or "output"
    low_q, high_q = table.attrs.get("low", 10), table.attrs.get("high", 90)
    base = float(rows["base"].iloc[0]) if len(rows) else 0.0
    order = rows.assign(_s=rows["swing"].abs()).sort_values(
        "_s", ascending=False, kind="stable", na_position="last"
    )
    names = [str(n) for n in order["input"]]
    xs = _Linear([*order["low_value"], *order["high_value"], base], str(output), pad=0.15)
    legend = _Legend()
    legend.add(f"input at its low (P{low_q:g})", "box", 0)
    legend.add(f"input at its high (P{high_q:g})", "hatch", 1)
    legend.add(f"base {format_number(base)}", "ref")
    variant = "one input at a time" if "input_low" in table.columns else "from the samples"
    statistic = table.attrs.get("statistic", "")
    subtitle = f"{variant}" + (f", {statistic} of {output}" if statistic else "")
    frame = _Frame(
        title or f"Tornado of {output}", xs, None, subtitle=subtitle, legend=legend,
        right=56, categories=names, row=30,
    )  # fmt: skip
    svg = frame.svg
    for i, r in enumerate(order.itertuples(index=False)):
        top, h = frame.band(i)
        lo, hi = float(r.low_value), float(r.high_value)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            svg.text(xs(base) + 6, top + h / 2 + 4, "no variation", "mu sm")
            continue
        svg.rect(xs(base), top + 4, xs(lo) - xs(base), h / 2 - 4, "f0")
        svg.rect(xs(base), top + h / 2, xs(hi) - xs(base), h / 2 - 4, None, hatch=1)
        for value, y in ((lo, top + h / 2 - 2), (hi, top + h - 2)):
            px = xs(value)
            right = value >= base
            svg.text(px + (4 if right else -4), y, format_number(value), "sm ha",
                     "start" if right else "end")  # fmt: skip
    svg.line(xs(base), frame.top, xs(base), frame.bottom, "rf")
    data = order.drop(columns="_s").reset_index(drop=True)
    return _chart(frame, data, "tornado", f"tornado of {output}")


def contribution_chart(table: pd.DataFrame, *, title: str | None = None) -> Chart:
    """Contribution to variance of each input (a table from
    :meth:`kerteriz.Result.sensitivity`): a bar per input, largest on top, solid when the
    input moves the output up and hatched when it moves it down, labelled with the share
    and the sign."""
    output = table.attrs.get("output", "output")
    rows = table.reset_index(drop=True).sort_values(
        "contribution", ascending=False, kind="stable", na_position="last"
    )
    names = [str(n) for n in rows["input"]]
    share = rows["contribution"].fillna(0).to_numpy(dtype=float)
    sign = np.sign(rows["srrc"].fillna(0).to_numpy(dtype=float))
    xs = _bar_axis([*share, 0.05], "Share of the output variance (rank regression)",
                   percent=True)  # fmt: skip
    legend = _Legend()
    legend.add("raises the output (+)", "box", 0)
    legend.add("lowers the output (−)", "hatch", 0)
    r2 = table.attrs.get("r_squared_rank")
    subtitle = f"R squared of the rank regression {format_number(r2, 3)}" if r2 is not None else ""
    frame = _Frame(
        title or f"Contribution to the variance of {output}", xs, None, subtitle=subtitle,
        legend=legend, right=56, categories=names,
    )  # fmt: skip
    for i, (s, g) in enumerate(zip(share, sign, strict=True)):
        top, h = frame.band(i)
        if g < 0:
            frame.svg.rect(xs(0), top + 5, xs(s) - xs(0), h - 10, None, hatch=0)
        else:
            frame.svg.rect(xs(0), top + 5, xs(s) - xs(0), h - 10, "f0")
        mark = "−" if g < 0 else "+"
        frame.svg.text(xs(s) + 5, top + h / 2 + 4, f"{format_percent(s)} ({mark})", "sm ha")
    data = pd.DataFrame({"input": names, "contribution": share, "sign": sign.astype(int)})
    return _chart(frame, data, "contribution", f"contribution to the variance of {output}")


def spider_chart(table: pd.DataFrame, *, title: str | None = None) -> Chart:
    """Spider of a table from :func:`kerteriz.sensitivity.spider`: one line per input, the
    output as that input alone runs through its percentiles, labelled at its right end."""
    output = table.attrs.get("output", "output")
    names = list(dict.fromkeys(str(n) for n in table["input"]))
    xs = _Linear(table["percentile"], "Percentile of the input", nice=False)
    ys = _Linear(table["output_value"], str(output))
    legend = _Legend()
    for i, name in enumerate(names):
        legend.add(name, "line", i % SERIES, DASHES[i % SERIES])
    longest = max([_width(_short(n, 16), 11) for n in names] + [0])
    frame = _Frame(
        title or f"Spider of {output}", xs, ys, legend=legend, right=20 + longest,
        subtitle="each input alone, the others at their base",
    )  # fmt: skip
    ends: list[tuple[float, str]] = []
    for i, name in enumerate(names):
        part = table[table["input"].astype(str) == name].sort_values("percentile")
        points = [
            (xs(p), ys(v)) for p, v in zip(part["percentile"], part["output_value"], strict=True)
        ]
        frame.svg.polyline(points, f"ln s{i % SERIES}", DASHES[i % SERIES] or None)
        for px, py in points:
            frame.svg.circle(px, py, 2.5, f"f{i % SERIES}")
        ends.append((points[-1][1], name))
    last = -math.inf
    for py, name in sorted(ends):
        py = max(py, last + 13)
        frame.svg.text(frame.right + 6, py + 4, _short(name, 16), "sm")
        last = py
    data = table[["input", "percentile", "input_value", "output_value"]].copy()
    return _chart(frame, data, "spider", f"spider of {output}")


def sobol_chart(
    table: pd.DataFrame,
    *,
    output: str = "output",
    conf_level: float = 0.95,
    title: str | None = None,
) -> Chart:
    """Sobol first order and total indices (a table from :func:`kerteriz.sensitivity.sobol`)
    as paired bars per input, with their confidence intervals as whiskers."""
    rows = table.reset_index(drop=True)
    names = [str(n) for n in rows["input"]]
    first, total = rows["first"].to_numpy(float), rows["total"].to_numpy(float)
    fc, tc = rows["first_conf"].to_numpy(float), rows["total_conf"].to_numpy(float)
    xs = _bar_axis([*first, *(total + tc), 1.0 if total.max() > 0.8 else 0],
                   "Sobol index (share of the output variance)")  # fmt: skip
    legend = _Legend()
    legend.add("first order", "box", 0)
    legend.add("total", "hatch", 1)
    legend.add(f"{format_percent(conf_level)} interval", "ref")
    frame = _Frame(
        title or f"Sobol indices of {output}",
        xs,
        None,
        legend=legend,
        right=56,
        categories=names,
        row=34,
    )
    svg = frame.svg
    for i in range(len(names)):
        top, h = frame.band(i)
        for j, (value, conf) in enumerate(((first[i], fc[i]), (total[i], tc[i]))):
            y = top + 4 + j * (h - 8) / 2
            bh = (h - 8) / 2 - 1
            v = max(value, xs.lo)
            if j == 0:
                svg.rect(xs(0), y, xs(v) - xs(0), bh, "f0")
            else:
                svg.rect(xs(0), y, xs(v) - xs(0), bh, None, hatch=1)
            mid = y + bh / 2
            a, b = xs(max(value - conf, xs.lo)), xs(min(value + conf, xs.hi))
            svg.line(a, mid, b, mid, "rf")
            svg.line(a, mid - 3, a, mid + 3, "rf")
            svg.line(b, mid - 3, b, mid + 3, "rf")
            svg.text(max(b, xs(value)) + 4, mid + 4, format_number(value, 2), "sm ha")
    data = rows[["input", "first", "first_conf", "total", "total_conf"]].copy()
    return _chart(frame, data, "sobol", f"Sobol indices of {output}")


# ---------------------------------------------------------------------------
# Distributions
# ---------------------------------------------------------------------------

COMPACT_WIDTH = 240
COMPACT_HEIGHT = 110


def _infinite_text(value: float) -> str:
    if math.isinf(value):
        return "infinite" if value > 0 else "minus infinite"
    return format_number(value)


def distribution_chart(
    x: Any,
    y: Any,
    *,
    discrete: bool,
    percentiles: Mapping[float, float],
    mean: float,
    std: float,
    name: str = "distribution",
    compact: bool = False,
    title: str | None = None,
) -> Chart:
    """The shape of one distribution: a density curve through ``x`` and ``y`` (density), or
    for a ``discrete`` distribution a bar at each value of ``x`` with its probability ``y``,
    with a dashed marker at each of ``percentiles`` (percent to value). ``compact`` draws a
    small figure without title, legend or axis titles, to sit next to a form's fields."""
    xv = np.asarray(x, dtype=float)
    yv = np.clip(np.nan_to_num(np.asarray(y, dtype=float), nan=0.0, posinf=0.0), 0, None)
    if xv.size == 0 or xv.size != yv.size:
        raise ValueError("x and y must be of the same non-zero length")
    gap = float(np.min(np.diff(xv))) if discrete and xv.size > 1 else 0.0
    half = 0.4 * gap if gap > 0 else 0.5
    lo, hi = float(xv[0]), float(xv[-1])
    if discrete:
        lo, hi = lo - half, hi + half
    marks = {float(q): float(v) for q, v in percentiles.items()}
    label = "Probability" if discrete else "Density"
    kind_text = "probability of each value" if discrete else "density"
    title = title or f"{name} distribution"
    numbers = ", ".join(f"P{q:g} {format_number(v)}" for q, v in marks.items())
    description = (
        f"{kind_text} of a {name} distribution: mean {_infinite_text(mean)}, "
        f"std {_infinite_text(std)}, {numbers}"
    )
    top_value = float(yv.max()) or 1.0
    if compact:
        width, height = COMPACT_WIDTH, COMPACT_HEIGHT
        xs = _Linear([lo, hi], "", nice=False, count=4)
        xs.r0, xs.r1 = 8.0, width - 8.0
        top, bottom = 30.0, height - 20.0
        ys = _Linear([0, top_value], "", nice=False, zero=True)
        ys.lo, ys.hi = 0.0, top_value * 1.05
        ys.r0, ys.r1 = bottom, top + 4
        svg = _Svg(width, height)
        for t, text in zip(xs.ticks, xs.labels(), strict=True):
            svg.line(xs(t), bottom, xs(t), bottom + 3, "ax")
            svg.text(xs(t), height - 6, text, "mu sm", "middle")
        svg.line(xs.r0, bottom, xs.r1, bottom, "ax")
        texts = [f"P{q:g}" for q in marks]
    else:
        xs = _Linear([lo, hi], "Value", nice=False)
        ys = _Linear([0, top_value], label, zero=True)
        subtitle = f"mean {_infinite_text(mean)}, std {_infinite_text(std)}"
        frame = _Frame(title, xs, ys, subtitle=subtitle)
        svg = frame.svg
        top = frame.top
        texts = [f"P{q:g} {format_number(v)}" for q, v in marks.items()]
    y0 = ys(0)
    if discrete:
        bar = max(1.0, xs(lo + 2 * half * 0.9) - xs(lo)) if gap > 0 else 10.0
        for a, b in zip(xv, yv, strict=True):
            if b > 0:
                svg.rect(xs(a) - bar / 2, ys(b), bar, y0 - ys(b), "f0")
    else:
        points = [(xs(a), ys(b)) for a, b in zip(xv, yv, strict=True)]
        svg.polygon([(points[0][0], y0), *points, (points[-1][0], y0)], "f0 op")
        svg.polyline(points, "ln s0")
    positions = [xs(v) for v in marks.values()]
    rows = _label_rows(positions, [_width(t, 11) for t in texts], rows=2)
    first = 12.0 if compact else top + 10
    for px, text, r in zip(positions, texts, rows, strict=True):
        svg.line(px, first + 3 + 13 * r, px, y0, "rf", "4 3")
        svg.text(px, first + 13 * r, text, "sm ha", "middle")
    column = "probability" if discrete else "density"
    data = pd.DataFrame({"x": xv, column: yv})
    data.attrs.update(percentiles=marks, mean=mean, std=std)
    if compact:
        return Chart(svg.finish(title, description), data, "distribution", title)
    return _chart(frame, data, "distribution", description)


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------


def _density(dist: Any, lo: float, hi: float, points: int = 161) -> tuple[np.ndarray, np.ndarray]:
    """Density of a fitted distribution on a grid, from differences of its cdf (so it works
    for every family, truncated ones included); for a discrete family the probability of
    each whole number."""
    if getattr(dist, "discrete", False):
        k = np.arange(math.ceil(lo), math.floor(hi) + 1, dtype=float)
        if k.size > 400:
            k = np.unique(np.round(np.linspace(k[0], k[-1], 400)))
        p = np.asarray(dist.cdf(k), dtype=float) - np.asarray(dist.cdf(k - 1), dtype=float)
        return k, np.clip(p, 0, None)
    edges = np.linspace(lo, hi, points + 1)
    f = np.asarray(dist.cdf(edges), dtype=float)
    mids = (edges[:-1] + edges[1:]) / 2
    return mids, np.clip(np.diff(f) / np.diff(edges), 0, None)


def fit_chart(
    values: Any,
    fits: Mapping[str, Any],
    *,
    name: str = "value",
    bins: int = 30,
    title: str | None = None,
) -> Chart:
    """Histogram of the data (as a density) with the density of each fitted distribution in
    ``fits`` (name to distribution) as a line with its own dash pattern; a discrete family
    shows the probability of each whole number as points."""
    x = _values(values, name)
    whole = bool(np.all(x == np.round(x))) and 0 < np.ptp(x) <= 200
    if whole:  # one bin per whole number, centred on it
        counts, edges = np.histogram(x, bins=np.arange(x.min() - 0.5, x.max() + 1.5), density=True)
    else:
        counts, edges = np.histogram(x, bins=int(bins), density=True)
    curves = {k: _density(d, float(edges[0]), float(edges[-1])) for k, d in fits.items()}
    top = max([float(counts.max())] + [float(c[1].max()) for c in curves.values()])
    xs = _Linear([edges[0], edges[-1]], name, nice=False)
    ys = _Linear([0, top], "Density", zero=True)
    legend = _Legend()
    legend.add("data", "band", 0)
    for i, label in enumerate(curves):
        legend.add(label, "line", (i + 1) % SERIES, DASHES[(i + 1) % SERIES])
    binned = "a bin per whole number" if whole else f"{len(counts)} bins"
    frame = _Frame(
        title or f"Fitted distributions of {name}", xs, ys, legend=legend,
        subtitle=f"{x.size:,} values, {binned}",
    )  # fmt: skip
    svg = frame.svg
    y0 = ys(0)
    for left, right, c in zip(edges[:-1], edges[1:], counts, strict=True):
        if c > 0:
            svg.rect(xs(left), ys(c), xs(right) - xs(left), y0 - ys(c), "f0 op")
    rows = [("data", (a + b) / 2, c) for a, b, c in zip(edges[:-1], edges[1:], counts, strict=True)]
    for i, (label, (gx, gy)) in enumerate(curves.items()):
        color = (i + 1) % SERIES
        points = [(xs(a), ys(b)) for a, b in zip(gx, gy, strict=True)]
        if getattr(fits[label], "discrete", False):
            svg.polyline(points, f"ln tn s{color}", DASHES[color] or None)
            for px, py in points:
                svg.circle(px, py, 3, f"f{color}")
        else:
            svg.polyline(points, f"ln s{color}", DASHES[color] or None)
        rows += [(label, a, b) for a, b in zip(gx, gy, strict=True)]
    data = pd.DataFrame(rows, columns=["series", "x", "density"])
    return _chart(frame, data, "fit", f"fitted distributions of {name}")


def quantile_chart(
    values: Any, dist: Any, *, family: str, name: str = "value", title: str | None = None
) -> Chart:
    """Quantile plot: the data quantiles against those of the fitted distribution at 99
    probabilities (1 % to 99 %), with the line where they are equal."""
    x = _values(values, name)
    p = np.arange(1, 100) / 100
    theoretical = np.asarray(dist.ppf(p), dtype=float)
    sample = np.percentile(x, p * 100)
    both = [*theoretical, *sample]
    xs = _Linear(both, f"Quantile of the fitted {family}")
    ys = _Linear(both, f"Quantile of the data ({name})")
    legend = _Legend()
    legend.add("quantile pairs, 1% to 99%", "dot", 0)
    legend.add("equal quantiles", "ref", 0, "4 3")
    frame = _Frame(title or f"Quantile plot of {name} against {family}", xs, ys, legend=legend)
    lo = max(xs.lo, ys.lo)
    hi = min(xs.hi, ys.hi)
    frame.svg.line(xs(lo), ys(lo), xs(hi), ys(hi), "rf", "4 3")
    for a, b in zip(theoretical, sample, strict=True):
        if math.isfinite(a) and math.isfinite(b):
            frame.svg.circle(xs(a), ys(b), 2.8, "f0")
    data = pd.DataFrame({"probability": p, "theoretical": theoretical, "sample": sample})
    return _chart(frame, data, "quantile", f"quantile plot of {name} against {family}")


# ---------------------------------------------------------------------------
# Optimization
# ---------------------------------------------------------------------------


def history_chart(
    history: pd.DataFrame, *, objective: str = "objective", title: str | None = None
) -> Chart:
    """Best feasible objective found so far against the number of evaluations, one point per
    iteration, with each new stage of the search marked and named."""
    h = history.reset_index(drop=True)
    x = h["evaluations"].to_numpy(dtype=float)
    y = h["objective"].to_numpy(dtype=float)
    ok = np.isfinite(y)
    xs = _Linear([0, *x], "Evaluations", zero=True)
    ys = _Linear(y[ok] if ok.any() else [0, 1], f"Best {objective}")
    legend = _Legend()
    legend.add("best feasible so far", "line", 0)
    legend.add("start of a stage", "ref", 0, "2 3")
    frame = _Frame(title or f"Search progress of {objective}", xs, ys, legend=legend)
    svg = frame.svg
    stages = h["stage"].astype(str).tolist() if "stage" in h else [""] * len(h)
    for i, stage in enumerate(stages):
        if i == 0 or stage != stages[i - 1]:
            px = xs(x[i])
            svg.line(px, frame.top, px, frame.bottom, "rm", "2 3")
            svg.text(px + 4, frame.bottom - 6, stage, "mu sm ha")
    points = []
    for a, b, good in zip(x, y, ok, strict=True):
        if good:
            if points:
                points.append((xs(a), points[-1][1]))
            points.append((xs(a), ys(b)))
    svg.polyline(points, "ln s0")
    for a, b, good in zip(x, y, ok, strict=True):
        if good:
            svg.circle(xs(a), ys(b), 2.5, "f0")
    columns = [c for c in ("iteration", "stage", "evaluations", "objective", "feasible")
               if c in h.columns]  # fmt: skip
    return _chart(frame, h[columns].copy(), "history", f"search progress of {objective}")


def frontier_chart(table: pd.DataFrame, *, title: str | None = None) -> Chart:
    """Efficient frontier (a table from :func:`kerteriz.frontier`): the objective against the
    risk measure, efficient points filled and joined, dominated points hollow, infeasible
    points crossed."""
    risk = table.attrs.get("risk", "risk")
    objective = table.attrs.get("objective", "objective")
    t = table.reset_index(drop=True)
    xs = _Linear(t["risk"], f"Risk: {risk}", pad=0.05)
    ys = _Linear(t["objective"], f"Objective: {objective}", pad=0.05)
    legend = _Legend()
    legend.add("efficient", "dot", 0)
    legend.add("dominated", "ring", 3)
    if not t["feasible"].all():
        legend.add("infeasible", "cross", 3)
    frame = _Frame(title or f"Efficient frontier of {objective}", xs, ys, legend=legend)
    svg = frame.svg
    feasible = t["feasible"].astype(bool).to_numpy()
    dominated = t["dominated"].astype(bool).to_numpy()
    efficient = t[feasible & ~dominated].sort_values("risk", kind="stable")
    svg.polyline([(xs(a), ys(b)) for a, b in zip(efficient["risk"], efficient["objective"],
                                                strict=True)], "ln s0")  # fmt: skip
    status = []
    for a, b, f, d in zip(t["risk"], t["objective"], feasible, dominated, strict=True):
        px, py = xs(a), ys(b)
        if not f:
            svg.line(px - 4, py - 4, px + 4, py + 4, "ln s3")
            svg.line(px - 4, py + 4, px + 4, py - 4, "ln s3")
            status.append("infeasible")
        elif d:
            svg.circle(px, py, 5, "fb s3 ln")
            status.append("dominated")
        else:
            svg.circle(px, py, 4.5, "f0")
            status.append("efficient")
    data = t[["risk_limit", "risk", "objective", "feasible", "dominated"]].copy()
    data["status"] = status
    return _chart(frame, data, "frontier", f"efficient frontier of {objective}")


# ---------------------------------------------------------------------------
# Decision trees and influence diagrams
# ---------------------------------------------------------------------------


def tree_chart(tree: Any, solution: Any = None, *, title: str | None = None) -> Chart:
    """A decision tree as a diagram, root on the left: squares for decisions, circles for
    chance nodes and triangles for end points. Each branch shows its name, its probability
    (chance branches) and its own value; each node its rolled back value and each end point
    its total. Chosen decision branches are thick, the others dashed."""
    if solution is None:
        solution = tree.solve()
    root, values, choices = tree._output_tree(solution)
    leaves: list[Any] = []
    depth = [0]

    def count(node: Any, d: int) -> None:
        depth[0] = max(depth[0], d + 1)
        for b in node.branches:
            if b.node is None:
                leaves.append(b)
            else:
                count(b.node, d + 1)

    count(root, 0)
    longest = 0.0
    stack = [root]
    while stack:
        node = stack.pop()
        for b in node.branches:
            label = max(_width(_short(b.name, 24)), _width("p 0.000 · -0.000", 11))
            child = _width(_short(b.node.name, 24)) if b.node is not None else 0.0
            longest = max(longest, label + child)
            if b.node is not None:
                stack.append(b.node)
    column = max(150.0, longest + 64)
    row = 46.0
    legend = _Legend()
    legend.add("decision", "box", 0)
    legend.add("chance", "dot", 1)
    legend.add("chosen branch", "ref")
    legend.add("branch not chosen", "ref", 0, "4 3")
    title = title or f"Decision tree {tree.name}"
    what = "certainty equivalent" if solution.utility else "expected value"
    subtitle = f"{tree.objective}, {what} {format_number(solution.value)}"
    top = 30 + 17 + 18 + 18
    width = 30 + _width(_short(root.name, 24), 11) + depth[0] * column + 90
    height = top + row * len(leaves) + 16
    frame = _Frame(title, None, None, subtitle=subtitle, legend=legend, width=max(width, 420),
                   height=height)  # fmt: skip
    svg = frame.svg
    svg.parts = [p for p in svg.parts if 'class="ax"' not in p]  # no axes on a diagram
    top = frame.top + 12
    leaf_y = {id(b): top + row * (i + 0.5) for i, b in enumerate(leaves)}
    rows: list[dict[str, Any]] = []
    reach = dict(zip(solution.nodes["path"], solution.nodes["probability"], strict=True))

    def y_of(node: Any) -> float:
        ys = [leaf_y[id(b)] if b.node is None else y_of(b.node) for b in node.branches]
        return sum(ys) / len(ys)

    def draw(node: Any, x: float, y: float, base: float) -> None:
        cx = x + column
        for b in node.branches:
            cy = leaf_y[id(b)] if b.node is None else y_of(b.node)
            chosen = node.type == "decision" and choices.get(node.path) == b.name
            if node.type == "decision":
                cls, dash = ("rf th", None) if chosen else ("rm", "4 3")
            else:
                cls, dash = "rf", None
            svg.polyline([(x + 9, y), (x + 26, cy), (cx - 10, cy)], cls, dash)
            svg.text(x + 30, cy - 6, _short(b.name, 24), "b sm" if chosen else "sm")
            detail = format_number(b.value)
            if b.probability is not None:
                detail = f"p {format_number(b.probability, 3)} · {detail}"
            svg.text(x + 30, cy + 14, detail, "mu sm")
            total = base + b.value
            if b.node is None:
                svg.polygon([(cx - 8, cy), (cx + 4, cy - 7), (cx + 4, cy + 7)], "nd ff")
                svg.text(cx + 9, cy + 4, format_number(total), "sm")
                rows.append(
                    {"path": b.path, "name": b.name, "type": "end", "x": cx, "y": cy,
                     "value": total, "probability": reach.get(b.path), "chosen": None}
                )  # fmt: skip
            else:
                draw(b.node, cx, cy, total)
        _node(node, x, y)

    def _node(node: Any, x: float, y: float) -> None:
        if node.type == "decision":
            svg.rect(x - 8, y - 8, 16, 16, "nd f0")
        else:
            svg.circle(x, y, 8, "nd f1")
        svg.text(x + 8, y - 13, _short(node.name, 24), "b sm ha", "end")
        svg.text(x + 8, y + 23, format_number(values[node.path]), "sm ha", "end")
        rows.append(
            {"path": node.path, "name": node.name, "type": node.type, "x": x, "y": y,
             "value": values[node.path], "probability": reach.get(node.path),
             "chosen": choices.get(node.path)}
        )  # fmt: skip

    draw(root, 30.0 + _width(_short(root.name, 24), 11), y_of(root), 0.0)
    data = pd.DataFrame(rows).sort_values("y", kind="stable").reset_index(drop=True)
    return _chart(frame, data, "tree", f"decision tree {tree.name}")


def risk_profile_chart(
    profile: pd.DataFrame, *, name: str = "value", title: str | None = None
) -> Chart:
    """Risk profile of a policy (from :meth:`kerteriz.Solution.risk_profile`): the
    cumulative probability of each end value as a step curve, each step labelled with its
    own probability."""
    v = profile["value"].to_numpy(dtype=float)
    p = profile["probability"].to_numpy(dtype=float)
    c = profile["cumulative"].to_numpy(dtype=float)
    span = (v.max() - v.min()) or max(1.0, abs(v.max()))
    xs = _Linear([v.min() - 0.05 * span, v.max() + 0.05 * span], f"End {name}")
    ys = _Linear([0, 1], "Probability of a value at or below", percent=True)
    legend = _Legend()
    legend.add("cumulative probability", "line", 0)
    frame = _Frame(title or "Risk profile", xs, ys, legend=legend)
    points = [(xs(xs.lo), ys(0))]
    previous = 0.0
    for value, cum in zip(v, c, strict=True):
        points += [(xs(value), ys(previous)), (xs(value), ys(cum))]
        previous = cum
    points.append((xs(xs.hi), ys(previous)))
    frame.svg.polyline(points, "ln s0")
    for value, prob, cum in zip(v, p, c, strict=True):
        frame.svg.circle(xs(value), ys(cum), 3.5, "f0")
        if len(v) <= 16:
            frame.svg.text(xs(value) + 5, ys(cum) + 14, f"p {format_number(prob, 3)}", "mu sm")
    data = pd.DataFrame({"value": v, "probability": p, "cumulative": c})
    return _chart(frame, data, "risk_profile", f"risk profile of {name}")


def diagram_chart(diagram: Any, *, title: str | None = None) -> Chart:
    """An influence diagram: rectangles for decisions, ovals for chance nodes and diamonds
    for value nodes; solid arcs for dependence and dashed arcs for information (what is
    known when a decision is made, and each decision before the next)."""
    names = diagram.nodes()
    types = {n: diagram.spec.nodes[n].type for n in names}
    arcs: list[tuple[str, str, str]] = []
    for n in names:
        for parent in diagram._parents(n):
            arcs.append((parent, n, "dependence"))
    decisions = diagram.nodes("decision")
    for i, d in enumerate(decisions):
        if i > 0:
            arcs.append((decisions[i - 1], d, "information"))
        for c in diagram.spec.nodes[d].informed_by:
            arcs.append((c, d, "information"))
    rank: dict[str, int] = {}

    def level(n: str, seen: tuple[str, ...] = ()) -> int:
        if n not in rank:
            parents = [a for a, b, _ in arcs if b == n and a not in seen]
            rank[n] = 1 + max((level(p, (*seen, n)) for p in parents), default=-1)
        return rank[n]

    for n in names:
        level(n)
    layers: dict[int, list[str]] = {}
    for n in names:
        layers.setdefault(rank[n], []).append(n)
    size = {n: (max(70.0, _width(_short(n, 24)) + 30), 40.0) for n in names}
    column = max(w for w, _ in size.values()) + 60
    row = 74.0
    tallest = max(len(v) for v in layers.values())
    legend = _Legend()
    legend.add("decision", "box", 0)
    legend.add("chance", "dot", 1)
    legend.add("value", "diamond", 2)
    legend.add("dependence", "ref")
    legend.add("information", "ref", 0, "5 4")
    width = 40 + column * len(layers)
    height = 30 + 17 + 18 + 20 + row * tallest + 20
    frame = _Frame(
        title or f"Influence diagram {diagram.name}", None, None, legend=legend,
        subtitle=f"{diagram.objective}; {len(names)} nodes, {len(arcs)} arcs",
        width=max(width, 460), height=height,
    )  # fmt: skip
    svg = frame.svg
    svg.parts = [p for p in svg.parts if 'class="ax"' not in p]
    pos: dict[str, tuple[float, float]] = {}
    for r, members in layers.items():
        offset = (tallest - len(members)) * row / 2
        for i, n in enumerate(members):
            pos[n] = (40 + column * r + column / 2 - 30, frame.top + 20 + offset + row * (i + 0.5))

    def edge(n: str, dx: float, dy: float) -> tuple[float, float]:
        """Point where a ray from the centre of ``n`` in direction (dx, dy) leaves it."""
        x, y = pos[n]
        w, h = size[n][0] / 2, size[n][1] / 2
        length = math.hypot(dx, dy) or 1.0
        ux, uy = dx / length, dy / length
        if types[n] == "decision":
            t = min(w / abs(ux) if ux else math.inf, h / abs(uy) if uy else math.inf)
        elif types[n] == "chance":
            t = 1 / math.sqrt((ux / w) ** 2 + (uy / h) ** 2)
        else:
            t = 1 / (abs(ux) / w + abs(uy) / h)
        return x + ux * t, y + uy * t

    rows = []
    for a, b, kind in arcs:
        (x0, y0), (x1, y1) = pos[a], pos[b]
        sx, sy = edge(a, x1 - x0, y1 - y0)
        ex, ey = edge(b, x0 - x1, y0 - y1)
        length = math.hypot(ex - sx, ey - sy) or 1.0
        ux, uy = (ex - sx) / length, (ey - sy) / length
        dash = "5 4" if kind == "information" else None
        skip = rank[b] - rank[a] - 1
        if skip > 0:  # a quadratic curve through a control point off the straight line
            bow = 34.0 * skip * (1 if (y0 + y1) / 2 <= frame.top + 20 + row * tallest / 2 else -1)
            mx, my = (x0 + x1) / 2 - uy * bow, (y0 + y1) / 2 + ux * bow
            sx, sy = edge(a, mx - x0, my - y0)
            ex, ey = edge(b, mx - x1, my - y1)
            length = math.hypot(ex - mx, ey - my) or 1.0
            ux, uy = (ex - mx) / length, (ey - my) / length
            tip = f"{_c(ex - 8 * ux)},{_c(ey - 8 * uy)}"
            extra = f' stroke-dasharray="{dash}"' if dash else ""
            svg.add(
                f'<path d="M{_c(sx)},{_c(sy)} Q{_c(mx)},{_c(my)} {tip}" class="rf arc"{extra}/>'
            )
        else:
            svg.line(sx, sy, ex - 8 * ux, ey - 8 * uy, "rf arc", dash)
        svg.polygon([(ex, ey), (ex - 9 * ux - 4 * uy, ey - 9 * uy + 4 * ux),
                     (ex - 9 * ux + 4 * uy, ey - 9 * uy - 4 * ux)], "ff")  # fmt: skip
        rows.append({"source": a, "target": b, "kind": kind})
    for n in names:
        x, y = pos[n]
        w, h = size[n]
        if types[n] == "decision":
            svg.rect(x - w / 2, y - h / 2, w, h, "nd f0")
        elif types[n] == "chance":
            svg.ellipse(x, y, w / 2, h / 2, "nd f1")
        else:
            svg.polygon([(x, y - h / 2 - 6), (x + w / 2 + 6, y), (x, y + h / 2 + 6),
                         (x - w / 2 - 6, y)], "nd f2")  # fmt: skip
        svg.text(x, y + 4, _short(n, 24), "b fb" if types[n] == "decision" else "b", "middle")
    nodes = pd.DataFrame(
        [{"node": n, "type": types[n], "layer": rank[n], "x": pos[n][0], "y": pos[n][1]}
         for n in names]
    )  # fmt: skip
    nodes.attrs["arcs"] = pd.DataFrame(rows, columns=["source", "target", "kind"])
    return _chart(frame, nodes, "diagram", f"influence diagram {diagram.name}")


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------


def _task_names(simulation: Any, tasks: Sequence[str]) -> list[str]:
    labels = simulation.schedule.labels() or {}
    return [str(labels.get(t) or t) for t in tasks]


def schedule_chart(simulation: Any, *, percentile: float = 80, title: str | None = None) -> Chart:
    """Bars per task in file order: the baseline (outline, upper half of the row) and the
    given percentile of the simulated start and finish (filled, lower half). Tasks critical
    in the baseline are hatched and marked, milestones are diamonds, and the baseline finish
    is a reference line. Dates on the axis when the schedule has a start date, else working
    days."""
    gantt = simulation.gantt(percentile)
    label = f"p{float(percentile):g}"
    tasks = list(gantt.index)
    critical = set(simulation.baseline.critical_tasks)
    names = [f"{n} (critical)" if t in critical else n
             for t, n in zip(tasks, _task_names(simulation, tasks), strict=True)]  # fmt: skip
    dated = simulation.schedule.start is not None
    if dated:

        def span(prefix: str) -> tuple[np.ndarray, np.ndarray]:
            s = np.array([_ordinal(d) for d in gantt[f"{prefix}_start_date"]])
            f = np.array([_ordinal(d) + 1 for d in gantt[f"{prefix}_finish_date"]])
            return s, f

        base_s, base_f = span("baseline")
        q_s, q_f = span(label)
        milestone = (gantt["baseline_finish"] <= gantt["baseline_start"]).to_numpy()
        base_s = np.where(milestone, base_f, base_s)
        q_s = np.where(milestone, q_f, q_s)
        xs: _Linear = _Dates([*base_s, *base_f, *q_s, *q_f], "Date")
    else:
        base_s = gantt["baseline_start"].to_numpy(float)
        base_f = gantt["baseline_finish"].to_numpy(float)
        q_s = gantt[f"{label}_start"].to_numpy(float)
        q_f = gantt[f"{label}_finish"].to_numpy(float)
        milestone = base_f <= base_s
        xs = _Linear([0, *base_f, *q_f], "Working days from the start", zero=True)
    legend = _Legend()
    legend.add("baseline", "outline", 0)
    legend.add(f"P{float(percentile):g} of the simulation", "box", 0)
    legend.add("critical in the baseline", "hatch", 0)
    legend.add("milestone", "diamond", 1)
    legend.add("baseline finish", "ref", 0, "4 3")
    frame = _Frame(
        title or f"Schedule of {simulation.schedule.name}", xs, None, legend=legend,
        categories=names, row=28,
        subtitle=f"P{float(percentile):g} per task over {simulation.result.n:,} samples",
    )  # fmt: skip
    svg = frame.svg
    for i, t in enumerate(tasks):
        top, h = frame.band(i)
        if milestone[i]:
            for value, y, cls in ((base_f[i], top + h * 0.3, "fb s1 tn"),
                                  (q_f[i], top + h * 0.7, "f1")):  # fmt: skip
                px = xs(value)
                svg.polygon([(px, y - 6), (px + 6, y), (px, y + 6), (px - 6, y)], cls)
            continue
        svg.rect(xs(base_s[i]), top + 4, xs(base_f[i]) - xs(base_s[i]), h / 2 - 5, "fb s0 tn")
        if t in critical:
            svg.rect(xs(q_s[i]), top + h / 2 + 1, xs(q_f[i]) - xs(q_s[i]), h / 2 - 5, None,
                     hatch=0)  # fmt: skip
        else:
            svg.rect(xs(q_s[i]), top + h / 2 + 1, xs(q_f[i]) - xs(q_s[i]), h / 2 - 5, "f0")
    end = max(base_f)
    svg.line(xs(end), frame.top, xs(end), frame.bottom, "rf", "4 3")
    data = gantt.copy()
    data.insert(0, "task", tasks)
    data["critical"] = [t in critical for t in tasks]
    data["milestone"] = milestone
    return _chart(frame, data, "schedule", f"schedule bars of {simulation.schedule.name}")


def plan_chart(schedule: Any, *, title: str | None = None) -> Chart:
    """The baseline plan without uncertainty: one bar per task in file order from its early
    start to its early finish, critical tasks hatched and marked, the total float of the
    others as a dashed line to their late finish, milestones as diamonds and the project
    finish as a reference line. Dates on the axis when the schedule has a start date, else
    working days."""
    cp = schedule.critical_path()
    table = cp.table
    tasks = list(table.index)
    labels = schedule.labels() or {}
    names = [
        f"{labels.get(t) or t} (critical)" if bool(c) else str(labels.get(t) or t)
        for t, c in zip(tasks, table["critical"], strict=True)
    ]
    es = table["early_start"].to_numpy(float)
    ef = table["early_finish"].to_numpy(float)
    lf = table["late_finish"].to_numpy(float)
    milestone = ef <= es
    dated = schedule.start is not None
    if dated:
        finish_dates = schedule.dates_at(ef, finish=True)
        # a milestone's dates are the day it completes, as in ScheduleSimulation.gantt
        start_dates = [
            f_date if m else s_date
            for s_date, f_date, m in zip(
                schedule.dates_at(es), finish_dates, milestone, strict=True
            )
        ]
        late_dates = schedule.dates_at(lf, finish=True)
        s = np.array([float(d.toordinal()) for d in start_dates])
        f = np.array([float(d.toordinal()) + 1 for d in finish_dates])
        late = np.array([float(d.toordinal()) + 1 for d in late_dates])
        s = np.where(milestone, f, s)
        late = np.maximum(late, f)
        xs: _Linear = _Dates([*s, *f, *late], "Date")
    else:
        s, f, late = es, ef, np.maximum(lf, ef)
        xs = _Linear([0, *f, *late], "Working days from the start", zero=True)
    floats = table["total_float"].to_numpy(float)
    legend = _Legend()
    legend.add("task", "box", 0)
    legend.add("critical", "hatch", 0)
    legend.add("total float", "ref", 0, "2 2")
    legend.add("milestone", "diamond", 1)
    legend.add("project finish", "ref", 0, "4 3")
    finish_text = (
        cp.finish_date.isoformat()
        if cp.finish_date is not None
        else f"working day {format_number(cp.duration)}"
    )
    frame = _Frame(
        title or f"Plan of {schedule.name}", xs, None, legend=legend, categories=names, row=26,
        subtitle=f"Baseline durations, no uncertainty: {format_number(cp.duration)} working "
                 f"days, finish {finish_text}",
    )  # fmt: skip
    svg = frame.svg
    for i in range(len(tasks)):
        top, h = frame.band(i)
        mid = top + h / 2
        if not milestone[i] and floats[i] > 0 and late[i] > f[i]:
            svg.line(xs(f[i]), mid, xs(late[i]), mid, "rf", "2 2")
            svg.line(xs(late[i]), mid - 4, xs(late[i]), mid + 4, "rf")
        if milestone[i]:
            px = xs(f[i])
            svg.polygon([(px, mid - 7), (px + 7, mid), (px, mid + 7), (px - 7, mid)], "f1")
            continue
        if bool(table["critical"].iloc[i]):
            svg.rect(xs(s[i]), top + 5, xs(f[i]) - xs(s[i]), h - 10, None, hatch=0)
        else:
            svg.rect(xs(s[i]), top + 5, xs(f[i]) - xs(s[i]), h - 10, "f0")
    end = xs(max(f))
    svg.line(end, frame.top, end, frame.bottom, "rf", "4 3")
    data = table.reset_index()
    data["milestone"] = milestone
    if dated:
        data["start_date"] = start_dates
        data["finish_date"] = finish_dates
    data.attrs.update(duration=cp.duration, critical_tasks=list(cp.critical_tasks))
    return _chart(frame, data, "plan", f"plan of {schedule.name}")


def criticality_chart(simulation: Any, *, title: str | None = None) -> Chart:
    """Criticality of each task: the share of samples in which it is on the critical path,
    largest on top, labelled with the percentage."""
    tasks = simulation.tasks.sort_values("criticality", ascending=False, kind="stable")
    names = _task_names(simulation, list(tasks.index))
    share = tasks["criticality"].to_numpy(dtype=float)
    xs = _bar_axis([*share, 1.0], "Share of samples on the critical path", percent=True)
    frame = _Frame(
        title or f"Task criticality of {simulation.schedule.name}", xs, None, right=56,
        categories=names, subtitle=f"{simulation.result.n:,} samples",
    )  # fmt: skip
    for i, s in enumerate(share):
        top, h = frame.band(i)
        frame.svg.rect(xs(0), top + 5, xs(s) - xs(0), h - 10, "f0")
        frame.svg.text(xs(s) + 5, top + h / 2 + 4, format_percent(s), "sm ha")
    data = pd.DataFrame({"task": list(tasks.index), "criticality": share})
    return _chart(frame, data, "criticality", f"task criticality of {simulation.schedule.name}")


def finish_chart(simulation: Any, *, title: str | None = None) -> Chart:
    """Cumulative probability of the project finish (dates when the schedule has a start
    date, else working days), drawn through its 101 percentiles, with the baseline finish
    marked and the probability of meeting it."""
    durations = simulation.result.values("duration")
    q = _quantiles(_values(durations, "duration"))
    baseline = simulation.baseline.duration
    probability = simulation.baseline_probability
    dated = simulation.schedule.start is not None
    if dated:
        dates = simulation.schedule.dates_at(q, finish=True)
        xv = np.array([float(d.toordinal()) for d in dates])
        base_x = float(simulation.schedule.date_at(baseline, finish=True).toordinal())
        xs: _Linear = _Dates([*xv, base_x], "Finish date")
        base_text = simulation.schedule.date_at(baseline, finish=True).isoformat()
    else:
        xv, base_x = q, float(baseline)
        xs = _Linear([*xv, base_x], "Project duration (working days)")
        base_text = format_number(baseline)
    ys = _Linear([0, 1], "Probability of finishing by", percent=True)
    legend = _Legend()
    legend.add("simulated finish", "line", 0)
    legend.add(f"baseline {base_text}: P {format_percent(probability)}", "ref", 0, "4 3")
    frame = _Frame(title or f"Finish of {simulation.schedule.name}", xs, ys, legend=legend)
    frame.svg.polyline([(xs(a), ys(p / 100)) for a, p in zip(xv, QUANTILE_STEPS, strict=True)],
                       "ln s0")  # fmt: skip
    px = xs(base_x)
    frame.svg.line(px, frame.top, px, frame.bottom, "rf", "4 3")
    frame.svg.circle(px, ys(probability), 4.5, "f1")
    frame.svg.text(
        px + 7, ys(probability) - 6, f"baseline, P {format_percent(probability)}", "b ha"
    )
    data = pd.DataFrame({"percentile": QUANTILE_STEPS, "duration": q})
    if dated:
        data["finish_date"] = dates
    data.attrs.update(baseline=baseline, baseline_probability=probability)
    return _chart(frame, data, "finish", f"finish of {simulation.schedule.name}")


# ---------------------------------------------------------------------------
# Forecasts
# ---------------------------------------------------------------------------

HISTORY_POINTS = 240  # most history values a forecast chart shows


def _time_axis(series: Any, positions: np.ndarray, extra: Sequence[Any] = ()) -> Any:
    if series.times is None:
        return None
    return [*series.times[positions], *extra]


def forecast_chart(forecast: Any, *, title: str | None = None) -> Chart:
    """History of the series, the forecast mean and its interval as a band. At most the last
    240 history values are drawn."""
    s = forecast.series
    y = np.asarray(s.values, dtype=float)
    start = max(0, y.size - HISTORY_POINTS)
    positions = np.arange(start, y.size)
    table = forecast.table
    if s.times is not None:
        hx = np.array([_ordinal(t) for t in s.times[positions]])
        fx = np.array([_ordinal(t) for t in table["time"]])
        xs: _Linear = _Dates([*hx, *fx], "Time")
    else:
        hx = positions.astype(float)
        fx = y.size - 1 + table["step"].to_numpy(float)
        xs = _Linear([*hx, *fx], "Position")
    mean = table["mean"].to_numpy(float)
    lower, upper = table["lower"].to_numpy(float), table["upper"].to_numpy(float)
    ys = _Linear([*y[positions], *lower, *upper], s.name)
    legend = _Legend()
    legend.add("history", "line", 0)
    legend.add(f"forecast mean ({forecast.chosen})", "line", 1, DASHES[1])
    legend.add(f"{format_percent(forecast.level)} interval", "band", 1)
    shown = "" if start == 0 else f", last {HISTORY_POINTS} of {y.size} values shown"
    frame = _Frame(
        title or f"Forecast of {s.name}", xs, ys, legend=legend,
        subtitle=f"{forecast.model}, {forecast.horizon} steps ahead{shown}",
    )  # fmt: skip
    svg = frame.svg
    band = [(xs(a), ys(b)) for a, b in zip(fx, upper, strict=True)]
    band += [(xs(a), ys(b)) for a, b in zip(fx[::-1], lower[::-1], strict=True)]
    svg.polygon([(xs(hx[-1]), ys(y[-1])), *band[: len(fx)], *band[len(fx):],
                 (xs(hx[-1]), ys(y[-1]))], "f1 op")  # fmt: skip
    svg.polyline([(xs(a), ys(b)) for a, b in zip(hx, y[positions], strict=True)], "ln s0")
    svg.polyline([(xs(hx[-1]), ys(y[-1]))] + [(xs(a), ys(b)) for a, b in zip(fx, mean,
                 strict=True)], "ln s1", DASHES[1])  # fmt: skip
    history = pd.DataFrame({"part": "history", "position": positions, "value": y[positions]})
    future = pd.DataFrame({"part": "forecast", "position": y.size - 1 + table["step"],
                           "value": mean, "lower": lower, "upper": upper})  # fmt: skip
    if s.times is not None:
        history["time"] = s.times[positions]
        future["time"] = table["time"].to_numpy()
    data = pd.concat([history, future], ignore_index=True)
    return _chart(frame, data, "forecast", f"forecast of {s.name}")


def holdout_chart(forecast: Any, *, title: str | None = None) -> Chart:
    """The holdout comparison: the held out values against the forecast of the chosen
    method fitted without them, after some of the values before them for context."""
    from kerteriz.forecasting import _FITTERS

    s = forecast.series
    y = np.asarray(s.values, dtype=float)
    k = forecast.holdout
    train = y[:-k]
    fit = _FITTERS[forecast.chosen](train, s.season, forecast._fit.spec)
    predicted, low, high = fit.forecast(k, forecast.level)
    context = min(train.size, max(3 * k, 24))
    positions = np.arange(y.size - k - context, y.size)
    held = np.arange(y.size - k, y.size)
    if s.times is not None:
        px = np.array([_ordinal(t) for t in s.times[positions]])
        hx = np.array([_ordinal(t) for t in s.times[held]])
        xs: _Linear = _Dates(px, "Time")
    else:
        px, hx = positions.astype(float), held.astype(float)
        xs = _Linear(px, "Position")
    ys = _Linear([*y[positions], *predicted, *low, *high], s.name)
    mase = forecast.accuracy.loc[forecast.chosen, "mase"]
    legend = _Legend()
    legend.add("actual", "line", 0)
    legend.add(f"forecast without the holdout ({forecast.chosen})", "line", 1, DASHES[1])
    legend.add(f"{format_percent(forecast.level)} interval", "band", 1)
    frame = _Frame(
        title or f"Holdout check of {s.name}", xs, ys, legend=legend,
        subtitle=f"last {k} values held out; scaled error {format_number(mase, 3)}",
    )  # fmt: skip
    svg = frame.svg
    svg.rect(xs(hx[0]), frame.top, xs(hx[-1]) - xs(hx[0]), frame.bottom - frame.top, "f5 op")
    svg.text(xs(hx[0]) + 4, frame.top + 12, "holdout", "mu sm")
    band = [(xs(a), ys(b)) for a, b in zip(hx, high, strict=True)]
    band += [(xs(a), ys(b)) for a, b in zip(hx[::-1], low[::-1], strict=True)]
    svg.polygon(band, "f1 op")
    svg.polyline([(xs(a), ys(b)) for a, b in zip(px, y[positions], strict=True)], "ln s0")
    svg.polyline([(xs(a), ys(b)) for a, b in zip(hx, predicted, strict=True)], "ln s1",
                 DASHES[1])  # fmt: skip
    data = pd.DataFrame({"position": held, "actual": y[held], "forecast": predicted,
                         "lower": low, "upper": high})  # fmt: skip
    if s.times is not None:
        data.insert(1, "time", s.times[held])
    return _chart(frame, data, "holdout", f"holdout check of {s.name}")


# ---------------------------------------------------------------------------
# Statistics and prediction
# ---------------------------------------------------------------------------


def coefficient_chart(
    coefficients: pd.DataFrame,
    *,
    level: float = 0.95,
    intercept: bool = False,
    title: str | None = None,
) -> Chart:
    """Regression coefficients with their confidence intervals: a point per term on a
    whisker, and a reference line at zero. The intercept is left out unless asked for."""
    table = coefficients if intercept else coefficients.drop(index="intercept", errors="ignore")
    names = [str(t) for t in table.index]
    est = table["estimate"].to_numpy(float)
    lo, hi = table["ci_low"].to_numpy(float), table["ci_high"].to_numpy(float)
    xs = _Linear([*lo, *hi, 0], "Coefficient", pad=0.04)
    legend = _Legend()
    legend.add("estimate", "dot", 0)
    legend.add(f"{format_percent(level)} interval", "ref")
    legend.add("zero", "ref", 0, "4 3")
    frame = _Frame(
        title or "Regression coefficients", xs, None, legend=legend, right=56, categories=names,
        subtitle="" if intercept else "intercept not shown",
    )  # fmt: skip
    svg = frame.svg
    svg.line(xs(0), frame.top, xs(0), frame.bottom, "rf", "4 3")
    for i in range(len(names)):
        top, h = frame.band(i)
        y = top + h / 2
        svg.line(xs(lo[i]), y, xs(hi[i]), y, "rf")
        svg.line(xs(lo[i]), y - 4, xs(lo[i]), y + 4, "rf")
        svg.line(xs(hi[i]), y - 4, xs(hi[i]), y + 4, "rf")
        svg.circle(xs(est[i]), y, 4.5, "f0")
        svg.text(xs(hi[i]) + 6, y + 4, format_number(est[i]), "sm ha")
    data = pd.DataFrame({"term": names, "estimate": est, "ci_low": lo, "ci_high": hi})
    return _chart(frame, data, "coefficients", "regression coefficients")


def importance_chart(
    importance: pd.DataFrame, *, score: str = "error", title: str | None = None
) -> Chart:
    """Permutation importance of each feature (a table with ``importance`` and ``std``):
    a bar per feature, largest on top, with one standard deviation as a whisker."""
    t = importance.sort_values("importance", ascending=False, kind="stable")
    names = [str(n) for n in t.index]
    v = t["importance"].to_numpy(float)
    sd = t["std"].to_numpy(float) if "std" in t else np.zeros_like(v)
    xs = _bar_axis([*(v - sd), *(v + sd)], f"Increase in {score} when shuffled")
    legend = _Legend()
    legend.add("mean increase", "box", 0)
    legend.add("one standard deviation", "ref")
    frame = _Frame(
        title or "Feature importance", xs, None, legend=legend, right=56, categories=names
    )
    for i in range(len(names)):
        top, h = frame.band(i)
        frame.svg.rect(xs(0), top + 6, xs(v[i]) - xs(0), h - 12, "f0")
        y = top + h / 2
        frame.svg.line(xs(v[i] - sd[i]), y, xs(v[i] + sd[i]), y, "rf")
        frame.svg.text(max(xs(v[i] + sd[i]), xs(v[i]), xs(0)) + 5, y + 4, format_number(v[i], 3),
                       "sm ha")  # fmt: skip
    data = pd.DataFrame({"feature": names, "importance": v, "std": sd})
    return _chart(frame, data, "importance", "feature importance")


def comparison_chart(
    comparison: pd.DataFrame,
    *,
    metric: str = "score",
    chosen: str | None = None,
    title: str | None = None,
) -> Chart:
    """Cross validated score of each method (``cv_mean``, with ``cv_std`` as a whisker when
    given), best (lowest) on top; the chosen method is hatched and labelled."""
    t = comparison.sort_values("cv_mean", kind="stable")
    names = [str(n) for n in t.index]
    if chosen is None and "chosen" in t:
        picked = t.index[t["chosen"].astype(bool)]
        chosen = str(picked[0]) if len(picked) else None
    v = t["cv_mean"].to_numpy(float)
    sd = t["cv_std"].to_numpy(float) if "cv_std" in t else np.zeros_like(v)
    xs = _bar_axis([*(v + sd)], f"Cross validated {metric} (lower is better)")
    legend = _Legend()
    legend.add("method", "box", 0)
    legend.add("chosen", "hatch", 1)
    if "cv_std" in t:
        legend.add("one standard deviation over the folds", "ref")
    labels = [f"{n} (chosen)" if n == chosen else n for n in names]
    frame = _Frame(
        title or "Method comparison", xs, None, legend=legend, right=56, categories=labels
    )
    for i, n in enumerate(names):
        top, h = frame.band(i)
        if n == chosen:
            frame.svg.rect(xs(0), top + 6, xs(v[i]) - xs(0), h - 12, None, hatch=1)
        else:
            frame.svg.rect(xs(0), top + 6, xs(v[i]) - xs(0), h - 12, "f0")
        y = top + h / 2
        if sd[i] > 0:
            frame.svg.line(xs(v[i] - sd[i]), y, xs(v[i] + sd[i]), y, "rf")
        frame.svg.text(xs(v[i] + sd[i]) + 5, y + 4, format_number(v[i], 3), "sm ha")
    data = pd.DataFrame({"method": names, "cv_mean": v, "cv_std": sd,
                         "chosen": [n == chosen for n in names]})  # fmt: skip
    return _chart(frame, data, "comparison", "method comparison")


# ---------------------------------------------------------------------------
# The chart methods of the analysis objects
# ---------------------------------------------------------------------------

RESULT_KINDS = (
    "histogram",
    "cumulative",
    "overlay",
    "convergence",
    "tornado",
    "contribution",
    "spider",
    "scatter",
)
FIT_KINDS = ("density", "quantile")
TREE_KINDS = ("tree", "risk_profile")
DIAGRAM_KINDS = ("diagram", "tree", "risk_profile")
SCHEDULE_KINDS = ("bars", "criticality", "finish")
FORECAST_KINDS = ("forecast", "holdout")
PREDICTOR_KINDS = ("importance", "comparison")


def result_chart(
    result: Any, name: str | None = None, kind: str = "histogram", **options: Any
) -> Chart:
    """The chart of :meth:`kerteriz.Result.chart`."""
    _check_kind(kind, RESULT_KINDS, "result chart")
    if name is None:
        name = result.output_names[0] if result.output_names else result.names[0]
    title = options.pop("title", None)
    if kind in ("tornado", "contribution", "spider") and name not in result.output_names:
        raise ValueError(
            f"{kind} explains an output; {name!r} is not one of {', '.join(result.output_names)}"
        )
    if kind == "histogram":
        return histogram_chart(result.values(name), name, title=title, **options)
    if kind == "cumulative":
        return cumulative_chart(result.values(name), name, title=title, **options)
    if kind == "overlay":
        compare = options.pop("compare", None)
        if not compare:
            raise ValueError("an overlay needs compare: other variable names or results")
        series: dict[str, Any] = {}
        results = any(not isinstance(c, str) for c in compare)
        own = f"{name} (seed {result.seed})" if results else name
        series[own] = result.values(name)
        for i, other in enumerate(compare, start=2):
            if isinstance(other, str):
                series[other] = result.values(other)
            else:
                label = f"{name} (seed {other.seed})"
                series[label if label not in series else f"{name} (run {i})"] = other.values(name)
        style = options.pop("style", "cumulative")
        return overlay_chart(series, kind=style, title=title, x_title=options.pop("x_title", name),
                             **options)  # fmt: skip
    if kind == "convergence":
        statistic = options.pop("statistic", "mean")
        steps = options.pop("steps", 20)
        table = result.convergence(name, statistic, steps)
        return convergence_chart(table, name, statistic=statistic, title=title, **options)
    if kind == "tornado":
        method = options.pop("method", "samples")
        if method == "samples":
            table = result.tornado(name, **options)
        elif method == "one_at_a_time":
            if result.model is None:
                raise ValueError("a one at a time tornado needs the result's model")
            from kerteriz.sensitivity import tornado

            table = tornado(result.model, name, **options)
        else:
            raise ValueError(f"method must be 'samples' or 'one_at_a_time', got {method!r}")
        return tornado_chart(table, title=title)
    if kind == "contribution":
        table = result.sensitivity(name)
        table.attrs["output"] = name
        return contribution_chart(table, title=title)
    if kind == "spider":
        if result.model is None:
            raise ValueError("a spider chart needs the result's model")
        from kerteriz.sensitivity import spider

        return spider_chart(spider(result.model, name, **options), title=title)
    other = options.pop("y", None)
    if other is None:
        raise ValueError("a scatter chart needs y, the name of the second variable")
    rho = float(result.correlation("spearman", [name, other]).iloc[0, 1])
    return scatter_chart(result.values(name), result.values(other), name, other,
                         correlation=rho, title=title, **options)  # fmt: skip


def fit_result_chart(
    fit: Any,
    kind: str = "density",
    *,
    family: str | None = None,
    families: Sequence[str] | None = None,
    name: str = "value",
    title: str | None = None,
    **options: Any,
) -> Chart:
    """The chart of :meth:`kerteriz.fitting.FitResult.chart`."""
    _check_kind(kind, FIT_KINDS, "fit chart")
    if kind == "quantile":
        chosen = family or fit.best_name
        return quantile_chart(fit.values, fit.distribution(chosen), family=chosen, name=name,
                              title=title)  # fmt: skip
    if families is None:
        fitted = fit.table[fit.table["skipped"].isna()] if "skipped" in fit.table else fit.table
        families = [str(f) for f in fitted.index[:3]]
    return fit_chart(fit.values, {f: fit.distribution(f) for f in families}, name=name,
                     title=title, **options)  # fmt: skip


def tree_solution_chart(
    tree: Any, kind: str = "tree", solution: Any = None, title: str | None = None
) -> Chart:
    """The chart of :meth:`kerteriz.DecisionTree.chart`."""
    _check_kind(kind, TREE_KINDS, "tree chart")
    solution = solution if solution is not None else tree.solve()
    if kind == "tree":
        return tree_chart(tree, solution, title=title)
    return risk_profile_chart(solution.risk_profile(), name="value",
                              title=title or f"Risk profile of {tree.name}")  # fmt: skip


def schedule_simulation_chart(
    simulation: Any, kind: str = "bars", percentile: float = 80, title: str | None = None
) -> Chart:
    """The chart of :meth:`kerteriz.schedule.ScheduleSimulation.chart`."""
    _check_kind(kind, SCHEDULE_KINDS, "schedule chart")
    if kind == "bars":
        return schedule_chart(simulation, percentile=percentile, title=title)
    if kind == "criticality":
        return criticality_chart(simulation, title=title)
    return finish_chart(simulation, title=title)


def predictor_chart(predictor: Any, kind: str = "importance", title: str | None = None) -> Chart:
    """The chart of :meth:`kerteriz.prediction.Predictor.chart`."""
    _check_kind(kind, PREDICTOR_KINDS, "predictor chart")
    score = "root mean squared error" if predictor.metric == "rmse" else "log loss"
    if kind == "importance":
        return importance_chart(predictor.importance(), score=score, title=title)
    return comparison_chart(predictor.comparison, metric=score, chosen=predictor.chosen,
                            title=title)  # fmt: skip
