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

__all__ = ["Chart", "format_number", "format_percent", "nice_ticks"]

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
            return [d.isoformat() for d in self.dates]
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
        top = 30.0 + (17 if subtitle else 0)
        legend_rows = self._legend_rows(width)
        top += 18 * len(legend_rows) + (6 if legend_rows else 4)
        if self.categories is not None:
            left = 14 + max([_width(c) for c in self.categories] + [20])
            height = top + row * len(self.categories) + 50
        else:
            labels = y.labels() if y is not None else []
            left = 30 + max([_width(t) for t in labels] + [10])
        self.height = height
        self.left, self.top = left, top
        self.right = width - right
        self.bottom = height - 46
        self.svg = _Svg(width, height)
        self.row = row
        self.svg.text(12, 22, title, "ti")
        if subtitle:
            self.svg.text(12, 40, subtitle, "mu")
        self._draw_legend(legend_rows, top - 18 * len(legend_rows) - 2)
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
