"""Forecasting a time series from a data table.

:func:`prepare_series` reads one value column, with an optional time column, into an equally
spaced series: it parses and sorts the times, infers the frequency and the season length, and
refuses duplicate times, gaps and missing values with an error that names the first offending
time. Nothing is filled in silently.

The forecasting methods need statsmodels, an optional dependency: ``pip install kerteriz[stats]``.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from kerteriz.datastats import (
    StatisticsError,
    TableLike,
    as_table,
    check_columns,
    is_numeric,
)

__all__ = ["Series", "prepare_series"]

MIN_LENGTH = 4

# Candidate frequencies from coarse to fine: (name, pandas offset alias builder, season length).
# The coarsest grid that holds every time is the frequency of the series.
_FREQUENCIES: Sequence[tuple[str, str, int | None]] = (
    ("yearly", "YS", None),
    ("yearly", "YE", None),
    ("quarterly", "QS", 4),
    ("quarterly", "QE", 4),
    ("monthly", "MS", 12),
    ("monthly", "ME", 12),
    ("weekly", "W", 52),
    ("business daily", "B", 5),
    ("daily", "D", 7),
    ("hourly", "h", 24),
    ("minutely", "min", None),
    ("secondly", "s", None),
)
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")
_WEEKDAYS = ("MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN")


@dataclass(frozen=True)
class Series:
    """An equally spaced series ready to forecast.

    ``values`` are the observations in time order. ``times`` are their times, or ``None``
    when the table had no time column and the rows were taken as equally spaced steps.
    ``frequency`` names the spacing (``"monthly"``) and ``freq`` is its pandas offset alias;
    both are ``None`` without times. ``season`` is the season length in steps, or ``None``.
    """

    name: str
    values: np.ndarray
    times: pd.DatetimeIndex | None
    frequency: str | None
    freq: str | None
    season: int | None

    def __len__(self) -> int:
        return int(self.values.size)

    def future_times(self, horizon: int) -> pd.DatetimeIndex | None:
        """The ``horizon`` times after the last one, or ``None`` without times."""
        if self.times is None or self.freq is None:
            return None
        return pd.date_range(self.times[-1], periods=horizon + 1, freq=self.freq)[1:]

    def label(self, position: int) -> str:
        """The time of the value at ``position``, or ``row <position>`` without times."""
        if self.times is None:
            return f"row {position}"
        return _time_text(self.times[position])


def _time_text(t: pd.Timestamp) -> str:
    if t == t.normalize():
        return t.strftime("%Y-%m-%d")
    return t.isoformat(sep=" ")


def _alias(base: str, first: pd.Timestamp) -> str:
    if base in ("YS", "YE", "QS", "QE"):
        return f"{base}-{_MONTHS[first.month - 1]}"
    if base == "W":
        return f"W-{_WEEKDAYS[first.weekday()]}"
    return base


def _grid(
    times: pd.DatetimeIndex, upto: pd.Timestamp | None = None
) -> tuple[str, str, int | None, pd.DatetimeIndex] | None:
    """The coarsest regular grid from the first time to ``upto`` (default: the last time)
    that holds every time."""
    first, last = times[0], times[-1] if upto is None else upto
    for name, base, season in _FREQUENCIES:
        alias = _alias(base, first)
        grid = pd.date_range(first, last, freq=alias)
        if len(grid) == 0 or grid[0] != first:
            continue
        if times.isin(grid).all():
            return name, alias, season, grid
    return None


def _irregular(times: pd.DatetimeIndex, column: str) -> StatisticsError:
    """Error naming the first time that breaks the rhythm of the times before it."""

    def gapless(k: int) -> bool:
        found = _grid(times[:k])
        return found is not None and len(found[3]) == k

    low, high = 2, len(times)  # gapless(2) always holds; gapless(len) does not
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (mid, high) if gapless(mid) else (low, mid)
    name = _grid(times[:low])[0]  # type: ignore[index]
    return StatisticsError(
        f"the times in {column!r} are not equally spaced: the times up to "
        f"{_time_text(times[low - 1])} are {name}, but {_time_text(times[low])} breaks that "
        "rhythm; aggregate the series to a regular frequency first"
    )


def prepare_series(
    table: TableLike,
    value: str,
    time: str | None = None,
    season: int | None = None,
) -> Series:
    """Read ``value`` (and ``time``) from a table into an equally spaced :class:`Series`.

    Without ``time`` the rows are taken in table order as equally spaced steps. With
    ``time`` the times are parsed as dates, sorted and their frequency inferred (yearly,
    quarterly, monthly, weekly, business daily, daily, hourly, by the minute or second).
    Duplicate times, gaps and missing values raise :class:`StatisticsError` naming the first
    offending time; nothing is filled in.

    ``season`` is the season length in steps; ``1`` means no season. By default it follows
    the frequency: monthly 12, quarterly 4, weekly 52, business daily 5, daily 7, hourly 24,
    otherwise none.
    """
    if season is not None:
        if isinstance(season, bool) or not isinstance(season, int | np.integer) or season < 1:
            raise StatisticsError(f"season must be a positive integer or None, got {season!r}")
    df = as_table(table)
    check_columns(df, [value] if time is None else [value, time])
    if time is not None and time == value:
        raise StatisticsError("the value and time columns must differ")
    if not is_numeric(df[value]):
        raise StatisticsError(f"column {value!r} is not numeric (dtype {df[value].dtype})")

    times = None
    frequency = freq = None
    inferred = None
    if time is None:
        values = df[value].astype(float).reset_index(drop=True)
    else:
        raw = df[time]
        if raw.isna().any():
            row = int(np.flatnonzero(raw.isna().to_numpy())[0])
            raise StatisticsError(
                f"time column {time!r} is empty at row {row}; give every row a time"
            )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                parsed = pd.to_datetime(raw)
        except (ValueError, TypeError) as exc:
            raise StatisticsError(
                f"time column {time!r} cannot be read as dates: {exc}; use a format such as "
                "2024-01-31"
            ) from None
        if getattr(parsed.dt, "tz", None) is not None:
            parsed = parsed.dt.tz_localize(None)
        order = np.argsort(parsed.to_numpy(), kind="stable")
        parsed = pd.DatetimeIndex(parsed.to_numpy()[order])
        values = pd.Series(df[value].to_numpy(dtype=float)[order])
        dup = parsed.duplicated()
        if dup.any():
            t = parsed[int(np.flatnonzero(dup)[0])]
            raise StatisticsError(
                f"time {_time_text(t)} appears more than once in {time!r}; combine the rows "
                "of each time first, for example by summing or averaging them"
            )
        if len(parsed) >= 2:
            found = _grid(parsed)
            # a grid that needs more missing rows than there are rows is not a gap but an
            # irregular series
            if found is None or len(found[3]) > 2 * len(parsed):
                raise _irregular(parsed, time)
            frequency, freq, inferred, grid = found
            if len(grid) > len(parsed):
                missing = grid[~grid.isin(parsed)][0]
                before = parsed[parsed < missing][-1]
                after = parsed[parsed > missing][0]
                raise StatisticsError(
                    f"gap in the {frequency} series {time!r}: {_time_text(missing)} is missing "
                    f"between {_time_text(before)} and {_time_text(after)}; add the missing "
                    "rows with their values, or forecast only the part after the gap"
                )
        times = parsed

    if values.isna().any():
        position = int(np.flatnonzero(values.isna().to_numpy())[0])
        where = f"at row {position}" if times is None else f"at {_time_text(times[position])}"
        raise StatisticsError(
            f"value {value!r} is missing {where}; fill it with a value you choose or cut the "
            "series there (missing values are never filled in silently)"
        )
    x = values.to_numpy(dtype=float)
    if not np.isfinite(x).all():
        position = int(np.flatnonzero(~np.isfinite(x))[0])
        raise StatisticsError(f"value {value!r} is not finite at position {position}")
    if x.size < MIN_LENGTH:
        raise StatisticsError(f"a forecast needs at least {MIN_LENGTH} values, got {x.size}")

    if season is None:
        season = inferred
    if season == 1:
        season = None
    return Series(str(value), x, times, frequency, freq, None if season is None else int(season))
