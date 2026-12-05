"""Everyday statistics on a data table: describe it, compare groups and test relationships.

Every function takes a DataFrame or a path that :func:`kerteriz.data.load_table` can read
(CSV or Parquet) and names the columns to use. Only NumPy, pandas and SciPy are needed.

Conventions
-----------
- Missing values are dropped and the number dropped is reported.
- ``std`` is the sample standard deviation (``ddof=1``); ``skewness`` and ``kurtosis`` are the
  bias corrected sample estimates, ``kurtosis`` is the excess kurtosis (0 for a normal).
- Boolean columns count as categorical, not numeric.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from os import PathLike
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from kerteriz.data import load_table

__all__ = [
    "Correlations",
    "Description",
    "Outliers",
    "StatisticsError",
    "correlations",
    "describe",
    "outliers",
]

TableLike = pd.DataFrame | str | PathLike[str]


class StatisticsError(ValueError):
    """A statistical question cannot be answered from the given table and columns."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def as_table(table: TableLike) -> pd.DataFrame:
    """The table itself, or the CSV or Parquet file at ``table`` read into a DataFrame."""
    if isinstance(table, pd.DataFrame):
        return table
    if isinstance(table, str | PathLike):
        return load_table(table)
    raise StatisticsError(
        f"table must be a DataFrame or a path to a CSV or Parquet file, got {type(table).__name__}"
    )


def check_columns(table: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise :class:`StatisticsError` naming any column that is not in ``table``."""
    missing = [c for c in columns if c not in table.columns]
    if missing:
        available = ", ".join(map(str, table.columns))
        names = ", ".join(map(repr, missing))
        raise StatisticsError(f"unknown column(s) {names}; available columns: {available}")


def is_numeric(series: pd.Series) -> bool:
    """True for numeric columns other than booleans."""
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def numeric_column(table: pd.DataFrame, column: str) -> pd.Series:
    """One column as floats; :class:`StatisticsError` if it is not numeric."""
    check_columns(table, [column])
    series = table[column]
    if not is_numeric(series):
        raise StatisticsError(f"column {column!r} is not numeric (dtype {series.dtype})")
    return series.astype(float)


def _columns(table: pd.DataFrame, columns: Sequence[str] | str | None) -> list[str]:
    if columns is None:
        return [str(c) for c in table.columns]
    if isinstance(columns, str):
        columns = [columns]
    columns = list(columns)
    check_columns(table, columns)
    return columns


def _mean_interval(x: np.ndarray, level: float) -> tuple[float, float]:
    n = x.size
    if n < 2:
        return math.nan, math.nan
    mean = float(np.mean(x))
    sem = float(np.std(x, ddof=1)) / math.sqrt(n)
    if sem == 0:
        return mean, mean
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * sem
    return mean - half, mean + half


def _skew_kurt(x: np.ndarray) -> tuple[float, float]:
    n = x.size
    if n < 3 or np.ptp(x) == 0:
        return math.nan, math.nan
    skew = float(stats.skew(x, bias=False))
    kurt = float(stats.kurtosis(x, bias=False)) if n >= 4 else math.nan
    return skew, kurt


def fmt(value: float, digits: int = 4) -> str:
    """A number for plain text: ``g`` format, ``nan`` shown as ``n/a``."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/a"
    return f"{value:.{digits}g}"


# ---------------------------------------------------------------------------
# describe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Description:
    """Summary of a table.

    ``numeric`` has one row per numeric column: ``count`` (values present), ``missing``,
    ``mean``, ``std``, ``min``, ``q1``, ``median``, ``q3``, ``max``, ``skewness``,
    ``kurtosis`` and the confidence interval of the mean ``mean_low`` to ``mean_high``.
    ``categorical`` has one row per other column: ``count``, ``missing``, ``distinct``,
    ``most_frequent`` and its ``frequency``.
    """

    numeric: pd.DataFrame
    categorical: pd.DataFrame
    level: float

    def text(self) -> str:
        """Both tables as plain text."""
        parts = []
        if len(self.numeric):
            parts.append(
                f"Numeric columns (mean interval at {self.level:.0%}):\n"
                + self.numeric.to_string(float_format=lambda v: f"{v:.4g}")
            )
        if len(self.categorical):
            parts.append("Other columns:\n" + self.categorical.to_string())
        return "\n\n".join(parts) if parts else "No columns."

    def __str__(self) -> str:
        return self.text()


NUMERIC_COLUMNS = [
    "count", "missing", "mean", "std", "min", "q1", "median", "q3", "max",
    "skewness", "kurtosis", "mean_low", "mean_high",
]  # fmt: skip
CATEGORICAL_COLUMNS = ["count", "missing", "distinct", "most_frequent", "frequency"]


def describe(
    table: TableLike, columns: Sequence[str] | None = None, *, level: float = 0.95
) -> Description:
    """Describe the columns of a table (all of them by default).

    Numeric columns get counts, location, spread, shape and a ``level`` confidence interval
    of the mean (Student t). Other columns get counts, the number of distinct values and the
    most frequent value (the first in sort order on a tie).
    """
    _check_level(level)
    df = as_table(table)
    names = _columns(df, columns)
    numeric: dict[str, dict[str, Any]] = {}
    other: dict[str, dict[str, Any]] = {}
    for name in names:
        series = df[name]
        missing = int(series.isna().sum())
        present = series.dropna()
        if is_numeric(series):
            x = present.to_numpy(dtype=float)
            row: dict[str, Any] = {"count": int(x.size), "missing": missing}
            if x.size:
                q1, median, q3 = np.percentile(x, [25, 50, 75])
                skew, kurt = _skew_kurt(x)
                low, high = _mean_interval(x, level)
                row.update(
                    mean=float(np.mean(x)),
                    std=float(np.std(x, ddof=1)) if x.size > 1 else math.nan,
                    min=float(np.min(x)),
                    q1=float(q1),
                    median=float(median),
                    q3=float(q3),
                    max=float(np.max(x)),
                    skewness=skew,
                    kurtosis=kurt,
                    mean_low=low,
                    mean_high=high,
                )
            numeric[name] = row
        else:
            counts = present.value_counts()
            row = {"count": int(present.size), "missing": missing, "distinct": int(counts.size)}
            if counts.size:
                top = counts[counts == counts.max()].index
                row["most_frequent"] = sorted(top, key=str)[0]
                row["frequency"] = int(counts.max())
            other[name] = row
    num = pd.DataFrame.from_dict(numeric, orient="index").reindex(columns=NUMERIC_COLUMNS)
    cat = pd.DataFrame.from_dict(other, orient="index").reindex(columns=CATEGORICAL_COLUMNS)
    for frame in (num, cat):
        frame.index.name = "column"
        for c in ("count", "missing", "distinct", "frequency"):
            if c in frame.columns:
                frame[c] = frame[c].astype("Int64")
    num[NUMERIC_COLUMNS[2:]] = num[NUMERIC_COLUMNS[2:]].astype(float)
    return Description(num, cat, level)


def _check_level(level: float) -> None:
    if not 0 < level < 1:
        raise StatisticsError(f"level must be between 0 and 1, got {level!r}")


# ---------------------------------------------------------------------------
# correlations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Correlations:
    """Pairwise correlations of numeric columns.

    ``matrix`` is the square coefficient matrix. ``pairs`` has one row per pair of columns:
    ``a``, ``b``, ``coefficient``, ``p_value`` (two sided test of zero correlation), ``n``
    (rows with both values present) and ``dropped`` (rows missing either value).
    """

    kind: str
    matrix: pd.DataFrame
    pairs: pd.DataFrame

    def text(self) -> str:
        return f"{self.kind.capitalize()} correlations:\n" + self.pairs.to_string(
            index=False, float_format=lambda v: f"{v:.4g}"
        )

    def __str__(self) -> str:
        return self.text()


CORRELATION_KINDS = ("pearson", "spearman")


def correlations(
    table: TableLike, columns: Sequence[str] | None = None, kind: str = "pearson"
) -> Correlations:
    """Correlation of every pair of numeric columns (all numeric columns by default).

    ``kind`` is ``"pearson"`` (linear) or ``"spearman"`` (rank, any monotone relationship).
    Missing values are dropped pairwise: each pair uses the rows where both are present.
    """
    if kind not in CORRELATION_KINDS:
        raise StatisticsError(f"unknown kind {kind!r}; expected one of {CORRELATION_KINDS}")
    df = as_table(table)
    if columns is None:
        names = [str(c) for c in df.columns if is_numeric(df[c])]
    else:
        names = _columns(df, columns)
        for name in names:
            numeric_column(df, name)
    if len(names) < 2:
        raise StatisticsError(f"correlations need at least 2 numeric columns, got {names}")
    test = stats.pearsonr if kind == "pearson" else stats.spearmanr
    matrix = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    rows = []
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            both = df[[a, b]].astype(float).dropna()
            n = len(both)
            r = p = math.nan
            if n >= 3:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    res = test(both[a].to_numpy(), both[b].to_numpy())
                r, p = float(res.statistic), float(res.pvalue)
            matrix.loc[a, b] = matrix.loc[b, a] = r
            rows.append(
                {"a": a, "b": b, "coefficient": r, "p_value": p, "n": n, "dropped": len(df) - n}
            )
    return Correlations(kind, matrix, pd.DataFrame(rows))


# ---------------------------------------------------------------------------
# outliers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outliers:
    """Rows whose value lies outside ``lower`` to ``upper``.

    ``rows`` holds the flagged rows of the table (original index). With ``method="iqr"`` the
    limits are ``q1 - factor * iqr`` and ``q3 + factor * iqr``; with ``"zscore"`` they are
    ``mean -/+ factor * std``. Missing values are never flagged and are counted in
    ``missing``.
    """

    column: str
    method: str
    factor: float
    lower: float
    upper: float
    rows: pd.DataFrame
    missing: int

    @property
    def count(self) -> int:
        return len(self.rows)

    def text(self) -> str:
        return (
            f"{self.count} outlier(s) in {self.column!r} by {self.method} "
            f"(factor {self.factor:g}): outside {fmt(self.lower)} to {fmt(self.upper)}"
        )

    def __str__(self) -> str:
        return self.text()


OUTLIER_FACTORS = {"iqr": 1.5, "zscore": 3.0}


def outliers(
    table: TableLike, column: str, method: str = "iqr", *, factor: float | None = None
) -> Outliers:
    """Flag the rows whose ``column`` value is far from the rest.

    ``method="iqr"`` (default) uses Tukey's fences, 1.5 interquartile ranges beyond the
    quartiles; ``"zscore"`` flags values more than 3 standard deviations from the mean.
    ``factor`` replaces the 1.5 or the 3.
    """
    if method not in OUTLIER_FACTORS:
        raise StatisticsError(f"unknown method {method!r}; expected 'iqr' or 'zscore'")
    factor = OUTLIER_FACTORS[method] if factor is None else float(factor)
    if not factor > 0:
        raise StatisticsError(f"factor must be positive, got {factor!r}")
    df = as_table(table)
    values = numeric_column(df, column)
    x = values.dropna().to_numpy()
    if x.size < 2:
        raise StatisticsError(f"column {column!r} needs at least 2 values, got {x.size}")
    if method == "iqr":
        q1, q3 = np.percentile(x, [25, 75])
        lower, upper = q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
    else:
        mean, std = np.mean(x), np.std(x, ddof=1)
        lower, upper = mean - factor * std, mean + factor * std
    flagged = (values < lower) | (values > upper)
    return Outliers(
        column,
        method,
        factor,
        float(lower),
        float(upper),
        df.loc[flagged],
        int(values.isna().sum()),
    )
