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

from kerteriz.data import load_table, table_columns

__all__ = [
    "Correlations",
    "Description",
    "HypothesisTest",
    "Outliers",
    "StatisticsError",
    "association",
    "compare_distributions",
    "compare_means",
    "correlations",
    "describe",
    "normality",
    "outliers",
]

TableLike = pd.DataFrame | str | PathLike[str]


class StatisticsError(ValueError):
    """A statistical question cannot be answered from the given table and columns."""


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def as_table(table: TableLike, columns: Sequence[str | None] | None = None) -> pd.DataFrame:
    """The table itself, or the CSV or Parquet file at ``table`` read into a DataFrame.

    For a file, ``columns`` names the columns the caller uses (``None`` entries are ignored);
    only those are read. If one of them is not in the file the whole table is read, so the
    caller reports the unknown column as it always has.
    """
    if isinstance(table, pd.DataFrame):
        return table
    if isinstance(table, str | PathLike):
        if columns is not None and not isinstance(columns, str):
            wanted = [c for c in columns if c is not None]
            if wanted and all(isinstance(c, str) for c in wanted):
                available = set(table_columns(table))
                if all(c in available for c in wanted):
                    return load_table(table, wanted)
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
    df = as_table(table, columns)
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
    df = as_table(table, columns)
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


# ---------------------------------------------------------------------------
# Tests of hypotheses
# ---------------------------------------------------------------------------

ASSUMPTION_COLUMNS = ["check", "test", "statistic", "p_value", "met", "note"]


@dataclass(frozen=True)
class HypothesisTest:
    """The outcome of a test of a hypothesis, the same shape for every test.

    Attributes
    ----------
    name:
        The test that was run, for example ``"Welch two sample t test"``.
    statistic_name, statistic, p_value:
        The test statistic and its two sided p value.
    df:
        Degrees of freedom: a number, a pair (numerator, denominator) for an F test, or
        ``None`` when the test has none.
    effect_name, effect_size:
        A measure of how large the effect is, independent of the sample size (``None`` when
        the test has none).
    estimate_name, estimate, ci:
        The quantity estimated and its confidence interval at ``1 - alpha`` (``None`` when
        it does not apply).
    n:
        Values used per group (or per column).
    dropped:
        Rows left out because a value was missing.
    assumptions:
        One row per assumption checked: ``check``, ``test``, ``statistic``, ``p_value``,
        ``met`` and a ``note``.
    alpha:
        The significance level of the conclusion.
    conclusion:
        One plain sentence on what was found at ``alpha``.
    warnings:
        Reasons to read the result with care.
    pairwise:
        For three or more groups: one row per pair with the p value adjusted for multiple
        testing.
    observed, expected:
        For :func:`association`: the contingency table and the counts expected under
        independence.
    """

    name: str
    statistic_name: str
    statistic: float
    p_value: float
    df: float | tuple[float, float] | None
    effect_name: str | None
    effect_size: float | None
    estimate_name: str | None
    estimate: float | None
    ci: tuple[float, float] | None
    n: dict[str, int]
    dropped: int
    assumptions: pd.DataFrame
    alpha: float
    conclusion: str
    warnings: tuple[str, ...] = ()
    pairwise: pd.DataFrame | None = None
    observed: pd.DataFrame | None = None
    expected: pd.DataFrame | None = None

    @property
    def significant(self) -> bool:
        """True when the p value is below ``alpha``."""
        return bool(self.p_value < self.alpha)

    def text(self) -> str:
        """A short plain report."""
        lines = [self.name]
        stat = f"{self.statistic_name} = {fmt(self.statistic)}, {_p_text(self.p_value)}"
        if self.df is not None:
            df = self.df if isinstance(self.df, tuple) else (self.df,)
            stat += f", df = {', '.join(fmt(float(d)) for d in df)}"
        lines.append(stat)
        if self.effect_name is not None:
            lines.append(f"effect size ({self.effect_name}): {fmt(self.effect_size)}")
        if self.estimate_name is not None:
            est = f"{self.estimate_name}: {fmt(self.estimate)}"
            if self.ci is not None:
                est += f" ({1 - self.alpha:.0%} interval {fmt(self.ci[0])} to {fmt(self.ci[1])})"
            lines.append(est)
        lines.append("n: " + ", ".join(f"{k} {v}" for k, v in self.n.items()))
        if self.dropped:
            lines.append(f"rows dropped for missing values: {self.dropped}")
        for row in self.assumptions.itertuples(index=False):
            state = "met" if row.met else "not met"
            lines.append(f"assumption {row.check}: {state} ({row.note})")
        lines.extend(f"warning: {w}" for w in self.warnings)
        if self.pairwise is not None:
            lines.append("pairwise comparisons:")
            lines.append(self.pairwise.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        lines.append(self.conclusion)
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()


def _p_text(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _conclusion(p: float, alpha: float, claim: str, null: str, detail: str = "") -> str:
    """One sentence that reports the finding at ``alpha`` without overstating it."""
    detail = f", {detail}" if detail else ""
    if p < alpha:
        return (
            f"At the {alpha:g} level the data indicate {claim} ({_p_text(p)}{detail}); "
            f"a result this extreme would be unlikely if {null}."
        )
    return (
        f"At the {alpha:g} level the data do not show {claim} ({_p_text(p)}{detail}); "
        f"this does not mean that {null}."
    )


def _check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise StatisticsError(f"alpha must be between 0 and 1, got {alpha!r}")


def _sorted_levels(values: Any) -> list[Any]:
    levels = list(pd.unique(values))
    try:
        return sorted(levels)
    except TypeError:
        return sorted(levels, key=str)


def _label(level: Any) -> str:
    return str(level)


def _grouped(df: pd.DataFrame, value: str, group: str) -> tuple[dict[str, np.ndarray], int]:
    """Values of ``value`` per level of ``group``, levels in sort order, and rows dropped."""
    values = numeric_column(df, value)
    check_columns(df, [group])
    keep = values.notna() & df[group].notna()
    dropped = int((~keep).sum())
    groups: dict[str, np.ndarray] = {}
    for level in _sorted_levels(df.loc[keep, group]):
        x = values[keep & (df[group] == level)].to_numpy()
        if x.size < 2:
            raise StatisticsError(
                f"group {level!r} of {group!r} has fewer than 2 values of {value!r} ({x.size})"
            )
        groups[_label(level)] = x
    if len(groups) < 2:
        raise StatisticsError(
            f"column {group!r} needs at least 2 groups with values, got {list(groups)}"
        )
    return groups, dropped


def _normality_rows(samples: dict[str, np.ndarray], alpha: float) -> list[dict[str, Any]]:
    rows = []
    for name, x in samples.items():
        if x.size < 3 or np.ptp(x) == 0:
            rows.append(
                {
                    "check": f"normality of {name}",
                    "test": "Shapiro-Wilk",
                    "statistic": math.nan,
                    "p_value": math.nan,
                    "met": False,
                    "note": "too few distinct values to check",
                }
            )
            continue
        res = stats.shapiro(x) if x.size <= SHAPIRO_LIMIT else None
        stat, p = (float(res.statistic), float(res.pvalue)) if res else _anderson(x)
        met = p >= alpha
        note = f"{_p_text(p)}"
        if not met and x.size >= 30:
            note += "; with 30 or more values the test of means is usually robust to this"
        rows.append(
            {
                "check": f"normality of {name}",
                "test": "Shapiro-Wilk" if res else "Anderson-Darling",
                "statistic": stat,
                "p_value": p,
                "met": met,
                "note": note,
            }
        )
    return rows


def _levene_row(samples: dict[str, np.ndarray], alpha: float, note_met: str) -> dict[str, Any]:
    res = stats.levene(*samples.values())
    p = float(res.pvalue)
    met = bool(p >= alpha) if not math.isnan(p) else False
    return {
        "check": "equal variances",
        "test": "Levene",
        "statistic": float(res.statistic),
        "p_value": p,
        "met": met,
        "note": f"{_p_text(p)}; {note_met}",
    }


def _assumptions(rows: list[dict[str, Any]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=ASSUMPTION_COLUMNS)
    frame["met"] = frame["met"].astype(bool)
    return frame


def adjust_p_values(p_values: Sequence[float], method: str = "holm") -> np.ndarray:
    """P values adjusted for multiple testing: ``"holm"`` (step down) or ``"bonferroni"``."""
    p = np.asarray(p_values, dtype=float)
    m = p.size
    if method == "bonferroni":
        return np.minimum(1.0, p * m)
    if method != "holm":
        raise StatisticsError(f"unknown adjustment {method!r}; expected 'holm' or 'bonferroni'")
    order = np.argsort(p)
    stepped = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adjusted = np.empty(m)
    adjusted[order] = np.minimum(1.0, stepped)
    return adjusted


def _pairwise(
    samples: dict[str, np.ndarray], alpha: float, adjust: str, ranks: bool
) -> pd.DataFrame:
    rows = []
    names = list(samples)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            x, y = samples[a], samples[b]
            if ranks:
                res = stats.mannwhitneyu(x, y)
                diff = float(np.median(x) - np.median(y))
            else:
                res = stats.ttest_ind(x, y, equal_var=False)
                diff = float(np.mean(x) - np.mean(y))
            rows.append(
                {
                    "a": a,
                    "b": b,
                    "difference": diff,
                    "statistic": float(res.statistic),
                    "p_value": float(res.pvalue),
                }
            )
    frame = pd.DataFrame(rows)
    frame["p_adjusted"] = adjust_p_values(frame["p_value"], adjust)
    frame["significant"] = frame["p_adjusted"] < alpha
    return frame


def compare_means(
    table: TableLike,
    value: str | Sequence[str],
    group: str | None = None,
    reference: float | None = None,
    paired: bool = False,
    *,
    alpha: float = 0.05,
    equal_var: bool = False,
    adjust: str = "holm",
) -> HypothesisTest:
    """Test whether means differ.

    - ``reference=`` a number, no ``group``: one sample t test of the mean of ``value``
      against it.
    - ``group=`` a column with two levels: two sample t test, Welch's (unequal variances) by
      default, Student's with ``equal_var=True``. The difference is first level minus second
      in sort order.
    - ``paired=True`` and ``value=[a, b]``: paired t test of two columns measured on the same
      rows; the difference is ``a - b``.
    - ``group=`` a column with three or more levels: one way analysis of variance, followed
      by Welch t tests of every pair with p values adjusted by ``adjust`` (``"holm"`` or
      ``"bonferroni"``).

    The confidence interval is at ``1 - alpha``.
    """
    _check_alpha(alpha)
    used = [value] if isinstance(value, str) else list(value) if isinstance(value, Sequence) else []
    df = as_table(table, [*used, group])
    level = 1 - alpha
    if paired:
        if group is not None or reference is not None:
            raise StatisticsError("a paired comparison takes value=[a, b] and no group")
        if isinstance(value, str) or len(value) != 2:
            raise StatisticsError(
                "a paired comparison needs value=[a, b], the two columns measured on each row"
            )
        return _paired(df, list(value), alpha, level)
    if not isinstance(value, str):
        raise StatisticsError("value must be one column name; pass paired=True for two columns")
    if group is None:
        if reference is None:
            raise StatisticsError(
                "compare_means needs a group column, a reference value, or paired=True"
            )
        return _one_sample(df, value, float(reference), alpha, level)
    if reference is not None:
        raise StatisticsError("give either group or reference, not both")
    groups, dropped = _grouped(df, value, group)
    if len(groups) == 2:
        return _two_sample(groups, value, group, dropped, alpha, level, equal_var)
    return _anova(groups, value, group, dropped, alpha, adjust)


def _one_sample(
    df: pd.DataFrame, value: str, reference: float, alpha: float, level: float
) -> HypothesisTest:
    values = numeric_column(df, value)
    x = values.dropna().to_numpy()
    if x.size < 2:
        raise StatisticsError(f"column {value!r} needs at least 2 values, got {x.size}")
    res = stats.ttest_1samp(x, reference)
    ci = res.confidence_interval(confidence_level=level)
    mean = float(np.mean(x))
    std = float(np.std(x, ddof=1))
    conclusion = _conclusion(
        float(res.pvalue),
        alpha,
        f"that the mean of {value} differs from {reference:g}",
        f"the mean is {reference:g}",
        f"mean {fmt(mean)}",
    )
    return HypothesisTest(
        name="one sample t test",
        statistic_name="t",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        df=float(res.df),
        effect_name="Cohen's d",
        effect_size=(mean - reference) / std if std > 0 else math.nan,
        estimate_name=f"mean of {value}",
        estimate=mean,
        ci=(float(ci.low), float(ci.high)),
        n={value: int(x.size)},
        dropped=int(values.isna().sum()),
        assumptions=_assumptions(_normality_rows({value: x}, alpha)),
        alpha=alpha,
        conclusion=conclusion,
    )


def _paired(df: pd.DataFrame, columns: list[str], alpha: float, level: float) -> HypothesisTest:
    a, b = columns
    va, vb = numeric_column(df, a), numeric_column(df, b)
    keep = va.notna() & vb.notna()
    x, y = va[keep].to_numpy(), vb[keep].to_numpy()
    if x.size < 2:
        raise StatisticsError(f"a paired comparison needs at least 2 complete rows, got {x.size}")
    res = stats.ttest_rel(x, y)
    ci = res.confidence_interval(confidence_level=level)
    d = x - y
    std = float(np.std(d, ddof=1))
    mean = float(np.mean(d))
    conclusion = _conclusion(
        float(res.pvalue),
        alpha,
        f"a difference between {a} and {b} on the same rows",
        "the mean difference is zero",
        f"mean difference {a} - {b} = {fmt(mean)}",
    )
    return HypothesisTest(
        name="paired t test",
        statistic_name="t",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        df=float(res.df),
        effect_name="Cohen's d (paired)",
        effect_size=mean / std if std > 0 else math.nan,
        estimate_name=f"mean difference ({a} - {b})",
        estimate=mean,
        ci=(float(ci.low), float(ci.high)),
        n={a: int(x.size), b: int(y.size)},
        dropped=int((~keep).sum()),
        assumptions=_assumptions(_normality_rows({f"{a} - {b}": d}, alpha)),
        alpha=alpha,
        conclusion=conclusion,
    )


def _two_sample(
    groups: dict[str, np.ndarray],
    value: str,
    group: str,
    dropped: int,
    alpha: float,
    level: float,
    equal_var: bool,
) -> HypothesisTest:
    (na, x), (nb, y) = groups.items()
    res = stats.ttest_ind(x, y, equal_var=equal_var)
    ci = res.confidence_interval(confidence_level=level)
    pooled = math.sqrt(
        ((x.size - 1) * np.var(x, ddof=1) + (y.size - 1) * np.var(y, ddof=1))
        / (x.size + y.size - 2)
    )
    diff = float(np.mean(x) - np.mean(y))
    rows = _normality_rows(groups, alpha)
    rows.append(
        _levene_row(
            groups,
            alpha,
            "not needed by Welch's test" if not equal_var else "needed by Student's test",
        )
    )
    conclusion = _conclusion(
        float(res.pvalue),
        alpha,
        f"a difference in the mean of {value} between {na} and {nb} ({group})",
        "the two means are equal",
        f"means {fmt(float(np.mean(x)))} and {fmt(float(np.mean(y)))}",
    )
    return HypothesisTest(
        name="Welch two sample t test" if not equal_var else "Student two sample t test",
        statistic_name="t",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        df=float(res.df),
        effect_name="Cohen's d",
        effect_size=diff / pooled if pooled > 0 else math.nan,
        estimate_name=f"mean difference ({na} - {nb})",
        estimate=diff,
        ci=(float(ci.low), float(ci.high)),
        n={k: int(v.size) for k, v in groups.items()},
        dropped=dropped,
        assumptions=_assumptions(rows),
        alpha=alpha,
        conclusion=conclusion,
    )


def _anova(
    groups: dict[str, np.ndarray], value: str, group: str, dropped: int, alpha: float, adjust: str
) -> HypothesisTest:
    res = stats.f_oneway(*groups.values())
    allx = np.concatenate(list(groups.values()))
    grand = np.mean(allx)
    between = sum(v.size * (np.mean(v) - grand) ** 2 for v in groups.values())
    total = float(np.sum((allx - grand) ** 2))
    k, n = len(groups), allx.size
    pairwise = _pairwise(groups, alpha, adjust, ranks=False)
    rows = _normality_rows(groups, alpha)
    rows.append(_levene_row(groups, alpha, "if not met, compare_distributions is the safer choice"))
    differing = int(pairwise["significant"].sum())
    conclusion = _conclusion(
        float(res.pvalue),
        alpha,
        f"a difference in the mean of {value} among the {k} groups of {group}",
        "all group means are equal",
        f"{differing} of {len(pairwise)} pairs differ after {adjust.capitalize()} adjustment",
    )
    return HypothesisTest(
        name="one way analysis of variance",
        statistic_name="F",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        df=(float(k - 1), float(n - k)),
        effect_name="eta squared",
        effect_size=float(between / total) if total > 0 else math.nan,
        estimate_name=None,
        estimate=None,
        ci=None,
        n={g: int(v.size) for g, v in groups.items()},
        dropped=dropped,
        assumptions=_assumptions(rows),
        alpha=alpha,
        conclusion=conclusion,
        pairwise=pairwise,
    )


def compare_distributions(
    table: TableLike, value: str, group: str, *, alpha: float = 0.05, adjust: str = "holm"
) -> HypothesisTest:
    """Rank based test of whether ``value`` tends to differ between the groups of ``group``.

    Two groups: Mann-Whitney U test with the rank biserial correlation as effect size (positive
    when the first group, in sort order, tends to be larger). Three or more: Kruskal-Wallis H
    test with epsilon squared, followed by Mann-Whitney tests of every pair with p values
    adjusted by ``adjust``. Neither assumes normal data.
    """
    _check_alpha(alpha)
    df = as_table(table, [value, group])
    groups, dropped = _grouped(df, value, group)
    n = {g: int(v.size) for g, v in groups.items()}
    medians = ", ".join(f"{g} {fmt(float(np.median(v)))}" for g, v in groups.items())
    claim = f"a difference in the distribution of {value} between the groups of {group}"
    null = "all groups come from the same distribution"
    if len(groups) == 2:
        (na, x), (nb, y) = groups.items()
        res = stats.mannwhitneyu(x, y)
        u = float(res.statistic)
        return HypothesisTest(
            name="Mann-Whitney U test",
            statistic_name="U",
            statistic=u,
            p_value=float(res.pvalue),
            df=None,
            effect_name="rank biserial correlation",
            effect_size=2 * u / (x.size * y.size) - 1,
            estimate_name=f"median difference ({na} - {nb})",
            estimate=float(np.median(x) - np.median(y)),
            ci=None,
            n=n,
            dropped=dropped,
            assumptions=_assumptions([]),
            alpha=alpha,
            conclusion=_conclusion(float(res.pvalue), alpha, claim, null, f"medians {medians}"),
        )
    res = stats.kruskal(*groups.values())
    total = sum(n.values())
    pairwise = _pairwise(groups, alpha, adjust, ranks=True)
    differing = int(pairwise["significant"].sum())
    return HypothesisTest(
        name="Kruskal-Wallis H test",
        statistic_name="H",
        statistic=float(res.statistic),
        p_value=float(res.pvalue),
        df=float(len(groups) - 1),
        effect_name="epsilon squared",
        effect_size=float(res.statistic) / (total - 1),
        estimate_name=None,
        estimate=None,
        ci=None,
        n=n,
        dropped=dropped,
        assumptions=_assumptions([]),
        alpha=alpha,
        conclusion=_conclusion(
            float(res.pvalue),
            alpha,
            claim,
            null,
            f"{differing} of {len(pairwise)} pairs differ after {adjust.capitalize()} adjustment",
        ),
        pairwise=pairwise,
    )


SMALL_EXPECTED = 5


def association(table: TableLike, a: str, b: str, *, alpha: float = 0.05) -> HypothesisTest:
    """Chi square test of independence of two categorical columns.

    The result carries the contingency table (``observed``) and the counts expected if the
    columns were independent (``expected``); Cramer's V is the effect size. A 2 by 2 table
    gets Yates' continuity correction. When an expected count is below 5 the chi square
    approximation is poor and a warning says so.
    """
    _check_alpha(alpha)
    df = as_table(table, [a, b])
    check_columns(df, [a, b])
    if a == b:
        raise StatisticsError("association needs two different columns")
    keep = df[a].notna() & df[b].notna()
    observed = pd.crosstab(df.loc[keep, a], df.loc[keep, b])
    for name, size in ((a, observed.shape[0]), (b, observed.shape[1])):
        if size < 2:
            raise StatisticsError(f"column {name!r} needs at least 2 distinct values")
    res = stats.chi2_contingency(observed.to_numpy())
    expected = pd.DataFrame(res.expected_freq, index=observed.index, columns=observed.columns)
    total = int(observed.to_numpy().sum())
    chi2 = float(res.statistic)
    cramer = math.sqrt(chi2 / (total * (min(observed.shape) - 1)))
    small = int((expected.to_numpy() < SMALL_EXPECTED).sum())
    cells = expected.size
    warns = []
    if small:
        warns.append(
            f"{small} of {cells} expected counts are below {SMALL_EXPECTED}; the chi square "
            "approximation may be poor, so read the p value with care"
        )
    rows = [
        {
            "check": f"expected counts of at least {SMALL_EXPECTED}",
            "test": "count",
            "statistic": float(expected.to_numpy().min()),
            "p_value": math.nan,
            "met": small == 0,
            "note": f"smallest expected count {fmt(float(expected.to_numpy().min()))}",
        }
    ]
    return HypothesisTest(
        name="chi square test of independence",
        statistic_name="chi2",
        statistic=chi2,
        p_value=float(res.pvalue),
        df=float(res.dof),
        effect_name="Cramer's V",
        effect_size=cramer,
        estimate_name=None,
        estimate=None,
        ci=None,
        n={a: total, b: total},
        dropped=int((~keep).sum()),
        assumptions=_assumptions(rows),
        alpha=alpha,
        conclusion=_conclusion(
            float(res.pvalue),
            alpha,
            f"an association between {a} and {b}",
            f"{a} and {b} are independent",
        ),
        warnings=tuple(warns),
        observed=observed,
        expected=expected,
    )


SHAPIRO_LIMIT = 5000


def _anderson(x: np.ndarray) -> tuple[float, float]:
    """Anderson-Darling statistic for normality (mean and variance estimated) and its p value
    by the approximation of D'Agostino and Stephens (1986)."""
    n = x.size
    z = np.sort((x - np.mean(x)) / np.std(x, ddof=1))
    i = np.arange(1, n + 1)
    a2 = float(-n - np.sum((2 * i - 1) * (stats.norm.logcdf(z) + stats.norm.logsf(z[::-1]))) / n)
    a = a2 * (1 + 0.75 / n + 2.25 / n**2)
    if a >= 0.6:
        p = math.exp(1.2937 - 5.709 * a + 0.0186 * a**2)
    elif a >= 0.34:
        p = math.exp(0.9177 - 4.279 * a - 1.38 * a**2)
    elif a >= 0.2:
        p = 1 - math.exp(-8.318 + 42.796 * a - 59.938 * a**2)
    else:
        p = 1 - math.exp(-13.436 + 101.14 * a - 223.73 * a**2)
    return a2, min(1.0, max(0.0, p))


def normality(table: TableLike, column: str, *, alpha: float = 0.05) -> HypothesisTest:
    """Test whether ``column`` departs from a normal distribution.

    Up to 5000 values: Shapiro-Wilk. Above that: Anderson-Darling, with its p value from the
    approximation of D'Agostino and Stephens. The test used is the result's ``name``.
    """
    _check_alpha(alpha)
    df = as_table(table, [column])
    values = numeric_column(df, column)
    x = values.dropna().to_numpy()
    if x.size < 3:
        raise StatisticsError(f"normality needs at least 3 values of {column!r}, got {x.size}")
    if np.ptp(x) == 0:
        raise StatisticsError(f"all values of {column!r} are equal")
    if x.size <= SHAPIRO_LIMIT:
        res = stats.shapiro(x)
        name, stat_name, stat, p = "Shapiro-Wilk", "W", float(res.statistic), float(res.pvalue)
    else:
        name, stat_name = "Anderson-Darling", "A2"
        stat, p = _anderson(x)
    warns = []
    if x.size > 1000:
        warns.append(
            f"with {x.size} values even a small, harmless departure from normal is detected"
        )
    return HypothesisTest(
        name=f"{name} test of normality",
        statistic_name=stat_name,
        statistic=stat,
        p_value=p,
        df=None,
        effect_name=None,
        effect_size=None,
        estimate_name=None,
        estimate=None,
        ci=None,
        n={column: int(x.size)},
        dropped=int(values.isna().sum()),
        assumptions=_assumptions([]),
        alpha=alpha,
        conclusion=_conclusion(
            p,
            alpha,
            f"a departure from a normal distribution in {column}",
            f"{column} is normally distributed",
            name,
        ),
        warnings=tuple(warns),
    )
