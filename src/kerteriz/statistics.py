"""Statistics of simulated samples.

Every function takes plain 1D arrays (or a DataFrame for :func:`summarize`). Boolean arrays are
treated as 0/1, so their mean is the probability of being true. :class:`kerteriz.Result`
exposes all of them as methods.

Conventions
-----------
- ``std`` is the sample standard deviation (``ddof=1``).
- ``skewness`` and ``kurtosis`` are the bias corrected sample estimates; ``kurtosis`` is the
  excess kurtosis (0 for a normal distribution).
- ``sem`` is the standard error of the mean, ``std / sqrt(n)``.
- Percentiles use NumPy's default linear interpolation.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from kerteriz.expressions import parse

__all__ = [
    "DEFAULT_PERCENTILES",
    "CDF",
    "Histogram",
    "cdf",
    "confidence_interval",
    "convergence",
    "histogram",
    "is_converged",
    "percentile",
    "probability",
    "summarize",
    "value_at",
]

DEFAULT_PERCENTILES = (5, 10, 25, 50, 75, 90, 95)


class Histogram(NamedTuple):
    """Bin edges (``bins + 1`` values) and the count of samples in each bin."""

    edges: np.ndarray
    counts: np.ndarray


class CDF(NamedTuple):
    """Sorted sample values and the empirical cumulative probability at each one."""

    values: np.ndarray
    probabilities: np.ndarray


def as_float(values: Any) -> np.ndarray:
    """1D float array; booleans become 0.0 and 1.0."""
    a = np.asarray(values)
    if a.ndim != 1 or a.size == 0:
        raise ValueError("values must be a non-empty 1D array")
    return a.astype(float)


def _check_percentile(q: Any) -> np.ndarray:
    qa = np.asarray(q, dtype=float)
    if not np.all((qa >= 0) & (qa <= 100)):
        raise ValueError(f"percentile q must be between 0 and 100, got {q!r}")
    return qa


def percentile_label(q: float) -> str:
    """Column label of a percentile: ``5 -> "p5"``, ``2.5 -> "p2.5"``."""
    return f"p{float(q):g}"


def summarize(
    samples: pd.DataFrame, percentiles: Sequence[float] = DEFAULT_PERCENTILES
) -> pd.DataFrame:
    """One row per column of ``samples``: mean, std, min, max, skewness, kurtosis, sem and
    the requested percentiles (columns ``p5``, ``p10``, ...)."""
    qs = [float(q) for q in percentiles]
    _check_percentile(qs)
    rows = {}
    for name in samples.columns:
        x = as_float(samples[name].to_numpy())
        n = x.size
        std = float(np.std(x, ddof=1)) if n > 1 else float("nan")
        constant = n < 3 or np.ptp(x) == 0
        row = {
            "mean": float(np.mean(x)),
            "std": std,
            "min": float(np.min(x)),
            "max": float(np.max(x)),
            "skewness": float("nan") if constant else float(stats.skew(x, bias=False)),
            "kurtosis": float("nan") if constant or n < 4 else float(stats.kurtosis(x, bias=False)),
            "sem": std / np.sqrt(n),
        }
        if qs:
            for q, v in zip(qs, np.percentile(x, qs), strict=True):
                row[percentile_label(q)] = float(v)
        rows[name] = row
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "variable"
    return table


def percentile(values: Any, q: float | Sequence[float]) -> float | np.ndarray:
    """Percentile(s) ``q`` in [0, 100] of ``values``."""
    qa = _check_percentile(q)
    result = np.percentile(as_float(values), qa)
    return float(result) if qa.ndim == 0 else result


def value_at(values: Any, probability: float | Sequence[float]) -> float | np.ndarray:
    """Value(s) ``x`` with ``P(X <= x) = probability``, for ``probability`` in [0, 1].

    The same as ``percentile(values, 100 * probability)``.
    """
    pa = np.asarray(probability, dtype=float)
    if not np.all((pa >= 0) & (pa <= 1)):
        raise ValueError(f"probability must be between 0 and 1, got {probability!r}")
    return percentile(values, pa * 100)


def probability(expression: str, env: Mapping[str, Any]) -> float:
    """Fraction of samples for which a condition such as ``"total > 200"`` is true.

    The condition is parsed by the safe expression evaluator (:mod:`kerteriz.expressions`)
    and evaluated over ``env`` (name to array or scalar). It must give true/false values.
    """
    expr = parse(expression)
    missing = [n for n in expr.names if n not in env]
    if missing:
        known = ", ".join(env) or "(none)"
        raise ValueError(
            f"unknown name(s) {', '.join(map(repr, missing))} in condition {expression!r}; "
            f"known names: {known}"
        )
    result = expr.evaluate(env)
    if result.dtype != bool:
        raise ValueError(
            f"condition {expression!r} must give true/false values, such as 'total > 200'"
        )
    return float(np.mean(result))


def confidence_interval(values: Any, level: float = 0.95) -> tuple[float, float]:
    """Confidence interval of the mean, from the t distribution with ``n - 1`` degrees of
    freedom."""
    if not 0 < level < 1:
        raise ValueError(f"level must be between 0 and 1, got {level!r}")
    x = as_float(values)
    if x.size < 2:
        raise ValueError("a confidence interval needs at least 2 samples")
    mean = float(np.mean(x))
    sem = float(np.std(x, ddof=1) / np.sqrt(x.size))
    if sem == 0:
        return mean, mean
    t = float(stats.t.ppf((1 + level) / 2, x.size - 1))
    return mean - t * sem, mean + t * sem


def histogram(values: Any, bins: int = 50) -> Histogram:
    """Equal width histogram: ``bins + 1`` edges and ``bins`` counts."""
    if isinstance(bins, bool) or not isinstance(bins, int | np.integer) or bins < 1:
        raise ValueError(f"bins must be a positive integer, got {bins!r}")
    counts, edges = np.histogram(as_float(values), bins=int(bins))
    return Histogram(edges, counts)


def cdf(values: Any) -> CDF:
    """Empirical cdf: sorted values and ``i / n`` for the i-th smallest (1 based)."""
    x = np.sort(as_float(values))
    return CDF(x, np.arange(1, x.size + 1) / x.size)


_PERCENTILE_STAT = re.compile(r"p(\d+(?:\.\d+)?)")


def _statistic(statistic: str):
    if statistic == "mean":
        return np.mean
    if statistic == "std":
        return lambda x: np.std(x, ddof=1)
    m = _PERCENTILE_STAT.fullmatch(statistic) if isinstance(statistic, str) else None
    if m and 0 <= float(m.group(1)) <= 100:
        q = float(m.group(1))
        return lambda x: np.percentile(x, q)
    raise ValueError(
        f"statistic must be 'mean', 'std' or a percentile such as 'p90', got {statistic!r}"
    )


def convergence(values: Any, statistic: str = "mean", steps: int = 20) -> pd.DataFrame:
    """Running ``statistic`` over the first ``k`` samples at ``steps`` evenly spaced ``k``.

    Returns a DataFrame with columns ``n`` (sample count) and ``value``. ``statistic`` is
    ``"mean"``, ``"std"`` or a percentile such as ``"p90"``. The last row covers every sample.
    """
    fn = _statistic(statistic)
    if isinstance(steps, bool) or not isinstance(steps, int | np.integer) or steps < 1:
        raise ValueError(f"steps must be a positive integer, got {steps!r}")
    x = as_float(values)
    total = x.size
    lowest = 2 if total >= 2 else 1
    counts = np.unique(np.clip(np.rint(np.linspace(total / steps, total, steps)), lowest, total))
    counts = counts.astype(int)
    return pd.DataFrame({"n": counts, "value": [float(fn(x[:k])) for k in counts]})


def is_converged(
    values: Any, statistic: str = "mean", tolerance: float = 0.01, steps: int = 20
) -> bool:
    """True when the running ``statistic`` stays within ``tolerance`` of its final value over
    the last quarter of the run.

    The change is relative to the final value; when the final value is 0 the absolute change
    is used instead.
    """
    if not tolerance >= 0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance!r}")
    table = convergence(values, statistic, steps)
    total = int(table["n"].iloc[-1])
    tail = table.loc[table["n"] >= 0.75 * total, "value"].to_numpy()
    final = tail[-1]
    if not np.all(np.isfinite(tail)):
        return False
    change = np.abs(tail - final)
    if final != 0:
        change = change / abs(final)
    return bool(np.max(change) <= tolerance)
