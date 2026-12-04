"""Which inputs drive an output: sensitivity analysis.

Two families of methods:

- **From a simulation result**, at no extra cost: :meth:`kerteriz.Result.sensitivity` (rank
  correlation, standardized regression coefficients, contribution to variance) and
  :meth:`kerteriz.Result.tornado` (the output statistic over the low and the high samples of
  each input). They read the samples that :func:`kerteriz.simulate` already drew, so they work
  with correlated inputs.
- **On designed points**, by evaluating the model again: :func:`tornado` and :func:`spider`
  move one input at a time with the others at base.

Every function treats boolean outputs as 0/1.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from kerteriz.distributions import Distribution
from kerteriz.model import Model
from kerteriz.statistics import _statistic, as_float

__all__ = ["sample_sensitivity", "sample_tornado", "spider", "tornado"]

ZERO_VARIANCE_NOTE = "zero variance in the samples"
TORNADO_COLUMNS = ["input", "low_value", "high_value", "base", "swing", "note"]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _check_low_high(low: Any, high: Any, *, open_ends: bool = False) -> tuple[float, float]:
    try:
        lo, hi = float(low), float(high)
    except (TypeError, ValueError):
        raise ValueError(f"low and high must be numbers, got low={low!r}, high={high!r}") from None
    inside = (0 < lo < hi < 100) if open_ends else (0 <= lo < hi <= 100)
    if not inside:
        bounds = "0 < low < high < 100" if open_ends else "0 <= low < high <= 100"
        raise ValueError(f"percentiles must satisfy {bounds}, got low={lo:g}, high={hi:g}")
    return lo, hi


def _output_values(samples: pd.DataFrame, outputs: Sequence[str], output: str) -> np.ndarray:
    if output not in outputs:
        raise KeyError(f"no output {output!r}; outputs: {', '.join(outputs) or '(none)'}")
    return as_float(samples[output].to_numpy())


def _standardized_regression(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Coefficients of ``y`` on the columns of ``x``, all standardized, and the R squared."""
    zx = (x - x.mean(axis=0)) / x.std(axis=0)
    zy = (y - y.mean()) / y.std()
    coef, *_ = np.linalg.lstsq(zx, zy, rcond=None)
    residual = zy - zx @ coef
    r2 = 1.0 - float(residual @ residual) / float(zy @ zy)
    return coef, r2


# ---------------------------------------------------------------------------
# From a simulation result
# ---------------------------------------------------------------------------


def sample_sensitivity(
    samples: pd.DataFrame, inputs: Sequence[str], outputs: Sequence[str], output: str
) -> pd.DataFrame:
    """Sensitivity measures of ``output`` to each input, from existing samples.

    One row per input, most important first, with columns:

    - ``input``
    - ``spearman``: Spearman rank correlation of the input with the output.
    - ``src``: standardized regression coefficient, from a multiple linear regression of the
      standardized output on all standardized inputs.
    - ``srrc``: standardized rank regression coefficient, the same regression on ranks.
    - ``contribution``: ``srrc**2`` normalized to sum to 1 over the inputs, the share of the
      explained rank variance; ``signed_contribution`` carries the sign of ``srrc``.
    - ``note``: why a row is empty (an input with zero variance in the samples), else ``None``.

    ``table.attrs["r_squared"]`` and ``table.attrs["r_squared_rank"]`` hold the R squared of the
    linear and of the rank regression. Rows are sorted by ``contribution``; inputs with zero
    variance come last with ``NaN`` measures. :meth:`kerteriz.Result.sensitivity` is the usual
    way to call this.
    """
    y = _output_values(samples, outputs, output)
    if np.ptp(y) == 0:
        raise ValueError(f"output {output!r} has zero variance in the samples; no input drives it")
    names = list(inputs)
    x = np.column_stack([as_float(samples[n].to_numpy()) for n in names]) if names else None
    varying = [i for i, n in enumerate(names) if np.ptp(x[:, i]) > 0] if names else []

    rows = {
        n: {"spearman": np.nan, "src": np.nan, "srrc": np.nan, "note": ZERO_VARIANCE_NOTE}
        for n in names
    }
    r2 = r2_rank = float("nan")
    if varying:
        xv = x[:, varying]
        ranks = np.column_stack([stats.rankdata(c) for c in xv.T])
        y_rank = stats.rankdata(y)
        src, r2 = _standardized_regression(xv, y)
        srrc, r2_rank = _standardized_regression(ranks, y_rank)
        for j, i in enumerate(varying):
            rho = float(np.corrcoef(ranks[:, j], y_rank)[0, 1])
            rows[names[i]] = {
                "spearman": rho,
                "src": float(src[j]),
                "srrc": float(srrc[j]),
                "note": None,
            }

    table = pd.DataFrame.from_dict(
        rows, orient="index", columns=["spearman", "src", "srrc", "note"]
    )
    squares = table["srrc"] ** 2
    total = squares.sum(skipna=True)
    table["contribution"] = squares / total if total > 0 else np.nan
    table["signed_contribution"] = np.sign(table["srrc"]) * table["contribution"]
    table = table.sort_values("contribution", ascending=False, na_position="last", kind="stable")
    table = table.rename_axis("input").reset_index()
    table = _with_notes(
        table[["input", "spearman", "src", "srrc", "contribution", "signed_contribution", "note"]]
    )
    table.attrs["output"] = output
    table.attrs["r_squared"] = r2
    table.attrs["r_squared_rank"] = r2_rank
    return table


def _with_notes(table: pd.DataFrame) -> pd.DataFrame:
    """``note`` as an object column holding a string or ``None`` (never ``NaN``)."""
    note = table["note"].astype(object)
    table["note"] = note.where(note.notna(), None)
    return table


def _sort_by_swing(table: pd.DataFrame) -> pd.DataFrame:
    order = table["swing"].abs().sort_values(ascending=False, na_position="last", kind="stable")
    return table.loc[order.index].reset_index(drop=True)


def sample_tornado(
    samples: pd.DataFrame,
    inputs: Sequence[str],
    outputs: Sequence[str],
    output: str,
    statistic: str = "mean",
    low: float = 10,
    high: float = 90,
) -> pd.DataFrame:
    """Tornado table of ``output`` from existing samples.

    For each input, ``low_value`` is the output ``statistic`` over the samples where the input
    is at or below its ``low`` percentile, ``high_value`` the same over the samples where it is
    at or above its ``high`` percentile, ``base`` the statistic over all samples and
    ``swing = high_value - low_value``. Rows are sorted by ``|swing|``. ``statistic`` is
    ``"mean"``, ``"std"`` or a percentile such as ``"p90"``. :meth:`kerteriz.Result.tornado` is
    the usual way to call this.
    """
    fn = _statistic(statistic)
    lo, hi = _check_low_high(low, high)
    y = _output_values(samples, outputs, output)
    base = float(fn(y))
    rows = []
    for name in inputs:
        x = as_float(samples[name].to_numpy())
        if np.ptp(x) == 0:
            rows.append([name, np.nan, np.nan, base, np.nan, ZERO_VARIANCE_NOTE])
            continue
        x_lo, x_hi = np.percentile(x, [lo, hi])
        low_value = float(fn(y[x <= x_lo]))
        high_value = float(fn(y[x >= x_hi]))
        rows.append([name, low_value, high_value, base, high_value - low_value, None])
    table = _sort_by_swing(_with_notes(pd.DataFrame(rows, columns=TORNADO_COLUMNS)))
    table.attrs.update(output=output, statistic=statistic, low=lo, high=hi)
    return table


# ---------------------------------------------------------------------------
# One at a time
# ---------------------------------------------------------------------------


def _check_model(model: Model, output: str) -> dict[str, Distribution]:
    if not isinstance(model, Model):
        raise ValueError(f"model must be a kerteriz Model, got {type(model).__name__}")
    if output not in model.output_names:
        known = ", ".join(model.output_names) or "(none)"
        raise KeyError(f"no output {output!r} in model {model.name!r}; outputs: {known}")
    distributions = model.distributions()
    if not distributions:
        raise ValueError(f"model {model.name!r} has no uncertain inputs")
    return distributions


def _evaluate(model: Model, output: str, points: dict[str, np.ndarray]) -> np.ndarray:
    """Output values at the given points (one array per distribution input)."""
    return as_float(model.evaluate(points)[output])


def _percentile_value(dist: Distribution, q: float) -> float:
    return float(dist.ppf(q / 100))


def _check_percentile(name: str, q: Any) -> float:
    try:
        value = float(q)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {q!r}") from None
    if not 0 < value < 100:
        raise ValueError(f"{name} must be strictly between 0 and 100, got {value:g}")
    return value


def _explicit_values(
    values: Mapping[str, Sequence[float]] | None, model: Model, names: Sequence[str]
) -> dict[str, tuple[float, float | None, float]]:
    """``{input: (low, base or None, high)}`` from ``(low, high)`` or ``(low, base, high)``."""
    if values is None:
        return {}
    if not isinstance(values, Mapping):
        raise ValueError("values must be a dict of input name to (low, high) or (low, base, high)")
    out: dict[str, tuple[float, float | None, float]] = {}
    for name, given in values.items():
        if name not in names:
            hint = " (a constant)" if name in model.constants() else ""
            raise ValueError(
                f"values: {name!r} is not an uncertain input{hint}; inputs: {', '.join(names)}"
            )
        try:
            numbers = [float(v) for v in given]
        except (TypeError, ValueError):
            raise ValueError(
                f"values[{name!r}] must be (low, high) or (low, base, high), got {given!r}"
            ) from None
        if len(numbers) == 2:
            out[name] = (numbers[0], None, numbers[1])
        elif len(numbers) == 3:
            out[name] = (numbers[0], numbers[1], numbers[2])
        else:
            raise ValueError(
                f"values[{name!r}] must be (low, high) or (low, base, high), got {given!r}"
            )
        if not all(np.isfinite(numbers)):
            raise ValueError(f"values[{name!r}] must be finite, got {given!r}")
    return out


def tornado(
    model: Model,
    output: str,
    low: float = 10,
    high: float = 90,
    base: float = 50,
    values: Mapping[str, Sequence[float]] | None = None,
) -> pd.DataFrame:
    """One at a time tornado: move each input alone from its low to its high value.

    Every uncertain input is set to its ``base`` percentile. Then each input in turn is moved
    to its ``low`` and to its ``high`` percentile while the others stay at base, and the model
    is evaluated. Discrete inputs use their own percentiles. Constants keep their values.

    Parameters
    ----------
    model, output:
        A :class:`kerteriz.Model` and the name of one of its outputs (an expression or a Python
        callable output).
    low, high, base:
        Percentiles strictly between 0 and 100, ``low < high``.
    values:
        Optional explicit values per input instead of percentiles: ``{name: (low, high)}`` or
        ``{name: (low, base, high)}``. Inputs not listed use the percentiles.

    Returns a DataFrame sorted by ``|swing|`` with the columns of
    :meth:`kerteriz.Result.tornado` (``input``, ``low_value``, ``high_value``, ``base``,
    ``swing = high_value - low_value``, ``note``) plus the input values used: ``input_low``,
    ``input_base`` and ``input_high``. ``base`` is the output with every input at base.
    Correlations between inputs are ignored: each input moves alone.
    """
    distributions = _check_model(model, output)
    lo = _check_percentile("low", low)
    hi = _check_percentile("high", high)
    mid = _check_percentile("base", base)
    if not lo < hi:
        raise ValueError(f"low must be < high, got low={lo:g}, high={hi:g}")
    names = list(distributions)
    explicit = _explicit_values(values, model, names)

    settings: dict[str, tuple[float, float, float]] = {}
    for name, dist in distributions.items():
        x_lo, x_mid, x_hi = (_percentile_value(dist, q) for q in (lo, mid, hi))
        if name in explicit:
            e_lo, e_mid, e_hi = explicit[name]
            x_lo, x_hi = e_lo, e_hi
            x_mid = x_mid if e_mid is None else e_mid
        settings[name] = (x_lo, x_mid, x_hi)

    # Point 0 is the base case; points 2i+1 and 2i+2 move input i to low and high.
    k = len(names)
    points = {n: np.full(1 + 2 * k, settings[n][1]) for n in names}
    for i, n in enumerate(names):
        points[n][2 * i + 1] = settings[n][0]
        points[n][2 * i + 2] = settings[n][2]
    y = _evaluate(model, output, points)

    rows = []
    for i, n in enumerate(names):
        x_lo, x_mid, x_hi = settings[n]
        low_value, high_value = float(y[2 * i + 1]), float(y[2 * i + 2])
        note = "the input has the same low and high value" if x_lo == x_hi else None
        rows.append(
            [n, low_value, high_value, float(y[0]), high_value - low_value, note,
             x_lo, x_mid, x_hi]
        )  # fmt: skip
    columns = [*TORNADO_COLUMNS, "input_low", "input_base", "input_high"]
    table = _sort_by_swing(_with_notes(pd.DataFrame(rows, columns=columns)))
    table.attrs.update(output=output, low=lo, high=hi, base=mid)
    return table


def spider(
    model: Model,
    output: str,
    percentiles: Sequence[float] = (5, 25, 50, 75, 95),
    base: float = 50,
) -> pd.DataFrame:
    """One at a time spider: the output as each input alone runs through ``percentiles``.

    For each uncertain input and each percentile, the input is set to that percentile of its
    distribution while every other input stays at its ``base`` percentile. Discrete inputs use
    their own percentiles. Returns a long DataFrame with columns ``input``, ``percentile``,
    ``input_value`` and ``output_value``, inputs in model order.
    """
    distributions = _check_model(model, output)
    qs = [_check_percentile("percentiles", q) for q in percentiles]
    if not qs:
        raise ValueError("percentiles must not be empty")
    if len(set(qs)) != len(qs):
        raise ValueError(f"percentiles must not repeat, got {list(percentiles)}")
    mid = _check_percentile("base", base)
    names = list(distributions)
    m = len(qs)
    points = {
        n: np.full(m * len(names), _percentile_value(d, mid)) for n, d in distributions.items()
    }
    rows = []
    for i, (n, d) in enumerate(distributions.items()):
        x = np.array([_percentile_value(d, q) for q in qs])
        points[n][i * m : (i + 1) * m] = x
        rows.extend((n, q, float(v)) for q, v in zip(qs, x, strict=True))
    y = _evaluate(model, output, points)
    table = pd.DataFrame(rows, columns=["input", "percentile", "input_value"])
    table["output_value"] = y
    table.attrs.update(output=output, base=mid)
    return table
