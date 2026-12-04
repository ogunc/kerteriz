"""Which inputs drive an output: sensitivity analysis.

Two families of methods:

- **From a simulation result**, at no extra cost: :meth:`kerteriz.Result.sensitivity` (rank
  correlation, standardized regression coefficients, contribution to variance) and
  :meth:`kerteriz.Result.tornado` (the output statistic over the low and the high samples of
  each input). They read the samples that :func:`kerteriz.simulate` already drew, so they work
  with correlated inputs.

Every function treats boolean outputs as 0/1.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from kerteriz.statistics import _statistic, as_float

__all__ = ["sample_sensitivity", "sample_tornado"]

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
