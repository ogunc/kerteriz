"""Fit distributions to data.

:func:`fit` fits candidate families to observed values by maximum likelihood
(``scipy.stats``), scores each fit and ranks them::

    from kerteriz import fit

    result = fit(values)                 # all continuous families, ranked by AIC
    print(result.table)
    model_input = result.best            # a kerteriz Distribution

Location is fixed at 0 for ``lognormal``, ``gamma``, ``exponential`` and ``weibull`` so the
fitted parameters match the kerteriz parameter sets.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import stats

from kerteriz.distributions import (
    Bernoulli,
    Beta,
    Distribution,
    Exponential,
    Gamma,
    LogNormal,
    Normal,
    Poisson,
    Triangular,
    Uniform,
    Weibull,
)

__all__ = [
    "CONTINUOUS_FAMILIES",
    "CRITERIA",
    "DISCRETE_FAMILIES",
    "FitResult",
    "QQ",
    "fit",
]

CONTINUOUS_FAMILIES = (
    "normal",
    "lognormal",
    "uniform",
    "triangular",
    "beta",
    "gamma",
    "exponential",
    "weibull",
)
DISCRETE_FAMILIES = ("poisson", "bernoulli")
FAMILIES = CONTINUOUS_FAMILIES + DISCRETE_FAMILIES
CRITERIA = ("aic", "bic", "ks")
MIN_VALUES = 5

TABLE_COLUMNS = [
    "rank",
    "parameters",
    "k",
    "log_likelihood",
    "aic",
    "bic",
    "ks",
    "test",
    "statistic",
    "p_value",
    "skipped",
]


class QQ(NamedTuple):
    """Quantile pairs for a QQ check: ``theoretical[i]`` against ``sample[i]``, both sorted."""

    theoretical: np.ndarray
    sample: np.ndarray


# ---------------------------------------------------------------------------
# Family fitters: values -> (kerteriz distribution, frozen scipy distribution, free params)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Family:
    name: str
    k: int
    discrete: bool
    check: Callable[[np.ndarray], str | None]
    fit: Callable[[np.ndarray], tuple[Distribution, Any]]


def _any(x: np.ndarray) -> str | None:
    return None


def _positive(x: np.ndarray) -> str | None:
    if np.min(x) <= 0:
        return f"needs values > 0; smallest value is {np.min(x):g}"
    return None


def _integers(x: np.ndarray) -> bool:
    return bool(np.all(x == np.round(x)))


def _counts(x: np.ndarray) -> str | None:
    if not _integers(x):
        return "needs integer values"
    if np.min(x) < 0:
        return f"needs values >= 0; smallest value is {np.min(x):g}"
    return None


def _zero_one(x: np.ndarray) -> str | None:
    if not np.all((x == 0) | (x == 1)):
        return "needs values that are all 0 or 1"
    return None


def _margin(x: np.ndarray) -> tuple[float, float]:
    """Start values just outside the data for families with fitted bounds."""
    span = float(np.ptp(x))
    pad = span / max(len(x), 10)
    return float(np.min(x)) - pad, span + 2 * pad


def _fit_normal(x: np.ndarray) -> tuple[Distribution, Any]:
    loc, scale = stats.norm.fit(x)
    return Normal(loc, scale), stats.norm(loc, scale)


def _fit_lognormal(x: np.ndarray) -> tuple[Distribution, Any]:
    s, _, scale = stats.lognorm.fit(x, floc=0)
    return LogNormal(math.log(scale), s), stats.lognorm(s, scale=scale)


def _fit_uniform(x: np.ndarray) -> tuple[Distribution, Any]:
    loc, scale = stats.uniform.fit(x)
    return Uniform(loc, loc + scale), stats.uniform(loc, scale)


def _fit_triangular(x: np.ndarray) -> tuple[Distribution, Any]:
    loc0, scale0 = _margin(x)
    c0 = float(np.clip((3 * np.mean(x) - np.min(x) - np.max(x) - loc0) / scale0, 0.05, 0.95))
    c, loc, scale = stats.triang.fit(x, c0, loc=loc0, scale=scale0)
    return Triangular(loc, loc + c * scale, loc + scale), stats.triang(c, loc, scale)


def _fit_beta(x: np.ndarray) -> tuple[Distribution, Any]:
    loc0, scale0 = _margin(x)
    z = (x - loc0) / scale0
    m, v = float(np.mean(z)), float(np.var(z))
    common = max(m * (1 - m) / v - 1, 0.5)
    a, b, loc, scale = stats.beta.fit(x, m * common, (1 - m) * common, loc=loc0, scale=scale0)
    return Beta(a, b, loc, loc + scale), stats.beta(a, b, loc, scale)


def _fit_gamma(x: np.ndarray) -> tuple[Distribution, Any]:
    a, _, scale = stats.gamma.fit(x, floc=0)
    return Gamma(a, scale), stats.gamma(a, scale=scale)


def _fit_exponential(x: np.ndarray) -> tuple[Distribution, Any]:
    _, scale = stats.expon.fit(x, floc=0)
    return Exponential(scale), stats.expon(scale=scale)


def _fit_weibull(x: np.ndarray) -> tuple[Distribution, Any]:
    c, _, scale = stats.weibull_min.fit(x, floc=0)
    return Weibull(c, scale), stats.weibull_min(c, scale=scale)


def _fit_poisson(x: np.ndarray) -> tuple[Distribution, Any]:
    rate = float(np.mean(x))
    if rate <= 0:
        raise ValueError("all values are 0; the rate would be 0")
    return Poisson(rate), stats.poisson(rate)


def _fit_bernoulli(x: np.ndarray) -> tuple[Distribution, Any]:
    p = float(np.mean(x))
    return Bernoulli(p), stats.bernoulli(p)


_FAMILIES: dict[str, _Family] = {
    f.name: f
    for f in (
        _Family("normal", 2, False, _any, _fit_normal),
        _Family("lognormal", 2, False, _positive, _fit_lognormal),
        _Family("uniform", 2, False, _any, _fit_uniform),
        _Family("triangular", 3, False, _any, _fit_triangular),
        _Family("beta", 4, False, _any, _fit_beta),
        _Family("gamma", 2, False, _positive, _fit_gamma),
        _Family("exponential", 1, False, _positive, _fit_exponential),
        _Family("weibull", 2, False, _positive, _fit_weibull),
        _Family("poisson", 1, True, _counts, _fit_poisson),
        _Family("bernoulli", 1, True, _zero_one, _fit_bernoulli),
    )
}


# ---------------------------------------------------------------------------
# Goodness of fit
# ---------------------------------------------------------------------------


def _ks_discrete(x: np.ndarray, frozen: Any) -> float:
    """Largest gap between the empirical and the fitted cdf, both step functions on integers."""
    grid = np.arange(np.min(x) - 1, np.max(x) + 1)
    ecdf = np.searchsorted(np.sort(x), grid, side="right") / x.size
    return float(np.max(np.abs(ecdf - frozen.cdf(grid))))


def _chi_square(x: np.ndarray, frozen: Any, k: int) -> tuple[float, float]:
    """Pearson chi square over integer classes, merged until every expected count is >= 5.

    The lowest class takes the lower tail and the highest the upper tail, so the expected
    counts add up to ``n``. Degrees of freedom: classes - 1 - fitted parameters.
    """
    n = x.size
    values = np.arange(np.min(x), np.max(x) + 1)
    observed = np.array([np.sum(x == v) for v in values], dtype=float)
    expected = n * frozen.pmf(values)
    expected[0] = n * frozen.cdf(values[0])
    expected[-1] += n * frozen.sf(values[-1])
    obs_bins: list[float] = []
    exp_bins: list[float] = []
    o_acc = e_acc = 0.0
    for o, e in zip(observed, expected, strict=True):
        o_acc += o
        e_acc += e
        if e_acc >= 5:
            obs_bins.append(o_acc)
            exp_bins.append(e_acc)
            o_acc = e_acc = 0.0
    if e_acc > 0 or o_acc > 0:
        if obs_bins:
            obs_bins[-1] += o_acc
            exp_bins[-1] += e_acc
        else:
            obs_bins.append(o_acc)
            exp_bins.append(e_acc)
    obs = np.array(obs_bins)
    exp = np.array(exp_bins)
    statistic = float(np.sum((obs - exp) ** 2 / exp))
    dof = len(obs) - 1 - k
    p = float(stats.chi2.sf(statistic, dof)) if dof > 0 else float("nan")
    return statistic, p


def _score(family: _Family, x: np.ndarray, frozen: Any) -> dict[str, Any]:
    n = x.size
    with np.errstate(divide="ignore"):
        logp = frozen.logpmf(x) if family.discrete else frozen.logpdf(x)
    ll = float(np.sum(logp))
    if not math.isfinite(ll):
        raise ValueError("the fitted distribution gives some values zero likelihood")
    row: dict[str, Any] = {
        "k": family.k,
        "log_likelihood": ll,
        "aic": 2 * family.k - 2 * ll,
        "bic": family.k * math.log(n) - 2 * ll,
    }
    if family.discrete:
        row["ks"] = _ks_discrete(x, frozen)
        row["statistic"], row["p_value"] = _chi_square(x, frozen, family.k)
        row["test"] = "chi2"
    else:
        ks = stats.kstest(x, frozen.cdf)
        row["ks"] = row["statistic"] = float(ks.statistic)
        row["p_value"] = float(ks.pvalue)
        row["test"] = "ks"
    return row


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def check_values(values: Any) -> np.ndarray:
    """Values as a 1D float array; raises ``ValueError`` for anything a fit cannot use."""
    try:
        x = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise ValueError("values must be numbers") from None
    if x.ndim != 1:
        x = x.ravel()
    bad = ~np.isfinite(x)
    if bad.any():
        first = int(np.flatnonzero(bad)[0])
        raise ValueError(
            f"values must be finite; found {int(bad.sum())} non-finite value(s), "
            f"first at position {first}: {x[first]}"
        )
    if x.size < MIN_VALUES:
        raise ValueError(f"fitting needs at least {MIN_VALUES} values, got {x.size}")
    if np.ptp(x) == 0:
        raise ValueError(f"values have zero variance (all equal to {x[0]:g}); nothing to fit")
    return x


def _candidates(x: np.ndarray, candidates: Sequence[str] | str | None) -> list[str]:
    if candidates is None:
        if _integers(x):
            return ["poisson", "bernoulli"] if _zero_one(x) is None else ["poisson"]
        return list(CONTINUOUS_FAMILIES)
    if isinstance(candidates, str):
        candidates = [candidates]
    names = list(candidates)
    if not names:
        raise ValueError("candidates must not be empty")
    unknown = [c for c in names if c not in _FAMILIES]
    if unknown:
        raise ValueError(
            f"unknown candidate(s) {', '.join(map(repr, unknown))}; "
            f"known families: {', '.join(FAMILIES)}"
        )
    if len(set(names)) != len(names):
        raise ValueError(f"candidates must not repeat, got {names}")
    return names


@dataclass(frozen=True)
class FitResult:
    """Ranked fits of candidate families to one set of values.

    Attributes
    ----------
    table:
        One row per candidate family (index ``family``), ranked by ``criterion``: ``rank``,
        ``parameters`` (dict form), ``k`` (fitted parameters), ``log_likelihood``, ``aic``,
        ``bic``, ``ks`` (Kolmogorov-Smirnov statistic), ``test`` (``"ks"`` or ``"chi2"`` for
        discrete families), its ``statistic`` and ``p_value``, and ``skipped`` (the reason a
        family was not fitted, else ``None``). Skipped families come last.
    criterion:
        ``"aic"``, ``"bic"`` or ``"ks"``.
    values:
        The fitted values.
    """

    table: pd.DataFrame
    criterion: str
    values: np.ndarray
    _fits: dict[str, tuple[Distribution, Any]] = field(repr=False)

    @property
    def best(self) -> Distribution:
        """Distribution of the top ranked family."""
        return self._fits[str(self.table.index[0])][0]

    @property
    def best_name(self) -> str:
        return str(self.table.index[0])

    def distribution(self, name: str) -> Distribution:
        """Fitted distribution of one family."""
        if name not in self._fits:
            if name in self.table.index:
                reason = self.table.loc[name, "skipped"]
                raise KeyError(f"family {name!r} was skipped: {reason}")
            raise KeyError(
                f"family {name!r} was not a candidate; candidates: {list(self.table.index)}"
            )
        return self._fits[name][0]

    def qq(self, name: str | None = None) -> QQ:
        """Theoretical quantiles of a fitted family (default: the best) at the plotting
        positions ``(i - 0.5) / n``, against the sorted values."""
        dist = self.best if name is None else self.distribution(name)
        n = self.values.size
        positions = (np.arange(1, n + 1) - 0.5) / n
        return QQ(np.asarray(dist.ppf(positions), dtype=float), np.sort(self.values))

    def __repr__(self) -> str:
        return (
            f"FitResult(best={self.best!r}, criterion={self.criterion!r}, n={self.values.size}, "
            f"candidates={list(self.table.index)})"
        )


def fit(
    values: Any, candidates: Sequence[str] | str | None = None, criterion: str = "aic"
) -> FitResult:
    """Fit candidate families to ``values`` and rank them by ``criterion``.

    Parameters
    ----------
    values:
        At least 5 finite numbers with some spread.
    candidates:
        Family names. Default: every continuous family (``normal``, ``lognormal``, ``uniform``,
        ``triangular``, ``beta``, ``gamma``, ``exponential``, ``weibull``); when every value is
        an integer, ``poisson`` (and ``bernoulli`` for 0/1 data) instead.
    criterion:
        ``"aic"`` (default), ``"bic"`` or ``"ks"``; lower is better for all three.

    Families the data cannot follow, and families whose fit fails, are listed as skipped with
    the reason; they never raise. If no family can be fitted, ``ValueError`` lists why.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    x = check_values(values)
    names = _candidates(x, candidates)

    rows: dict[str, dict[str, Any]] = {}
    fits: dict[str, tuple[Distribution, Any]] = {}
    for name in names:
        family = _FAMILIES[name]
        reason = family.check(x)
        if reason is None:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    dist, frozen = family.fit(x)
                    row = _score(family, x, frozen)
            except Exception as exc:  # noqa: BLE001 - any failure of one family is recorded
                reason = f"fit failed: {exc}"
            else:
                row["parameters"] = dist.params
                rows[name] = row
                fits[name] = (dist, frozen)
                continue
        rows[name] = {"k": family.k, "skipped": reason}

    if not fits:
        why = "; ".join(f"{n}: {r['skipped']}" for n, r in rows.items())
        raise ValueError(f"no candidate family could be fitted ({why})")

    table = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=TABLE_COLUMNS)
    table["skipped"] = table["skipped"].astype(object).where(table["skipped"].notna(), None)
    fitted = table[table["skipped"].isna()].sort_values(criterion, kind="stable")
    skipped = table[table["skipped"].notna()]
    table = pd.concat([fitted, skipped])
    table["rank"] = [*range(1, len(fitted) + 1), *([None] * len(skipped))]
    table["rank"] = table["rank"].astype("Int64")
    table.index.name = "family"
    return FitResult(table, criterion, x, fits)
