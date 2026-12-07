"""Fit distributions to data or to percentile estimates.

:func:`fit` fits candidate families to observed values by maximum likelihood
(``scipy.stats``), scores each fit and ranks them::

    from kerteriz import fit

    result = fit(values)                 # all continuous families, ranked by AIC
    print(result.table)
    model_input = result.best            # a kerteriz Distribution

:func:`fit_percentiles` turns estimates such as "10 % chance below 80, median 100, 10 % chance
above 150" into a distribution::

    from kerteriz import fit_percentiles

    labour = fit_percentiles({10: 80, 50: 100, 90: 150}, "lognormal")

Location is fixed at 0 for ``lognormal``, ``gamma``, ``exponential`` and ``weibull`` so the
fitted parameters match the kerteriz parameter sets.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

from kerteriz.distributions import (
    PERT,
    Bernoulli,
    Beta,
    Distribution,
    Exponential,
    Gamma,
    LogNormal,
    Metalog,
    NegativeBinomial,
    Normal,
    Poisson,
    Triangular,
    Uniform,
    Weibull,
)

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = [
    "CONTINUOUS_FAMILIES",
    "Candidate",
    "Candidates",
    "CRITERIA",
    "DISCRETE_FAMILIES",
    "FIT_RANK_ROWS",
    "REFITS",
    "FitResult",
    "OPTIONAL_FAMILIES",
    "PERCENTILE_TYPES",
    "QQ",
    "candidates_from_percentiles",
    "fit",
    "fit_percentiles",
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
DISCRETE_FAMILIES = ("poisson", "negative_binomial", "bernoulli")
# Fitted only when named in ``candidates``.
OPTIONAL_FAMILIES = ("metalog",)
FAMILIES = CONTINUOUS_FAMILIES + DISCRETE_FAMILIES + OPTIONAL_FAMILIES
CRITERIA = ("aic", "bic", "ks")
MIN_VALUES = 5
# Above this many values every candidate is fitted to a random subsample of this size: the
# slow families (beta, triangular) took 3.4 to 5.6 s and 0.9 to 2.5 s on 200000 values, and
# 24 to 152 s and 9 to 71 s on 1.25 and 6.2 million.
FIT_RANK_ROWS = 200_000
FIT_RANK_SEED = 0
# What is fitted again to every value above the limit: nothing (default), the best family,
# or every family (the full fit).
REFITS = (None, "best", "all")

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
    # With a < 1 (or b < 1) the density is infinite at the lower (upper) bound. If the fit puts
    # that bound on a data value the likelihood is unbounded and the fit is meaningless.
    touch = 1e-9 * float(np.ptp(x))
    if (a < 1 and np.min(x) - loc <= touch) or (b < 1 and loc + scale - np.max(x) <= touch):
        raise ValueError(
            "degenerate: a bound sits on the data where the density is infinite "
            "(unbounded likelihood)"
        )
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


def _overdispersed(x: np.ndarray) -> str | None:
    reason = _counts(x)
    if reason is not None:
        return reason
    mean, var = float(np.mean(x)), float(np.var(x, ddof=1))
    if not var > mean:
        return (
            f"needs a sample variance larger than the mean; variance is {var:.4g}, "
            f"mean is {mean:.4g}"
        )
    return None


def _fit_negative_binomial(x: np.ndarray) -> tuple[Distribution, Any]:
    mean = float(np.mean(x))  # the maximum likelihood mean is the sample mean for any dispersion
    var = float(np.var(x, ddof=1))
    start = math.log(mean**2 / (var - mean))  # method of moments

    def nll(t: np.ndarray) -> float:
        r = math.exp(float(t[0]))
        return -float(np.sum(stats.nbinom.logpmf(x, r, r / (r + mean))))

    sol = optimize.minimize(
        nll, np.array([start]), method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12}
    )
    dispersion = math.exp(float(sol.x[0]))
    if not math.isfinite(dispersion) or dispersion > 1e8:
        raise ValueError("the dispersion grows without bound; the data look Poisson")
    dist = NegativeBinomial(mean, dispersion)
    return dist, stats.nbinom(dispersion, dispersion / (dispersion + mean))


METALOG_DATA_TERMS = 4


def _metalog_basis(p: np.ndarray, terms: int) -> np.ndarray:
    """Rows ``[1, L, (p - 0.5) L, p - 0.5, (p - 0.5)**2][:terms]`` with ``L = logit(p)``."""
    L = np.log(p) - np.log1p(-p)
    c = p - 0.5
    return np.column_stack([np.ones_like(p), L, c * L, c, c * c])[:, :terms]


def _metalog_target(x: np.ndarray, lower: float | None, upper: float | None) -> np.ndarray:
    """Values mapped to the metalog function ``M``: the inverse of the bounded transform."""
    if lower is not None and upper is not None:
        return np.log(x - lower) - np.log(upper - x)
    if lower is not None:
        return np.log(x - lower)
    if upper is not None:
        return -np.log(upper - x)
    return x


def _metalog_least_squares(
    p: np.ndarray, x: np.ndarray, terms: int, lower: float | None, upper: float | None
) -> Metalog:
    """Metalog whose quantile function fits ``(p, x)`` by linear least squares.

    Raises ``ValueError`` if the coefficients are infeasible."""
    coef, *_ = np.linalg.lstsq(_metalog_basis(p, terms), _metalog_target(x, lower, upper))
    return Metalog([float(c) for c in coef], lower=lower, upper=upper)


def _fit_metalog(x: np.ndarray) -> tuple[Distribution, Any]:
    n = x.size
    positions = (np.arange(1, n + 1) - 0.5) / n
    dist = _metalog_least_squares(positions, np.sort(x), METALOG_DATA_TERMS, None, None)
    return dist, dist  # a Metalog has the cdf and logpdf the scoring needs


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
        _Family("negative_binomial", 2, True, _overdispersed, _fit_negative_binomial),
        _Family("bernoulli", 1, True, _zero_one, _fit_bernoulli),
        _Family("metalog", METALOG_DATA_TERMS, False, _any, _fit_metalog),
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
    row.update(_goodness(family, x, frozen))
    return row


def _goodness(family: _Family, x: np.ndarray, frozen: Any) -> dict[str, Any]:
    """The goodness of fit test of ``frozen`` on ``x``: Kolmogorov-Smirnov for a continuous
    family, chi square for a discrete one."""
    row: dict[str, Any] = {}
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
            counts = ["poisson", "negative_binomial"]
            return [*counts, "bernoulli"] if _zero_one(x) is None else counts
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
    subsample:
        ``None`` when every family was fitted to all values. For more values than the rank
        limit (:data:`FIT_RANK_ROWS` by default): ``{"size", "seed", "refit", "refitted",
        "statistic_all", "p_value_all"}``, the random subsample the families were fitted to
        and ranked on, the ``refit`` option, the families fitted again to all values, and
        the goodness of fit statistic of the best family and its p value on all values. The
        table then has a ``subsample`` column (``True`` for the families whose numbers come
        from the subsample) and, next to ``statistic`` and ``p_value``, the columns
        ``statistic_all`` and ``p_value_all``, filled for the best family.
    """

    table: pd.DataFrame
    criterion: str
    values: np.ndarray
    _fits: dict[str, tuple[Distribution, Any]] = field(repr=False)
    subsample: dict[str, Any] | None = None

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

    def chart(self, kind: str = "density", **options: Any) -> Chart:
        """A :class:`kerteriz.Chart` of the fit: ``"density"`` (default), the histogram of
        the values with the density of the best three fitted families (or ``families``),
        or ``"quantile"``, the quantile plot of one ``family`` (default: the best). Options:
        ``name`` (of the values, for the axis), ``bins``, ``title``."""
        from kerteriz.charts import fit_result_chart

        return fit_result_chart(self, kind, **options)

    def __repr__(self) -> str:
        return (
            f"FitResult(best={self.best!r}, criterion={self.criterion!r}, n={self.values.size}, "
            f"candidates={list(self.table.index)})"
        )


def _fit_families(
    x: np.ndarray, names: Sequence[str], checked: Mapping[str, str | None] | None = None
) -> tuple[dict[str, dict[str, Any]], dict[str, tuple[Distribution, Any]]]:
    """Fit and score each family in ``names`` to ``x``; ``checked`` holds reasons already
    found (on all values) for families the data cannot follow."""
    rows: dict[str, dict[str, Any]] = {}
    fits: dict[str, tuple[Distribution, Any]] = {}
    for name in names:
        family = _FAMILIES[name]
        reason = checked[name] if checked is not None else family.check(x)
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
    return rows, fits


def _ranked(rows: dict[str, dict[str, Any]], criterion: str) -> tuple[pd.DataFrame, int]:
    """The table of ``rows``, fitted families sorted by ``criterion``, skipped ones last."""
    table = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=TABLE_COLUMNS)
    table["skipped"] = table["skipped"].astype(object).where(table["skipped"].notna(), None)
    fitted = table[table["skipped"].isna()].sort_values(criterion, kind="stable")
    skipped = table[table["skipped"].notna()]
    return pd.concat([fitted, skipped]), len(fitted)


def fit(
    values: Any,
    candidates: Sequence[str] | str | None = None,
    criterion: str = "aic",
    rank_rows: int | None = FIT_RANK_ROWS,
    refit: str | None = None,
) -> FitResult:
    """Fit candidate families to ``values`` and rank them by ``criterion``.

    Parameters
    ----------
    values:
        At least 5 finite numbers with some spread.
    candidates:
        Family names. Default: every continuous family (``normal``, ``lognormal``, ``uniform``,
        ``triangular``, ``beta``, ``gamma``, ``exponential``, ``weibull``); when every value is
        an integer, ``poisson`` and ``negative_binomial`` (and ``bernoulli`` for 0/1 data)
        instead.
    criterion:
        ``"aic"`` (default), ``"bic"`` or ``"ks"``; lower is better for all three.
    rank_rows:
        With more values than this (default :data:`FIT_RANK_ROWS`, 200000), every family is
        fitted to a random subsample of this many values (seed :data:`FIT_RANK_SEED`) and
        ranked on it; the parameters come from the subsample, and the goodness of fit
        statistic of the best family is evaluated on all values as well. The table's
        ``subsample`` column marks the numbers that come from the subsample, and
        :attr:`FitResult.subsample` records the route. ``None`` fits every family to all
        values.
    refit:
        Above ``rank_rows``: ``None`` (default) fits nothing again to all values; ``"best"``
        fits the best family on the subsample again to all values, so its parameters and
        scores come from every value; ``"all"`` fits every family to all values, the same
        result as ``rank_rows=None``.

    Families the data cannot follow, and families whose fit fails, are listed as skipped with
    the reason; they never raise. If no family can be fitted, ``ValueError`` lists why.
    """
    if criterion not in CRITERIA:
        raise ValueError(f"criterion must be one of {CRITERIA}, got {criterion!r}")
    if rank_rows is not None and (
        isinstance(rank_rows, bool) or not isinstance(rank_rows, int | np.integer) or rank_rows < 1
    ):
        raise ValueError(f"rank_rows must be a positive integer or None, got {rank_rows!r}")
    if refit is not None and (not isinstance(refit, str) or refit not in REFITS):
        raise ValueError(f"refit must be None, 'best' or 'all', got {refit!r}")
    x = check_values(values)
    names = _candidates(x, candidates)

    if rank_rows is None or x.size <= rank_rows or refit == "all":
        rows, fits = _fit_families(x, names)
        if not fits:
            why = "; ".join(f"{n}: {r['skipped']}" for n, r in rows.items())
            raise ValueError(f"no candidate family could be fitted ({why})")
        table, n_fitted = _ranked(rows, criterion)
        table["rank"] = [*range(1, n_fitted + 1), *([None] * (len(table) - n_fitted))]
        table["rank"] = table["rank"].astype("Int64")
        table.index.name = "family"
        return FitResult(table, criterion, x, fits)

    # Fit and rank on a subsample; whether the data can follow a family is checked on all
    # values.
    rank_rows = int(rank_rows)
    checked = {name: _FAMILIES[name].check(x) for name in names}
    rng = np.random.default_rng(FIT_RANK_SEED)
    sample = x[np.sort(rng.choice(x.size, size=rank_rows, replace=False))]
    sample_rows, fits = _fit_families(sample, names, checked)
    if not fits:
        why = "; ".join(f"{n}: {r['skipped']}" for n, r in sample_rows.items())
        raise ValueError(f"no candidate family could be fitted ({why})")
    ranked, n_fitted = _ranked(sample_rows, criterion)
    best = str(ranked.index[0])
    rows = {n: {**r, "subsample": "skipped" not in r} for n, r in sample_rows.items()}
    refitted: list[str] = []
    if refit == "best":
        full_rows, full_fits = _fit_families(x, [best], checked)
        if best in full_fits:
            rows[best] = {**full_rows[best], "subsample": False}
            fits[best] = full_fits[best]
            refitted = [best]
    if refitted:
        on_all = {"statistic": rows[best]["statistic"], "p_value": rows[best]["p_value"]}
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            on_all = _goodness(_FAMILIES[best], x, fits[best][1])
    rows[best]["statistic_all"] = on_all["statistic"]
    rows[best]["p_value_all"] = on_all["p_value"]

    at = TABLE_COLUMNS.index("p_value") + 1
    columns = [*TABLE_COLUMNS[:at], "statistic_all", "p_value_all", *TABLE_COLUMNS[at:]]
    table = pd.DataFrame.from_dict(rows, orient="index").reindex(
        index=ranked.index, columns=[*columns, "subsample"]
    )
    table["skipped"] = table["skipped"].astype(object).where(table["skipped"].notna(), None)
    table["subsample"] = table["subsample"].astype(bool)
    table["rank"] = [*range(1, n_fitted + 1), *([None] * (len(table) - n_fitted))]
    table["rank"] = table["rank"].astype("Int64")
    table.index.name = "family"
    record = {
        "size": rank_rows,
        "seed": FIT_RANK_SEED,
        "refit": refit,
        "refitted": refitted,
        "statistic_all": float(on_all["statistic"]),
        "p_value_all": float(on_all["p_value"]),
    }
    return FitResult(table, criterion, x, fits, record)


# ---------------------------------------------------------------------------
# Fitting from percentile estimates
# ---------------------------------------------------------------------------

PERCENTILE_TYPES = (
    "normal",
    "lognormal",
    "triangular",
    "pert",
    "gamma",
    "weibull",
    "beta",
    "metalog",
)
_FREE_PARAMETERS = {
    "normal": 2,
    "lognormal": 2,
    "triangular": 3,
    "pert": 3,
    "gamma": 2,
    "weibull": 2,
    "beta": 2,
}


def _check_points(points: Mapping[Any, Any]) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(points, Mapping) or not points:
        raise ValueError("points must be a non-empty mapping of percentile to value")
    try:
        items = sorted((float(k), float(v)) for k, v in points.items())
    except (TypeError, ValueError):
        raise ValueError(f"percentiles and values must be numbers, got {dict(points)!r}") from None
    q = np.array([k for k, _ in items])
    x = np.array([v for _, v in items])
    if not np.all(np.isfinite(q)) or not np.all(np.isfinite(x)):
        raise ValueError("percentiles and values must be finite")
    bad = q[(q <= 0) | (q >= 100)]
    if bad.size:
        listed = ", ".join(f"{b:g}" for b in bad)
        raise ValueError(f"percentiles must be strictly between 0 and 100, got {listed}")
    if np.any(np.diff(x) <= 0):
        pairs = ", ".join(f"p{a:g}={b:g}" for a, b in zip(q, x, strict=True))
        raise ValueError(f"values must increase with the percentile, got {pairs}")
    return q / 100, x


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def _percentile_model(
    kind: str, p: np.ndarray, x: np.ndarray, low: float | None, high: float | None
) -> tuple[list[np.ndarray], Callable[[np.ndarray], Distribution]]:
    """Start points and a builder from unconstrained parameters to a distribution."""
    z = special.ndtri(p)
    span = float(x[-1] - x[0])
    # normal through the outermost points, a common start for most families
    std0 = span / float(z[-1] - z[0]) if z[-1] > z[0] else span
    mean0 = float(np.interp(0.0, z, x)) if z[0] < 0 < z[-1] else float(x[0] - z[0] * std0)

    if kind == "normal":
        return [np.array([mean0, math.log(std0)])], lambda t: Normal(t[0], math.exp(t[1]))
    if kind in ("lognormal", "gamma", "weibull"):
        if x[0] <= 0:
            raise ValueError(f"{kind} needs values > 0, got {x[0]:g}")
        lx = np.log(x)
        sig0 = float(lx[-1] - lx[0]) / float(z[-1] - z[0])
        mu0 = float(np.interp(0.0, z, lx)) if z[0] < 0 < z[-1] else float(lx[0] - z[0] * sig0)
        if kind == "lognormal":
            return [np.array([mu0, math.log(sig0)])], lambda t: LogNormal(t[0], math.exp(t[1]))
        mean = math.exp(mu0 + sig0**2 / 2)
        cv = math.sqrt(math.expm1(sig0**2))
        if kind == "gamma":
            shape0 = 1 / cv**2
            start = np.array([math.log(shape0), math.log(mean / shape0)])
            return [start], lambda t: Gamma(math.exp(t[0]), math.exp(t[1]))
        shape0 = max(1.2 / cv, 0.2)
        starts = [np.array([math.log(shape0), math.log(mean)]), np.array([0.0, math.log(mean)])]
        return starts, lambda t: Weibull(math.exp(t[0]), math.exp(t[1]))
    if kind == "beta":
        assert low is not None and high is not None
        if not (low < x[0] and x[-1] < high):
            raise ValueError(
                f"beta needs every value strictly between low={low:g} and high={high:g}"
            )
        u = (x - low) / (high - low)
        m = float(np.clip(np.interp(0.0, z, u), 0.05, 0.95))
        sd = max(float(u[-1] - u[0]) / float(z[-1] - z[0]), 1e-3)
        common = max(m * (1 - m) / sd**2 - 1, 0.5)
        starts = [np.array([math.log(m * common), math.log((1 - m) * common)]), np.zeros(2)]
        return starts, lambda t: Beta(math.exp(t[0]), math.exp(t[1]), low, high)
    # triangular and pert: low below the smallest value, high above the largest
    cls = Triangular if kind == "triangular" else PERT
    mid = float(np.interp(0.5, p, x))

    def build(t: np.ndarray) -> Distribution:
        lo = x[0] - math.exp(t[0]) * span
        hi = x[-1] + math.exp(t[1]) * span
        mode = lo + special.expit(t[2]) * (hi - lo)
        return cls(lo, mode, hi)

    starts = []
    for pad in (0.25, 1.0):
        lo, hi = x[0] - pad * span, x[-1] + pad * span
        for mode in (mid, (lo + hi) / 2):
            starts.append(np.array([math.log(pad), math.log(pad), _logit((mode - lo) / (hi - lo))]))
    return starts, build


def _closest(
    kind: str, p: np.ndarray, x: np.ndarray, low: float | None, high: float | None
) -> tuple[Distribution | None, np.ndarray]:
    """The least squares fit of a classic family to the points, and its percentiles at ``p``
    (NaN when the fit makes no distribution); not checked against a tolerance."""
    starts, build = _percentile_model(kind, p, x, low, high)
    span = float(x[-1] - x[0])

    def residuals(t: np.ndarray) -> np.ndarray:
        try:
            with np.errstate(all="ignore"):
                q = np.asarray(build(t).ppf(p), dtype=float)
        except (ValueError, OverflowError):
            return np.full(p.size, 1e6)
        r = (q - x) / span
        return np.where(np.isfinite(r), r, 1e6)

    best: Any = None
    for start in starts:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sol = optimize.least_squares(residuals, start, xtol=1e-14, ftol=1e-14, gtol=1e-14)
        if best is None or sol.cost < best.cost:
            best = sol
    try:
        dist = build(best.x)
    except (ValueError, OverflowError):
        return None, np.full(p.size, np.nan)
    return dist, np.asarray(dist.ppf(p), dtype=float)


def _miss_message(kind: str, tolerance: float, p: np.ndarray, x: np.ndarray, got: Any) -> str:
    listed = ", ".join(
        f"p{100 * a:g}: wanted {b:g}, got {c:.6g}" for a, b, c in zip(p, x, got, strict=True)
    )
    return (
        f"{kind} cannot match the points within tolerance {tolerance:g} of their spread; "
        f"closest fit: {listed}"
    )


def _fit_percentiles_metalog(
    p: np.ndarray, x: np.ndarray, lower: float | None, upper: float | None, tolerance: float
) -> Metalog:
    if p.size < Metalog.MIN_TERMS:
        raise ValueError(f"metalog needs at least {Metalog.MIN_TERMS} points, got {p.size}")
    if lower is not None and upper is not None and not lower < upper:
        raise ValueError(f"metalog needs lower < upper, got lower={lower:g}, upper={upper:g}")
    if (lower is not None and not x[0] > lower) or (upper is not None and not x[-1] < upper):
        bounds = ", ".join(
            f"{name}={value:g}" for name, value in (("lower", lower), ("upper", upper))
            if value is not None
        )  # fmt: skip
        raise ValueError(f"metalog needs every value strictly inside its bounds ({bounds})")
    terms = min(p.size, Metalog.MAX_TERMS)
    try:
        dist = _metalog_least_squares(p, x, terms, lower, upper)
    except ValueError as exc:
        raise ValueError(
            f"the {terms} term metalog through these points is infeasible: {exc}. "
            "Revisit the estimates or give fewer points"
        ) from None
    achieved = np.asarray(dist.ppf(p), dtype=float)
    if not np.all(np.abs(achieved - x) / float(x[-1] - x[0]) <= tolerance):
        raise ValueError(
            f"the {terms} term least squares fit misses a point: "
            + _miss_message("metalog", tolerance, p, x, achieved)
        )
    return dist


def fit_percentiles(
    points: Mapping[float, float],
    type: str,  # noqa: A002 - matches the dict form key
    low: float | None = None,
    high: float | None = None,
    tolerance: float = 0.01,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> Distribution:
    """Distribution of ``type`` whose percentiles match ``points``.

    Parameters
    ----------
    points:
        Percentile (strictly between 0 and 100) to value, for example
        ``{10: 80, 50: 100, 90: 150}``. Values must increase with the percentile, and there
        must be at least as many points as the family has free parameters (2, or 3 for
        ``triangular`` and ``pert``; 2 for ``metalog``).
    type:
        ``normal``, ``lognormal``, ``triangular``, ``pert`` (``shape`` 4), ``gamma``,
        ``weibull``, ``beta`` or ``metalog``.
    low, high:
        The fixed bounds of ``beta``; required for ``beta`` and not accepted otherwise.
    tolerance:
        Largest allowed miss at any point, as a fraction of the spread of the values. With more
        points than parameters the fit is a least squares compromise; if it misses by more,
        ``ValueError`` states the percentiles the best fit achieves.
    lower, upper:
        Optional bounds of ``metalog`` (not accepted otherwise): none gives the unbounded
        metalog, ``lower`` the log metalog, both the logit metalog.

    The parameters are found by least squares on the quantiles: the squared differences
    between the distribution's quantiles at the given percentiles and the given values. For
    ``metalog`` this is linear least squares with one term per point (at most 5), so up to 5
    points are matched exactly; ``ValueError`` says so if the result is infeasible (its
    quantile function is not strictly increasing).
    """
    if type not in PERCENTILE_TYPES:
        raise ValueError(f"type must be one of {PERCENTILE_TYPES}, got {type!r}")
    if type != "metalog" and (lower is not None or upper is not None):
        raise ValueError(f"'lower' and 'upper' apply to metalog only, not to {type!r}")
    if type == "metalog":
        if low is not None or high is not None:
            raise ValueError("metalog takes 'lower' and 'upper' as bounds, not 'low' and 'high'")
        if not tolerance > 0:
            raise ValueError(f"tolerance must be > 0, got {tolerance!r}")
        p, x = _check_points(points)
        lo = None if lower is None else float(lower)
        hi = None if upper is None else float(upper)
        return _fit_percentiles_metalog(p, x, lo, hi, tolerance)
    if type == "beta":
        if low is None or high is None:
            raise ValueError("beta needs both 'low' and 'high'")
        low, high = float(low), float(high)
        if not low < high:
            raise ValueError(f"beta needs low < high, got low={low:g}, high={high:g}")
    elif low is not None or high is not None:
        raise ValueError(f"'low' and 'high' apply to beta only, not to {type!r}")
    p, x = _check_points(points)
    needed = _FREE_PARAMETERS[type]
    if p.size < needed:
        raise ValueError(
            f"{type} has {needed} free parameters and needs at least {needed} points, got {p.size}"
        )
    if not tolerance > 0:
        raise ValueError(f"tolerance must be > 0, got {tolerance!r}")

    dist, achieved = _closest(type, p, x, low, high)
    miss = np.abs(achieved - x) / float(x[-1] - x[0])
    if dist is None or not np.all(miss <= tolerance):
        raise ValueError(
            _miss_message(type, tolerance, p, x, achieved)
            + f". If the points are more skewed than {type} can be, try type 'metalog', "
            "which matches up to 5 percentiles exactly"
        )
    return dist


# ---------------------------------------------------------------------------
# Candidates from percentile estimates
# ---------------------------------------------------------------------------

# families that are 0 at most below and unbounded above
_POSITIVE_FAMILIES = ("lognormal", "gamma", "weibull")
NOT_OFFERED_KINDS = ("points", "limits", "no_match", "infeasible")
# the largest miss, as a fraction of the spread of the values, of a close match: a family that
# misses by more than the match tolerance but no more than this is offered as a close match
CLOSE_TOLERANCE = 0.05


@dataclass(frozen=True)
class Candidate:
    """One family tried by :func:`candidates_from_percentiles`.

    A match, or a close match, has its ``distribution``, the ``achieved`` values at the
    requested percentiles and ``miss``, the largest miss as a fraction of the spread of the
    values. A family not offered
    has ``distribution`` ``None``, a ``kind`` (``points``: too few points; ``limits``: it
    cannot respect the limits; ``no_match``: its closest fit misses by more than the
    close tolerance; ``infeasible``: no valid distribution of it goes through the points) and
    a ``reason`` in words; a ``no_match`` also has the ``achieved`` values and ``miss`` of the
    closest fit.
    """

    family: str
    parameters: int
    distribution: Distribution | None = None
    achieved: tuple[float, ...] | None = None
    miss: float | None = None
    kind: str | None = None
    reason: str | None = None

    @property
    def matches(self) -> bool:
        return self.distribution is not None


@dataclass(frozen=True)
class Candidates:
    """The result of :func:`candidates_from_percentiles`: the requested ``percentiles`` and
    ``values``, the ``limits``, the ``matches`` in order of preference, the ``close`` matches
    (missing by more than ``tolerance`` but at most ``close_tolerance`` of the spread) in the
    same order and the families ``not_offered`` with their reasons."""

    percentiles: tuple[float, ...]
    values: tuple[float, ...]
    lower: float | None
    upper: float | None
    tolerance: float
    matches: list[Candidate]
    not_offered: list[Candidate]
    close: list[Candidate] = field(default_factory=list)
    close_tolerance: float = CLOSE_TOLERANCE

    @property
    def best(self) -> Distribution | None:
        """The first match, or ``None`` when no family matches."""
        return self.matches[0].distribution if self.matches else None


def _check_estimates(
    points: Mapping[Any, Any] | Sequence[Any], lower: Any, upper: Any
) -> tuple[np.ndarray, np.ndarray, float | None, float | None]:
    """The percentiles (as fractions) and values of the estimates, and the limits, checked."""
    if isinstance(points, Mapping):
        pairs = list(points.items())
    elif isinstance(points, Sequence) and not isinstance(points, str):
        pairs = []
        for item in points:
            if not isinstance(item, Sequence) or isinstance(item, str) or len(item) != 2:
                raise ValueError(f"each point must be a pair of percentile and value, got {item!r}")
            pairs.append((item[0], item[1]))
    else:
        raise ValueError("points must map percentiles to values")
    try:
        keyed = [(float(k), v) for k, v in pairs]
    except (TypeError, ValueError):
        raise ValueError(f"percentiles must be numbers, got {[k for k, _ in pairs]!r}") from None
    seen = [k for k, _ in keyed]
    twice = sorted({k for k in seen if seen.count(k) > 1})
    if twice:
        raise ValueError(f"percentile {twice[0]:g} is given more than once")
    if len(keyed) < 2:
        raise ValueError(f"give at least 2 points (3 for triangular and pert), got {len(keyed)}")
    p, x = _check_points(dict(keyed))
    limits: list[float | None] = []
    for name, value in (("lower", lower), ("upper", upper)):
        if value is None:
            limits.append(None)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be a number, got {value!r}") from None
        if not math.isfinite(number):
            raise ValueError(f"{name} must be finite, got {value!r}")
        limits.append(number)
    lo, hi = limits
    if lo is not None and not lo < x[0]:
        raise ValueError(
            f"lower must be below every value: lower is {lo:g}, the smallest value {x[0]:g}"
        )
    if hi is not None and not hi > x[-1]:
        raise ValueError(
            f"upper must be above every value: upper is {hi:g}, the largest value {x[-1]:g}"
        )
    return p, x, lo, hi


def _limits_text(lower: float | None, upper: float | None) -> str:
    parts = [f"{n} {v:g}" for n, v in (("lower", lower), ("upper", upper)) if v is not None]
    return " and ".join(parts)


def _incompatible(
    family: str, x: np.ndarray, lower: float | None, upper: float | None
) -> str | None:
    """Why ``family`` cannot be offered for these values and limits before fitting it."""
    if family == "normal" and (lower is not None or upper is not None):
        return f"normal is unbounded, so it cannot respect the limit ({_limits_text(lower, upper)})"
    if family in _POSITIVE_FAMILIES:
        if not x[0] > 0:
            return f"{family} takes positive values only, and the smallest value is {x[0]:g}"
        if upper is not None:
            return f"{family} is unbounded above, so it cannot respect upper {upper:g}"
        if lower is not None and lower > 0:
            return f"{family} goes down to 0, below lower {lower:g}"
    if family == "beta" and (lower is None or upper is None):
        return "beta needs both limits, which are its fixed range"
    return None


def _outside(dist: Distribution, lower: float | None, upper: float | None) -> str | None:
    """Why a fitted distribution with a finite range breaks the limits, if it does."""
    lo, hi = dist.support()
    if lower is not None and lo < lower:
        return f"its fitted range starts at {lo:.6g}, below lower {lower:g}"
    if upper is not None and hi > upper:
        return f"its fitted range ends at {hi:.6g}, above upper {upper:g}"
    return None


def _order(candidate: Candidate) -> tuple[int, int, float]:
    return (candidate.family == "metalog", candidate.parameters, candidate.miss or 0.0)


def candidates_from_percentiles(
    points: Mapping[float, float] | Sequence[tuple[float, float]],
    lower: float | None = None,
    upper: float | None = None,
    tolerance: float = 0.01,
) -> Candidates:
    """Every family of :func:`fit_percentiles` that matches the percentile estimates
    ``points``, within the optional hard limits ``lower`` and ``upper``.

    Each family of :data:`PERCENTILE_TYPES` is tried: those that take positive values only
    (``lognormal``, ``gamma``, ``weibull``) when the values are positive, ``beta`` when both
    limits are given (as its fixed range), ``metalog`` always (its bounded forms with the
    limits). ``normal`` is unbounded and is not offered with a limit; the positive families
    are not offered with ``upper`` or with ``lower`` above 0; ``triangular`` and ``pert`` are
    offered when their fitted range is within the limits.

    The matches are ordered: classic families before ``metalog``, fewer parameters first,
    then the smaller miss. A family is a match when its least squares fit misses no point by
    more than ``tolerance`` times the spread of the values, as for :func:`fit_percentiles`.
    A family whose largest miss is above ``tolerance`` but at most :data:`CLOSE_TOLERANCE`
    (5 %) of the spread is a close match, in ``close``, in the same order, with the values it
    achieves; a close match must respect the limits as a match does.

    ``points`` maps percentiles (strictly between 0 and 100) to values that increase with the
    percentile, or is a sequence of such pairs; at least 2 points, and 3 for ``triangular``
    and ``pert``. The limits must lie outside the range of the values. Invalid input raises
    ``ValueError``.
    """
    if not tolerance > 0:
        raise ValueError(f"tolerance must be > 0, got {tolerance!r}")
    p, x, lower, upper = _check_estimates(points, lower, upper)
    span = float(x[-1] - x[0])
    matches: list[Candidate] = []
    close: list[Candidate] = []
    not_offered: list[Candidate] = []
    for family in PERCENTILE_TYPES:
        needed = Metalog.MIN_TERMS if family == "metalog" else _FREE_PARAMETERS[family]
        terms = min(p.size, Metalog.MAX_TERMS) if family == "metalog" else needed
        base = {"family": family, "parameters": terms}
        if p.size < needed:
            reason = f"{family} needs at least {needed} points, got {p.size}"
            not_offered.append(Candidate(**base, kind="points", reason=reason))
            continue
        problem = _incompatible(family, x, lower, upper)
        if problem is not None:
            not_offered.append(Candidate(**base, kind="limits", reason=problem))
            continue
        dist: Distribution | None
        if family == "metalog":
            try:
                dist = _metalog_least_squares(p, x, terms, lower, upper)
            except ValueError as exc:
                reason = f"the {terms} term metalog through these points is infeasible: {exc}"
                not_offered.append(Candidate(**base, kind="infeasible", reason=reason))
                continue
            achieved = np.asarray(dist.ppf(p), dtype=float)
        else:
            low, high = (lower, upper) if family == "beta" else (None, None)
            dist, achieved = _closest(family, p, x, low, high)
        if dist is None or not np.all(np.isfinite(achieved)):
            reason = f"no {family} distribution goes through these points"
            not_offered.append(Candidate(**base, kind="infeasible", reason=reason))
            continue
        miss = float(np.max(np.abs(achieved - x)) / span)
        values = tuple(float(a) for a in achieved)
        if not miss <= max(tolerance, CLOSE_TOLERANCE):
            listed = ", ".join(
                f"p{100 * a:g} wanted {b:g}, got {c:.6g}"
                for a, b, c in zip(p, x, achieved, strict=True)
            )
            reason = (
                f"the closest {family} misses by {miss:.1%} of the spread, more than "
                f"{max(tolerance, CLOSE_TOLERANCE):.0%}: {listed}"
            )
            not_offered.append(
                Candidate(**base, achieved=values, miss=miss, kind="no_match", reason=reason)
            )
            continue
        outside = _outside(dist, lower, upper)
        if outside is not None:
            reason = f"{family} matches the points, but {outside}"
            not_offered.append(Candidate(**base, kind="limits", reason=reason))
            continue
        found = Candidate(**base, distribution=dist, achieved=values, miss=miss)
        (matches if miss <= tolerance else close).append(found)
    matches.sort(key=_order)
    close.sort(key=_order)
    return Candidates(
        percentiles=tuple(float(100 * a) for a in p),
        values=tuple(float(b) for b in x),
        lower=lower,
        upper=upper,
        tolerance=float(tolerance),
        matches=matches,
        not_offered=not_offered,
        close=close,
        close_tolerance=float(max(tolerance, CLOSE_TOLERANCE)),
    )
