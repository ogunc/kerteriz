"""Probability distributions for uncertain inputs.

Each distribution wraps a frozen ``scipy.stats`` distribution and exposes a small, uniform
interface: ``ppf``, ``cdf``, ``mean``, ``std`` and ``to_dict``. ``from_dict`` rebuilds any
distribution from its dict form, so models can be stored as plain text.

Continuous distributions accept optional ``lower`` and ``upper`` truncation bounds. Truncation
is applied through the cdf range, so ``ppf`` of a truncated distribution stays exact.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import numpy as np
from scipy import integrate, stats
from scipy.special import expit as special_expit

__all__ = [
    "Bernoulli",
    "Beta",
    "Binomial",
    "ContinuousDistribution",
    "Discrete",
    "DiscreteDistribution",
    "Distribution",
    "Empirical",
    "Exponential",
    "Gamma",
    "LogNormal",
    "Metalog",
    "NegativeBinomial",
    "Normal",
    "PERT",
    "Poisson",
    "Triangular",
    "Uniform",
    "Weibull",
    "distribution_types",
    "from_dict",
]

_REGISTRY: dict[str, type[Distribution]] = {}


# ---------------------------------------------------------------------------
# Parameter checks
# ---------------------------------------------------------------------------


def _finite(name: str, value: Any) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {value!r}") from None
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return x


def _positive(name: str, value: Any) -> float:
    x = _finite(name, value)
    if x <= 0:
        raise ValueError(f"{name} must be > 0, got {x}")
    return x


def _probability(name: str, value: Any) -> float:
    x = _finite(name, value)
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {x}")
    return x


def _ordered(low: float, high: float, low_name: str = "low", high_name: str = "high") -> None:
    if low >= high:
        raise ValueError(
            f"{low_name} must be < {high_name}, got {low_name}={low}, {high_name}={high}"
        )


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


class Distribution:
    """Base class for all distributions.

    Subclasses set ``type_name`` and build ``self._dist`` (a frozen scipy distribution) and
    ``self._params`` (the constructor parameters, in dict form order).
    """

    type_name: ClassVar[str] = ""
    discrete: ClassVar[bool] = False

    _dist: Any
    _params: dict[str, Any]

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if cls.type_name:
            _REGISTRY[cls.type_name] = cls

    @property
    def params(self) -> dict[str, Any]:
        """Constructor parameters, as stored in the dict form (without ``type``)."""
        return dict(self._params)

    def ppf(self, u: Any) -> Any:
        """Inverse cdf (quantile function). Vectorized over ``u`` in [0, 1]."""
        return self._dist.ppf(u)

    def cdf(self, x: Any) -> Any:
        """Cumulative distribution function. Vectorized over ``x``."""
        return self._dist.cdf(x)

    def mean(self) -> float:
        return float(self._dist.mean())

    def std(self) -> float:
        return float(self._dist.std())

    def to_dict(self) -> dict[str, Any]:
        """Plain dict form: ``{"type": ..., **params}``. JSON and YAML friendly."""
        return {"type": self.type_name, **self.params}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Distribution):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.params.items())
        return f"{type(self).__name__}({args})"


class ContinuousDistribution(Distribution):
    """Continuous distribution with optional truncation to ``[lower, upper]``."""

    def _setup(
        self,
        dist: Any,
        params: dict[str, Any],
        lower: float | None,
        upper: float | None,
    ) -> None:
        self._dist = dist
        self._params = dict(params)
        self.lower = None if lower is None else _finite("lower", lower)
        self.upper = None if upper is None else _finite("upper", upper)
        if self.lower is not None and self.upper is not None:
            _ordered(self.lower, self.upper, "lower", "upper")
        self._f_lo = 0.0 if self.lower is None else float(dist.cdf(self.lower))
        self._f_hi = 1.0 if self.upper is None else float(dist.cdf(self.upper))
        if self.truncated and not self._f_hi > self._f_lo:
            raise ValueError(
                f"truncation bounds lower={self.lower}, upper={self.upper} "
                "leave no probability mass"
            )
        if self.lower is not None:
            self._params["lower"] = self.lower
        if self.upper is not None:
            self._params["upper"] = self.upper

    @property
    def truncated(self) -> bool:
        return self.lower is not None or self.upper is not None

    def ppf(self, u: Any) -> Any:
        if not self.truncated:
            return self._dist.ppf(u)
        u = np.asarray(u, dtype=float)
        x = self._dist.ppf(self._f_lo + u * (self._f_hi - self._f_lo))
        # Guard against rounding pushing a value just outside the bounds.
        lo = -np.inf if self.lower is None else self.lower
        hi = np.inf if self.upper is None else self.upper
        return np.clip(x, lo, hi)

    def cdf(self, x: Any) -> Any:
        if not self.truncated:
            return self._dist.cdf(x)
        f = (self._dist.cdf(x) - self._f_lo) / (self._f_hi - self._f_lo)
        return np.clip(f, 0.0, 1.0)

    def _expect(self, fn: Callable[[Any], Any]) -> float:
        return float(self._dist.expect(fn, lb=self.lower, ub=self.upper, conditional=True))

    def mean(self) -> float:
        if not self.truncated:
            return float(self._dist.mean())
        return self._expect(lambda x: x)

    def std(self) -> float:
        if not self.truncated:
            return float(self._dist.std())
        m = self.mean()
        return math.sqrt(max(self._expect(lambda x: (x - m) ** 2), 0.0))


class DiscreteDistribution(Distribution):
    """Discrete distribution built on a frozen scipy discrete distribution."""

    discrete = True

    def ppf(self, u: Any) -> Any:
        # scipy returns support_min - 1 at u = 0; clamp to the support.
        return np.maximum(self._dist.ppf(u), self._dist.support()[0])


# ---------------------------------------------------------------------------
# Continuous distributions
# ---------------------------------------------------------------------------


class Normal(ContinuousDistribution):
    type_name = "normal"

    def __init__(
        self, mean: float, std: float, *, lower: float | None = None, upper: float | None = None
    ) -> None:
        mean = _finite("mean", mean)
        std = _positive("std", std)
        self._setup(stats.norm(loc=mean, scale=std), {"mean": mean, "std": std}, lower, upper)


class LogNormal(ContinuousDistribution):
    """Log-normal: ``log(X)`` is normal with mean ``mu`` and std ``sigma``."""

    type_name = "lognormal"

    def __init__(
        self, mu: float, sigma: float, *, lower: float | None = None, upper: float | None = None
    ) -> None:
        mu = _finite("mu", mu)
        sigma = _positive("sigma", sigma)
        self._setup(
            stats.lognorm(s=sigma, scale=math.exp(mu)),
            {"mu": mu, "sigma": sigma},
            lower,
            upper,
        )

    @classmethod
    def from_mean_std(
        cls, mean: float, std: float, *, lower: float | None = None, upper: float | None = None
    ) -> LogNormal:
        """Build from the mean and std of ``X`` itself (not of ``log(X)``)."""
        mean = _positive("mean", mean)
        std = _positive("std", std)
        sigma2 = math.log1p((std / mean) ** 2)
        return cls(math.log(mean) - sigma2 / 2, math.sqrt(sigma2), lower=lower, upper=upper)


class Uniform(ContinuousDistribution):
    type_name = "uniform"

    def __init__(
        self, low: float, high: float, *, lower: float | None = None, upper: float | None = None
    ) -> None:
        low = _finite("low", low)
        high = _finite("high", high)
        _ordered(low, high)
        self._setup(
            stats.uniform(loc=low, scale=high - low), {"low": low, "high": high}, lower, upper
        )


def _check_three_point(low: Any, mode: Any, high: Any) -> tuple[float, float, float]:
    low = _finite("low", low)
    mode = _finite("mode", mode)
    high = _finite("high", high)
    _ordered(low, high)
    if not low <= mode <= high:
        raise ValueError(f"mode must be in [low, high], got low={low}, mode={mode}, high={high}")
    return low, mode, high


class Triangular(ContinuousDistribution):
    type_name = "triangular"

    def __init__(
        self,
        low: float,
        mode: float,
        high: float,
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        low, mode, high = _check_three_point(low, mode, high)
        width = high - low
        self._setup(
            stats.triang(c=(mode - low) / width, loc=low, scale=width),
            {"low": low, "mode": mode, "high": high},
            lower,
            upper,
        )


class PERT(ContinuousDistribution):
    """PERT distribution: a scaled beta on ``[low, high]`` peaking at ``mode``.

    With the default ``shape=4`` the mean is ``(low + 4*mode + high) / 6``.
    """

    type_name = "pert"

    def __init__(
        self,
        low: float,
        mode: float,
        high: float,
        shape: float = 4.0,
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        low, mode, high = _check_three_point(low, mode, high)
        shape = _positive("shape", shape)
        width = high - low
        a = 1.0 + shape * (mode - low) / width
        b = 1.0 + shape * (high - mode) / width
        self._setup(
            stats.beta(a, b, loc=low, scale=width),
            {"low": low, "mode": mode, "high": high, "shape": shape},
            lower,
            upper,
        )


class Beta(ContinuousDistribution):
    """Beta distribution with shape ``a``, ``b``, scaled to ``[low, high]``."""

    type_name = "beta"

    def __init__(
        self,
        a: float,
        b: float,
        low: float = 0.0,
        high: float = 1.0,
        *,
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        a = _positive("a", a)
        b = _positive("b", b)
        low = _finite("low", low)
        high = _finite("high", high)
        _ordered(low, high)
        self._setup(
            stats.beta(a, b, loc=low, scale=high - low),
            {"a": a, "b": b, "low": low, "high": high},
            lower,
            upper,
        )


class Gamma(ContinuousDistribution):
    type_name = "gamma"

    def __init__(
        self, shape: float, scale: float, *, lower: float | None = None, upper: float | None = None
    ) -> None:
        shape = _positive("shape", shape)
        scale = _positive("scale", scale)
        self._setup(
            stats.gamma(a=shape, scale=scale), {"shape": shape, "scale": scale}, lower, upper
        )


class Exponential(ContinuousDistribution):
    type_name = "exponential"

    def __init__(
        self, mean: float, *, lower: float | None = None, upper: float | None = None
    ) -> None:
        mean = _positive("mean", mean)
        self._setup(stats.expon(scale=mean), {"mean": mean}, lower, upper)


class Weibull(ContinuousDistribution):
    type_name = "weibull"

    def __init__(
        self, shape: float, scale: float, *, lower: float | None = None, upper: float | None = None
    ) -> None:
        shape = _positive("shape", shape)
        scale = _positive("scale", scale)
        self._setup(
            stats.weibull_min(c=shape, scale=scale), {"shape": shape, "scale": scale}, lower, upper
        )


class Metalog(Distribution):
    """Metalog distribution: a quantile function with 2 to 5 ``coefficients``.

    With ``y`` in (0, 1) and ``L = ln(y / (1 - y))`` the metalog function is::

        M(y) = a1 + a2*L + a3*(y - 0.5)*L + a4*(y - 0.5) + a5*(y - 0.5)**2

    using as many terms as there are coefficients. The quantile function ``ppf(y)`` is

    - ``M(y)`` without bounds (unbounded),
    - ``lower + exp(M(y))`` with ``lower`` only (log metalog),
    - ``upper - exp(-M(y))`` with ``upper`` only,
    - ``(lower + upper*exp(M(y))) / (1 + exp(M(y)))`` with both (logit metalog).

    ``lower`` and ``upper`` are the bounds of the distribution itself; truncation is not
    supported for this type. Coefficients whose quantile function is not strictly increasing
    are rejected. ``cdf`` inverts ``ppf`` numerically; ``mean`` and ``std`` are integrals over
    the probability axis and are ``inf`` when a tail is too heavy for them to exist.
    """

    type_name = "metalog"
    MIN_TERMS: ClassVar[int] = 2
    MAX_TERMS: ClassVar[int] = 5
    # Logit grid for the feasibility check and range of the numerical inversion:
    # |L| <= 60 covers probabilities from about 1e-26 to 1 - 1e-26.
    _L_MAX: ClassVar[float] = 60.0
    _GRID: ClassVar[np.ndarray] = np.linspace(-60.0, 60.0, 12001)

    def __init__(
        self,
        coefficients: Sequence[float],
        lower: float | None = None,
        upper: float | None = None,
    ) -> None:
        if isinstance(coefficients, (str, bytes)) or not isinstance(coefficients, Sequence):
            raise ValueError(f"coefficients must be a list of numbers, got {coefficients!r}")
        a = [_finite("coefficients", c) for c in coefficients]
        if not self.MIN_TERMS <= len(a) <= self.MAX_TERMS:
            raise ValueError(
                f"metalog needs {self.MIN_TERMS} to {self.MAX_TERMS} coefficients, got {len(a)}"
            )
        self.lower = None if lower is None else _finite("lower", lower)
        self.upper = None if upper is None else _finite("upper", upper)
        if self.lower is not None and self.upper is not None:
            _ordered(self.lower, self.upper, "lower", "upper")
        self._a = np.zeros(self.MAX_TERMS)
        self._a[: len(a)] = a
        slope = self._slope(self._GRID)
        if not np.all(slope > 0):
            bad = self._GRID[slope <= 0]
            where = float(special_expit(bad[int(np.argmin(np.abs(bad)))]))  # closest to median
            raise ValueError(
                f"infeasible metalog coefficients {a}: the quantile function is not strictly "
                f"increasing (for example near probability {where:.4g})"
            )
        self._params: dict[str, Any] = {"coefficients": a}
        if self.lower is not None:
            self._params["lower"] = self.lower
        if self.upper is not None:
            self._params["upper"] = self.upper

    @property
    def coefficients(self) -> list[float]:
        return list(self._params["coefficients"])

    @property
    def terms(self) -> int:
        return len(self._params["coefficients"])

    @property
    def truncated(self) -> bool:
        return False

    # -- metalog function in logit space -------------------------------------------------

    def _m(self, L: np.ndarray) -> np.ndarray:
        """``M`` as a function of the logit ``L`` (precise in both tails)."""
        a1, a2, a3, a4, a5 = self._a
        c = 0.5 * np.tanh(L / 2)  # y - 0.5
        return a1 + a2 * L + a3 * c * L + a4 * c + a5 * c * c

    def _slope(self, L: np.ndarray) -> np.ndarray:
        """``dM/dL``; the quantile function is increasing where this is > 0."""
        _, a2, a3, a4, a5 = self._a
        c = 0.5 * np.tanh(L / 2)
        w = 0.25 - c * c  # y (1 - y)
        return a2 + a3 * (c + L * w) + a4 * w + 2 * a5 * c * w

    def _from_m(self, m: np.ndarray) -> np.ndarray:
        lo, hi = self.lower, self.upper
        with np.errstate(over="ignore"):
            if lo is None and hi is None:
                return m
            if hi is None:
                return lo + np.exp(m)
            if lo is None:
                return hi - np.exp(-m)
            return lo + (hi - lo) * special_expit(m)

    def _to_m(self, x: np.ndarray) -> np.ndarray:
        lo, hi = self.lower, self.upper
        with np.errstate(divide="ignore", invalid="ignore"):
            if lo is None and hi is None:
                return x
            if hi is None:
                return np.log(x - lo)
            if lo is None:
                return -np.log(hi - x)
            return np.log(x - lo) - np.log(hi - x)

    # -- interface -----------------------------------------------------------------------

    def ppf(self, u: Any) -> Any:
        y = np.asarray(u, dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            L = np.log(y) - np.log1p(-y)
            x = self._from_m(self._m(L))  # y = 0 and y = 1 are set below
        bottom = -np.inf if self.lower is None else self.lower
        top = np.inf if self.upper is None else self.upper
        x = np.where(y <= 0, bottom, np.where(y >= 1, top, x))
        x = np.where((y < 0) | (y > 1) | np.isnan(y), np.nan, x)
        return x[()] if x.ndim == 0 else x

    def _logit_of(self, x: np.ndarray) -> np.ndarray:
        """The logit ``L`` with ``ppf(expit(L)) == x``, by bisection (vectorized)."""
        target = self._to_m(x)
        lo = np.full(x.shape, -self._L_MAX)
        hi = np.full(x.shape, self._L_MAX)
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            below = self._m(mid) < target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def cdf(self, x: Any) -> Any:
        x = np.asarray(x, dtype=float)
        f = special_expit(self._logit_of(x))
        if self.lower is not None:
            f = np.where(x <= self.lower, 0.0, f)
        if self.upper is not None:
            f = np.where(x >= self.upper, 1.0, f)
        f = np.where(np.isnan(x), np.nan, f)
        return f[()] if f.ndim == 0 else f

    def logpdf(self, x: Any) -> Any:
        """Log density: ``-log(dppf/dy)`` at ``y = cdf(x)``."""
        x = np.asarray(x, dtype=float)
        L = self._logit_of(x)
        # log dM/dy = log dM/dL - log(y (1 - y)), with log(y (1 - y)) computed stably
        log_w = -np.abs(L) - 2 * np.log1p(np.exp(-np.abs(L)))
        with np.errstate(divide="ignore", invalid="ignore"):
            log_dm = np.log(self._slope(L)) - log_w
            m = self._m(L)
            lo, hi = self.lower, self.upper
            if lo is None and hi is None:
                log_dq = log_dm
            elif hi is None:
                log_dq = m + log_dm
            elif lo is None:
                log_dq = -m + log_dm
            else:
                s = special_expit(m)
                log_dq = math.log(hi - lo) + np.log(s) + np.log1p(-s) + log_dm
        out = -log_dq
        outside = np.zeros(x.shape, dtype=bool)
        if self.lower is not None:
            outside |= x <= self.lower
        if self.upper is not None:
            outside |= x >= self.upper
        out = np.where(outside, -np.inf, out)
        return out[()] if out.ndim == 0 else out

    def pdf(self, x: Any) -> Any:
        return np.exp(self.logpdf(x))

    def _moment_exists(self, power: int) -> bool:
        """Whether ``E[|X|**power]`` is finite. Only an exponential tail (log metalog upper
        tail, upper-only metalog lower tail) can be too heavy: ``exp(s*L)`` with tail slope
        ``s`` of ``M`` has a ``power``-th moment only when ``power * s < 1``."""
        _, a2, a3, _, _ = self._a
        if self.lower is not None and self.upper is None:
            return power * (a2 + a3 / 2) < 1
        if self.upper is not None and self.lower is None:
            return power * (a2 - a3 / 2) < 1
        return True

    def _integrate(self, fn: Callable[[np.ndarray], np.ndarray]) -> float:
        """``integral of fn(ppf(y)) dy`` over (0, 1), as an integral over the logit
        ``L`` with ``dy = y (1 - y) dL``, which has no singularities at the ends."""

        def integrand(L: float) -> float:
            with np.errstate(over="ignore", invalid="ignore"):
                x = self._from_m(self._m(np.float64(L)))
                value = float(fn(x)) * math.exp(-abs(L) - 2 * math.log1p(math.exp(-abs(L))))
            # Far out in a tail whose moment exists the true integrand is ~0, while x itself
            # may overflow.
            return value if math.isfinite(value) else 0.0

        total = 0.0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", integrate.IntegrationWarning)
            for a, b in ((-np.inf, -5.0), (-5.0, 5.0), (5.0, np.inf)):
                value, _ = integrate.quad(integrand, a, b, limit=200, epsabs=0.0, epsrel=1e-10)
                total += value
        return float(total)

    def mean(self) -> float:
        if not self._moment_exists(1):
            return math.inf if self.lower is not None else -math.inf
        return self._integrate(lambda x: x)

    def std(self) -> float:
        if not self._moment_exists(2):
            return math.inf
        m = self.mean()
        return math.sqrt(max(self._integrate(lambda x: (x - m) ** 2), 0.0))


# ---------------------------------------------------------------------------
# Discrete distributions
# ---------------------------------------------------------------------------


class Discrete(DiscreteDistribution):
    """Finite set of ``values`` with matching ``probabilities`` (summing to 1)."""

    type_name = "discrete"

    def __init__(self, values: Sequence[float], probabilities: Sequence[float]) -> None:
        vals = [_finite("values", v) for v in values]
        probs = [_finite("probabilities", p) for p in probabilities]
        if not vals:
            raise ValueError("values must not be empty")
        if len(vals) != len(probs):
            raise ValueError(
                f"values and probabilities must have the same length, "
                f"got {len(vals)} and {len(probs)}"
            )
        if len(set(vals)) != len(vals):
            raise ValueError("values must be unique")
        if any(p < 0 for p in probs):
            raise ValueError("probabilities must be >= 0")
        total = math.fsum(probs)
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"probabilities must sum to 1, got {total}")

        order = np.argsort(vals)
        self._values = np.asarray(vals, dtype=float)[order]
        p = np.asarray(probs, dtype=float)[order]
        # scipy works on integer support, so index the sorted values 0..k-1.
        self._dist = stats.rv_discrete(values=(np.arange(len(vals)), p / p.sum()))
        self._params = {"values": vals, "probabilities": probs}

    def ppf(self, u: Any) -> Any:
        idx = np.clip(self._dist.ppf(u), 0, len(self._values) - 1)
        out = self._values[np.nan_to_num(idx, nan=0).astype(int)]
        result = np.where(np.isnan(idx), np.nan, out)
        return result[()] if result.ndim == 0 else result

    def cdf(self, x: Any) -> Any:
        idx = np.searchsorted(self._values, x, side="right") - 1
        return self._dist.cdf(idx)

    def mean(self) -> float:
        return float(np.dot(self._dist.pk, self._values))

    def std(self) -> float:
        m = self.mean()
        var = np.dot(self._dist.pk, (self._values - m) ** 2)
        return math.sqrt(max(float(var), 0.0))


class Empirical(Distribution):
    """Distribution of observed data: each value carries probability ``1 / len(values)``.

    ``ppf`` is the empirical quantile (inverse of the empirical cdf), so samples are always
    observed values. ``mean`` and ``std`` are the data mean and population std.
    """

    type_name = "empirical"
    discrete = True

    def __init__(self, values: Sequence[float]) -> None:
        try:
            arr = np.asarray(values, dtype=float).ravel()
        except (TypeError, ValueError):
            raise ValueError("values must be numbers") from None
        if arr.size == 0:
            raise ValueError("values must not be empty")
        bad = ~np.isfinite(arr)
        if bad.any():
            first = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"values must be finite; found {int(bad.sum())} non-finite value(s), "
                f"first at position {first}: {arr[first]}"
            )
        self._data = arr
        self._sorted = np.sort(arr)
        self._params = {"values": arr.tolist()}

    @property
    def values(self) -> np.ndarray:
        return self._data.copy()

    def ppf(self, u: Any) -> Any:
        return np.quantile(self._sorted, u, method="inverted_cdf")

    def cdf(self, x: Any) -> Any:
        f = np.searchsorted(self._sorted, x, side="right") / self._sorted.size
        return f[()] if np.ndim(f) == 0 else f

    def mean(self) -> float:
        return float(np.mean(self._data))

    def std(self) -> float:
        return float(np.std(self._data))

    def __repr__(self) -> str:
        return f"Empirical(n={self._data.size}, mean={self.mean():.6g}, std={self.std():.6g})"


class Bernoulli(DiscreteDistribution):
    type_name = "bernoulli"

    def __init__(self, p: float) -> None:
        p = _probability("p", p)
        self._dist = stats.bernoulli(p)
        self._params = {"p": p}


class Binomial(DiscreteDistribution):
    type_name = "binomial"

    def __init__(self, n: int, p: float) -> None:
        n_f = _finite("n", n)
        if n_f < 0 or n_f != int(n_f):
            raise ValueError(f"n must be a non-negative integer, got {n!r}")
        p = _probability("p", p)
        self._dist = stats.binom(int(n_f), p)
        self._params = {"n": int(n_f), "p": p}


class Poisson(DiscreteDistribution):
    type_name = "poisson"

    def __init__(self, rate: float) -> None:
        rate = _positive("rate", rate)
        self._dist = stats.poisson(rate)
        self._params = {"rate": rate}


class NegativeBinomial(DiscreteDistribution):
    """Counts with more spread than a Poisson: ``variance = mean + mean**2 / dispersion``.

    A small ``dispersion`` means strong overdispersion; as ``dispersion`` grows the
    distribution approaches a Poisson with the same mean.
    """

    type_name = "negative_binomial"

    def __init__(self, mean: float, dispersion: float) -> None:
        mean = _positive("mean", mean)
        dispersion = _positive("dispersion", dispersion)
        # scipy: n successes with success probability p; mean n(1-p)/p, var n(1-p)/p**2
        self._dist = stats.nbinom(dispersion, dispersion / (dispersion + mean))
        self._params = {"mean": mean, "dispersion": dispersion}


# ---------------------------------------------------------------------------
# Dict form
# ---------------------------------------------------------------------------


def distribution_types() -> tuple[str, ...]:
    """Names accepted in the ``type`` key of a distribution dict."""
    return tuple(_REGISTRY)


def from_dict(d: dict[str, Any]) -> Distribution:
    """Rebuild a distribution from its dict form (``{"type": ..., **params}``)."""
    if not isinstance(d, dict) or "type" not in d:
        raise ValueError("distribution dict must contain a 'type' key")
    params = dict(d)
    name = params.pop("type")
    cls = _REGISTRY.get(name)
    if cls is None:
        known = ", ".join(sorted(_REGISTRY))
        raise ValueError(f"unknown distribution type {name!r}; known types: {known}")
    try:
        return cls(**params)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name!r}: {exc}") from None
