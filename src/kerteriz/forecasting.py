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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from kerteriz.datastats import (
    HypothesisTest,
    StatisticsError,
    TableLike,
    _assumptions,
    _conclusion,
    _p_text,
    as_table,
    check_columns,
    fmt,
    is_numeric,
)
from kerteriz.distributions import Empirical

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = [
    "Forecast",
    "ForecastDiagnostics",
    "Series",
    "accuracy_measures",
    "forecast",
    "prepare_series",
]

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
    df = as_table(table, [value, time])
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


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------

INSTALL_HINT = "pip install kerteriz[stats]"
METHODS = ("naive", "seasonal_naive", "drift", "ets", "arima")
MAX_MODEL_SEASON = 24  # ets and arima use a season only up to this length
ARIMA_PQ = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2))
ARIMA_SEASONAL_PQ = ((0, 1), (1, 0))
SEASONAL_STRENGTH = 0.64  # seasonal difference above this STL seasonal strength
MIN_TRAIN = 3

# Selection must not depend on the last bits of the arithmetic, which differ between
# processors and BLAS kernels. Four measures keep it stable:
#
# 1. ETS likelihoods can have several local optima. On examples/monthly_demand the training fit
#    of ETS(A,A,A) has one with alpha 0.19 (AIC 597.85) and a better one with alpha at its lower
#    bound (AIC 596.27); statsmodels' own start lies between the two, so the AVX-512 and AVX2
#    kernels reached different ones. Each ETS form is therefore fitted from these fixed starts
#    (alpha, beta, gamma, phi; None is statsmodels' own start) and the best converged fit kept.
ETS_STARTS: tuple[tuple[float, float, float, float] | None, ...] = (
    None,
    (0.5, 0.05, 0.05, 0.9),
    (0.001, 0.0001, 0.0001, 0.98),
)
ETS_MAX_ITERATIONS = 2000  # statsmodels' default is 1000; damped seasonal fits can need more
# statsmodels' default for ARIMA is 50, which seasonal fits on monthly data reach (51 for one
# order on the example); a fit stopped by the cap has not converged
ARIMA_MAX_ITERATIONS = 500
#
# 2. ETS and ARIMA fits run L-BFGS with tighter tolerances than scipy's defaults (factr 1e7,
#    pgtol 1e-5), which left forecasts of the same model differing by about 1e-5 relative
#    between kernels on the example; these bring that below 1e-6. Tighter still does not help
#    (the likelihood's own rounding sets the floor) and makes damped fits stop with an abnormal
#    line search, so a start that does not converge with these is fitted again with the
#    defaults before it counts as failed.
OPTIMIZER_FACTR = 1e3
OPTIMIZER_PGTOL = 1e-7
#
# 3. Candidate model forms whose AIC differ by less than this are a tie, settled by the fixed
#    preference: fewer parameters first, then the order of the candidate list. Fits of the
#    same optimum from different starts or on different processors differ by up to about
#    0.002 in AIC; a difference below 0.01 says nothing about which form fits better (an AIC
#    difference only starts to matter around 2).
AIC_TIE_MARGIN = 0.01
#
# 4. Methods whose holdout scaled error is within this relative margin of the lowest are a
#    near tie, settled by the order of METHODS (simpler methods first). The same model scored on
#    different processors differs by about 2e-5 relative (an ARIMA on the example); 0.1 % is
#    50 times that and still far below the sampling noise of a holdout of a few values.
HOLDOUT_TIE_MARGIN = 1e-3


def _statsmodels() -> None:
    try:
        import statsmodels.api  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"forecasting needs statsmodels, an optional dependency; install it with {INSTALL_HINT}"
        ) from exc


def _rng_keyword(function: object) -> str:
    """statsmodels 0.15 takes ``rng``, earlier versions ``random_state``."""
    import inspect

    return "rng" if "rng" in inspect.signature(function).parameters else "random_state"  # type: ignore[arg-type]


class _Skip(Exception):
    """A method cannot be fitted to this series; the message says why."""


@dataclass
class _Fit:
    """A method fitted to a series: point forecasts, intervals and simulated paths."""

    method: str
    model: str
    y: np.ndarray
    fitted: np.ndarray
    residuals: np.ndarray
    spec: object
    note: str = ""

    def forecast(self, horizon: int, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        raise NotImplementedError

    def simulate(self, horizon: int, n: int, rng: np.random.Generator) -> np.ndarray:
        raise NotImplementedError


class _NaiveFit(_Fit):
    """Naive, seasonal naive and drift: closed form forecasts and normal intervals; paths
    from resampled residuals accumulated as the method implies."""

    lag: int
    slope: float
    sigma: float

    def _setup(self, lag: int, slope: float) -> _NaiveFit:
        y = self.y
        self.lag, self.slope = lag, slope
        e = y[lag:] - y[:-lag] - slope
        self.fitted = np.r_[np.full(lag, np.nan), y[:-lag] + slope]
        self.residuals = np.r_[np.full(lag, np.nan), e]
        self.sigma = float(np.std(e, ddof=1)) if e.size > 1 else 0.0
        return self

    def _base(self, horizon: int) -> np.ndarray:
        steps = np.arange(1, horizon + 1)
        last = self.y[-self.lag :]
        return last[(steps - 1) % self.lag] + self.slope * steps

    def _scale(self, horizon: int) -> np.ndarray:
        steps = np.arange(1, horizon + 1)
        if self.method == "drift":
            return np.sqrt(steps * (1 + steps / (self.y.size - 1)))
        return np.sqrt((steps - 1) // self.lag + 1)

    def forecast(self, horizon: int, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        from scipy import stats

        mean = self._base(horizon)
        half = stats.norm.ppf(0.5 + level / 2) * self.sigma * self._scale(horizon)
        return mean, mean - half, mean + half

    def simulate(self, horizon: int, n: int, rng: np.random.Generator) -> np.ndarray:
        e = self.residuals[self.lag :]
        e = e - e.mean()
        shocks = (
            rng.choice(e, size=(n, horizon), replace=True) if e.size else np.zeros((n, horizon))
        )
        paths = np.empty((n, horizon))
        last = self.y[-self.lag :]
        for h in range(horizon):
            previous = paths[:, h - self.lag] if h >= self.lag else np.full(n, last[h % self.lag])
            paths[:, h] = previous + self.slope + shocks[:, h]
        if self.method == "drift":
            # uncertainty of the estimated slope: sd sigma / sqrt(T - 1), shared by all steps
            slope_error = rng.normal(0, self.sigma / np.sqrt(self.y.size - 1), size=(n, 1))
            paths += slope_error * np.arange(1, horizon + 1)
        return paths


def _fit_naive(y: np.ndarray, season: int | None, spec: object = None) -> _Fit:
    if y.size < 2:
        raise _Skip("needs at least 2 values")
    return _NaiveFit("naive", "last value", y, y, y, None)._setup(1, 0.0)


def _fit_seasonal_naive(y: np.ndarray, season: int | None, spec: object = None) -> _Fit:
    if season is None:
        raise _Skip("no season: the series has no season length")
    if y.size < 2 * season:
        raise _Skip(f"needs two full seasons ({2 * season} values), has {y.size}")
    fit = _NaiveFit("seasonal_naive", f"value one season ({season}) back", y, y, y, None)
    return fit._setup(season, 0.0)


def _fit_drift(y: np.ndarray, season: int | None, spec: object = None) -> _Fit:
    if y.size < 3:
        raise _Skip("needs at least 3 values")
    slope = float((y[-1] - y[0]) / (y.size - 1))
    return _NaiveFit("drift", f"last value plus average change {slope:.4g}", y, y, y, None)._setup(
        1, slope
    )


def _model_season(y: np.ndarray, season: int | None) -> tuple[int | None, str]:
    """The season ets and arima may use, and a note when the series' season is left out."""
    if season is None:
        return None, ""
    if season > MAX_MODEL_SEASON:
        return None, f"season {season} not used: above {MAX_MODEL_SEASON} is too slow to fit"
    if y.size < 2 * season + 2:
        return None, f"season not used: needs more than two full seasons ({2 * season + 2} values)"
    return season, ""


class _ETSFit(_Fit):
    result: object

    def forecast(self, horizon: int, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        n = self.y.size
        frame = self.result.get_prediction(start=n, end=n + horizon - 1).summary_frame(  # type: ignore[attr-defined]
            alpha=1 - level
        )
        return (
            frame["mean"].to_numpy(),
            frame["pi_lower"].to_numpy(),
            frame["pi_upper"].to_numpy(),
        )

    def simulate(self, horizon: int, n: int, rng: np.random.Generator) -> np.ndarray:
        simulate = self.result.simulate  # type: ignore[attr-defined]
        sims = simulate(horizon, anchor="end", repetitions=n, **{_rng_keyword(simulate): rng})
        return np.asarray(sims, dtype=float).reshape(horizon, n).T


def _ets_name(spec: tuple[str | None, bool, str | None]) -> str:
    trend, damped, seasonal = spec
    t = "N" if trend is None else ("Ad" if damped else "A")
    return f"ETS(A,{t},{'N' if seasonal is None else 'A'})"


_TIGHT = {"factr": OPTIMIZER_FACTR, "pgtol": OPTIMIZER_PGTOL}


def _converged(result: object) -> bool:
    retvals = getattr(result, "mle_retvals", None) or {}
    return bool(retvals.get("converged", False)) and np.isfinite(float(result.aic))  # type: ignore[attr-defined]


def _pick(candidates: Sequence[tuple[object, float, int]]) -> object:
    """The candidate (spec, aic, number of parameters) with the lowest AIC, where those
    within :data:`AIC_TIE_MARGIN` of it count as tied and the fewest parameters win, then the
    earliest in the list."""
    best = min(aic for _, aic, _ in candidates)
    tied = [
        (k, i, spec) for i, (spec, aic, k) in enumerate(candidates) if aic <= best + AIC_TIE_MARGIN
    ]
    return min(tied, key=lambda t: (t[0], t[1]))[2]


def _ets_model(y: np.ndarray, spec: tuple[str | None, bool, str | None], season: int | None):
    """The best converged fit of one ETS form from the fixed :data:`ETS_STARTS`.

    Raises :class:`_Skip` when no start converges."""
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    trend, damped, seasonal = spec
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ETSModel(
            pd.Series(y),
            error="add",
            trend=trend,
            damped_trend=damped,
            seasonal=seasonal,
            seasonal_periods=season if seasonal else None,
        )
        fits: list[tuple[object, float, int]] = []
        error = "did not converge"
        for start in ETS_STARTS:
            x = None
            if start is not None:
                alpha, beta, gamma, phi = start
                smoothing = [alpha]
                smoothing += [beta] if trend else []
                smoothing += [gamma] if seasonal else []
                smoothing += [phi] if damped else []
                x = np.asarray(model.start_params, dtype=float).copy()
                x[: len(smoothing)] = smoothing
            for tolerance in (_TIGHT, {}):
                try:
                    result = model.fit(
                        start_params=x, maxiter=ETS_MAX_ITERATIONS, disp=False, **tolerance
                    )
                except Exception as exc:  # noqa: BLE001 - a failed start is left out
                    error = str(exc)
                    continue
                if _converged(result):
                    fits.append((result, float(result.aic), 0))
                    break
    if not fits:
        raise _Skip(f"{_ets_name(spec)} {error} from any of {len(ETS_STARTS)} starting points")
    return _pick(fits)  # the same parameter count: the lowest AIC, the earliest start on a tie


def _fit_ets(y: np.ndarray, season: int | None, spec: object = None) -> _Fit:
    if y.size < 8:
        raise _Skip("needs at least 8 values")
    m, note = _model_season(y, season)
    results: dict[object, object] = {}  # each candidate's fit, so the chosen one is not refitted
    if spec is None:
        candidates = [(None, False, None), ("add", False, None), ("add", True, None)]
        if m:
            candidates += [(t, d, "add") for t, d, _ in candidates]
        fitted: list[tuple[object, float, int]] = []
        failed: list[str] = []
        for candidate in candidates:
            try:
                result = _ets_model(y, candidate, m)
            except Exception as exc:  # noqa: BLE001 - any failed candidate is left out
                failed.append(str(exc))
                continue
            results[candidate] = result
            fitted.append((candidate, float(result.aic), int(np.size(result.params))))  # type: ignore[attr-defined]
        if not fitted:
            raise _Skip(f"fit failed: {'; '.join(failed)}")
        spec = _pick(fitted)
        if failed:
            note = "; ".join([x for x in (note, f"left out {', '.join(failed)}") if x])
    if spec in results:
        result = results[spec]
    else:
        try:
            result = _ets_model(y, spec, m)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            raise _Skip(f"fit failed: {exc}") from None
    fit = _ETSFit(
        "ets",
        _ets_name(spec),  # type: ignore[arg-type]
        y,
        np.asarray(result.fittedvalues, dtype=float),
        np.asarray(result.resid, dtype=float),
        spec,
        note,
    )
    fit.result = result
    return fit


class _ARIMAFit(_Fit):
    result: object

    def forecast(self, horizon: int, level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fc = self.result.get_forecast(horizon)  # type: ignore[attr-defined]
        ci = np.asarray(fc.conf_int(alpha=1 - level), dtype=float)
        return np.asarray(fc.predicted_mean, dtype=float), ci[:, 0], ci[:, 1]

    def simulate(self, horizon: int, n: int, rng: np.random.Generator) -> np.ndarray:
        simulate = self.result.simulate  # type: ignore[attr-defined]
        sims = simulate(horizon, anchor="end", repetitions=n, **{_rng_keyword(simulate): rng})
        return np.asarray(sims, dtype=float).reshape(horizon, n).T


def _differences(y: np.ndarray, m: int | None) -> tuple[int, int]:
    """Seasonal differences D (0 or 1) by STL seasonal strength, then differences d (0 to 2)
    by repeated KPSS tests at the 5 % level."""
    from statsmodels.tsa.seasonal import STL
    from statsmodels.tsa.stattools import kpss

    D = 0
    x = y
    if m:
        parts = STL(y, period=m).fit()
        detrended = parts.seasonal + parts.resid
        var = float(np.var(detrended))
        strength = max(0.0, 1 - float(np.var(parts.resid)) / var) if var > 0 else 0.0
        if strength > SEASONAL_STRENGTH:
            D, x = 1, y[m:] - y[:-m]
    d = 0
    while d < 2 and x.size > 8 and np.ptp(x) > 0:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            p = kpss(x, regression="c", nlags="auto")[1]
        if p >= 0.05:
            break
        d, x = d + 1, np.diff(x)
    return d, D


def _arima_model(y: np.ndarray, spec: tuple, m: int | None):
    from statsmodels.tsa.arima.model import ARIMA

    """A converged fit of one ARIMA order: from statsmodels' start, then once more from zero
    AR and MA coefficients. Raises :class:`_Skip` when neither converges."""
    (p, d, q), (P, D, Q) = spec
    trend = {0: "c", 1: "t"}.get(d + D, "n")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(
            y,
            order=(p, d, q),
            seasonal_order=(P, D, Q, m) if m else (0, 0, 0, 0),
            trend=trend,
        )
        zero = np.asarray(model.start_params, dtype=float).copy()
        for i, name in enumerate(model.param_names):
            if name.startswith(("ar.", "ma.")):
                zero[i] = 0.0
        for start in (None, zero):
            for tolerance in (_TIGHT, {}):
                options = {"maxiter": ARIMA_MAX_ITERATIONS, **tolerance}
                result = model.fit(start_params=start, method_kwargs=options)
                if _converged(result):
                    return result
    raise _Skip(f"{_arima_name(spec, m)} did not converge from 2 starting points")


def _arima_name(spec: tuple, m: int | None) -> str:
    (p, d, q), (P, D, Q) = spec
    name = f"ARIMA({p},{d},{q})"
    if m:
        name += f"({P},{D},{Q})[{m}]"
    if d + D == 0:
        name += " with constant"
    elif d + D == 1:
        name += " with drift"
    return name


def _fit_arima(y: np.ndarray, season: int | None, spec: object = None) -> _Fit:
    if y.size < 10:
        raise _Skip("needs at least 10 values")
    m, note = _model_season(y, season)
    results: dict[object, object] = {}  # each candidate's fit, so the chosen one is not refitted
    if spec is None:
        d, D = _differences(y, m)
        seasonal = ARIMA_SEASONAL_PQ if m else ((0, 0),)
        fitted: list[tuple[object, float, int]] = []
        failed: list[str] = []
        for p, q in ARIMA_PQ:
            for P, Q in seasonal:
                candidate = ((p, d, q), (P, D if m else 0, Q))
                try:
                    result = _arima_model(y, candidate, m)
                except Exception as exc:  # noqa: BLE001
                    failed.append(str(exc))
                    continue
                results[candidate] = result
                fitted.append((candidate, float(result.aic), int(np.size(result.params))))
        if not fitted:
            raise _Skip(f"fit failed: {'; '.join(failed)}")
        spec = _pick(fitted)
        if failed:
            note = "; ".join([x for x in (note, f"left out {', '.join(failed)}") if x])
    if spec in results:
        result = results[spec]
    else:
        try:
            result = _arima_model(y, spec, m)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            raise _Skip(f"fit failed: {exc}") from None
    (_, d, _), (_, D, _) = spec  # type: ignore[misc]
    burn = d + D * (m or 0)  # the first residuals only reflect the diffuse start
    resid = np.asarray(result.resid, dtype=float).copy()
    fitted = np.asarray(result.fittedvalues, dtype=float).copy()
    resid[:burn] = np.nan
    fitted[:burn] = np.nan
    fit = _ARIMAFit("arima", _arima_name(spec, m), y, fitted, resid, spec, note)
    fit.result = result
    return fit


_FITTERS = {
    "naive": _fit_naive,
    "seasonal_naive": _fit_seasonal_naive,
    "drift": _fit_drift,
    "ets": _fit_ets,
    "arima": _fit_arima,
}


# ---------------------------------------------------------------------------
# Accuracy and selection
# ---------------------------------------------------------------------------

ACCURACY_COLUMNS = ["model", "mae", "rmse", "mape", "mase", "chosen", "near_tie", "skipped", "note"]


def accuracy_measures(
    actual: Sequence[float], predicted: Sequence[float], train: Sequence[float], season: int | None
) -> dict[str, float | str]:
    """Mean absolute error, root mean squared error, mean absolute percentage error and mean
    absolute scaled error of ``predicted`` against ``actual``.

    The scale of the scaled error is the mean absolute error of the one step seasonal naive
    forecast (naive without a season) within ``train``. The percentage error is NaN, with a
    note, when an actual value is zero.
    """
    a = np.asarray(actual, dtype=float)
    p = np.asarray(predicted, dtype=float)
    x = np.asarray(train, dtype=float)
    e = a - p
    note = ""
    if np.any(a == 0):
        mape = float("nan")
        note = "percentage error undefined: the holdout has zero values"
    else:
        mape = float(np.mean(np.abs(e / a)) * 100)
    lag = season if season and x.size > season else 1
    scale = float(np.mean(np.abs(x[lag:] - x[:-lag]))) if x.size > lag else float("nan")
    mase = float(np.mean(np.abs(e)) / scale) if scale > 0 else float("nan")
    return {
        "mae": float(np.mean(np.abs(e))),
        "rmse": float(np.sqrt(np.mean(e**2))),
        "mape": mape,
        "mase": mase,
        "note": note,
    }


def _default_holdout(n: int, horizon: int) -> int:
    return max(1, min(horizon, int(0.2 * n)))


def _benchmark(season: int | None) -> str:
    return "seasonal_naive" if season else "naive"


@dataclass(frozen=True)
class Forecast:
    """The forecast of a series; see :func:`forecast`.

    ``table`` has one row per future step: ``step`` (1 to ``horizon``), ``time`` when the
    series has times, and the ``mean`` with the interval ``lower`` to ``upper`` at ``level``.
    ``accuracy`` has one row per method scored on the holdout, and per method skipped with
    its reason; ``chosen`` names the method used for the forecast and ``model`` its form;
    ``auto`` tells whether it won the holdout competition or was named in the call.
    ``near_tie`` in ``accuracy`` marks the other methods whose scaled error was within
    :data:`HOLDOUT_TIE_MARGIN` of the lowest, so that the choice between them was close.
    ``diagnostics`` holds the residuals and fitted values of the final fit and a Ljung-Box
    test of the residuals; ``seed`` fixes the simulated paths.
    """

    series: Series
    horizon: int
    level: float
    holdout: int
    chosen: str
    auto: bool
    model: str
    table: pd.DataFrame
    accuracy: pd.DataFrame
    seed: int
    diagnostics: ForecastDiagnostics
    _fit: _Fit = field(repr=False, compare=False)

    # -- simulated paths --------------------------------------------------------------

    def paths(self, n: int = 1000, seed: int | None = None) -> pd.DataFrame:
        """``n`` simulated future paths of the series: one row per path, one column per
        step (``1`` to ``horizon``).

        Each path follows the fitted model step by step, so the dependence between steps is
        kept: a path that runs high early tends to stay high. ets and arima paths come from
        the model with normal errors; naive, seasonal naive and drift paths add residuals
        drawn at random from the fit (centred on zero) the way each method accumulates them,
        and drift also draws the slope from its estimation uncertainty. Without ``seed`` the
        forecast's recorded ``seed`` is used, so the same forecast gives the same paths.
        """
        if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
            raise StatisticsError(f"n must be a positive integer, got {n!r}")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        values = self._fit.simulate(self.horizon, int(n), rng)
        return pd.DataFrame(values, columns=pd.Index(range(1, self.horizon + 1), name="step"))

    def distribution(self, step: int, n: int = 10_000, seed: int | None = None) -> Empirical:
        """The value at one future ``step`` (1 to ``horizon``) as a kerteriz
        :class:`~kerteriz.distributions.Empirical` built from ``n`` simulated paths."""
        self._check_step(step, "step")
        return Empirical(self.paths(n, seed)[int(step)].to_numpy())

    def total(
        self, steps: int | None = None, n: int = 10_000, seed: int | None = None
    ) -> Empirical:
        """The sum over the first ``steps`` future steps (default: all) as a kerteriz
        :class:`~kerteriz.distributions.Empirical`, summed path by path so that the
        dependence between steps is kept."""
        steps = self.horizon if steps is None else steps
        self._check_step(steps, "steps")
        paths = self.paths(n, seed)
        return Empirical(paths.iloc[:, : int(steps)].sum(axis=1).to_numpy())

    def _check_step(self, step: int, name: str) -> None:
        if isinstance(step, bool) or not isinstance(step, int | np.integer):
            raise StatisticsError(f"{name} must be an integer, got {step!r}")
        if not 1 <= step <= self.horizon:
            raise StatisticsError(f"{name} must be between 1 and {self.horizon}, got {step}")

    # -- chart ------------------------------------------------------------------------

    def chart(self, kind: str = "forecast", title: str | None = None) -> Chart:
        """A :class:`kerteriz.Chart`: ``"forecast"`` (default), the history, the forecast
        mean and its interval; or ``"holdout"``, the held out values against the forecast of
        the chosen method fitted without them."""
        from kerteriz.charts import FORECAST_KINDS, _check_kind, forecast_chart, holdout_chart

        _check_kind(kind, FORECAST_KINDS, "forecast chart")
        if kind == "forecast":
            return forecast_chart(self, title=title)
        return holdout_chart(self, title=title)

    # -- text -------------------------------------------------------------------------

    def text(self) -> str:
        """A short plain summary."""
        s = self.series
        lines = []
        first, last = self.table.iloc[0], self.table.iloc[-1]
        span = f"{self.horizon} {s.frequency + ' ' if s.frequency else ''}steps"
        if "time" in self.table:
            span += f", {_time_text(first['time'])} to {_time_text(last['time'])}"
        lines.append(f"Forecast of {s.name} from {len(s)} values: {span}.")
        acc = self.accuracy
        chosen = acc.loc[self.chosen]
        how = "lowest scaled error on the holdout" if self.auto else "named in the call"
        near = [str(k) for k in acc.index[acc["near_tie"].astype(bool)]]
        if near:
            how = (
                f"near tie with {', '.join(near)} on the holdout scaled error (within "
                f"{HOLDOUT_TIE_MARGIN:.1%}), settled by preferring the simpler method"
            )
        lines.append(f"Method: {self.chosen}, {self.model} ({how}).")
        bench = _benchmark(s.season)
        if bench not in acc.index or acc.loc[bench, "skipped"]:
            bench = "naive"
        scale = "seasonal naive" if s.season and len(s) - self.holdout > s.season else "naive"
        err = f"scaled error {fmt(chosen['mase'], 3)}"
        if bench != self.chosen and bench in acc.index and not acc.loc[bench, "skipped"]:
            err += f", {bench.replace('_', ' ')} {fmt(acc.loc[bench, 'mase'], 3)}"
        lines.append(
            f"Holdout of the last {self.holdout} values: {err} (1 is the typical one step "
            f"error of the {scale} method on the fitted part)."
        )
        pct = f"{self.level:.0%}"
        for row in (first, last):
            when = f" ({_time_text(row['time'])})" if "time" in self.table else ""
            lines.append(
                f"Step {int(row['step'])}{when}: {fmt(row['mean'])}, {pct} interval "
                f"{fmt(row['lower'])} to {fmt(row['upper'])}."
            )
        lb = self.diagnostics.ljung_box
        if lb is not None and lb.significant:
            lines.append(
                f"The residuals keep some autocorrelation (Ljung-Box {_p_text(lb.p_value)}); "
                "the intervals may be too narrow."
            )
        skipped = acc[acc["skipped"] != ""]
        for method, row in skipped.iterrows():
            lines.append(f"Skipped {method}: {row['skipped']}.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.text()


@dataclass(frozen=True)
class ForecastDiagnostics:
    """Checks of the final fit, on the whole series.

    ``fitted`` are the in sample one step forecasts and ``residuals`` the actual values minus
    them (NaN where the method has none, such as the first value for naive). ``ljung_box``
    tests whether the residuals are still autocorrelated, over ``2 * season`` lags (10
    without a season, at most a fifth of the series); ``None`` when the series is too short.
    """

    fitted: pd.Series
    residuals: pd.Series
    ljung_box: HypothesisTest | None


def _ljung_box(residuals: np.ndarray, season: int | None) -> HypothesisTest | None:
    from statsmodels.stats.diagnostic import acorr_ljungbox

    e = residuals[np.isfinite(residuals)]
    lags = min(2 * season if season else 10, e.size // 5)
    if lags < 1 or np.ptp(e) == 0:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = acorr_ljungbox(e, lags=[lags], return_df=True)
    stat, p = float(frame["lb_stat"].iloc[0]), float(frame["lb_pvalue"].iloc[0])
    alpha = 0.05
    return HypothesisTest(
        name="Ljung-Box test of residual autocorrelation",
        statistic_name="Q",
        statistic=stat,
        p_value=p,
        df=float(lags),
        effect_name=None,
        effect_size=None,
        estimate_name=None,
        estimate=None,
        ci=None,
        n={"residuals": int(e.size)},
        dropped=int(residuals.size - e.size),
        assumptions=_assumptions([]),
        alpha=alpha,
        conclusion=_conclusion(
            p,
            alpha,
            f"autocorrelation left in the residuals over {lags} lags",
            "the residuals are uncorrelated",
        ),
    )


def forecast(
    table: TableLike,
    value: str,
    time: str | None = None,
    horizon: int = 12,
    method: str = "auto",
    season: int | None = None,
    holdout: int | None = None,
    level: float = 0.95,
    seed: int | None = None,
) -> Forecast:
    """Forecast ``value`` ``horizon`` steps ahead.

    ``method="auto"`` holds out the last ``holdout`` values (default: the horizon, at most
    20 % of the series), fits every method to the rest, scores each on the held out values
    and chooses the lowest mean absolute scaled error (scores within :data:`HOLDOUT_TIE_MARGIN`
    of the lowest are a near tie, settled by the order of ``METHODS``, simpler methods first,
    and marked in the ``near_tie`` column); the chosen model form is then fitted
    again to the whole series. A named method (``"naive"``, ``"seasonal_naive"``,
    ``"drift"``, ``"ets"``, ``"arima"``) is used directly, but is still scored on the
    holdout next to the naive benchmarks. Intervals are at ``level``. ``seed`` fixes the
    simulated paths; without it one is drawn and recorded in ``result.seed``.
    """
    _statsmodels()
    if method != "auto" and method not in METHODS:
        raise StatisticsError(f"unknown method {method!r}; expected 'auto' or one of {METHODS}")
    if isinstance(horizon, bool) or not isinstance(horizon, int | np.integer) or horizon < 1:
        raise StatisticsError(f"horizon must be a positive integer, got {horizon!r}")
    if not 0 < level < 1:
        raise StatisticsError(f"level must be between 0 and 1, got {level!r}")
    if seed is None:
        import secrets

        seed = secrets.randbits(32)
    elif isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise StatisticsError(f"seed must be a non-negative integer or None, got {seed!r}")
    series = prepare_series(table, value, time, season)
    y, m = series.values, series.season
    n = y.size
    if holdout is None:
        holdout = _default_holdout(n, int(horizon))
    elif isinstance(holdout, bool) or not isinstance(holdout, int | np.integer) or holdout < 1:
        raise StatisticsError(f"holdout must be a positive integer or None, got {holdout!r}")
    if n - holdout < MIN_TRAIN:
        raise StatisticsError(
            f"a holdout of {holdout} leaves {n - holdout} values to fit; at least {MIN_TRAIN} "
            "are needed, so give a smaller holdout"
        )
    train, test = y[:-holdout], y[-holdout:]

    if method == "auto":
        candidates = list(METHODS)
    else:
        candidates = [method] + [b for b in ("naive", "seasonal_naive") if b != method]
    rows: dict[str, dict[str, object]] = {}
    fits: dict[str, _Fit] = {}
    for name in candidates:
        row: dict[str, object] = dict.fromkeys(ACCURACY_COLUMNS, None)
        row.update(model="", chosen=False, near_tie=False, skipped="", note="")
        try:
            fit = _FITTERS[name](train, m)
            mean, _, _ = fit.forecast(holdout, level)
            if not np.all(np.isfinite(mean)):
                raise _Skip("fit failed: the forecast is not finite")
        except _Skip as reason:
            row["skipped"] = str(reason)
        else:
            fits[name] = fit
            measures = accuracy_measures(test, mean, train, m)
            notes = [str(measures.pop("note")), fit.note]
            row.update(measures, model=fit.model, note="; ".join(x for x in notes if x))
        rows[name] = row

    if method == "auto":
        scored = {k: rows[k]["mase"] for k in fits if np.isfinite(rows[k]["mase"])}  # type: ignore[arg-type]
        if not scored:
            scored = {k: rows[k]["mae"] for k in fits}  # constant training data: no scale
        if not scored:
            reasons = "; ".join(f"{k}: {r['skipped']}" for k, r in rows.items())
            raise StatisticsError(f"no method could be fitted to the series ({reasons})")
        # scores within the margin of the lowest are a near tie: the simplest method wins
        lowest = min(scored.values())
        near = [k for k in scored if scored[k] - lowest <= HOLDOUT_TIE_MARGIN * abs(lowest)]
        chosen = min(near, key=METHODS.index)
        for k in near:
            rows[k]["near_tie"] = k != chosen
    else:
        chosen = method
    spec = fits[chosen].spec if chosen in fits else None
    try:
        final = _FITTERS[chosen](y, m, spec)
    except _Skip as reason:
        raise StatisticsError(f"method {chosen!r} cannot forecast this series: {reason}") from None
    rows[chosen]["chosen"] = True
    if not rows[chosen]["model"]:
        rows[chosen]["model"] = final.model

    accuracy = pd.DataFrame.from_dict(rows, orient="index").reindex(columns=ACCURACY_COLUMNS)
    accuracy.index.name = "method"
    for column in ("mae", "rmse", "mape", "mase"):
        accuracy[column] = accuracy[column].astype(float)
    accuracy["chosen"] = accuracy["chosen"].astype(bool)
    accuracy["near_tie"] = accuracy["near_tie"].astype(bool)
    scored_first = accuracy["skipped"] == ""
    accuracy = pd.concat(
        [accuracy[scored_first].sort_values("mase", kind="stable"), accuracy[~scored_first]]
    )

    mean, lower, upper = final.forecast(int(horizon), level)
    index = series.times if series.times is not None else pd.RangeIndex(n, name="position")
    out = pd.DataFrame({"step": np.arange(1, horizon + 1)})
    future = series.future_times(int(horizon))
    if future is not None:
        out["time"] = future
    out["mean"], out["lower"], out["upper"] = mean, lower, upper
    return Forecast(
        series=series,
        horizon=int(horizon),
        level=float(level),
        holdout=int(holdout),
        chosen=chosen,
        auto=method == "auto",
        model=final.model,
        table=out,
        accuracy=accuracy,
        seed=int(seed),
        diagnostics=ForecastDiagnostics(
            pd.Series(final.fitted, index=index, name="fitted"),
            pd.Series(final.residuals, index=index, name="residual"),
            _ljung_box(final.residuals, m),
        ),
        _fit=final,
    )
