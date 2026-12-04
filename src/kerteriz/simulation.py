"""Run a model: sample its inputs, evaluate its outputs and keep everything in a :class:`Result`.

Example::

    from kerteriz import Model, simulate

    model = Model.from_yaml("examples/project_cost/model.yaml")
    result = simulate(model, n=10_000, seed=42)
    print(result.summary())

A run is fully described by the model, ``n``, ``method`` and ``seed``. When no seed is given a
random one is drawn and recorded in :attr:`Result.info`, so every run can be repeated.
"""

from __future__ import annotations

import secrets
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd

from kerteriz import statistics
from kerteriz.model import Model
from kerteriz.sampling import METHODS, sample

__all__ = ["Result", "simulate"]


def _check_seed(seed: Any) -> int:
    if seed is None:
        return secrets.randbits(32)
    if isinstance(seed, bool) or not isinstance(seed, int | np.integer) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer or None, got {seed!r}")
    return int(seed)


def _version() -> str:
    from kerteriz import __version__

    return __version__


def simulate(model: Model, n: int = 10_000, method: str = "lhs", seed: int | None = None) -> Result:
    """Sample the model's inputs, evaluate its outputs and return a :class:`Result`.

    Parameters
    ----------
    model:
        A :class:`kerteriz.Model`.
    n:
        Number of samples.
    method:
        ``"lhs"`` (Latin hypercube, default) or ``"mc"`` (plain Monte Carlo).
    seed:
        Non-negative integer seed. ``None`` draws a random seed; the seed used is recorded in
        ``result.info["seed"]`` either way. The same model, ``n``, ``method`` and ``seed``
        give identical samples.
    """
    if not isinstance(model, Model):
        raise ValueError(f"model must be a kerteriz Model, got {type(model).__name__}")
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    seed = _check_seed(seed)
    n = int(n)

    distributions = model.distributions()
    if not distributions and not model.output_names:
        raise ValueError(f"model {model.name!r} has no uncertain inputs and no outputs")
    draws = sample(distributions, n, method=method, seed=seed) if distributions else {}
    outputs = model.evaluate(draws)

    columns: dict[str, np.ndarray] = dict(draws)
    for name, values in outputs.items():
        columns[name] = np.broadcast_to(values, (n,)).copy()
    samples = pd.DataFrame(columns, index=pd.RangeIndex(n))

    info = {
        "model": model.name,
        "n": n,
        "method": method,
        "seed": seed,
        "kerteriz_version": _version(),
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "inputs": list(distributions),
        "outputs": list(outputs),
        "constants": dict(model.constants()),
    }
    return Result(samples, info, model=model)


class Result:
    """The outcome of :func:`simulate`.

    Attributes
    ----------
    samples:
        DataFrame with one column per sampled input and per output (constants excluded), one
        row per sample.
    info:
        Run information: model name, ``n``, ``method``, ``seed``, kerteriz version, UTC
        timestamp, input names, output names and the constant inputs.
    model:
        The model that was run, or ``None`` when it is not available (a loaded result whose
        model has Python callable outputs).
    """

    def __init__(
        self, samples: pd.DataFrame, info: dict[str, Any], model: Model | None = None
    ) -> None:
        self.samples = samples
        self.info = info
        self.model = model

    # -- run info -----------------------------------------------------------

    @property
    def n(self) -> int:
        return int(self.info["n"])

    @property
    def method(self) -> str:
        return str(self.info["method"])

    @property
    def seed(self) -> int:
        return int(self.info["seed"])

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self.info["inputs"])

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self.info["outputs"])

    @property
    def names(self) -> tuple[str, ...]:
        """Every variable in :attr:`samples`: sampled inputs, then outputs."""
        return tuple(self.samples.columns)

    def values(self, name: str) -> np.ndarray:
        """Samples of one input or output as a NumPy array."""
        if name not in self.samples.columns:
            known = ", ".join(self.samples.columns)
            constants = self.info.get("constants") or {}
            hint = " (a constant, not sampled)" if name in constants else ""
            raise KeyError(f"no variable {name!r} in this result{hint}; known: {known}")
        return self.samples[name].to_numpy()

    # -- statistics ---------------------------------------------------------

    def summary(
        self, percentiles: Sequence[float] = statistics.DEFAULT_PERCENTILES
    ) -> pd.DataFrame:
        """One row per variable: mean, std, min, max, skewness, kurtosis, sem (standard error
        of the mean) and the percentiles as columns ``p5``, ``p10``, ... Boolean outputs count
        as 0/1, so their mean is a probability."""
        return statistics.summarize(self.samples, percentiles)

    def percentile(self, name: str, q: float | Sequence[float]) -> float | np.ndarray:
        """Percentile(s) ``q`` (0 to 100) of one variable."""
        return statistics.percentile(self.values(name), q)

    def value_at(self, name: str, probability: float | Sequence[float]) -> float | np.ndarray:
        """Value ``x`` of one variable with ``P(X <= x) = probability`` (0 to 1)."""
        return statistics.value_at(self.values(name), probability)

    def probability(self, expression: str) -> float:
        """Fraction of samples for which a condition is true, such as ``"total > 200"`` or
        ``"total > 200 and delay > 5"``. Uses the safe expression evaluator; inputs, outputs
        and constants can be named."""
        env: dict[str, Any] = {c: self.samples[c].to_numpy() for c in self.samples.columns}
        env.update(self.info.get("constants") or {})
        return statistics.probability(expression, env)

    def confidence_interval(self, name: str, level: float = 0.95) -> tuple[float, float]:
        """Confidence interval ``(low, high)`` of the mean of one variable."""
        return statistics.confidence_interval(self.values(name), level)

    def histogram(self, name: str, bins: int = 50) -> statistics.Histogram:
        """Equal width histogram of one variable: ``(edges, counts)``."""
        return statistics.histogram(self.values(name), bins)

    def cdf(self, name: str) -> statistics.CDF:
        """Empirical cdf of one variable: ``(values, probabilities)``, values sorted."""
        return statistics.cdf(self.values(name))

    def convergence(self, name: str, statistic: str = "mean", steps: int = 20) -> pd.DataFrame:
        """Running statistic (``"mean"``, ``"std"`` or ``"p90"`` style) of one variable at
        ``steps`` evenly spaced sample counts, as a DataFrame with columns ``n`` and
        ``value``."""
        return statistics.convergence(self.values(name), statistic, steps)

    def is_converged(self, name: str, statistic: str = "mean", tolerance: float = 0.01) -> bool:
        """True when the running statistic changes by at most ``tolerance`` (relative to its
        final value) over the last quarter of the run."""
        return statistics.is_converged(self.values(name), statistic, tolerance)

    def __repr__(self) -> str:
        return (
            f"Result(model={self.info['model']!r}, n={self.n}, method={self.method!r}, "
            f"seed={self.seed}, inputs={list(self.input_names)}, "
            f"outputs={list(self.output_names)})"
        )
