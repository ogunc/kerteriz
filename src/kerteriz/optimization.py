"""Optimization: find the decision values that give the best objective while meeting the
constraints, with the uncertain inputs at their means or under uncertainty.

Example::

    from kerteriz import Model, optimize

    model = Model.from_yaml("examples/production_mix/model.yaml")
    result = optimize(model, seed=1)
    print(result.decisions, result.objective)
    print(result.constraints)

The decision variables, the objective and the constraints come from the model's ``decisions``
and ``optimize`` sections (see :mod:`kerteriz.model`); the objective and constraints can be
overridden by arguments.

Without statistics every uncertain input is held at its mean, so each candidate is evaluated
once and the problem is deterministic. When the objective has a statistic (``mean``, ``std``,
a percentile such as ``p10``) or is a probability, or a constraint uses a statistic function
(``mean(...)``, ``std(...)``, ``pNN(...)``, ``prob(...)``), the problem is under uncertainty:
the inputs are sampled once and every candidate is evaluated on those same samples (common
random numbers), and the best decisions are then checked on a fresh, larger sample.

Two methods are available:

- ``"evolution"`` (default): differential evolution from SciPy, for integer, choice and
  continuous decisions and any constraints. Whole populations are evaluated in one array call.
  When the model has continuous decisions, the best point is then refined by a local gradient
  search over those decisions with the others fixed.
- ``"local"``: a gradient based local search (SciPy's SLSQP) from the current decision values,
  for models whose decisions are all continuous.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import pandas as pd
from scipy import optimize as sopt

from kerteriz.expressions import Expression, parse, reducer
from kerteriz.model import (
    ChoiceDecisionSpec,
    Constraint,
    IntegerDecisionSpec,
    Model,
    ModelError,
    check_statistic,
    check_uncertainty,
    parse_condition,
    parse_constraint,
)
from kerteriz.sampling import METHODS as SAMPLING_METHODS
from kerteriz.sampling import sample
from kerteriz.simulation import (
    MODEL_FILE,
    RUN_FILE,
    Result,
    _check_seed,
    _json_safe,
    _version,
    simulate,
    write_model,
)

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = ["METHODS", "Frontier", "OptimizationResult", "frontier", "optimize", "search_samples"]

METHODS = ("evolution", "local")
GOALS = ("maximize", "minimize")
POPULATION_PER_DECISION = 15  # population size of differential evolution per free decision
LOCAL_MAX_ITERATIONS = 1000

INPUTS_NOTE = "uncertain inputs are fixed at their means; the problem is deterministic"

DEFAULT_N = 1000  # samples per candidate under uncertainty
DEFAULT_SAMPLING = "lhs"
DEFAULT_VERIFY_N = 10_000
DEFAULT_CHUNK_SIZE = 1_000_000  # rows (candidates times samples) evaluated in one array call


class _BudgetExhausted(Exception):
    """Raised inside a local search when the evaluation budget is used up."""


def optimize(
    model: Model,
    method: str = "evolution",
    seed: int | None = None,
    max_evaluations: int = 20_000,
    tolerance: float = 1e-6,
    *,
    objective: str | None = None,
    goal: str | None = None,
    constraints: Sequence[str] | None = None,
    statistic: str | None = None,
    probability: str | None = None,
    n: int | None = None,
    sampling: str | None = None,
    simulation_seed: int | None = None,
    verify_n: int = DEFAULT_VERIFY_N,
    verify_seed: int | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> OptimizationResult:
    """Search the decision values of ``model`` that give the best objective while meeting the
    constraints.

    Without statistics every uncertain input is held at its mean. With a statistic in the
    objective or a statistic function in a constraint, the problem is optimized under
    uncertainty over samples drawn once and shared by every candidate, and the best decisions
    are verified on a fresh sample.

    Parameters
    ----------
    model:
        A :class:`kerteriz.Model` with at least one decision.
    method:
        ``"evolution"`` (differential evolution, any decision types) or ``"local"`` (gradient
        based, continuous decisions only, starts from the current decision values).
    seed:
        Non-negative integer. ``None`` draws one; the seed used is recorded in the result.
        The same model, arguments and seed give identical results.
    max_evaluations:
        Budget of model evaluations (distinct candidate points). Differential evolution
        evaluates whole populations, so it may exceed the budget by at most one population.
    tolerance:
        Convergence tolerance of the search, and the feasibility tolerance of the constraints:
        a constraint counts as met when it is violated by at most
        ``tolerance * max(1, |left|, |right|)``.
    objective, goal:
        Output to optimize, or a statistic expression such as ``"std(profit)"``, and
        ``"maximize"`` or ``"minimize"``. Default: the model's ``optimize.objective``. Giving
        ``objective`` replaces the model's objective with its statistic or probability.
    constraints:
        Constraint formulas such as ``"machine_hours <= 400"`` or
        ``"prob(profit < 0) <= 0.05"``. Default: the model's ``optimize.constraints``; ``[]``
        drops them.
    statistic:
        Statistic of the objective output: ``"mean"``, ``"std"`` or a percentile such as
        ``"p10"``. Default: the model's.
    probability:
        A condition such as ``"profit > 5000"`` whose probability is the objective, in place of
        an output.
    n, sampling, simulation_seed:
        Samples per candidate under uncertainty, ``"lhs"`` or ``"mc"``, and their seed.
        Default: the model's ``optimize.simulation``, else 1000, ``"lhs"`` and ``seed``.
    verify_n, verify_seed:
        Size and seed of the fresh sample the best decisions are verified on. ``verify_seed``
        must differ from the simulation seed; default: the simulation seed plus 1.
    chunk_size:
        Most rows (candidates times samples) evaluated in one array call under uncertainty;
        a population is split into chunks of ``chunk_size // n`` candidates (at least one).
    """
    if not isinstance(model, Model):
        raise ValueError(f"model must be a kerteriz Model, got {type(model).__name__}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    _check_count("max_evaluations", max_evaluations)
    if (
        isinstance(tolerance, bool)
        or not isinstance(tolerance, int | float)
        or not math.isfinite(tolerance)
        or tolerance <= 0
    ):
        raise ValueError(f"tolerance must be a positive number, got {tolerance!r}")
    seed = _check_seed(seed)
    if not model.decision_names:
        raise ValueError(f"model {model.name!r} has no decisions to optimize")
    target, goal, parsed = _settings(model, objective, goal, constraints, statistic, probability)
    stochastic = _is_stochastic(model, target, parsed)

    started = time.perf_counter()
    settings: _Simulation | None = None
    if stochastic:
        settings = _simulation_settings(
            model, seed, n, sampling, simulation_seed, verify_n, verify_seed, chunk_size
        )
        problem: _Problem = _StochasticProblem(
            model, target, goal, parsed, float(tolerance), settings
        )
    else:
        given = [
            name
            for name, value in (
                ("n", n),
                ("sampling", sampling),
                ("simulation_seed", simulation_seed),
                ("verify_seed", verify_seed),
            )
            if value is not None
        ]
        if given:
            raise ValueError(
                f"{', '.join(given)} apply only when the objective has a statistic or a "
                "probability or a constraint uses a statistic function"
            )
        assert target.output is not None
        problem = _Problem(model, target.output, goal, parsed, float(tolerance))
    if method == "local":
        not_continuous = [
            n
            for n, spec in zip(problem.names, problem.specs, strict=True)
            if spec.type != "continuous"
        ]
        if not_continuous:
            raise ValueError(
                "method 'local' needs continuous decisions only; "
                f"{', '.join(map(repr, not_continuous))} "
                f"{'is' if len(not_continuous) == 1 else 'are'} integer or choice; "
                "use method='evolution'"
            )
    search = _Search(problem, int(max_evaluations), float(tolerance), seed)
    if method == "evolution":
        search_message = search.evolution()
    else:
        search_message = search.local(problem.start, stage="local")
    result = search.result(model, method, search_message, 0.0)
    if settings is not None:
        assert isinstance(problem, _StochasticProblem)
        _verify(result, problem, settings)
    result.runtime = time.perf_counter() - started
    return result


class Frontier(NamedTuple):
    """The outcome of :func:`frontier`: ``table`` (one row per point) and ``results`` (the
    :class:`OptimizationResult` of each point, in the same order)."""

    table: pd.DataFrame
    results: list[OptimizationResult]

    def chart(self, title: str | None = None) -> Chart:
        """The frontier as a :class:`kerteriz.Chart`: objective against risk, efficient
        points joined, dominated points hollow and infeasible points crossed."""
        from kerteriz.charts import frontier_chart

        return frontier_chart(self.table, title=title)


def frontier(model: Model, risk: str, points: int = 10, **optimize_options: Any) -> Frontier:
    """Efficient frontier: the best objective for a range of limits on a risk measure.

    ``risk`` is a statistic expression that is lower when safer, such as ``"std(profit)"`` or
    ``"prob(profit < 0)"`` (write ``"-p5(profit)"`` for a measure where higher is safer). The
    risk minimizing solution and the objective optimizing solution give the range of the risk
    measure; the main problem is then solved with the constraint ``risk <= limit`` at
    ``points`` evenly spaced limits from one end of that range to the other. Each point starts
    from the previous point's decisions (the first from the risk minimizing solution, the last
    from the objective optimizing one), so every point starts from a feasible solution.

    ``optimize_options`` are passed to :func:`optimize` for every run (objective, goal,
    constraints, statistic, method, seed, n, sampling, ...). Every run uses the same seed and
    so the same samples; when ``seed`` is ``None`` one is drawn for all runs.

    Returns a :class:`Frontier`: ``table`` with the columns ``risk_limit``, ``risk`` (achieved,
    in sample), ``objective`` (in sample), ``feasible``, ``dominated`` and one column per
    decision, and ``results``. A feasible point is ``dominated`` when another feasible point is
    at least as good on both risk and objective and better on one.
    """
    if not isinstance(model, Model):
        raise ValueError(f"model must be a kerteriz Model, got {type(model).__name__}")
    if isinstance(points, bool) or not isinstance(points, int | np.integer) or points < 2:
        raise ValueError(f"points must be an integer of at least 2, got {points!r}")
    if not isinstance(risk, str):
        raise ValueError(f"risk must be a statistic expression such as 'std(profit)', got {risk!r}")
    measure = parse(risk, statistics=True)
    if not measure.statistics:
        raise ValueError(
            f"risk {risk!r} must use a statistic function, such as 'std(profit)' or "
            "'prob(profit < 0)'"
        )
    options = dict(optimize_options)
    constraints = options.pop("constraints", None)
    if constraints is None:
        constraints = [c.source for c in model.constraints()]
    elif isinstance(constraints, str):
        raise ValueError("constraints must be a list of formulas, not a single string")
    constraints = list(constraints)
    options["seed"] = _check_seed(options.get("seed"))

    # check the whole problem, with the risk constraint, before the first run
    target, goal, parsed = _settings(
        model,
        options.get("objective"),
        options.get("goal"),
        [*constraints, f"{measure.source} <= 0"],
        options.get("statistic"),
        options.get("probability"),
    )
    _is_stochastic(model, target, parsed)

    lowest = optimize(
        model,
        constraints=constraints,
        **{
            **options,
            "objective": measure.source,
            "goal": "minimize",
            "statistic": None,
            "probability": None,
        },
    )
    best = optimize(model, constraints=constraints, **options)
    low = lowest.objective
    high = max(_statistic_at(model, measure, best), low)

    limits = np.linspace(low, high, int(points))
    results: list[OptimizationResult] = []
    start = lowest.decisions
    for i, limit in enumerate(limits):
        if i == len(limits) - 1:
            start = best.decisions
        result = optimize(
            model.with_decisions(start),
            constraints=[*constraints, f"{measure.source} <= {float(limit)!r}"],
            **options,
        )
        results.append(result)
        start = result.decisions

    table = pd.DataFrame(
        {
            "risk_limit": limits,
            "risk": [float(r.constraints["left"].iloc[-1]) for r in results],
            "objective": [r.objective for r in results],
            "feasible": [r.feasible for r in results],
        }
    )
    table["dominated"] = _dominated(table, goal)
    for name in model.decision_names:
        table[name] = [r.decisions[name] for r in results]
    table.attrs.update(
        {"risk": measure.source, "objective": results[0].objective_label, "goal": goal}
    )
    return Frontier(table, results)


def _statistic_at(model: Model, measure: Expression, result: OptimizationResult) -> float:
    """Value of a statistic expression at the decisions of ``result``, on its search samples."""
    assert result.n is not None and result.sampling is not None
    assert result.simulation_seed is not None
    settings = _Simulation(
        result.n,
        result.sampling,
        result.simulation_seed,
        DEFAULT_VERIFY_N,
        result.simulation_seed + 1,
        DEFAULT_CHUNK_SIZE,
    )
    target = _Objective("expression", measure.source, expression=measure)
    problem = _StochasticProblem(model, target, "minimize", [], result.tolerance, settings)
    x = np.array([[_coordinate(problem, name, v) for name, v in result.decisions.items()]])
    return float(problem.measure(problem.samples, result.n, problem.canonical(x))[0][0])


def _dominated(table: pd.DataFrame, goal: str) -> np.ndarray:
    """Per row: whether another feasible row has no more risk and no worse objective, and is
    strictly better in one of them. Infeasible rows are never marked."""
    sign = 1.0 if goal == "maximize" else -1.0
    risk = table["risk"].to_numpy(dtype=float)
    value = sign * table["objective"].to_numpy(dtype=float)
    feasible = table["feasible"].to_numpy(dtype=bool)
    out = np.zeros(len(table), dtype=bool)
    for j in np.flatnonzero(feasible):
        others = feasible & (risk <= risk[j]) & (value >= value[j])
        others &= (risk < risk[j]) | (value > value[j])
        out[j] = bool(others.any())
    return out


def _check_count(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int | np.integer) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


class _Objective:
    """What is optimized: an output (``kind`` ``"output"``), a statistic of an output
    (``"statistic"``), the probability of a condition (``"probability"``) or a statistic
    expression such as ``std(profit)`` (``"expression"``)."""

    def __init__(
        self,
        kind: str,
        label: str,
        output: str | None = None,
        statistic: str | None = None,
        expression: Expression | None = None,
    ) -> None:
        self.kind = kind
        self.label = label
        self.output = output
        self.statistic = statistic
        self.expression = expression

    @property
    def has_statistic(self) -> bool:
        return self.kind != "output"

    @property
    def names(self) -> tuple[str, ...]:
        """Names the objective depends on outside a statistic."""
        if self.kind == "output":
            assert self.output is not None
            return (self.output,)
        if self.kind == "expression":
            assert self.expression is not None
            return self.expression.outer_names
        return ()

    def value(self, env: dict[str, Any], m: int) -> np.ndarray:
        """Objective of ``m`` candidates; ``env`` holds (m, n) sample arrays and (m, 1)
        decision only arrays."""
        if self.kind == "output":
            v: Any = env[self.output]  # type: ignore[index]
        elif self.kind == "statistic":
            v = reducer(self.statistic)(env[self.output])  # type: ignore[arg-type,index]
        else:
            assert self.expression is not None
            v = self.expression.evaluate(env)
            if self.kind == "probability":
                if v.dtype != bool:
                    raise ValueError(
                        f"probability {self.label!r} must give true/false values, such as "
                        "'profit > 5000'"
                    )
                v = reducer("prob")(v)
        return _column(v, m)


def _column(value: Any, m: int) -> np.ndarray:
    """A value per candidate: broadcast a (m, 1) or scalar result to shape (m,)."""
    return np.broadcast_to(np.asarray(value, dtype=float), (m, 1)).reshape(m)


def _settings(
    model: Model,
    objective: str | None,
    goal: str | None,
    constraints: Sequence[str] | None,
    statistic: str | None = None,
    probability: str | None = None,
) -> tuple[_Objective, str, list[Constraint]]:
    opt = model.spec.optimize
    if objective is not None and probability is not None:
        raise ValueError("give either objective or probability, not both")
    if statistic is not None and probability is not None:
        raise ValueError("a probability objective takes no statistic")
    if objective is None and probability is None:
        if opt is None:
            raise ValueError(
                f"model {model.name!r} has no optimize section; give the objective output"
            )
        if opt.objective.probability is not None:
            if statistic is not None:
                raise ValueError(
                    "the model's objective is a probability; a statistic needs an output objective"
                )
            probability = opt.objective.probability
        else:
            objective = opt.objective.output
            if statistic is None:
                statistic = opt.objective.statistic
    target = _objective(model, objective, statistic, probability)
    if goal is None:
        if opt is None:
            raise ValueError("give goal='maximize' or goal='minimize'")
        goal = opt.objective.goal
    if goal not in GOALS:
        raise ValueError(f"goal must be 'maximize' or 'minimize', got {goal!r}")

    known = set(model.input_names) | set(model.decision_names) | set(model.output_names)
    if constraints is None:
        parsed = model.constraints()
    else:
        if isinstance(constraints, str):
            raise ValueError("constraints must be a list of formulas, not a single string")
        parsed = []
        for text in constraints:
            c = parse_constraint(text)
            unknown = [n for n in c.names if n not in known]
            if unknown:
                raise ValueError(
                    f"constraint {c.source!r} uses undefined name(s) "
                    f"{', '.join(map(repr, unknown))}"
                )
            parsed.append(c)
    return target, goal, parsed


def _objective(
    model: Model, objective: str | None, statistic: str | None, probability: str | None
) -> _Objective:
    known = set(model.input_names) | set(model.decision_names) | set(model.output_names)
    if probability is not None:
        condition = parse_condition(probability)
        unknown = [n for n in condition.names if n not in known]
        if unknown:
            raise ValueError(
                f"probability {condition.source!r} uses undefined name(s) "
                f"{', '.join(map(repr, unknown))}"
            )
        return _Objective("probability", f"prob({condition.source})", expression=condition)
    if not isinstance(objective, str):
        raise ValueError(f"objective must be an output name, got {objective!r}")
    if objective.strip().isidentifier():
        objective = objective.strip()
        if objective not in model.output_names:
            outputs = ", ".join(model.output_names) or "(none)"
            raise ValueError(f"objective {objective!r} is not an output; outputs: {outputs}")
        if statistic is None:
            return _Objective("output", objective, output=objective)
        check_statistic(statistic)
        return _Objective("statistic", f"{statistic}({objective})", objective, statistic)
    expression = parse(objective, statistics=True)
    if not expression.statistics:
        raise ValueError(
            f"objective {objective!r} must be an output name or a statistic expression such "
            "as 'std(profit)'"
        )
    if statistic is not None:
        raise ValueError(f"objective {objective!r} is a statistic expression; give no statistic")
    unknown = [n for n in expression.names if n not in known]
    if unknown:
        raise ValueError(
            f"objective {expression.source!r} uses undefined name(s) "
            f"{', '.join(map(repr, unknown))}"
        )
    return _Objective("expression", expression.source, expression=expression)


def _is_stochastic(model: Model, target: _Objective, constraints: list[Constraint]) -> bool:
    uncertain = model._uncertain_names()
    if target.kind == "expression":
        bad = [name for name in target.names if name in uncertain]
        if bad:
            raise ValueError(
                f"objective {target.label!r} uses the uncertain {', '.join(map(repr, bad))} "
                "outside a statistic; move it inside the statistic function"
            )
    return check_uncertainty(
        target.label, target.names, target.has_statistic, constraints, uncertain
    )


class _Simulation:
    """Sample settings of an optimization under uncertainty."""

    def __init__(
        self,
        n: int,
        sampling: str,
        seed: int,
        verify_n: int,
        verify_seed: int,
        chunk_size: int,
    ) -> None:
        self.n = n
        self.sampling = sampling
        self.seed = seed
        self.verify_n = verify_n
        self.verify_seed = verify_seed
        self.chunk_size = chunk_size


def _simulation_settings(
    model: Model,
    seed: int,
    n: int | None,
    sampling: str | None,
    simulation_seed: int | None,
    verify_n: int,
    verify_seed: int | None,
    chunk_size: int,
) -> _Simulation:
    spec = model.spec.optimize.simulation if model.spec.optimize is not None else None
    if n is None:
        n = spec.n if spec is not None else DEFAULT_N
    n = _check_count("n", n)
    if sampling is None:
        sampling = spec.method if spec is not None else DEFAULT_SAMPLING
    if sampling not in SAMPLING_METHODS:
        raise ValueError(f"sampling must be one of {SAMPLING_METHODS}, got {sampling!r}")
    if simulation_seed is None:
        simulation_seed = spec.seed if spec is not None and spec.seed is not None else seed
    simulation_seed = _check_seed(simulation_seed)
    verify_n = _check_count("verify_n", verify_n)
    if verify_seed is None:
        verify_seed = (simulation_seed + 1) % 2**32
    verify_seed = _check_seed(verify_seed)
    if verify_seed == simulation_seed:
        raise ValueError(
            f"verify_seed must differ from the simulation seed ({simulation_seed}) so that the "
            "verification uses fresh samples"
        )
    chunk_size = _check_count("chunk_size", chunk_size)
    return _Simulation(n, sampling, simulation_seed, verify_n, verify_seed, chunk_size)


def search_samples(model: Model, n: int, sampling: str, seed: int) -> dict[str, np.ndarray]:
    """The input samples an optimization under uncertainty draws once and evaluates every
    candidate on: ``sample(model.distributions(), n, sampling, seed, model.correlation())``,
    or no arrays for a model without uncertain inputs."""
    distributions = model.distributions()
    if not distributions:
        return {}
    return sample(distributions, n, method=sampling, seed=seed, correlation=model.correlation())


class _Problem:
    """The decision vector, its decoding and the vectorized evaluation of the model."""

    def __init__(
        self,
        model: Model,
        output: str,
        goal: str,
        constraints: list[Constraint],
        tolerance: float,
    ) -> None:
        self._setup(model, output, goal, constraints, tolerance)
        self.means: dict[str, float] = {}
        for name, dist in model.distributions().items():
            mean = float(dist.mean())
            if not math.isfinite(mean):
                raise ValueError(f"input {name!r} has no finite mean ({mean})")
            self.means[name] = mean

    def _setup(
        self,
        model: Model,
        output: str | None,
        goal: str,
        constraints: list[Constraint],
        tolerance: float,
    ) -> None:
        self.model = model
        self.output = output
        self.goal = goal
        self.sign = -1.0 if goal == "maximize" else 1.0
        self.constraints = constraints
        self.tolerance = tolerance
        self.names = list(model.decision_names)
        self.specs = [model.spec.decisions[n] for n in self.names]
        current = model.decisions()

        lower, upper, integrality, start = [], [], [], []
        for name, spec in zip(self.names, self.specs, strict=True):
            if isinstance(spec, ChoiceDecisionSpec):
                lower.append(0.0)
                upper.append(float(len(spec.options) - 1))
                integrality.append(True)
                start.append(float(spec.options.index(current[name])))
            else:
                lower.append(float(spec.low))
                upper.append(float(spec.high))
                integrality.append(isinstance(spec, IntegerDecisionSpec))
                start.append(float(current[name]))
        self.lower = np.array(lower)
        self.upper = np.array(upper)
        self.integrality = np.array(integrality, dtype=bool)
        self.continuous = ~self.integrality
        self.start = np.array(start)
        # a choice with a single option is fixed; everything else is searched
        self.free = self.upper > self.lower
        self.vectorized = set(model.output_names) == set(model.spec.outputs)

    def canonical(self, x: np.ndarray) -> np.ndarray:
        """Clip to the bounds and round the integer and choice coordinates. ``x``: (m, d)."""
        x = np.clip(np.asarray(x, dtype=float), self.lower, self.upper)
        x[:, self.integrality] = np.round(x[:, self.integrality])
        return x

    def decode(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """Decision values per name for canonical rows ``x`` (m, d)."""
        values: dict[str, np.ndarray] = {}
        for j, (name, spec) in enumerate(zip(self.names, self.specs, strict=True)):
            if isinstance(spec, ChoiceDecisionSpec):
                values[name] = np.asarray(spec.options, dtype=float)[x[:, j].astype(int)]
            else:
                values[name] = x[:, j]
        return values

    def values(self, x: np.ndarray) -> dict[str, Any]:
        """Decision values of one canonical point, as plain Python numbers."""
        out: dict[str, Any] = {}
        for j, (name, spec) in enumerate(zip(self.names, self.specs, strict=True)):
            if isinstance(spec, ChoiceDecisionSpec):
                out[name] = spec.options[int(x[j])]
            elif isinstance(spec, IntegerDecisionSpec):
                out[name] = int(x[j])
            else:
                out[name] = float(x[j])
        return out

    def compute(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Objective (m,), constraint left sides (m, k) and right sides (m, k) for canonical
        rows ``x``. One array call when every output is a formula, else one call per row."""
        if self.vectorized:
            return self._compute(x)
        parts = [self._compute(x[i : i + 1]) for i in range(len(x))]
        return (
            np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
        )

    def _compute(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        m = len(x)
        decisions = self.decode(x)
        samples = {n: np.full(m, v) for n, v in self.means.items()}
        outputs = self.model.evaluate(samples, decisions=decisions)
        env: dict[str, Any] = {**samples, **self.model.constants(), **decisions, **outputs}
        objective = np.asarray(outputs[self.output], dtype=float)
        k = len(self.constraints)
        left = np.empty((m, k))
        right = np.empty((m, k))
        for j, c in enumerate(self.constraints):
            left[:, j] = np.broadcast_to(np.asarray(c.left.evaluate(env), dtype=float), (m,))
            right[:, j] = np.broadcast_to(np.asarray(c.right.evaluate(env), dtype=float), (m,))
        return objective, left, right

    def violations(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Per row: the total violation and whether every constraint is met within the
        tolerance."""
        if not self.constraints:
            zeros = np.zeros(len(left))
            return zeros, np.ones(len(left), dtype=bool)
        v = np.column_stack(
            [c.violation(left[:, j], right[:, j]) for j, c in enumerate(self.constraints)]
        )
        v = np.where(np.isnan(v), np.inf, v)
        scale = np.maximum(1.0, np.maximum(np.abs(left), np.abs(right)))
        met = np.all(v <= self.tolerance * scale, axis=1)
        return v.sum(axis=1), met


class _StochasticProblem(_Problem):
    """A problem under uncertainty: the objective and the constraints are statistics over input
    samples drawn once and shared by every candidate (common random numbers)."""

    def __init__(
        self,
        model: Model,
        objective: _Objective,
        goal: str,
        constraints: list[Constraint],
        tolerance: float,
        settings: _Simulation,
    ) -> None:
        self._setup(model, objective.output, goal, constraints, tolerance)
        self.means = {}
        self.objective = objective
        self.settings = settings
        self.uncertain = model._uncertain_names()
        self.samples = search_samples(model, settings.n, settings.sampling, settings.seed)

    def compute(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Objective, left and right sides for canonical rows ``x``, evaluated on the shared
        samples in chunks of at most ``chunk_size`` rows (one candidate per call when an
        output is a Python callable)."""
        n = self.settings.n
        step = max(1, self.settings.chunk_size // n) if self.vectorized else 1
        parts = [self.measure(self.samples, n, x[i : i + step]) for i in range(0, len(x), step)]
        return (
            np.concatenate([p[0] for p in parts]),
            np.concatenate([p[1] for p in parts]),
            np.concatenate([p[2] for p in parts]),
        )

    def measure(
        self, samples: dict[str, np.ndarray], n: int, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Objective (m,), left (m, k) and right (m, k) of canonical rows ``x`` (m, d), each
        candidate evaluated on all ``n`` rows of ``samples``, in one array call."""
        m = len(x)
        decisions = self.decode(x)
        draws = {name: np.tile(values, m) for name, values in samples.items()}
        outputs = self.model.evaluate(
            draws, decisions={name: np.repeat(v, n) for name, v in decisions.items()}
        )
        env: dict[str, Any] = dict(self.model.constants())
        for name, values in draws.items():
            env[name] = values.reshape(m, n)
        for name, values in decisions.items():
            env[name] = values[:, None]
        for name, values in outputs.items():
            values = values.reshape(m, n)
            # outputs that do not depend on the samples keep one column, like the decisions
            env[name] = values if name in self.uncertain else values[:, :1]
        objective = self.objective.value(env, m)
        k = len(self.constraints)
        left = np.empty((m, k))
        right = np.empty((m, k))
        for j, c in enumerate(self.constraints):
            left[:, j] = _column(c.left.evaluate(env), m)
            right[:, j] = _column(c.right.evaluate(env), m)
        return objective, left, right


class _Search:
    """Runs the scipy searches over a :class:`_Problem`, caches evaluations, counts them and
    keeps the best point seen."""

    def __init__(self, problem: _Problem, budget: int, tolerance: float, seed: int) -> None:
        self.p = problem
        self.budget = budget
        self.tolerance = tolerance
        self.seed = seed
        self.cache: dict[bytes, tuple[float, np.ndarray, np.ndarray]] = {}
        self.evaluations = 0
        self.limit: int | None = None  # hard limit, used during local searches
        self.best_x: np.ndarray | None = None
        self.best_key = (True, math.inf, math.inf)  # (infeasible, violation, signed objective)
        self.history: list[dict[str, Any]] = []
        self.iteration = 0

    # -- evaluation ------------------------------------------------------------

    def evaluate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Objective, left and right sides for rows ``x`` (m, d), using the cache."""
        x = self.p.canonical(np.atleast_2d(x))
        keys = [row.tobytes() for row in x]
        missing: dict[bytes, int] = {}
        for i, key in enumerate(keys):
            if key not in self.cache and key not in missing:
                missing[key] = i
        if missing:
            if self.limit is not None and self.evaluations + len(missing) > self.limit:
                raise _BudgetExhausted
            rows = x[list(missing.values())]
            objective, left, right = self.p.compute(rows)
            self.evaluations += len(rows)
            for j, key in enumerate(missing):
                self.cache[key] = (float(objective[j]), left[j], right[j])
            self._track(rows, objective, left, right)
        objective = np.array([self.cache[k][0] for k in keys])
        k = len(self.p.constraints)
        left = np.array([self.cache[key][1] for key in keys]).reshape(len(keys), k)
        right = np.array([self.cache[key][2] for key in keys]).reshape(len(keys), k)
        return objective, left, right

    def _track(
        self, x: np.ndarray, objective: np.ndarray, left: np.ndarray, right: np.ndarray
    ) -> None:
        total, met = self.p.violations(left, right)
        signed = self.p.sign * objective
        for i in range(len(x)):
            valid = bool(met[i]) and math.isfinite(signed[i])
            s = signed[i] if math.isfinite(signed[i]) else math.inf
            key = (not valid, 0.0 if valid else float(total[i]), float(s))
            if key < self.best_key:
                self.best_key = key
                self.best_x = x[i].copy()

    def energy(self, x: np.ndarray) -> np.ndarray:
        objective = self.evaluate(x)[0]
        energy = self.p.sign * objective
        return np.where(np.isfinite(energy), energy, np.inf)

    def record(self, stage: str, final: bool = False) -> None:
        """Add a history row. A ``final`` row is skipped when the last row already shows the
        same stage and number of evaluations."""
        if final and self.history:
            last = self.history[-1]
            if last["stage"] == stage and last["evaluations"] == self.evaluations:
                return
        self.iteration += 1
        feasible = not self.best_key[0]
        objective = self.p.sign * self.best_key[2] if feasible else math.nan
        self.history.append(
            {
                "iteration": self.iteration,
                "stage": stage,
                "evaluations": self.evaluations,
                "objective": objective,
                "feasible": feasible,
                "violation": self.best_key[1],
            }
        )

    # -- methods -----------------------------------------------------------------

    def evolution(self) -> str:
        p = self.p
        free = np.flatnonzero(p.free)
        if free.size == 0:
            self.evaluate(p.start)
            self.record("evolution")
            return "every decision has a single possible value"
        population = POPULATION_PER_DECISION * free.size
        continuous = int(np.count_nonzero(p.continuous & p.free))
        reserve = min(self.budget // 5, 100 * (continuous + 1)) if continuous else 0
        evolution_budget = self.budget - reserve
        max_iterations = max(0, evolution_budget // population - 1)

        base = p.canonical(p.start[None, :])[0]

        def full(z: np.ndarray) -> np.ndarray:
            """Expand free coordinates (n_free, S) or (n_free,) to full rows (S, d)."""
            z = np.asarray(z, dtype=float)
            z = z.reshape(len(free), -1).T
            x = np.repeat(base[None, :], len(z), axis=0)
            x[:, free] = z
            return x

        def func(z: np.ndarray) -> np.ndarray:
            return self.energy(full(z))

        constraints: list[Any] = []
        if p.constraints:
            lb = np.array([-np.inf if c.op == "<=" else 0.0 for c in p.constraints])
            ub = np.array([np.inf if c.op == ">=" else 0.0 for c in p.constraints])

            def gap(z: np.ndarray) -> np.ndarray:
                _, left, right = self.evaluate(full(z))
                g = left - right
                return np.where(np.isfinite(g), g, 1e300).T

            constraints.append(sopt.NonlinearConstraint(gap, lb, ub))

        def callback(intermediate_result: sopt.OptimizeResult) -> bool:
            self.record("evolution")
            return self.evaluations >= evolution_budget

        result = sopt.differential_evolution(
            func,
            bounds=sopt.Bounds(p.lower[free], p.upper[free]),
            constraints=tuple(constraints),
            integrality=p.integrality[free],
            vectorized=True,
            updating="deferred",
            popsize=POPULATION_PER_DECISION,
            maxiter=max_iterations,
            tol=self.tolerance,
            atol=0.0,
            polish=False,
            init="latinhypercube",
            x0=base[free],
            callback=callback,
            rng=np.random.default_rng(self.seed),
        )
        self.record("evolution", final=True)  # the final state, also when no generation ran
        message = f"differential evolution: {result.message}"
        if continuous and self.best_x is not None and self.evaluations < self.budget:
            message += "; " + self.local(self.best_x, stage="refine", only_continuous=True)
        return message

    def local(self, start: np.ndarray, stage: str, only_continuous: bool = False) -> str:
        p = self.p
        mask = p.free & (p.continuous if only_continuous else np.ones_like(p.free))
        index = np.flatnonzero(mask)
        base = p.canonical(np.asarray(start, dtype=float)[None, :])[0]
        if index.size == 0:
            self.evaluate(base)
            self.record(stage)
            return "nothing to search"

        def full(z: np.ndarray) -> np.ndarray:
            x = base.copy()
            x[index] = z
            return x[None, :]

        def fun(z: np.ndarray) -> float:
            objective = self.evaluate(full(z))[0][0]
            value = p.sign * objective
            return float(value) if math.isfinite(value) else 1e300

        def side(j: int, z: np.ndarray) -> float:
            _, left, right = self.evaluate(full(z))
            c = p.constraints[j]
            if c.op == "==":
                value = float(left[0, j] - right[0, j])
            else:
                value = float(c.slack(left[0, j], right[0, j]))
            return value if math.isfinite(value) else -1e300

        cons = [
            {"type": "eq" if c.op == "==" else "ineq", "fun": (lambda z, j=j: side(j, z))}
            for j, c in enumerate(p.constraints)
        ]
        self.limit = self.budget
        try:
            result = sopt.minimize(
                fun,
                base[index],
                method="SLSQP",
                bounds=sopt.Bounds(p.lower[index], p.upper[index]),
                constraints=cons,
                callback=lambda intermediate_result: self.record(stage),
                # ftol bounds the change of the objective; a tighter value than the tolerance
                # puts the decisions themselves within about the tolerance of the optimum
                options={"maxiter": LOCAL_MAX_ITERATIONS, "ftol": self.tolerance**2},
            )
            message = f"local search: {result.message}"
        except _BudgetExhausted:
            message = (
                f"local search: stopped after reaching the budget of {self.budget} evaluations"
            )
        finally:
            self.limit = None
        self.record(stage, final=True)
        return message

    # -- result --------------------------------------------------------------------

    def result(
        self, model: Model, method: str, search_message: str, runtime: float
    ) -> OptimizationResult:
        p = self.p
        assert self.best_x is not None
        x = self.best_x
        objective, left, right = self.evaluate(x)
        total, met = p.violations(left, right)
        feasible = bool(met[0]) and math.isfinite(objective[0])
        table = _constraint_table(p.constraints, p.tolerance, left[0], right[0])
        decisions = p.values(x)
        if feasible:
            message = f"found a feasible solution; {search_message}"
        else:
            message = (
                "no feasible point found; returning the point with the least constraint "
                f"violation (total {float(total[0]):.6g}); {search_message}"
            )
        history = pd.DataFrame(
            self.history,
            columns=["iteration", "stage", "evaluations", "objective", "feasible", "violation"],
        )
        stochastic = isinstance(p, _StochasticProblem)
        return OptimizationResult(
            decisions=decisions,
            objective=float(objective[0]),
            objective_label=p.objective.label if stochastic else p.output,
            objective_output=p.output,
            goal=p.goal,
            constraints=table,
            feasible=feasible,
            evaluations=self.evaluations,
            method=method,
            seed=self.seed,
            message=message,
            history=history,
            model=model.with_decisions(decisions),
            inputs=dict(p.means),
            max_evaluations=self.budget,
            tolerance=self.tolerance,
            runtime=runtime,
        )


def _constraint_table(
    constraints: list[Constraint], tolerance: float, left: np.ndarray, right: np.ndarray
) -> pd.DataFrame:
    """One row per constraint: expression, the values of both sides, satisfied and slack."""
    rows = []
    for j, c in enumerate(constraints):
        lv, rv = float(left[j]), float(right[j])
        scale = max(1.0, abs(lv), abs(rv))
        rows.append(
            {
                "expression": c.source,
                "left": lv,
                "right": rv,
                "satisfied": bool(c.violation(lv, rv) <= tolerance * scale),
                "slack": float(c.slack(lv, rv)) + 0.0,  # + 0.0 turns -0.0 into 0.0
            }
        )
    return pd.DataFrame(rows, columns=["expression", "left", "right", "satisfied", "slack"])


def _verify(result: OptimizationResult, problem: _StochasticProblem, settings: _Simulation) -> None:
    """Simulate the best decisions on a fresh sample and add the out of sample objective and
    constraints, the flags and the settings of the run to ``result``."""
    sim = simulate(
        result.model, n=settings.verify_n, method=settings.sampling, seed=settings.verify_seed
    )
    samples = {name: sim.values(name) for name in problem.samples}
    best = problem.canonical(
        np.array([[_coordinate(problem, name, v) for name, v in result.decisions.items()]])
    )
    objective, left, right = problem.measure(samples, settings.verify_n, best)
    fresh = _constraint_table(problem.constraints, problem.tolerance, left[0], right[0])
    table = result.constraints
    for column in ("left", "right", "satisfied", "slack"):
        table[f"{column}_out_of_sample"] = fresh[column].to_numpy()
    table["fails_out_of_sample"] = table["satisfied"].to_numpy(dtype=bool) & ~fresh[
        "satisfied"
    ].to_numpy(dtype=bool)
    failing = table.loc[table["fails_out_of_sample"], "expression"].tolist()

    result.stochastic = True
    result.statistic = problem.objective.statistic
    if problem.objective.kind == "probability":
        assert problem.objective.expression is not None
        result.probability = problem.objective.expression.source
    result.objective_out_of_sample = float(objective[0])
    result.fails_out_of_sample = bool(failing)
    result.simulation = sim
    result.n = settings.n
    result.sampling = settings.sampling
    result.simulation_seed = settings.seed
    result.verify_n = settings.verify_n
    result.verify_seed = settings.verify_seed
    result.model_runs = result.evaluations * settings.n
    result.inputs = {}
    result.note = (
        f"objective and constraints are statistics over {settings.n} {settings.sampling} "
        f"samples (seed {settings.seed}) shared by every candidate; the best decisions were "
        f"verified on {settings.verify_n} fresh samples (seed {settings.verify_seed})"
    )
    if failing:
        result.message += (
            f"; {len(failing)} constraint(s) hold in sample but fail out of sample: "
            + ", ".join(map(repr, failing))
        )


def _coordinate(problem: _Problem, name: str, value: Any) -> float:
    """Search coordinate of one decision value (the option index for a choice)."""
    spec = problem.specs[problem.names.index(name)]
    if isinstance(spec, ChoiceDecisionSpec):
        return float(spec.options.index(value))
    return float(value)


class OptimizationResult:
    """The outcome of :func:`optimize`.

    Attributes
    ----------
    decisions:
        Best decision values, by name (int for integer decisions, the option for choice
        decisions).
    objective:
        Value of the objective at the best decisions; under uncertainty, the statistic over
        the search samples (in sample).
    objective_label:
        The objective as text: the output name, or for example ``"mean(profit)"``,
        ``"prob(profit > 5000)"`` or ``"std(profit)"``.
    objective_output, goal:
        The output optimized (``None`` for a probability or statistic expression objective)
        and ``"maximize"`` or ``"minimize"``.
    statistic, probability:
        The statistic of the objective output and the condition of a probability objective,
        ``None`` when not used.
    constraints:
        DataFrame with one row per constraint: ``expression``, ``left`` and ``right`` (the
        values of both sides), ``satisfied`` and ``slack`` (room left; negative when violated).
        Under uncertainty also ``left_out_of_sample``, ``right_out_of_sample``,
        ``satisfied_out_of_sample``, ``slack_out_of_sample`` and ``fails_out_of_sample``
        (holds in sample but fails on the verification sample).
    feasible:
        Whether every constraint is met within the tolerance (in sample).
    evaluations:
        Number of distinct candidate points evaluated.
    model_runs:
        Rows of the model evaluated by the search: ``evaluations`` times ``n`` (``evaluations``
        when deterministic).
    method, seed, message:
        The method, the seed used (drawn when none was given) and what happened.
    history:
        DataFrame of the search progress: ``iteration``, ``stage`` (``evolution``,
        ``refine`` or ``local``), ``evaluations`` so far, best feasible ``objective`` so far
        (``NaN`` before the first feasible point), ``feasible`` and the ``violation`` of the
        best point.
    model:
        The input model with the best decisions applied; simulate it to see the decisions
        under uncertainty.
    inputs:
        The value each uncertain input was held at: its mean (empty under uncertainty).
    note:
        How the uncertain inputs were treated.
    stochastic:
        Whether the problem was optimized under uncertainty. The attributes below are
        ``None`` otherwise.
    n, sampling, simulation_seed:
        Samples per candidate, their method and seed.
    objective_out_of_sample:
        The objective on the verification sample.
    fails_out_of_sample:
        Whether a constraint holds in sample but fails on the verification sample.
    simulation:
        The verification run: a :class:`kerteriz.Result` of the optimized model with
        ``verify_n`` samples and seed ``verify_seed``.
    verify_n, verify_seed:
        Size and seed of the verification sample.
    """

    def __init__(
        self,
        *,
        decisions: dict[str, Any],
        objective: float,
        objective_output: str | None,
        goal: str,
        constraints: pd.DataFrame,
        feasible: bool,
        evaluations: int,
        method: str,
        seed: int,
        message: str,
        history: pd.DataFrame,
        model: Model,
        inputs: dict[str, float],
        max_evaluations: int,
        tolerance: float,
        runtime: float,
        objective_label: str | None = None,
    ) -> None:
        self.decisions = decisions
        self.objective = objective
        self.objective_output = objective_output
        self.objective_label = objective_label if objective_label is not None else objective_output
        self.goal = goal
        self.constraints = constraints
        self.feasible = feasible
        self.evaluations = evaluations
        self.method = method
        self.seed = seed
        self.message = message
        self.history = history
        self.model = model
        self.inputs = inputs
        self.max_evaluations = max_evaluations
        self.tolerance = tolerance
        self.runtime = runtime
        self.note = INPUTS_NOTE
        self.timestamp = datetime.now(UTC).isoformat(timespec="seconds")
        self.model_runs = evaluations
        self.stochastic = False
        self.statistic: str | None = None
        self.probability: str | None = None
        self.n: int | None = None
        self.sampling: str | None = None
        self.simulation_seed: int | None = None
        self.objective_out_of_sample: float | None = None
        self.fails_out_of_sample: bool | None = None
        self.simulation: Result | None = None
        self.verify_n: int | None = None
        self.verify_seed: int | None = None

    @property
    def info(self) -> dict[str, Any]:
        """Everything about the run as plain JSON friendly values. Under uncertainty it also
        holds ``n``, ``sampling``, ``simulation_seed``, ``verify_n``, ``verify_seed``,
        ``model_runs`` and ``fails_out_of_sample``, and the objective its statistic,
        probability and out of sample value."""
        objective: dict[str, Any] = {
            "output": self.objective_output,
            "goal": self.goal,
            "value": self.objective,
        }
        info: dict[str, Any] = {
            "model": self.model.name,
            "method": self.method,
            "seed": self.seed,
            "max_evaluations": self.max_evaluations,
            "tolerance": self.tolerance,
            "kerteriz_version": _version(),
            "timestamp": self.timestamp,
            "runtime_seconds": self.runtime,
            "note": self.note,
            "inputs": dict(self.inputs),
            "objective": objective,
            "decisions": dict(self.decisions),
            "constraints": self.constraints.to_dict(orient="records"),
            "feasible": self.feasible,
            "evaluations": self.evaluations,
            "message": self.message,
            "history": self.history.to_dict(orient="records"),
        }
        if self.stochastic:
            objective.update(
                {
                    "label": self.objective_label,
                    "statistic": self.statistic,
                    "probability": self.probability,
                    "value_out_of_sample": self.objective_out_of_sample,
                }
            )
            info.update(
                {
                    "stochastic": True,
                    "n": self.n,
                    "sampling": self.sampling,
                    "simulation_seed": self.simulation_seed,
                    "verify_n": self.verify_n,
                    "verify_seed": self.verify_seed,
                    "model_runs": self.model_runs,
                    "fails_out_of_sample": self.fails_out_of_sample,
                }
            )
        return info

    def chart(self, title: str | None = None) -> Chart:
        """The search progress as a :class:`kerteriz.Chart`: the best feasible objective
        found so far against the number of evaluations, with the stages marked."""
        from kerteriz.charts import history_chart

        return history_chart(self.history, objective=str(self.objective_label), title=title)

    def save(self, folder: str | PathLike[str]) -> Path:
        """Write ``model.yaml`` (the optimized model, with data files copied to ``data/``)
        and ``run.json`` (:attr:`info`) to ``folder``, created if needed. A model with Python
        callable outputs cannot be written as YAML; ``model.yaml`` is then skipped and
        ``run.json`` says why."""
        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        model_file: str | None = None
        model_note: str | None = None
        data_files: dict[str, Any] = {}
        try:
            self.model.to_yaml()
        except ModelError as exc:
            model_note = f"model.yaml not written: {exc}"
            (out / MODEL_FILE).unlink(missing_ok=True)
        else:
            data_files = write_model(self.model, out)
            model_file = MODEL_FILE
        run = {
            "run": self.info,
            "model_file": model_file,
            "model_note": model_note,
            "data_files": data_files,
        }
        text = json.dumps(_json_safe(run), indent=2, ensure_ascii=False, allow_nan=False)
        (out / RUN_FILE).write_text(text + "\n", encoding="utf-8")
        return out

    def __repr__(self) -> str:
        return (
            f"OptimizationResult(method={self.method!r}, {self.goal} {self.objective_label}"
            f"={self.objective:.6g}, feasible={self.feasible}, decisions={self.decisions}, "
            f"evaluations={self.evaluations})"
        )
