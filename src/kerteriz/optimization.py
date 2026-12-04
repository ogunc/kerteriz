"""Deterministic optimization: find the decision values that give the best objective while
meeting the constraints.

Example::

    from kerteriz import Model, optimize

    model = Model.from_yaml("examples/production_mix/model.yaml")
    result = optimize(model, seed=1)
    print(result.decisions, result.objective)
    print(result.constraints)

The decision variables, the objective and the constraints come from the model's ``decisions``
and ``optimize`` sections (see :mod:`kerteriz.model`); the objective and constraints can be
overridden by arguments. In this version every uncertain input is held at its mean, so each
candidate is evaluated once and the problem is deterministic.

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
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize as sopt

from kerteriz.model import (
    ChoiceDecisionSpec,
    Constraint,
    IntegerDecisionSpec,
    Model,
    ModelError,
    parse_constraint,
)
from kerteriz.simulation import MODEL_FILE, RUN_FILE, _check_seed, _json_safe, _version, write_model

__all__ = ["METHODS", "OptimizationResult", "optimize"]

METHODS = ("evolution", "local")
GOALS = ("maximize", "minimize")
POPULATION_PER_DECISION = 15  # population size of differential evolution per free decision
LOCAL_MAX_ITERATIONS = 1000

INPUTS_NOTE = "uncertain inputs are fixed at their means; the problem is deterministic"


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
) -> OptimizationResult:
    """Search the decision values of ``model`` that give the best objective while meeting the
    constraints, with every uncertain input at its mean.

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
        Output to optimize and ``"maximize"`` or ``"minimize"``. Default: the model's
        ``optimize.objective``.
    constraints:
        Constraint formulas such as ``"machine_hours <= 400"``. Default: the model's
        ``optimize.constraints``; ``[]`` drops them.
    """
    if not isinstance(model, Model):
        raise ValueError(f"model must be a kerteriz Model, got {type(model).__name__}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if (
        isinstance(max_evaluations, bool)
        or not isinstance(max_evaluations, int | np.integer)
        or max_evaluations < 1
    ):
        raise ValueError(f"max_evaluations must be a positive integer, got {max_evaluations!r}")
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
    output, goal, parsed = _settings(model, objective, goal, constraints)

    started = time.perf_counter()
    problem = _Problem(model, output, goal, parsed, float(tolerance))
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
    runtime = time.perf_counter() - started
    return search.result(model, method, search_message, runtime)


def _settings(
    model: Model,
    objective: str | None,
    goal: str | None,
    constraints: Sequence[str] | None,
) -> tuple[str, str, list[Constraint]]:
    opt = model.spec.optimize
    if objective is None:
        if opt is None:
            raise ValueError(
                f"model {model.name!r} has no optimize section; give the objective output"
            )
        objective = opt.objective.output
    if objective not in model.output_names:
        known = ", ".join(model.output_names) or "(none)"
        raise ValueError(f"objective {objective!r} is not an output; outputs: {known}")
    if goal is None:
        if opt is None:
            raise ValueError("give goal='maximize' or goal='minimize'")
        goal = opt.objective.goal
    if goal not in GOALS:
        raise ValueError(f"goal must be 'maximize' or 'minimize', got {goal!r}")

    if constraints is None:
        parsed = model.constraints()
    else:
        if isinstance(constraints, str):
            raise ValueError("constraints must be a list of formulas, not a single string")
        parsed = []
        known = set(model.input_names) | set(model.decision_names) | set(model.output_names)
        for text in constraints:
            c = parse_constraint(text)
            unknown = [n for n in c.names if n not in known]
            if unknown:
                raise ValueError(
                    f"constraint {c.source!r} uses undefined name(s) "
                    f"{', '.join(map(repr, unknown))}"
                )
            parsed.append(c)
    return objective, goal, parsed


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

        self.means: dict[str, float] = {}
        for name, dist in model.distributions().items():
            mean = float(dist.mean())
            if not math.isfinite(mean):
                raise ValueError(f"input {name!r} has no finite mean ({mean})")
            self.means[name] = mean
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
        rows = []
        for j, c in enumerate(p.constraints):
            lv, rv = float(left[0, j]), float(right[0, j])
            scale = max(1.0, abs(lv), abs(rv))
            rows.append(
                {
                    "expression": c.source,
                    "left": lv,
                    "right": rv,
                    "satisfied": bool(c.violation(lv, rv) <= p.tolerance * scale),
                    "slack": float(c.slack(lv, rv)) + 0.0,  # + 0.0 turns -0.0 into 0.0
                }
            )
        table = pd.DataFrame(rows, columns=["expression", "left", "right", "satisfied", "slack"])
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
        return OptimizationResult(
            decisions=decisions,
            objective=float(objective[0]),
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


class OptimizationResult:
    """The outcome of :func:`optimize`.

    Attributes
    ----------
    decisions:
        Best decision values, by name (int for integer decisions, the option for choice
        decisions).
    objective:
        Value of the objective output at the best decisions.
    objective_output, goal:
        The output optimized and ``"maximize"`` or ``"minimize"``.
    constraints:
        DataFrame with one row per constraint: ``expression``, ``left`` and ``right`` (the
        values of both sides), ``satisfied`` and ``slack`` (room left; negative when violated).
    feasible:
        Whether every constraint is met within the tolerance.
    evaluations:
        Number of distinct candidate points evaluated.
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
        The value each uncertain input was held at: its mean.
    note:
        States that the uncertain inputs were held at their means.
    """

    def __init__(
        self,
        *,
        decisions: dict[str, Any],
        objective: float,
        objective_output: str,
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
    ) -> None:
        self.decisions = decisions
        self.objective = objective
        self.objective_output = objective_output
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

    @property
    def info(self) -> dict[str, Any]:
        """Everything about the run as plain JSON friendly values."""
        return {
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
            "objective": {
                "output": self.objective_output,
                "goal": self.goal,
                "value": self.objective,
            },
            "decisions": dict(self.decisions),
            "constraints": self.constraints.to_dict(orient="records"),
            "feasible": self.feasible,
            "evaluations": self.evaluations,
            "message": self.message,
            "history": self.history.to_dict(orient="records"),
        }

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
            f"OptimizationResult(method={self.method!r}, {self.goal} {self.objective_output}"
            f"={self.objective:.6g}, feasible={self.feasible}, decisions={self.decisions}, "
            f"evaluations={self.evaluations})"
        )
