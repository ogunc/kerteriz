"""Declarative models: a YAML (or dict) file of data sources, inputs and output formulas.

Example file::

    name: project_cost
    description: Total cost of a small project
    data:
      history:
        path: data/history.csv        # relative to the model file; csv or parquet
    inputs:
      labour:   {type: pert, low: 80, mode: 100, high: 150}
      material: {type: normal, mean: 50, std: 5}
      delay:    {type: empirical, data: history, column: delay_days}
      rate:     12.5                   # a plain number is a constant
    correlations:                      # optional; Spearman rank correlations
      method: iman_conover
      pairs:
        - {between: [labour, material], value: 0.6}
    outputs:
      total: labour + material + delay * rate
      over_budget: total > 200

:meth:`Model.distributions` gives the uncertain inputs ready for :func:`kerteriz.sample`, and
:meth:`Model.evaluate` computes every output for given input arrays.

A model may also have decision variables, whose values an optimizer searches, and the
settings of that search::

    decisions:
      units_a:  {type: integer, low: 0, high: 200, value: 50}
      units_b:  {type: continuous, low: 0, high: 150}
      supplier: {type: choice, options: [1, 2, 3]}
    optimize:
      objective: {output: profit, goal: maximize}
      constraints:
        - machine_hours <= 400

Decisions are used in formulas like inputs; their current ``value`` acts as a constant when the
model is evaluated or simulated. See :mod:`kerteriz.optimization`.

To optimize under uncertainty, the objective takes a ``statistic`` (``mean``, ``std`` or a
percentile such as ``p10``) or is a ``probability``, and constraints may reduce expressions
over the samples with ``mean(...)``, ``std(...)``, ``pNN(...)`` and ``prob(...)``::

    optimize:
      objective: {output: profit, goal: maximize, statistic: mean}
      constraints:
        - prob(profit < 0) <= 0.05
        - p95(machine_hours) <= 400
      simulation: {n: 1000, method: lhs, seed: 1}
"""

from __future__ import annotations

import ast
import copy
import inspect
import json
import keyword
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from os import PathLike
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError

from kerteriz.correlation import DEPENDENCE_METHODS, Correlation
from kerteriz.data import DataSourceError, load_table, table_column, table_columns
from kerteriz.distributions import Distribution, Empirical, distribution_types, from_dict
from kerteriz.expressions import FUNCTIONS, Expression, is_condition, parse, reducer
from kerteriz.fitting import FitResult, fit

__all__ = [
    "ChoiceDecisionSpec",
    "Constraint",
    "ContinuousDecisionSpec",
    "CorrelationPairSpec",
    "CorrelationsSpec",
    "DataSourceSpec",
    "DistributionSpec",
    "IntegerDecisionSpec",
    "Model",
    "ModelError",
    "ModelSpec",
    "ObjectiveSpec",
    "OptimizeSpec",
    "SimulationSpec",
    "parse_constraint",
]


class ModelError(ValueError):
    """A model file or model definition is invalid."""


# ---------------------------------------------------------------------------
# File format (pydantic)
# ---------------------------------------------------------------------------

FIT_TYPE = "fit"
DistributionType = Literal[distribution_types() + (FIT_TYPE,)]  # type: ignore[valid-type]


class DataSourceSpec(BaseModel):
    """A tabular data file."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(
        description="Path to a CSV or Parquet file, relative to the model file.",
        min_length=1,
    )


class DistributionSpec(BaseModel):
    """A distribution in dict form: ``type`` plus that distribution's parameters.

    ``empirical`` inputs take either ``values`` or a ``data`` source name and a ``column``.
    ``fit`` inputs take a ``data`` source name and a ``column``, and optionally
    ``candidates`` (family names) and ``criterion`` (``aic``, ``bic`` or ``ks``); the best
    fitting family is chosen when the model is loaded.
    """

    model_config = ConfigDict(extra="allow")

    type: DistributionType = Field(description="Distribution type.")


Constant = StrictInt | StrictFloat

CorrelationMethod = Literal[DEPENDENCE_METHODS]  # type: ignore[valid-type]


class CorrelationPairSpec(BaseModel):
    """A rank correlation between two inputs."""

    model_config = ConfigDict(extra="forbid")

    between: list[str] = Field(
        description="The two distribution inputs.", min_length=2, max_length=2
    )
    value: float = Field(description="Spearman rank correlation.", ge=-1, le=1, strict=True)


class CorrelationsSpec(BaseModel):
    """Rank correlations between distribution inputs. Pairs not listed are 0."""

    model_config = ConfigDict(extra="forbid")

    method: CorrelationMethod = Field(  # type: ignore[valid-type]
        default="iman_conover", description="Dependence method."
    )
    df: float | None = Field(
        default=None, description="Degrees of freedom, t_copula only.", gt=0, strict=True
    )
    adjust: bool = Field(
        default=False,
        description="Replace an invalid matrix by the nearest valid one instead of failing.",
        strict=True,
    )
    pairs: list[CorrelationPairSpec] = Field(description="Correlated pairs.", min_length=1)


class IntegerDecisionSpec(BaseModel):
    """A whole number decision between ``low`` and ``high`` (both included)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["integer"] = Field(description="Decision type.")
    low: Constant = Field(description="Smallest allowed value, a whole number.")
    high: Constant = Field(description="Largest allowed value, a whole number.")
    value: Constant | None = Field(
        default=None,
        description="Current value. Default: the midpoint of the range, rounded.",
    )


class ContinuousDecisionSpec(BaseModel):
    """A real valued decision between ``low`` and ``high`` (both included)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["continuous"] = Field(description="Decision type.")
    low: Constant = Field(description="Smallest allowed value.")
    high: Constant = Field(description="Largest allowed value.")
    value: Constant | None = Field(
        default=None, description="Current value. Default: the midpoint of the range."
    )


class ChoiceDecisionSpec(BaseModel):
    """A decision that takes one of a list of numbers."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["choice"] = Field(description="Decision type.")
    options: list[Constant] = Field(description="The allowed values, numbers.", min_length=1)
    value: Constant | None = Field(
        default=None, description="Current value, one of the options. Default: the first."
    )


DecisionSpec = Annotated[
    IntegerDecisionSpec | ContinuousDecisionSpec | ChoiceDecisionSpec,
    Field(discriminator="type"),
]


class ObjectiveSpec(BaseModel):
    """What the optimizer improves: an output (optionally a statistic of it) or a probability,
    and a direction.

    Without ``statistic`` or ``probability`` and without statistic functions in the
    constraints, the output is evaluated with every uncertain input at its mean.
    """

    model_config = ConfigDict(extra="forbid")

    output: str | None = Field(
        default=None, description="Name of the output to optimize.", min_length=1
    )
    goal: Literal["maximize", "minimize"] = Field(description="maximize or minimize.")
    statistic: str | None = Field(
        default=None,
        description=(
            "Statistic of the output over the simulated samples: mean, std or a percentile "
            "such as p10."
        ),
    )
    probability: str | None = Field(
        default=None,
        description=(
            "Instead of output: a condition such as 'profit > 5000' whose probability over "
            "the simulated samples is optimized."
        ),
        min_length=1,
    )


class SimulationSpec(BaseModel):
    """Samples used to optimize under uncertainty."""

    model_config = ConfigDict(extra="forbid")

    n: StrictInt = Field(default=1000, description="Number of samples.", ge=1)
    method: Literal["lhs", "mc"] = Field(
        default="lhs", description="lhs (Latin hypercube) or mc (plain Monte Carlo)."
    )
    seed: StrictInt | None = Field(
        default=None, description="Seed of the samples. Default: the optimizer's seed.", ge=0
    )


class OptimizeSpec(BaseModel):
    """Optimization settings: the objective, the constraints and, under uncertainty, the
    simulation."""

    model_config = ConfigDict(extra="forbid")

    objective: ObjectiveSpec = Field(description="The objective.")
    constraints: list[str] = Field(
        default_factory=list,
        description=(
            "Constraints, each a comparison with <=, >= or == between two formulas. A side may "
            "use the statistic functions mean(...), std(...), pNN(...) and prob(...)."
        ),
    )
    simulation: SimulationSpec | None = Field(
        default=None,
        description=(
            "Samples for an objective with a statistic or constraints with statistic "
            "functions: n, method and seed."
        ),
    )


class ModelSpec(BaseModel):
    """The model file format."""

    model_config = ConfigDict(
        extra="forbid",
        title="kerteriz model",
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"},
    )

    name: str = Field(description="Model name.", min_length=1)
    description: str = Field(default="", description="Free text description.")
    data: dict[str, DataSourceSpec] = Field(default_factory=dict, description="Named data sources.")
    inputs: dict[str, Constant | DistributionSpec] = Field(
        default_factory=dict,
        description="Inputs: a plain number is a constant, a dict is a distribution.",
    )
    correlations: CorrelationsSpec | None = Field(
        default=None, description="Rank correlations between distribution inputs."
    )
    decisions: dict[str, DecisionSpec] = Field(
        default_factory=dict,
        description="Decision variables: values an optimizer may choose, used like inputs.",
    )
    outputs: dict[str, str] = Field(
        default_factory=dict,
        description="Outputs: name to formula over inputs, decisions and other outputs.",
    )
    optimize: OptimizeSpec | None = Field(
        default=None, description="Optimization settings: objective and constraints."
    )


# ---------------------------------------------------------------------------
# YAML helpers
# ---------------------------------------------------------------------------


def yaml_text(d: Mapping[str, Any]) -> str:
    """The model file text of a model dict, as :meth:`Model.to_yaml` writes it: block style,
    keys in their order."""
    return yaml.safe_dump(dict(d), sort_keys=False, allow_unicode=True)


class _UniqueKeyLoader(yaml.SafeLoader):
    """Safe YAML loader that rejects duplicate keys instead of silently keeping the last."""


def _construct_mapping(loader: _UniqueKeyLoader, node: yaml.MappingNode, deep: bool = False):
    seen: set[Any] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in seen:
            raise ModelError(f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
        seen.add(key)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping,  # type: ignore[arg-type]
)


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(
            str(p) for p in err["loc"] if not str(p).startswith(("constrained-", "function-"))
        )
        lines.append(f"  {loc or '(root)'}: {err['msg']}")
    return "invalid model:\n" + "\n".join(lines)


def _short_repr(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _check_input_values(inputs: Any) -> None:
    """Reject inputs that are neither a number nor a distribution dict with one short message.

    Run before pydantic so a bad input does not produce one error line per union branch.
    """
    if not isinstance(inputs, Mapping):
        return  # pydantic reports the wrong type of the whole section
    allowed = "a number (constant) or a distribution dict such as {type: normal, mean: 0, std: 1}"
    for name, value in inputs.items():
        given = f"{_short_repr(value)} ({type(value).__name__})"
        if isinstance(value, bool) or not isinstance(value, int | float | Mapping):
            raise ModelError(f"input {name!r}: got {given}; expected {allowed}")
        if isinstance(value, Mapping):
            kind = value.get("type")
            if isinstance(kind, str) and (kind in distribution_types() or kind == FIT_TYPE):
                continue
            if "type" in value and not isinstance(kind, str):
                reason = f"distribution 'type' must be a string, got {_short_repr(kind)}"
            else:
                try:
                    from_dict({"type": kind} if "type" in value else {})
                except ValueError as exc:
                    reason = str(exc)
                else:  # pragma: no cover - from_dict accepts only known types
                    reason = f"unknown distribution type {kind!r}"
            raise ModelError(f"input {name!r}: got {given}; {reason}")


def _check_name(kind: str, name: Any) -> None:
    if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
        raise ModelError(f"{kind} name {name!r} is not a valid identifier")
    if name in FUNCTIONS:
        raise ModelError(f"{kind} name {name!r} is reserved for a function")


# ---------------------------------------------------------------------------
# Decisions and constraints
# ---------------------------------------------------------------------------

_CONSTRAINT_OPS: dict[type[ast.cmpop], str] = {ast.LtE: "<=", ast.GtE: ">=", ast.Eq: "=="}


@dataclass(frozen=True)
class Constraint:
    """A constraint ``left <op> right`` with ``op`` one of ``<=``, ``>=``, ``==``.

    Build with :func:`parse_constraint`.
    """

    source: str
    left: Expression
    op: str
    right: Expression

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(self.left.names + self.right.names))

    @property
    def statistical(self) -> bool:
        """Whether a side uses a statistic function such as ``mean`` or ``prob``."""
        return bool(self.left.statistics or self.right.statistics)

    def violation(self, left: Any, right: Any) -> np.ndarray:
        """How far ``left`` and ``right`` are from meeting the constraint (0 when met)."""
        diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
        if self.op == "<=":
            return np.maximum(diff, 0.0)
        if self.op == ">=":
            return np.maximum(-diff, 0.0)
        return np.abs(diff)

    def slack(self, left: Any, right: Any) -> np.ndarray:
        """Room left before the constraint is violated: ``right - left`` for ``<=``,
        ``left - right`` for ``>=`` and ``-|left - right|`` for ``==``. Negative when
        violated."""
        diff = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
        if self.op == "<=":
            return -diff
        if self.op == ">=":
            return diff
        return -np.abs(diff)

    def __str__(self) -> str:
        return self.source

    def __repr__(self) -> str:
        return f"Constraint({self.source!r})"


def parse_constraint(source: str) -> Constraint:
    """Parse a constraint such as ``"machine_hours <= 400"``.

    It must be a single comparison with ``<=``, ``>=`` or ``==`` between two formulas in the
    safe expression language. Each side may use the statistic functions ``mean``, ``std``,
    ``pNN`` and ``prob`` (see :mod:`kerteriz.expressions`). Raises ``ValueError`` otherwise.
    """
    if not isinstance(source, str):
        raise ValueError(f"constraint must be a string, got {type(source).__name__}")
    whole = parse(source, statistics=True, _constraint=True)  # syntax and whitelist
    body = whole.tree.body
    if not isinstance(body, ast.Compare) or len(body.ops) != 1:
        raise ValueError(
            f"constraint {whole.source!r} must be one comparison with <=, >= or == "
            "between two formulas, such as 'hours <= 400'"
        )
    op = _CONSTRAINT_OPS.get(type(body.ops[0]))
    if op is None:
        raise ValueError(
            f"constraint {whole.source!r} must use <=, >= or ==; strict comparisons and != "
            "are not allowed"
        )

    def side(node: ast.AST) -> Expression:
        segment = ast.get_source_segment(whole.source, node) or ast.unparse(node)
        return parse(segment, statistics=True)

    return Constraint(whole.source, side(body.left), op, side(body.comparators[0]))


def parse_condition(source: str, what: str = "probability") -> Expression:
    """Parse a condition such as ``"profit > 5000"`` (no statistic functions). Raises
    ``ValueError`` when it is not a condition."""
    expr = parse(source)
    if not is_condition(expr.tree):
        raise ValueError(
            f"{what} {expr.source!r} must be a condition with true/false values, such as "
            "'profit > 5000'"
        )
    return expr


def check_statistic(statistic: Any) -> str:
    """Return ``statistic`` if it is ``mean``, ``std`` or a percentile such as ``p10``."""
    if not isinstance(statistic, str):
        raise ValueError(
            f"statistic must be 'mean', 'std' or a percentile such as 'p10', got {statistic!r}"
        )
    reducer(statistic)  # raises for anything else
    return statistic


def check_uncertainty(
    objective: str,
    objective_names: Sequence[str],
    objective_statistic: bool,
    constraints: Sequence[Constraint],
    uncertain: set[str],
) -> bool:
    """Decide whether an optimization is under uncertainty and check it.

    It is when the objective has a statistic (or is a probability) or a constraint uses a
    statistic function. Then every uncertain name, outside a statistic, is an error that asks
    to wrap it. Returns whether the problem is under uncertainty; raises ``ValueError``."""
    stochastic = objective_statistic or any(c.statistical for c in constraints)
    if not stochastic:
        return False
    if not objective_statistic:
        bad = [n for n in objective_names if n in uncertain]
        if bad:
            raise ValueError(
                f"objective {objective!r} depends on uncertain inputs while a constraint uses "
                "a statistic; give the objective a statistic (mean, std or a percentile such "
                "as p10) or a probability"
            )
    for c in constraints:
        for side in (c.left, c.right):
            bad = [n for n in side.outer_names if n in uncertain]
            if not bad:
                continue
            what = f"constraint {c.source!r} uses the uncertain {', '.join(map(repr, bad))}"
            if side.statistics:
                raise ValueError(
                    f"{what} outside a statistic; a statistic combines only with numbers and "
                    "decisions, so move it inside the statistic function"
                )
            raise ValueError(
                f"{what} outside a statistic; wrap it in mean(...), std(...), a percentile "
                f"such as p95(...) or prob(...), for example 'mean({side.source}) {c.op} ...'"
            )
    return True


def _default_value(spec: Any) -> float:
    if isinstance(spec, ChoiceDecisionSpec):
        return spec.options[0]
    mid = (spec.low + spec.high) / 2
    if isinstance(spec, IntegerDecisionSpec):
        return int(math.floor(mid + 0.5))
    return mid


def _check_decision(name: str, spec: Any) -> None:
    where = f"decision {name!r}"
    if isinstance(spec, ChoiceDecisionSpec):
        bad = [o for o in spec.options if not math.isfinite(o)]
        if bad:
            raise ModelError(f"{where}: options must be finite numbers, got {bad[0]}")
        for i, option in enumerate(spec.options):
            if option in spec.options[:i]:
                raise ModelError(f"{where}: option {option} is listed more than once")
        if spec.value is not None and spec.value not in spec.options:
            raise ModelError(f"{where}: value {spec.value} is not one of the options")
        return
    for key in ("low", "high"):
        v = getattr(spec, key)
        if not math.isfinite(v):
            raise ModelError(f"{where}: {key} must be finite, got {v}")
        if isinstance(spec, IntegerDecisionSpec) and not float(v).is_integer():
            raise ModelError(f"{where}: {key} of an integer decision must be whole, got {v}")
    if not spec.low < spec.high:
        raise ModelError(f"{where}: low ({spec.low}) must be less than high ({spec.high})")
    if spec.value is not None:
        v = spec.value
        if not math.isfinite(v) or not spec.low <= v <= spec.high:
            raise ModelError(f"{where}: value {v} is outside the range {spec.low} to {spec.high}")
        if isinstance(spec, IntegerDecisionSpec) and not float(v).is_integer():
            raise ModelError(f"{where}: value of an integer decision must be whole, got {v}")


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _CallableOutput:
    def __init__(self, name: str, function: Callable[..., Any]) -> None:
        if not callable(function):
            raise ModelError(f"output {name!r}: function must be callable")
        try:
            sig = inspect.signature(function)
        except (TypeError, ValueError) as exc:
            raise ModelError(f"output {name!r}: cannot inspect function signature") from exc
        self.function = function
        self.params: list[str] = []
        self.var_keyword = False
        for p in sig.parameters.values():
            if p.kind is p.VAR_KEYWORD:
                self.var_keyword = True
            elif p.kind is p.VAR_POSITIONAL:
                continue
            elif p.kind is p.POSITIONAL_ONLY:
                raise ModelError(
                    f"output {name!r}: function parameters must accept keywords, "
                    f"{p.name!r} is positional only"
                )
            else:
                self.params.append(p.name)


class Model:
    """A validated model: data sources, inputs and outputs.

    Build with :meth:`from_yaml` or :meth:`from_dict`. Relative data paths resolve against
    ``base_dir`` (the model file's folder for :meth:`from_yaml`).
    """

    def __init__(self, spec: ModelSpec, base_dir: str | PathLike[str] | None = None) -> None:
        self.spec = spec
        self.base_dir = Path(base_dir) if base_dir is not None else Path.cwd()
        self._tables: dict[str, pd.DataFrame] = {}
        self._callables: dict[str, _CallableOutput] = {}
        self._expressions: dict[str, Expression] = {}
        self._distributions: dict[str, Distribution] = {}
        self._correlation: Correlation | None = None
        self._fits: dict[str, FitResult] = {}
        self._constraints: list[Constraint] = []
        self._validate()

    # -- construction -------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], base_dir: str | PathLike[str] | None = None) -> Model:
        if not isinstance(d, Mapping):
            raise ModelError(f"model must be a mapping, got {type(d).__name__}")
        _check_input_values(d.get("inputs"))
        try:
            spec = ModelSpec.model_validate(dict(d))
        except ValidationError as exc:
            raise ModelError(_format_validation_error(exc)) from None
        return cls(spec, base_dir=base_dir)

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> Model:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise ModelError(f"model file not found: {p}") from None
        try:
            d = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader subclass
        except yaml.YAMLError as exc:
            raise ModelError(f"invalid YAML in {p}: {exc}") from None
        if not isinstance(d, dict):
            raise ModelError(f"model file {p} must contain a mapping at the top level")
        return cls.from_dict(d, base_dir=p.parent)

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The model in file form. Python callable outputs are not included."""
        return self.spec.model_dump(mode="json", exclude_unset=True)

    def to_yaml(self, path: str | PathLike[str] | None = None) -> str:
        """Write the model as YAML (to ``path`` if given) and return the text.

        Raises :class:`ModelError` if the model has Python callable outputs.
        """
        if self._callables:
            names = ", ".join(map(repr, self._callables))
            raise ModelError(
                f"output(s) {names} are Python callables and cannot be written to YAML"
            )
        text = yaml_text(self.to_dict())
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """JSON Schema of the model file format."""
        return ModelSpec.model_json_schema()

    # -- accessors ----------------------------------------------------------

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def description(self) -> str:
        return self.spec.description

    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(self.spec.inputs)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(self.spec.outputs) + tuple(self._callables)

    @property
    def decision_names(self) -> tuple[str, ...]:
        return tuple(self.spec.decisions)

    def decisions(self) -> dict[str, float]:
        """Current value of every decision variable, in file order. A decision without a
        ``value`` takes the midpoint of its range (rounded for integers) or its first option."""
        return {
            name: (spec.value if spec.value is not None else _default_value(spec))
            for name, spec in self.spec.decisions.items()
        }

    def constraints(self) -> list[Constraint]:
        """The parsed constraints of the ``optimize`` section (empty without one)."""
        return list(self._constraints)

    def with_decisions(self, values: Mapping[str, Any]) -> Model:
        """A new model with the given decision values set; other decisions keep theirs.

        Values are validated like the file: within the range, whole for integer decisions and
        one of the options for choice decisions. Python callable outputs are kept.
        """
        if not isinstance(values, Mapping):
            raise ModelError(f"decision values must be a mapping, got {type(values).__name__}")
        unknown = [n for n in values if n not in self.spec.decisions]
        if unknown:
            known = ", ".join(self.spec.decisions) or "(none)"
            raise ModelError(
                f"unknown decision(s) {', '.join(map(repr, unknown))}; decisions: {known}"
            )
        decisions = dict(self.spec.decisions)
        for name, raw in values.items():
            spec = decisions[name]
            if isinstance(raw, bool) or not isinstance(raw, int | float | np.integer | np.floating):
                raise ModelError(
                    f"decision {name!r}: value must be a number, got {_short_repr(raw)}"
                )
            value: float = float(raw)
            if isinstance(spec, IntegerDecisionSpec) and float(value).is_integer():
                value = int(value)
            elif isinstance(spec, ChoiceDecisionSpec):
                value = next((o for o in spec.options if o == value), value)
            updated = spec.model_copy(update={"value": value})
            _check_decision(name, updated)
            decisions[name] = updated
        new = copy.copy(self)
        new.spec = self.spec.model_copy(update={"decisions": decisions})
        new._callables = dict(self._callables)
        new._expressions = dict(self._expressions)
        new._constraints = list(self._constraints)
        return new

    def constants(self) -> dict[str, float]:
        """Inputs given as plain numbers."""
        return {k: v for k, v in self.spec.inputs.items() if not isinstance(v, DistributionSpec)}

    def distributions(self) -> dict[str, Distribution]:
        """Uncertain inputs as distributions, in file order, ready for ``sample``."""
        return dict(self._distributions)

    def fits(self) -> dict[str, FitResult]:
        """The :class:`kerteriz.FitResult` of every ``fit`` input, by input name."""
        return dict(self._fits)

    def correlation(self) -> Correlation | None:
        """The rank correlation between inputs, ready for ``sample(..., correlation=...)``,
        or ``None`` when the model has no ``correlations`` section."""
        return self._correlation

    # -- validation ---------------------------------------------------------

    def _table(self, source: str) -> pd.DataFrame:
        """The table of ``source``, read once with the columns every input takes from it.

        If an input names a column the file does not have, the whole table is read so that
        the error lists the columns it has."""
        if source not in self._tables:
            path = self._data_path(source)
            needed = self._needed_columns(source)
            available = set(table_columns(path))
            self._tables[source] = load_table(
                path, needed if needed and all(c in available for c in needed) else None
            )
        return self._tables[source]

    def _needed_columns(self, source: str) -> list[str]:
        """The columns of ``source`` named by ``fit`` and ``empirical`` inputs, in file order."""
        columns: list[str] = []
        for spec in self.spec.inputs.values():
            if not isinstance(spec, DistributionSpec):
                continue
            extra = spec.model_extra or {}
            if extra.get("data") == source and isinstance(extra.get("column"), str):
                columns.append(extra["column"])
        return list(dict.fromkeys(columns))

    def _data_path(self, source: str) -> Path:
        p = Path(self.spec.data[source].path)
        return p if p.is_absolute() else self.base_dir / p

    def _column(self, name: str, source: Any, column: Any) -> np.ndarray:
        if not isinstance(source, str) or not isinstance(column, str):
            raise ModelError(f"input {name!r}: 'data' and 'column' must be names")
        if source not in self.spec.data:
            known = ", ".join(self.spec.data) or "(none)"
            raise ModelError(
                f"input {name!r}: data source {source!r} is not defined; defined sources: {known}"
            )
        try:
            return table_column(self._table(source), column, self._data_path(source))
        except DataSourceError as exc:
            raise ModelError(f"input {name!r}: {exc}") from None

    def _build_fit(self, name: str, d: dict[str, Any]) -> Distribution:
        allowed = {"type", "data", "column", "candidates", "criterion"}
        extra = [k for k in d if k not in allowed]
        if extra:
            raise ModelError(
                f"input {name!r}: unknown key(s) for fit: {', '.join(extra)}; "
                "allowed: data, column, candidates, criterion"
            )
        if "data" not in d or "column" not in d:
            raise ModelError(f"input {name!r}: fit needs both 'data' and 'column'")
        candidates = d.get("candidates")
        if candidates is not None and (
            not isinstance(candidates, list) or not all(isinstance(c, str) for c in candidates)
        ):
            raise ModelError(f"input {name!r}: 'candidates' must be a list of family names")
        criterion = d.get("criterion", "aic")
        values = self._column(name, d["data"], d["column"])
        try:
            result = fit(values, candidates=candidates, criterion=criterion)
        except ValueError as exc:
            raise ModelError(f"input {name!r}: column {d['column']!r}: {exc}") from None
        self._fits[name] = result
        return result.best

    def _build_distribution(self, name: str, spec: DistributionSpec) -> Distribution:
        d = spec.model_dump(mode="json")
        if d["type"] == FIT_TYPE:
            return self._build_fit(name, d)
        if d["type"] == "empirical" and ("data" in d or "column" in d):
            source = d.pop("data", None)
            column = d.pop("column", None)
            if source is None or column is None:
                raise ModelError(f"input {name!r}: empirical data needs both 'data' and 'column'")
            if "values" in d:
                raise ModelError(
                    f"input {name!r}: give either 'values' or 'data' and 'column', not both"
                )
            if len(d) > 1:
                extra = ", ".join(k for k in d if k != "type")
                raise ModelError(f"input {name!r}: unknown key(s) for empirical: {extra}")
            if source not in self.spec.data:
                known = ", ".join(self.spec.data) or "(none)"
                raise ModelError(
                    f"input {name!r}: data source {source!r} is not defined; "
                    f"defined sources: {known}"
                )
            try:
                values = table_column(self._table(source), column, self._data_path(source))
                return Empirical(values)
            except DataSourceError as exc:
                raise ModelError(f"input {name!r}: {exc}") from None
            except ValueError as exc:
                raise ModelError(f"input {name!r}: column {column!r}: {exc}") from None
        try:
            return from_dict(d)
        except ValueError as exc:
            raise ModelError(f"input {name!r}: {exc}") from None

    def _validate(self) -> None:
        spec = self.spec
        for name in spec.inputs:
            _check_name("input", name)
        for name in spec.decisions:
            _check_name("decision", name)
        for name in spec.outputs:
            _check_name("output", name)
        for a, b, kind in (
            (spec.inputs, spec.outputs, "an input and an output"),
            (spec.inputs, spec.decisions, "an input and a decision"),
            (spec.decisions, spec.outputs, "a decision and an output"),
        ):
            clash = [n for n in b if n in a]
            if clash:
                raise ModelError(f"name(s) {', '.join(map(repr, clash))} used for both {kind}")
        for name, decision in spec.decisions.items():
            _check_decision(name, decision)

        for name, value in spec.inputs.items():
            if isinstance(value, DistributionSpec):
                self._distributions[name] = self._build_distribution(name, value)
            elif not np.isfinite(value):
                raise ModelError(f"input {name!r}: constant must be finite, got {value}")

        self._correlation = self._build_correlation()

        for name, text in spec.outputs.items():
            try:
                self._expressions[name] = parse(text)
            except ValueError as exc:
                raise ModelError(f"output {name!r}: {exc}") from None

        known = set(spec.inputs) | set(spec.decisions) | set(spec.outputs)
        for name, expr in self._expressions.items():
            unknown = [n for n in expr.names if n not in known]
            if unknown:
                raise ModelError(
                    f"output {name!r} uses undefined name(s) {', '.join(map(repr, unknown))}"
                )
        self._order = self._dependency_order()
        self._constraints = self._build_optimize(known)

    def _build_optimize(self, known: set[str]) -> list[Constraint]:
        opt = self.spec.optimize
        if opt is None:
            return []
        if not self.spec.decisions:
            raise ModelError("optimize: the model has no decisions to optimize")
        objective = opt.objective
        if objective.output is None and objective.probability is None:
            raise ModelError("optimize: the objective needs an output or a probability")
        if objective.output is not None and objective.probability is not None:
            raise ModelError(
                "optimize: the objective takes either an output or a probability, not both"
            )
        if objective.statistic is not None and objective.probability is not None:
            raise ModelError(
                "optimize: a probability objective takes no statistic; the statistic belongs "
                "to an output objective"
            )
        objective_names: tuple[str, ...]
        if objective.output is not None:
            if objective.output not in self.spec.outputs:
                outputs = ", ".join(self.spec.outputs) or "(none)"
                raise ModelError(
                    f"optimize: objective output {objective.output!r} is not an output; "
                    f"outputs: {outputs}"
                )
            if objective.statistic is not None:
                try:
                    check_statistic(objective.statistic)
                except ValueError as exc:
                    raise ModelError(f"optimize: objective: {exc}") from None
            objective_names = (objective.output,)
            label = objective.output
        else:
            assert objective.probability is not None
            try:
                condition = parse_condition(objective.probability)
            except ValueError as exc:
                raise ModelError(f"optimize: objective: {exc}") from None
            unknown = [n for n in condition.names if n not in known]
            if unknown:
                raise ModelError(
                    f"optimize: objective probability {condition.source!r} uses undefined "
                    f"name(s) {', '.join(map(repr, unknown))}"
                )
            objective_names = condition.names
            label = condition.source
        constraints = []
        for i, text in enumerate(opt.constraints):
            try:
                c = parse_constraint(text)
            except ValueError as exc:
                raise ModelError(f"optimize: constraint {i + 1}: {exc}") from None
            unknown = [n for n in c.names if n not in known]
            if unknown:
                raise ModelError(
                    f"optimize: constraint {c.source!r} uses undefined name(s) "
                    f"{', '.join(map(repr, unknown))}"
                )
            constraints.append(c)
        has_statistic = objective.statistic is not None or objective.probability is not None
        try:
            stochastic = check_uncertainty(
                label, objective_names, has_statistic, constraints, self._uncertain_names()
            )
        except ValueError as exc:
            raise ModelError(f"optimize: {exc}") from None
        if opt.simulation is not None and not stochastic:
            raise ModelError(
                "optimize: the simulation settings are used only when the objective has a "
                "statistic or a probability or a constraint uses a statistic function; "
                "without them the inputs are held at their means"
            )
        return constraints

    def _uncertain_names(self) -> set[str]:
        """Distribution inputs and the outputs that depend on them, directly or through other
        outputs. A Python callable output depends on its parameters (on every input when it
        takes ``**kwargs``)."""
        uncertain = set(self._distributions)
        for name in self._order:
            if name in self._expressions:
                used: Sequence[str] = self._expressions[name].names
            else:
                co = self._callables[name]
                used = list(co.params) + (list(self._distributions) if co.var_keyword else [])
            if any(n in uncertain for n in used):
                uncertain.add(name)
        return uncertain

    def _build_correlation(self) -> Correlation | None:
        c = self.spec.correlations
        if c is None:
            return None
        for pair in c.pairs:
            a, b = pair.between
            for name in (a, b):
                if name not in self.spec.inputs:
                    raise ModelError(f"correlations: pair {a}-{b}: {name!r} is not an input")
                if name not in self._distributions:
                    raise ModelError(
                        f"correlations: pair {a}-{b}: input {name!r} is a constant and "
                        "cannot be correlated"
                    )
        used = {name for pair in c.pairs for name in pair.between}
        names = [n for n in self._distributions if n in used]
        pairs = [(p.between[0], p.between[1], p.value) for p in c.pairs]
        try:
            return Correlation.from_pairs(names, pairs, c.method, c.df, c.adjust)
        except ValueError as exc:
            raise ModelError(f"correlations: {exc}") from None

    def _dependencies(self) -> dict[str, list[str]]:
        outputs = set(self.output_names)
        deps: dict[str, list[str]] = {}
        for name, expr in self._expressions.items():
            deps[name] = [n for n in expr.names if n in outputs]
        for name, co in self._callables.items():
            deps[name] = [n for n in co.params if n in outputs]
        return deps

    def _dependency_order(self) -> list[str]:
        try:
            return list(TopologicalSorter(self._dependencies()).static_order())
        except CycleError as exc:
            cycle = exc.args[1]
            raise ModelError(
                f"circular reference between outputs: {' -> '.join(reversed(cycle))}"
            ) from None

    # -- Python callable outputs -------------------------------------------

    def add_output(self, name: str, function: Callable[..., Any]) -> Model:
        """Add an output computed by a Python function.

        The function's parameter names say which inputs and outputs it receives, as keyword
        arrays. A function with ``**kwargs`` also receives every input. Such outputs cannot be
        written to YAML.
        """
        _check_name("output", name)
        if name in self.spec.inputs or name in self.spec.decisions or name in self.output_names:
            raise ModelError(f"name {name!r} is already used by an input, decision or output")
        co = _CallableOutput(name, function)
        known = set(self.spec.inputs) | set(self.spec.decisions) | set(self.output_names)
        unknown = [p for p in co.params if p not in known and p != name]
        if name in co.params:
            raise ModelError(f"circular reference between outputs: {name} -> {name}")
        if unknown:
            raise ModelError(
                f"output {name!r}: function parameter(s) {', '.join(map(repr, unknown))} "
                "do not name an input, decision or output"
            )
        self._callables[name] = co
        self._order = self._dependency_order()
        return self

    # -- evaluation ---------------------------------------------------------

    def evaluate(
        self, samples: Mapping[str, Any], decisions: Mapping[str, Any] | None = None
    ) -> dict[str, np.ndarray]:
        """Evaluate every output for the given input arrays.

        ``samples`` maps each distribution input to a 1D array (for example the result of
        ``sample(model.distributions(), n)``). Constants and the current decision values are
        added automatically. ``decisions`` overrides decision values for this call, each a
        number or a 1D array (one value per row). Returns a dict of output name to 1D array,
        in declaration order.
        """
        missing = [n for n in self._distributions if n not in samples]
        if missing:
            raise ModelError(f"missing samples for input(s) {', '.join(map(repr, missing))}")
        extra = [n for n in samples if n not in self._distributions]
        if extra:
            raise ModelError(
                f"samples given for unknown or constant name(s) {', '.join(map(repr, extra))}"
            )
        arrays = {n: np.asarray(samples[n]) for n in self._distributions}
        chosen: dict[str, Any] = self.decisions()
        if decisions:
            unknown = [n for n in decisions if n not in chosen]
            if unknown:
                raise ModelError(f"unknown decision(s) {', '.join(map(repr, unknown))}")
            for name, value in decisions.items():
                v = np.asarray(value, dtype=float)
                if v.ndim > 1:
                    raise ModelError(f"decision {name!r}: values must be a number or a 1D array")
                chosen[name] = v if v.ndim == 1 else float(v)
        lengths = {a.shape for a in arrays.values()}
        lengths |= {v.shape for v in chosen.values() if isinstance(v, np.ndarray)}
        if any(len(s) != 1 for s in lengths) or len({s[0] for s in lengths}) > 1:
            raise ModelError("all sample and decision arrays must be 1D and of equal length")
        n = next(iter(lengths))[0] if lengths else 1

        env: dict[str, Any] = dict(arrays)
        env.update(self.constants())
        env.update(chosen)
        inputs = dict(env)
        for name in self._order:
            if name in self._expressions:
                value = self._expressions[name].evaluate(env)
            else:
                co = self._callables[name]
                kwargs = dict(inputs) if co.var_keyword else {}
                kwargs.update({p: env[p] for p in co.params if p in env})
                value = np.asarray(co.function(**kwargs))
            try:
                env[name] = np.broadcast_to(value, (n,)).copy()
            except ValueError:
                raise ModelError(
                    f"output {name!r} has shape {np.shape(value)}, expected ({n},)"
                ) from None
        return {name: env[name] for name in self.output_names}

    def __repr__(self) -> str:
        decisions = f", decisions={list(self.decision_names)}" if self.spec.decisions else ""
        return (
            f"Model(name={self.name!r}, inputs={list(self.input_names)}{decisions}, "
            f"outputs={list(self.output_names)})"
        )


def write_json_schema(path: str | PathLike[str]) -> None:
    """Write the model JSON Schema to ``path``."""
    text = json.dumps(Model.json_schema(), indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
