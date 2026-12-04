"""Influence diagrams: decisions, chance events, values and what is known when deciding.

Example file::

    name: drill_or_not
    objective: maximize
    parameters:
      p_oil: 0.4
      drill_cost: 70
    nodes:
      Oil:
        type: chance
        outcomes: {oil: p_oil, dry: 1 - p_oil}
      Drill:
        type: decision
        options: [drill, walk_away]
      Profit:
        type: value
        given: [Drill, Oil]
        table:
          - {when: {Drill: drill, Oil: oil}, value: 250 - drill_cost}
          - {when: {Drill: drill, Oil: dry}, value: -drill_cost}
          - {when: {Drill: walk_away}, value: 0}

Decisions are made in file order. A decision knows every earlier decision and everything those
decisions knew, plus the chance nodes in its own ``informed_by``. Chance and value nodes depend
on the nodes in their ``given``; each table row applies to the parent states that match its
``when``, and a parent left out of ``when`` matches any state. The total value is the sum of
all value nodes.

A diagram is solved by converting it to a :class:`kerteriz.DecisionTree`.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kerteriz.decision_tree import (
    PROBABILITY_TOLERANCE,
    Number,
    ParameterDistributionSpec,
    Quantity,
    TreeError,
    _check_parameter_values,
    _is_number,
    _parameter_values,
)
from kerteriz.distributions import Distribution
from kerteriz.expressions import Expression, parse
from kerteriz.model import ModelError, _UniqueKeyLoader

__all__ = [
    "ChanceNodeSpec",
    "DecisionNodeSpec",
    "DiagramError",
    "DiagramSpec",
    "InfluenceDiagram",
    "OutcomeRowSpec",
    "ValueNodeSpec",
    "ValueRowSpec",
]

RESERVED_CHARACTERS = "/|=,"  # kept out of names: they build paths and tree node names


class DiagramError(ValueError):
    """An influence diagram file or definition is invalid."""


# ---------------------------------------------------------------------------
# File format (pydantic)
# ---------------------------------------------------------------------------


class DecisionNodeSpec(BaseModel):
    """A decision: one of ``options`` is chosen."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["decision"] = Field(description="Node type.")
    options: list[str] = Field(description="At least two options.", min_length=2)
    informed_by: list[str] = Field(
        default_factory=list,
        description="Chance nodes whose outcome is known when this decision is made, in "
        "addition to what earlier decisions knew.",
    )


class OutcomeRowSpec(BaseModel):
    """A row of a chance node table: outcome probabilities for the matching parent states."""

    model_config = ConfigDict(extra="forbid")

    when: dict[str, str] = Field(
        default_factory=dict,
        description="Parent name to state. A parent left out matches any state.",
    )
    outcomes: dict[str, Quantity] = Field(
        description="Outcome name to probability, a number or an expression over the "
        "parameters. Outcomes left out have probability 0.",
        min_length=1,
    )


class ChanceNodeSpec(BaseModel):
    """An uncertain event: ``outcomes`` without parents, a ``table`` with ``given``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["chance"] = Field(description="Node type.")
    given: list[str] = Field(
        default_factory=list, description="Decision and chance nodes this event depends on."
    )
    outcomes: dict[str, Quantity] | None = Field(
        default=None,
        description="Without given: outcome name to probability.",
        min_length=1,
    )
    table: list[OutcomeRowSpec] | None = Field(
        default=None,
        description="With given: rows of outcome probabilities. Every combination of parent "
        "states must match exactly one row.",
        min_length=1,
    )


class ValueRowSpec(BaseModel):
    """A row of a value node table: the amount for the matching parent states."""

    model_config = ConfigDict(extra="forbid")

    when: dict[str, str] = Field(
        default_factory=dict,
        description="Parent name to state. A parent left out matches any state.",
    )
    value: Quantity = Field(description="A number or an expression over the parameters.")


class ValueNodeSpec(BaseModel):
    """An amount that adds to the total value: ``value`` without parents, a ``table`` with
    ``given``."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["value"] = Field(description="Node type.")
    given: list[str] = Field(
        default_factory=list, description="Decision and chance nodes the amount depends on."
    )
    value: Quantity | None = Field(
        default=None, description="Without given: a number or an expression."
    )
    table: list[ValueRowSpec] | None = Field(
        default=None,
        description="With given: rows of amounts. Every combination of parent states must "
        "match exactly one row.",
        min_length=1,
    )


NodeSpec = Annotated[DecisionNodeSpec | ChanceNodeSpec | ValueNodeSpec, Field(discriminator="type")]


class DiagramSpec(BaseModel):
    """The influence diagram file format."""

    model_config = ConfigDict(
        extra="forbid",
        title="kerteriz influence diagram",
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"},
    )

    name: str = Field(description="Diagram name.", min_length=1)
    objective: Literal["maximize", "minimize"] = Field(
        default="maximize", description="Whether decisions maximize or minimize the total value."
    )
    parameters: dict[str, Number | ParameterDistributionSpec] = Field(
        default_factory=dict,
        description="Named parameters used in probabilities and values: a plain number, or a "
        "distribution dict, which contributes its mean.",
    )
    nodes: dict[str, NodeSpec] = Field(  # type: ignore[valid-type]
        description="Node name to node. Decisions are made in the order they are listed."
    )


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(
            str(p) for p in err["loc"] if not str(p).startswith(("constrained-", "function-"))
        )
        lines.append(f"  {loc or '(root)'}: {err['msg']}")
    return "invalid influence diagram:\n" + "\n".join(lines)


def _states_text(states: Mapping[str, str]) -> str:
    return ", ".join(f"{k}={v}" for k, v in states.items())


# ---------------------------------------------------------------------------
# InfluenceDiagram
# ---------------------------------------------------------------------------


class InfluenceDiagram:
    """A validated influence diagram. Build with :meth:`from_yaml` or :meth:`from_dict`."""

    def __init__(self, spec: DiagramSpec) -> None:
        self.spec = spec
        self._distributions: dict[str, Distribution] = {}
        self._base: dict[str, float] = {}
        # node -> outcome names (chance) or options (decision)
        self._states: dict[str, list[str]] = {}
        # node -> parent state tuple -> index of the matching table row
        self._rows: dict[str, dict[tuple[str, ...], int]] = {}
        # node -> compiled probabilities per row (chance) or value per row (value)
        self._probabilities: dict[str, list[dict[str, Expression | float]]] = {}
        self._values: dict[str, list[Expression | float]] = {}
        self._check()
        self._evaluate(self._base)

    # -- construction -------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> InfluenceDiagram:
        if not isinstance(d, Mapping):
            raise DiagramError(f"influence diagram must be a mapping, got {type(d).__name__}")
        try:
            _check_parameter_values(d.get("parameters"))
        except TreeError as exc:
            raise DiagramError(str(exc)) from None
        try:
            spec = DiagramSpec.model_validate(dict(d))
        except ValidationError as exc:
            raise DiagramError(_format_validation_error(exc)) from None
        return cls(spec)

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> InfluenceDiagram:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise DiagramError(f"influence diagram file not found: {p}") from None
        try:
            d = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader subclass
        except (ModelError, yaml.YAMLError) as exc:
            raise DiagramError(f"invalid YAML in {p}: {exc}") from None
        if not isinstance(d, dict):
            raise DiagramError(
                f"influence diagram file {p} must contain a mapping at the top level"
            )
        return cls.from_dict(d)

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The diagram in file form."""
        return self.spec.model_dump(mode="json", exclude_unset=True)

    def to_yaml(self, path: str | PathLike[str] | None = None) -> str:
        """Write the diagram as YAML (to ``path`` if given) and return the text."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """JSON Schema of the influence diagram file format."""
        return DiagramSpec.model_json_schema()

    # -- accessors ----------------------------------------------------------

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def objective(self) -> str:
        return self.spec.objective

    @property
    def parameters(self) -> dict[str, float]:
        """The base parameter values: numbers, and the mean of each distribution."""
        return dict(self._base)

    def distributions(self) -> dict[str, Distribution]:
        """Name to distribution of the uncertain parameters."""
        return dict(self._distributions)

    def nodes(self, type: str | None = None) -> list[str]:
        """Node names in file order, optionally only those of one ``type``."""
        return [n for n, s in self.spec.nodes.items() if type is None or s.type == type]

    def states(self, node: str) -> list[str]:
        """Options of a decision or outcomes of a chance node."""
        if node not in self._states:
            raise DiagramError(f"{node!r} is not a decision or chance node")
        return list(self._states[node])

    def knowledge(self, decision: str) -> list[str]:
        """Chance nodes known when ``decision`` is made, in file order: those in its
        ``informed_by`` and in that of every earlier decision."""
        decisions = self.nodes("decision")
        if decision not in decisions:
            raise DiagramError(f"{decision!r} is not a decision node")
        known: set[str] = set()
        for d in decisions[: decisions.index(decision) + 1]:
            known.update(self.spec.nodes[d].informed_by)
        return [n for n in self.nodes("chance") if n in known]

    # -- validation ---------------------------------------------------------

    def _check(self) -> None:
        try:
            self._distributions, self._base = _parameter_values(self.spec.parameters)
        except TreeError as exc:
            raise DiagramError(str(exc)) from None
        nodes = self.spec.nodes
        for name in nodes:
            _check_name("node name", name, name)
        decisions = self.nodes("decision")
        if not decisions:
            raise DiagramError("an influence diagram needs at least one decision node")
        if not self.nodes("value"):
            raise DiagramError("an influence diagram needs at least one value node")

        # fields and states
        for name, node in nodes.items():
            if isinstance(node, DecisionNodeSpec):
                _check_unique(name, "option", node.options)
                for option in node.options:
                    _check_name("option", option, name)
                self._states[name] = list(node.options)
            elif isinstance(node, ChanceNodeSpec):
                _check_form(name, node.given, node.outcomes, node.table, "outcomes")
                rows = (
                    [node.outcomes]
                    if node.outcomes is not None
                    else [r.outcomes for r in node.table or []]
                )
                states = list(dict.fromkeys(o for row in rows for o in row))
                for state in states:
                    _check_name("outcome", state, name)
                self._states[name] = states
            else:
                _check_form(name, node.given, node.value, node.table, "value")

        # references
        for name, node in nodes.items():
            if isinstance(node, DecisionNodeSpec):
                _check_unique(name, "informed_by entry", node.informed_by)
                for other in node.informed_by:
                    if other not in nodes:
                        raise DiagramError(f"{name}: informed_by names unknown node {other!r}")
                    if nodes[other].type != "chance":
                        raise DiagramError(
                            f"{name}: informed_by names {other!r}, a {nodes[other].type} node; "
                            "only chance nodes can inform a decision (earlier decisions are "
                            "known anyway)"
                        )
                continue
            _check_unique(name, "parent", node.given)
            for parent in node.given:
                if parent == name:
                    raise DiagramError(f"{name}: lists itself in given")
                if parent not in nodes:
                    raise DiagramError(f"{name}: given names unknown node {parent!r}")
                if nodes[parent].type == "value":
                    raise DiagramError(
                        f"{name}: given names {parent!r}, a value node; value nodes cannot be "
                        "parents"
                    )
            for i, row in enumerate(node.table or []):
                for parent, state in row.when.items():
                    if parent not in node.given:
                        raise DiagramError(
                            f"{name}: table[{i}]: when names {parent!r}, which is not in given"
                        )
                    if state not in self._states[parent]:
                        raise DiagramError(
                            f"{name}: table[{i}]: {parent!r} has no state {state!r}; its states "
                            f"are: {', '.join(self._states[parent])}"
                        )

        self._check_cycles()

        # information: an observed event must not depend on this decision or a later one
        for i, decision in enumerate(decisions):
            for chance in nodes[decision].informed_by:
                later = [d for d in decisions[i:] if d in self._ancestors(chance)]
                if later:
                    which = "this decision" if later[0] == decision else "a later decision"
                    raise DiagramError(
                        f"{decision}: informed_by names {chance!r}, which depends on "
                        f"{which}, {later[0]!r}; an event cannot be known before the "
                        "decisions it depends on"
                    )

        # tables cover every parent combination exactly once; compile expressions
        for name, node in nodes.items():
            if isinstance(node, DecisionNodeSpec):
                continue
            if node.table is not None:
                self._rows[name] = self._match_rows(name, node.given, node.table)
            if isinstance(node, ChanceNodeSpec):
                rows = (
                    [node.outcomes]
                    if node.outcomes is not None
                    else [r.outcomes for r in node.table or []]
                )
                self._probabilities[name] = [
                    {
                        o: self._compile(f"{_where(name, node, i)}: probability of {o!r}", q)
                        for o, q in row.items()
                    }
                    for i, row in enumerate(rows)
                ]
            else:
                quantities = [node.value] if node.table is None else [r.value for r in node.table]
                self._values[name] = [
                    self._compile(f"{_where(name, node, i)}: value", q)
                    for i, q in enumerate(quantities)
                ]

    def _parents(self, name: str) -> list[str]:
        node = self.spec.nodes[name]
        return [] if isinstance(node, DecisionNodeSpec) else list(node.given)

    def _ancestors(self, name: str) -> set[str]:
        """Every node ``name`` depends on through ``given``, directly or indirectly."""
        seen: set[str] = set()
        stack = self._parents(name)
        while stack:
            node = stack.pop()
            if node not in seen:
                seen.add(node)
                stack.extend(self._parents(node))
        return seen

    def _check_cycles(self) -> None:
        state: dict[str, int] = {}  # 1 visiting, 2 done
        trail: list[str] = []

        def visit(node: str) -> None:
            state[node] = 1
            trail.append(node)
            for parent in self._parents(node):
                if state.get(parent) == 1:
                    cycle = trail[trail.index(parent) :] + [parent]
                    raise DiagramError(
                        "cycle in the dependencies: "
                        + " <- ".join(cycle)
                        + " (each node is given the next)"
                    )
                if parent not in state:
                    visit(parent)
            trail.pop()
            state[node] = 2

        for node in self.spec.nodes:
            if node not in state:
                visit(node)

    def _match_rows(
        self, name: str, given: list[str], table: list[Any]
    ) -> dict[tuple[str, ...], int]:
        matches: dict[tuple[str, ...], int] = {}
        for combo in itertools.product(*(self._states[p] for p in given)):
            hits = [
                i
                for i, row in enumerate(table)
                if all(combo[given.index(p)] == s for p, s in row.when.items())
            ]
            states = _states_text(dict(zip(given, combo, strict=True)))
            if not hits:
                raise DiagramError(f"{name}: no table row matches {states}")
            if len(hits) > 1:
                rows = " and ".join(f"table[{i}]" for i in hits)
                raise DiagramError(f"{name}: {rows} both match {states}; exactly one must")
            matches[combo] = hits[0]
        return matches

    def _compile(self, what: str, quantity: Quantity) -> Expression | float:
        if not isinstance(quantity, str):
            return float(quantity)
        try:
            expr = parse(quantity)
        except ValueError as exc:
            raise DiagramError(f"{what}: {exc}") from None
        unknown = [n for n in expr.names if n not in self.spec.parameters]
        if unknown:
            known = ", ".join(self.spec.parameters) or "none"
            raise DiagramError(
                f"{what} {quantity!r} uses unknown name(s) "
                f"{', '.join(map(repr, unknown))}; parameters are: {known}"
            )
        return expr

    # -- evaluation ---------------------------------------------------------

    def _resolve_parameters(self, overrides: Mapping[str, Any] | None) -> dict[str, float]:
        params = {k: float(v) for k, v in self._base.items()}
        if overrides is None:
            return params
        if not isinstance(overrides, Mapping):
            raise DiagramError(f"parameters must be a mapping, got {type(overrides).__name__}")
        for name, value in overrides.items():
            if name not in params:
                known = ", ".join(params) or "none"
                raise DiagramError(f"unknown parameter {name!r}; parameters are: {known}")
            if not _is_number(value):
                raise DiagramError(f"parameter {name!r} must be a finite number, got {value!r}")
            params[name] = float(value)
        return params

    def _evaluate(
        self, params: Mapping[str, float]
    ) -> tuple[dict[str, list[list[float]]], dict[str, list[float]]]:
        """Evaluate every table: per chance node, per row, the probability of each outcome
        (in the order of :meth:`states`); per value node, per row, the amount."""
        probabilities: dict[str, list[list[float]]] = {}
        for name, rows in self._probabilities.items():
            node = self.spec.nodes[name]
            evaluated = []
            for i, row in enumerate(rows):
                where = _where(name, node, i)
                probs = []
                for outcome in self._states[name]:
                    p = 0.0
                    if outcome in row:
                        p = _number(row[outcome], params, f"{where}: probability of {outcome!r}")
                        if not 0 <= p <= 1:
                            raise DiagramError(
                                f"{where}: probability of {outcome!r} is {p:g}, outside 0 to 1"
                            )
                    probs.append(p)
                total = math.fsum(probs)
                if abs(total - 1) > PROBABILITY_TOLERANCE:
                    raise DiagramError(f"{where}: probabilities sum to {total:.12g}, not 1")
                evaluated.append(probs)
            probabilities[name] = evaluated
        values = {
            name: [
                _number(v, params, f"{_where(name, self.spec.nodes[name], i)}: value")
                for i, v in enumerate(rows)
            ]
            for name, rows in self._values.items()
        }
        return probabilities, values

    def __repr__(self) -> str:
        counts = {t: len(self.nodes(t)) for t in ("decision", "chance", "value")}
        return (
            f"InfluenceDiagram(name={self.name!r}, objective={self.objective!r}, "
            f"decisions={counts['decision']}, chance={counts['chance']}, "
            f"values={counts['value']})"
        )


def _check_name(kind: str, name: str, node: str) -> None:
    if not name or name != name.strip():
        raise DiagramError(f"{node}: {kind} {name!r} must be non-empty without outer spaces")
    bad = [c for c in RESERVED_CHARACTERS if c in name]
    if bad:
        raise DiagramError(f"{node}: {kind} {name!r} must not contain {', '.join(map(repr, bad))}")


def _check_unique(node: str, kind: str, items: list[str]) -> None:
    seen: set[str] = set()
    for item in items:
        if item in seen:
            raise DiagramError(f"{node}: duplicate {kind} {item!r}")
        seen.add(item)


def _check_form(name: str, given: list[str], single: Any, table: Any, field: str) -> None:
    if given:
        if table is None or single is not None:
            raise DiagramError(f"{name}: a node with given needs a table and no {field}")
    elif table is not None or single is None:
        raise DiagramError(f"{name}: a node without given needs {field} and no table")


def _where(name: str, node: Any, row: int) -> str:
    return name if node.table is None else f"{name}: table[{row}]"


def _number(compiled: Expression | float, params: Mapping[str, float], what: str) -> float:
    if isinstance(compiled, float):
        value = compiled
    else:
        arr = compiled.evaluate(params)
        if arr.ndim != 0:
            raise DiagramError(f"{what} {compiled.source!r} does not evaluate to a single number")
        value = float(arr)
    if not math.isfinite(value):
        raise DiagramError(f"{what} evaluates to {value}, not a finite number")
    return value


def write_json_schema(path: str | PathLike[str]) -> None:
    """Write the influence diagram JSON Schema to ``path``."""
    text = json.dumps(InfluenceDiagram.json_schema(), indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
