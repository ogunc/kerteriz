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
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from kerteriz.decision_tree import (
    PROBABILITY_TOLERANCE,
    DecisionTree,
    Number,
    ParameterDistributionSpec,
    Quantity,
    Solution,
    TreeError,
    _check_parameter_values,
    _dot_quote,
    _is_number,
    _parameter_values,
)
from kerteriz.distributions import Distribution
from kerteriz.expressions import Expression, parse
from kerteriz.model import ModelError, _UniqueKeyLoader

if TYPE_CHECKING:
    from kerteriz.charts import Chart

__all__ = [
    "ChanceNodeSpec",
    "DecisionNodeSpec",
    "DiagramError",
    "DiagramSpec",
    "InfluenceDiagram",
    "InformationValue",
    "OutcomeRowSpec",
    "ValueNodeSpec",
    "ValueRowSpec",
]

RESERVED_CHARACTERS = "/|=,"  # kept out of names: they build paths and tree node names
MAX_COMBINATIONS = 200_000  # limit of the joint enumeration of chance nodes and decisions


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
        # tree layout: node order of the tree, and the nodes the joint enumeration covers
        self._sequence: list[str] = []
        self._joint_chance: list[str] = []
        self._joint_decisions: list[str] = []
        self._check()
        self._layout()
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

    # -- conversion to a decision tree ----------------------------------------

    def _layout(self) -> None:
        """Order of the tree and the extent of the joint enumeration; checks the size limit."""
        nodes = self.spec.nodes
        chance = self.nodes("chance")
        placed: list[str] = []
        sequence: list[str] = []
        for decision in self.nodes("decision"):
            observed = [c for c in chance if c in nodes[decision].informed_by]
            new = [c for c in observed if c not in placed]
            placed.extend(new)
            sequence.extend(new)
            sequence.append(decision)
        relevant: set[str] = set()
        for value in self.nodes("value"):
            relevant.update(a for a in self._ancestors(value) if nodes[a].type == "chance")
        rest = [c for c in chance if c in relevant and c not in placed]
        sequence.extend(rest)
        placed.extend(rest)

        needed = set(placed)
        for c in placed:
            needed.update(a for a in self._ancestors(c) if nodes[a].type == "chance")
        self._sequence = sequence
        self._joint_chance = [c for c in chance if c in needed]
        self._joint_decisions = [
            d
            for d in self.nodes("decision")
            if any(d in self._parents(c) for c in self._joint_chance)
        ]
        size = math.prod(len(self._states[n]) for n in self._joint_chance + self._joint_decisions)
        if size > MAX_COMBINATIONS:
            raise DiagramError(
                f"the joint enumeration of chance nodes {', '.join(self._joint_chance)}"
                + (
                    f" and decisions {', '.join(self._joint_decisions)}"
                    if self._joint_decisions
                    else ""
                )
                + f" has {size} combinations, more than the limit of {MAX_COMBINATIONS}"
            )

    def _joint(self, probabilities: Mapping[str, list[list[float]]]) -> _Joint:
        """Enumerate every combination of chance states, with its probability for every
        combination of the decisions the chance nodes depend on."""
        chance, decisions = self._joint_chance, self._joint_decisions
        index = np.array(
            list(itertools.product(*(range(len(self._states[c])) for c in chance))),
            dtype=np.intp,
        ).reshape(-1, len(chance))
        joint: dict[tuple[int, ...], np.ndarray] = {}
        for combo in itertools.product(*(range(len(self._states[d])) for d in decisions)):
            p = np.ones(len(index))
            for j, node in enumerate(chance):
                rows = probabilities[node]
                parents = self._parents(node)
                if not parents:
                    p *= np.asarray(rows[0])[index[:, j]]
                    continue
                config = np.zeros(len(index), dtype=np.intp)
                for parent in parents:
                    state = (
                        combo[decisions.index(parent)]
                        if parent in decisions
                        else index[:, chance.index(parent)]
                    )
                    config = config * len(self._states[parent]) + state
                table = np.array(
                    [
                        rows[self._rows[node][states]]
                        for states in itertools.product(*(self._states[q] for q in parents))
                    ]
                )
                p *= table[config, index[:, j]]
            joint[combo] = p
        return _Joint(self._states, chance, decisions, index, joint)

    def to_tree(self, parameters: Mapping[str, float] | None = None) -> DecisionTree:
        """Convert the diagram to a :class:`kerteriz.DecisionTree` with numeric values and
        probabilities, using the base parameter values or ``parameters`` overriding them.

        The tree takes, for each decision in file order, the chance nodes it observes that are
        not yet placed and then the decision; after the last decision, the remaining chance
        nodes that a value node depends on. Chance probabilities are conditional on
        everything earlier on the path, so observing an event that depends on an unobserved one
        reverses the dependence by Bayes' rule. Outcomes with probability 0 are dropped, and a
        chance node with a single remaining outcome is folded into the path. A chance node with
        no decision after it is left out of a path when no value amount still open on that path
        changes with its outcome (``walk_away`` in the example ends at once). Each value node's
        amount is placed on the earliest branch where all its parents are known.
        """
        params = self._resolve_parameters(parameters)
        probabilities, values = self._evaluate(params)
        joint = self._joint(probabilities)
        nodes = self.spec.nodes
        value_nodes = self.nodes("value")

        def amount(name: str, known: Mapping[str, str]) -> float:
            given = self._parents(name)
            if not given:
                return values[name][0]
            return values[name][self._rows[name][tuple(known[p] for p in given)]]

        last_decision = max(
            i for i, n in enumerate(self._sequence) if isinstance(nodes[n], DecisionNodeSpec)
        )

        def matters(name: str, known: Mapping[str, str]) -> bool:
            """Whether an open value amount changes with the outcome of chance node ``name``."""
            for value in value_nodes:
                given = self._parents(value)
                if name not in given or all(p in known for p in given):
                    continue
                others = [p for p in given if p not in known and p != name]
                for combo in itertools.product(*(self._states[p] for p in others)):
                    fixed = {**known, **dict(zip(others, combo, strict=True))}
                    amounts = {amount(value, {**fixed, name: s}) for s in self._states[name]}
                    if len(amounts) > 1:
                        return True
            return False

        def newly_known(before: Mapping[str, str], after: Mapping[str, str]) -> float:
            total = 0.0
            for name in value_nodes:
                given = self._parents(name)
                if given and all(p in after for p in given) and not all(p in before for p in given):
                    total += amount(name, after)
            return total

        def label(name: str, known: Mapping[str, str]) -> str:
            return f"{name} | {_states_text(known)}" if known else name

        def build(
            k: int, known: dict[str, str], carried: float, filler: dict[str, str]
        ) -> tuple[dict | None, float]:
            # ``known``: states on the path, which condition the probabilities. ``filler``: an
            # arbitrary state for each chance node left out of the path; no open value amount
            # changes with it, so it only completes the lookups of those amounts.
            if k == len(self._sequence):
                return None, carried
            name = self._sequence[k]
            node = nodes[name]
            lookup = {**filler, **known}
            choices: list[tuple[str, float | None]]
            if isinstance(node, DecisionNodeSpec):
                choices = [(option, None) for option in node.options]
            else:
                if k > last_decision and not matters(name, lookup):  # prune: nothing depends on it
                    filled = {**filler, name: self._states[name][0]}
                    after = {**filled, **known}
                    return build(k + 1, known, carried + newly_known(lookup, after), filled)
                probs = joint.conditional(name, known)
                choices = [
                    (s, float(p)) for s, p in zip(self._states[name], probs, strict=True) if p > 0
                ]
                if len(choices) == 1:  # a certain outcome: fold it into the path
                    after = {**known, name: choices[0][0]}
                    return build(
                        k + 1, after, carried + newly_known(lookup, {**filler, **after}), filler
                    )
            branches = []
            for state, probability in choices:
                after = {**known, name: state}
                child, extra = build(k + 1, after, 0.0, filler)
                branch: dict[str, Any] = {"name": state}
                if probability is not None:
                    branch["probability"] = probability
                branch["value"] = carried + newly_known(lookup, {**filler, **after}) + extra
                if child is not None:
                    branch["node"] = child
                branches.append(branch)
            return {"type": node.type, "name": label(name, known), "branches": branches}, 0.0

        start = sum(amount(n, {}) for n in value_nodes if not self._parents(n))
        root, _ = build(0, {}, start, {})
        assert root is not None  # there is always a decision node
        return DecisionTree.from_dict(
            {"name": self.name, "objective": self.objective, "tree": root}
        )

    # -- solving and analysis -----------------------------------------------

    def solve(
        self, parameters: Mapping[str, float] | None = None, **options: Any
    ) -> tuple[Solution, DecisionTree]:
        """Convert the diagram to a tree with :meth:`to_tree` and solve it.

        Returns the tree's :class:`kerteriz.Solution` and the tree itself. ``options`` are
        passed to :meth:`kerteriz.DecisionTree.solve`, for example ``utility="exponential"``
        and ``risk_tolerance``.
        """
        tree = self.to_tree(parameters)
        return tree.solve(**options), tree

    def value_of_information(
        self,
        chance: str,
        decision: str | None = None,
        parameters: Mapping[str, float] | None = None,
    ) -> InformationValue:
        """Gain in value when ``chance`` is known before ``decision`` (default: the first
        decision) is made.

        The chance node is added to the decision's ``informed_by`` and the changed diagram is
        solved. The gain is 0 when the decision already knows the node. Raises
        :class:`DiagramError` when the change would make the diagram invalid, for example when
        the chance node depends on that decision or a later one.
        """
        if chance not in self.nodes("chance"):
            raise DiagramError(f"{chance!r} is not a chance node")
        decisions = self.nodes("decision")
        if decision is None:
            decision = decisions[0]
        elif decision not in decisions:
            raise DiagramError(f"{decision!r} is not a decision node")
        without = self.solve(parameters)[0].value
        if chance in self.knowledge(decision):
            with_info = without
        else:
            d = self.to_dict()
            node = d["nodes"][decision]
            node["informed_by"] = [*node.get("informed_by", []), chance]
            try:
                informed = InfluenceDiagram.from_dict(d)
            except DiagramError as exc:
                raise DiagramError(f"{chance!r} cannot inform {decision!r}: {exc}") from None
            with_info = informed.solve(parameters)[0].value
        sign = 1.0 if self.objective == "maximize" else -1.0
        return InformationValue(
            chance=chance,
            decision=decision,
            value_with=with_info,
            value_without=without,
            difference=sign * (with_info - without),
        )

    # -- output -------------------------------------------------------------

    def chart(
        self,
        kind: str = "diagram",
        parameters: Mapping[str, float] | None = None,
        title: str | None = None,
    ) -> Chart:
        """A :class:`kerteriz.Chart`: ``"diagram"`` (default), the nodes and arcs; or, of the
        diagram solved as a tree (with ``parameters``), ``"tree"`` or ``"risk_profile"``."""
        from kerteriz.charts import DIAGRAM_KINDS, _check_kind, diagram_chart, tree_solution_chart

        _check_kind(kind, DIAGRAM_KINDS, "diagram chart")
        if kind == "diagram":
            return diagram_chart(self, title=title)
        solution, tree = self.solve(parameters)
        return tree_solution_chart(tree, kind, solution, title)

    def to_dot(self) -> str:
        """Graphviz DOT text of the diagram: rectangles for decisions, ovals for chance nodes
        and diamonds for value nodes; solid arcs for dependence (``given``) and dashed arcs
        for information (``informed_by``, and each decision to the next one)."""
        shapes = {"decision": "box", "chance": "ellipse", "value": "diamond"}
        lines = [f"digraph {_dot_quote(self.name)} {{", "  rankdir=LR;"]
        for name, node in self.spec.nodes.items():
            lines.append(f"  {_dot_quote(name)} [shape={shapes[node.type]}];")
        for name in self.spec.nodes:
            for parent in self._parents(name):
                lines.append(f"  {_dot_quote(parent)} -> {_dot_quote(name)};")
        decisions = self.nodes("decision")
        for i, decision in enumerate(decisions):
            if i > 0:
                lines.append(
                    f"  {_dot_quote(decisions[i - 1])} -> {_dot_quote(decision)} [style=dashed];"
                )
            for chance in self.spec.nodes[decision].informed_by:
                lines.append(f"  {_dot_quote(chance)} -> {_dot_quote(decision)} [style=dashed];")
        lines.append("}")
        return "\n".join(lines) + "\n"

    def __repr__(self) -> str:
        counts = {t: len(self.nodes(t)) for t in ("decision", "chance", "value")}
        return (
            f"InfluenceDiagram(name={self.name!r}, objective={self.objective!r}, "
            f"decisions={counts['decision']}, chance={counts['chance']}, "
            f"values={counts['value']})"
        )


@dataclass(frozen=True)
class InformationValue:
    """The result of :meth:`InfluenceDiagram.value_of_information`.

    Attributes
    ----------
    chance, decision:
        The chance node and the decision that learns it.
    value_with:
        Value of the diagram with the chance node known before the decision.
    value_without:
        Value of the diagram as it is.
    difference:
        How much better ``value_with`` is, in the direction of the objective; never negative.
    """

    chance: str
    decision: str
    value_with: float
    value_without: float
    difference: float

    def __repr__(self) -> str:
        return (
            f"InformationValue(chance={self.chance!r}, decision={self.decision!r}, "
            f"value_with={self.value_with:.6g}, value_without={self.value_without:.6g}, "
            f"difference={self.difference:.6g})"
        )


class _Joint:
    """The enumerated joint distribution of the chance nodes, per decision combination."""

    def __init__(
        self,
        states: Mapping[str, list[str]],
        chance: list[str],
        decisions: list[str],
        index: np.ndarray,
        joint: dict[tuple[int, ...], np.ndarray],
    ) -> None:
        self.states = states
        self.chance = chance
        self.decisions = decisions
        self.index = index
        self.joint = joint

    def conditional(self, node: str, known: Mapping[str, str]) -> np.ndarray:
        """Probabilities of the states of ``node`` given the ``known`` states.

        Decisions not yet known take their first option: the events known on a path and the
        event asked about never depend on a decision made later, so the choice does not matter.
        """
        combo = tuple(self.states[d].index(known[d]) if d in known else 0 for d in self.decisions)
        p = self.joint[combo]
        mask = np.ones(len(p), dtype=bool)
        for name, state in known.items():
            if name in self.chance:
                mask &= self.index[:, self.chance.index(name)] == self.states[name].index(state)
        counts = np.bincount(
            self.index[mask, self.chance.index(node)],
            weights=p[mask],
            minlength=len(self.states[node]),
        )
        return np.clip(counts / counts.sum(), 0.0, 1.0)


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
