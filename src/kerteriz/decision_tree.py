"""Decision trees: a YAML (or dict) file of decisions, chance events and values.

Example file::

    name: drill_or_not
    objective: maximize            # or minimize
    parameters:
      drill_cost: 70
      p_oil: {type: beta, a: 4, b: 6}   # uncertain: a distribution, as for a model input
    tree:
      type: decision
      name: Drill
      branches:
        - name: drill
          value: -drill_cost
          node:
            type: chance
            name: Outcome
            branches:
              - {name: oil, probability: p_oil, value: 250}
              - {name: dry, probability: 1 - p_oil, value: 0}
        - name: walk_away
          value: 0

Branch values add up along a path; a branch without a node is an end point. Values and
probabilities are numbers or expressions over the parameters, evaluated with the safe expression
evaluator of :mod:`kerteriz.expressions`.

A parameter is a number or a distribution dict, written like a model input. The base value of
an uncertain parameter is its mean; :meth:`DecisionTree.solve` and the other analyses use base
values, and :meth:`DecisionTree.simulate` samples the distributions.

Nodes and end points are named by their path: node and branch names joined by ``/`` from the
root, such as ``Drill/drill/Outcome/oil``.
"""

from __future__ import annotations

import json
import keyword
import math
from collections.abc import Mapping
from dataclasses import dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError

from kerteriz.distributions import Distribution, distribution_types, from_dict
from kerteriz.expressions import FUNCTIONS, Expression, parse
from kerteriz.model import ModelError, _UniqueKeyLoader

__all__ = [
    "BranchSpec",
    "DecisionTree",
    "EventValue",
    "NodeSpec",
    "ParameterDistributionSpec",
    "Solution",
    "TreeError",
    "TreeSpec",
]

PROBABILITY_TOLERANCE = 1e-9
TIE_TOLERANCE = 1e-12  # relative: a later branch must be better by more than this to win
UTILITIES = ("exponential",)
SEPARATOR = "/"


class TreeError(ValueError):
    """A decision tree file or definition is invalid."""


# ---------------------------------------------------------------------------
# File format (pydantic)
# ---------------------------------------------------------------------------

Number = StrictInt | StrictFloat
Quantity = StrictInt | StrictFloat | str


DistributionType = Literal[distribution_types()]  # type: ignore[valid-type]


class ParameterDistributionSpec(BaseModel):
    """An uncertain parameter: ``type`` plus that distribution's parameters, as for a model
    input. Data backed forms (``fit``, ``empirical`` with ``data``) are not available."""

    model_config = ConfigDict(extra="allow")

    type: DistributionType = Field(description="Distribution type.")  # type: ignore[valid-type]


class BranchSpec(BaseModel):
    """A branch of a decision or chance node. Without ``node`` it is an end point."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="Branch name, unique within its node.", min_length=1)
    probability: Quantity | None = Field(
        default=None,
        description="Chance branches only: probability, a number or an expression over the "
        "parameters.",
    )
    value: Quantity = Field(
        default=0,
        description="Value added when the branch is taken: a number or an expression over the "
        "parameters. Values add up along a path.",
    )
    node: NodeSpec | None = Field(
        default=None, description="The node the branch leads to. Omit for an end point."
    )


class NodeSpec(BaseModel):
    """A decision node (choose a branch) or a chance node (a branch happens at random)."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["decision", "chance"] = Field(description="Node type.")
    name: str = Field(
        description="Node name. Chance nodes that share a name describe the same event.",
        min_length=1,
    )
    branches: list[BranchSpec] = Field(
        description="At least two branches.", json_schema_extra={"minItems": 2}
    )


class TreeSpec(BaseModel):
    """The decision tree file format."""

    model_config = ConfigDict(
        extra="forbid",
        title="kerteriz decision tree",
        json_schema_extra={"$schema": "https://json-schema.org/draft/2020-12/schema"},
    )

    name: str = Field(description="Tree name.", min_length=1)
    objective: Literal["maximize", "minimize"] = Field(
        default="maximize", description="Whether decisions maximize or minimize value."
    )
    parameters: dict[str, Number | ParameterDistributionSpec] = Field(
        default_factory=dict,
        description="Named parameters used in values and probabilities: a plain number, or a "
        "distribution dict for an uncertain parameter.",
    )
    tree: NodeSpec = Field(description="The root node.")


ParameterDistributionSpec.model_rebuild()
BranchSpec.model_rebuild()
NodeSpec.model_rebuild()
TreeSpec.model_rebuild()


def _short_repr(value: Any, limit: int = 60) -> str:
    text = repr(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _check_parameter_values(parameters: Any) -> None:
    """Reject parameters that are neither a number nor a distribution dict with one short
    message, before pydantic reports one error line per union branch."""
    if not isinstance(parameters, Mapping):
        return  # pydantic reports the wrong type of the whole section
    allowed = "a number or a distribution dict such as {type: normal, mean: 0, std: 1}"
    for name, value in parameters.items():
        given = f"{_short_repr(value)} ({type(value).__name__})"
        if isinstance(value, bool) or not isinstance(value, int | float | Mapping):
            raise TreeError(f"parameters.{name}: got {given}; expected {allowed}")
        if isinstance(value, Mapping):
            kind = value.get("type")
            if isinstance(kind, str) and kind in distribution_types():
                continue
            if "type" not in value:
                reason = "a distribution dict needs a 'type' key"
            elif not isinstance(kind, str):
                reason = f"distribution 'type' must be a string, got {_short_repr(kind)}"
            else:
                known = ", ".join(sorted(distribution_types()))
                reason = f"unknown distribution type {kind!r}; known types: {known}"
            raise TreeError(f"parameters.{name}: got {given}; {reason}")


def _format_validation_error(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(
            str(p) for p in err["loc"] if not str(p).startswith(("constrained-", "function-"))
        )
        lines.append(f"  {loc or '(root)'}: {err['msg']}")
    return "invalid decision tree:\n" + "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluated tree
# ---------------------------------------------------------------------------


@dataclass
class _Branch:
    name: str
    path: str
    value: float
    probability: float | None
    node: _Node | None


@dataclass
class _Node:
    type: str
    name: str
    path: str
    branches: list[_Branch]


def _join(*parts: str) -> str:
    return SEPARATOR.join(parts)


def _is_number(x: Any) -> bool:
    return isinstance(x, int | float) and not isinstance(x, bool) and math.isfinite(x)


# ---------------------------------------------------------------------------
# DecisionTree
# ---------------------------------------------------------------------------


class DecisionTree:
    """A validated decision tree. Build with :meth:`from_yaml` or :meth:`from_dict`."""

    def __init__(self, spec: TreeSpec) -> None:
        self.spec = spec
        # branch path -> (value expression, probability expression or None)
        self._expressions: dict[str, tuple[Expression | float, Expression | float | None]] = {}
        self._distributions: dict[str, Distribution] = {}
        self._base: dict[str, float] = {}
        self._check()
        self._evaluate(self.parameters)  # probabilities and shared events with file values

    # -- construction -------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DecisionTree:
        if not isinstance(d, Mapping):
            raise TreeError(f"decision tree must be a mapping, got {type(d).__name__}")
        _check_parameter_values(d.get("parameters"))
        try:
            spec = TreeSpec.model_validate(dict(d))
        except ValidationError as exc:
            raise TreeError(_format_validation_error(exc)) from None
        return cls(spec)

    @classmethod
    def from_yaml(cls, path: str | PathLike[str]) -> DecisionTree:
        p = Path(path)
        try:
            text = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise TreeError(f"decision tree file not found: {p}") from None
        try:
            d = yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader subclass
        except ModelError as exc:  # duplicate key
            raise TreeError(f"invalid YAML in {p}: {exc}") from None
        except yaml.YAMLError as exc:
            raise TreeError(f"invalid YAML in {p}: {exc}") from None
        if not isinstance(d, dict):
            raise TreeError(f"decision tree file {p} must contain a mapping at the top level")
        return cls.from_dict(d)

    # -- serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """The tree in file form."""
        return self.spec.model_dump(mode="json", exclude_unset=True)

    def to_yaml(self, path: str | PathLike[str] | None = None) -> str:
        """Write the tree as YAML (to ``path`` if given) and return the text."""
        text = yaml.safe_dump(self.to_dict(), sort_keys=False, allow_unicode=True)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @staticmethod
    def json_schema() -> dict[str, Any]:
        """JSON Schema of the decision tree file format."""
        return TreeSpec.model_json_schema()

    # -- accessors ----------------------------------------------------------

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def objective(self) -> str:
        return self.spec.objective

    @property
    def parameters(self) -> dict[str, float]:
        """The base parameter values: the numbers of the file, and the mean of each uncertain
        parameter."""
        return dict(self._base)

    def distributions(self) -> dict[str, Distribution]:
        """Name to distribution of the uncertain parameters, in file order."""
        return dict(self._distributions)

    # -- validation ---------------------------------------------------------

    def _check(self) -> None:
        """Checks that do not depend on parameter values; parses every expression."""
        for name in self.spec.parameters:
            if not name.isidentifier() or keyword.iskeyword(name):
                raise TreeError(f"parameter name {name!r} is not a valid identifier")
            if name in FUNCTIONS:
                raise TreeError(f"parameter name {name!r} is reserved for a function")
        for name, value in self.spec.parameters.items():
            if isinstance(value, ParameterDistributionSpec):
                try:
                    dist = from_dict(value.model_dump(mode="json"))
                except ValueError as exc:
                    raise TreeError(f"parameter {name!r}: {exc}") from None
                mean = dist.mean()
                if not math.isfinite(mean):
                    raise TreeError(
                        f"parameter {name!r}: the distribution has no finite mean, which is "
                        "needed as its base value"
                    )
                self._distributions[name] = dist
                self._base[name] = float(mean)
            elif not math.isfinite(value):
                raise TreeError(f"parameter {name!r} must be finite, got {value}")
            else:
                self._base[name] = value
        self._check_node(self.spec.tree, self.spec.tree.name)

    def _compile(self, path: str, field: str, quantity: Quantity) -> Expression | float:
        if not isinstance(quantity, str):
            return float(quantity)
        try:
            expr = parse(quantity)
        except ValueError as exc:
            raise TreeError(f"{path}: {field}: {exc}") from None
        unknown = [n for n in expr.names if n not in self.spec.parameters]
        if unknown:
            known = ", ".join(self.spec.parameters) or "none"
            raise TreeError(
                f"{path}: {field} {quantity!r} uses unknown name(s) "
                f"{', '.join(map(repr, unknown))}; parameters are: {known}"
            )
        return expr

    def _check_node(self, node: NodeSpec, path: str) -> None:
        if len(node.branches) < 2:
            raise TreeError(
                f"{path}: a {node.type} node needs at least 2 branches, got {len(node.branches)}"
            )
        seen: set[str] = set()
        for branch in node.branches:
            if branch.name in seen:
                raise TreeError(f"{path}: duplicate branch name {branch.name!r}")
            seen.add(branch.name)
            bpath = _join(path, branch.name)
            if node.type == "decision" and branch.probability is not None:
                raise TreeError(f"{bpath}: probability is only allowed on chance branches")
            if node.type == "chance" and branch.probability is None:
                raise TreeError(f"{bpath}: a chance branch needs a probability")
            value = self._compile(bpath, "value", branch.value)
            probability = (
                None
                if branch.probability is None
                else self._compile(bpath, "probability", branch.probability)
            )
            self._expressions[bpath] = (value, probability)
            if branch.node is not None:
                self._check_node(branch.node, _join(bpath, branch.node.name))

    def _resolve_parameters(self, overrides: Mapping[str, Any] | None) -> dict[str, float]:
        params = {k: float(v) for k, v in self._base.items()}
        if overrides is None:
            return params
        if not isinstance(overrides, Mapping):
            raise TreeError(f"parameters must be a mapping, got {type(overrides).__name__}")
        for name, value in overrides.items():
            if name not in params:
                known = ", ".join(params) or "none"
                raise TreeError(f"unknown parameter {name!r}; parameters are: {known}")
            if not _is_number(value):
                raise TreeError(f"parameter {name!r} must be a finite number, got {value!r}")
            params[name] = float(value)
        return params

    @staticmethod
    def _value_of(compiled: Expression | float, env: Mapping[str, float], what: str) -> float:
        if isinstance(compiled, float):
            v = compiled
        else:
            arr = compiled.evaluate(env)
            if arr.ndim != 0:
                raise TreeError(f"{what} {compiled.source!r} does not evaluate to a single number")
            v = float(arr)
        if not math.isfinite(v):
            raise TreeError(f"{what} evaluates to {v}, not a finite number")
        return v

    def _evaluate(self, params: Mapping[str, float]) -> _Node:
        """Evaluate every value and probability and check probabilities and shared events."""
        root = self._evaluate_node(self.spec.tree, self.spec.tree.name, params)
        events: dict[str, _Node] = {}
        for node in _walk(root):
            if node.type != "chance":
                continue
            first = events.setdefault(node.name, node)
            if first is node:
                continue
            names = [b.name for b in node.branches]
            first_names = [b.name for b in first.branches]
            if names != first_names:
                raise TreeError(
                    f"chance nodes named {node.name!r} describe the same event but have "
                    f"different branches: {first_names} at {first.path}, {names} at {node.path}"
                )
            for a, b in zip(first.branches, node.branches, strict=True):
                if abs(a.probability - b.probability) > PROBABILITY_TOLERANCE:  # type: ignore[operator]
                    raise TreeError(
                        f"chance nodes named {node.name!r} describe the same event but branch "
                        f"{a.name!r} has probability {a.probability:g} at {first.path} and "
                        f"{b.probability:g} at {node.path}"
                    )
        return root

    def _evaluate_node(self, node: NodeSpec, path: str, params: Mapping[str, float]) -> _Node:
        branches = []
        for branch in node.branches:
            bpath = _join(path, branch.name)
            value_expr, prob_expr = self._expressions[bpath]
            value = self._value_of(value_expr, params, f"{bpath}: value")
            probability = None
            if prob_expr is not None:
                probability = self._value_of(prob_expr, params, f"{bpath}: probability")
                if not 0 <= probability <= 1:
                    raise TreeError(f"{bpath}: probability {probability:g} is outside 0 to 1")
            child = None
            if branch.node is not None:
                child = self._evaluate_node(branch.node, _join(bpath, branch.node.name), params)
            branches.append(_Branch(branch.name, bpath, value, probability, child))
        if node.type == "chance":
            total = math.fsum(b.probability for b in branches)  # type: ignore[misc]
            if abs(total - 1) > PROBABILITY_TOLERANCE:
                raise TreeError(f"{path}: probabilities sum to {total:.12g}, not 1")
        return _Node(node.type, node.name, path, branches)

    # -- solving ------------------------------------------------------------

    def solve(
        self,
        parameters: Mapping[str, float] | None = None,
        utility: str | None = None,
        risk_tolerance: float | None = None,
    ) -> Solution:
        """Roll the tree back and return the best policy.

        Parameters
        ----------
        parameters:
            Parameter values that override the file values for this call.
        utility:
            ``None`` rolls back expected values. ``"exponential"`` rolls back expected utility
            ``u(x) = 1 - exp(-x / risk_tolerance)`` and reports certainty equivalents. For a
            ``minimize`` tree the utility is applied to the negated value.
        risk_tolerance:
            The risk tolerance of the exponential utility, a positive number in the units of
            the values. Larger means closer to risk neutral.

        Values are totals: an end point's value is the sum of the branch values on its path, a
        chance node's value is the probability weighted mean (or certainty equivalent) of its
        branches, and a decision node's value is that of its best branch. Ties go to the first
        branch.
        """
        params = self._resolve_parameters(parameters)
        risk = _check_utility(utility, risk_tolerance)
        root = self._evaluate(params)
        rolled = _Rollback(root, _sign(self.objective), risk)
        return Solution._build(root, rolled, self.objective, params, utility, risk)

    # -- analysis -----------------------------------------------------------

    def sensitivity(self, parameter: str, values: Any) -> pd.DataFrame:
        """Solve the tree for each value of one parameter, the others at their file values.

        Returns one row per value, sorted: the parameter value (column named after the
        parameter), ``value`` (root value), ``choice`` (chosen branch at the root decision) and
        one column per root alternative with its value. ``table.attrs["switch_points"]`` is a
        DataFrame of the parameter values where the chosen branch changes (columns: the
        parameter, ``from``, ``to``), found by bisection between neighbouring values whose
        choices differ. Several switches between two neighbouring values show as one.
        """
        params = self._resolve_parameters(None)
        if parameter not in params:
            known = ", ".join(params) or "none"
            raise TreeError(f"unknown parameter {parameter!r}; parameters are: {known}")
        root_spec = self.spec.tree
        if root_spec.type != "decision":
            raise TreeError("sensitivity needs a decision node at the root of the tree")
        alternatives = [b.name for b in root_spec.branches]
        clash = {parameter, "value", "choice"} & set(alternatives)
        if clash:
            raise TreeError(
                f"root branch name(s) {sorted(clash)} clash with sensitivity column names"
            )
        grid = np.unique(np.asarray(values, dtype=float).ravel())
        if grid.size == 0 or not np.isfinite(grid).all():
            raise ValueError("values must be one or more finite numbers")
        sign = _sign(self.objective)

        def roll(x: float) -> tuple[_Node, _Rollback]:
            root = self._evaluate({**params, parameter: x})
            return root, _Rollback(root, sign, None)

        rows = []
        choices = []
        for x in grid:
            root, rolled = roll(float(x))
            choice = root.branches[rolled.choices[root.path]].name
            choices.append(choice)
            row = {parameter: float(x), "value": rolled.value, "choice": choice}
            row.update(zip(alternatives, rolled.alternatives[root.path], strict=True))
            rows.append(row)
        table = pd.DataFrame(rows, columns=[parameter, "value", "choice", *alternatives])

        switches = []
        for i in range(len(grid) - 1):
            if choices[i] == choices[i + 1]:
                continue
            lo, hi = float(grid[i]), float(grid[i + 1])
            to = choices[i + 1]
            for _ in range(200):
                if hi - lo <= 1e-12 * max(1.0, abs(lo), abs(hi)):
                    break
                mid = 0.5 * (lo + hi)
                root, rolled = roll(mid)
                choice = root.branches[rolled.choices[root.path]].name
                if choice == choices[i]:
                    lo = mid
                else:
                    hi, to = mid, choice
            switches.append({parameter: 0.5 * (lo + hi), "from": choices[i], "to": to})
        table.attrs["switch_points"] = pd.DataFrame(switches, columns=[parameter, "from", "to"])
        return table

    def value_of_information(
        self, chance_name: str, parameters: Mapping[str, float] | None = None
    ) -> EventValue:
        """Expected value of perfect information on the event of the chance node(s) named so.

        The tree is solved once per outcome with the event fixed to that outcome (decisions
        then know it), and the values are weighted by the outcome probabilities.
        """
        return self._event_value(chance_name, parameters, "information")

    def value_of_control(
        self, chance_name: str, parameters: Mapping[str, float] | None = None
    ) -> EventValue:
        """Value of choosing the outcome of the event of the chance node(s) named so."""
        return self._event_value(chance_name, parameters, "control")

    def _event_value(
        self, chance_name: str, parameters: Mapping[str, float] | None, kind: str
    ) -> EventValue:
        params = self._resolve_parameters(parameters)
        sign = _sign(self.objective)
        root = self._evaluate(params)
        events = [n for n in _walk(root) if n.type == "chance" and n.name == chance_name]
        if not events:
            names = sorted({n.name for n in _walk(root) if n.type == "chance"})
            raise TreeError(
                f"no chance node named {chance_name!r}; chance nodes are: "
                f"{', '.join(map(repr, names)) or 'none'}"
            )
        without = _Rollback(root, sign, None).value
        outcomes = [(b.name, b.probability) for b in events[0].branches]
        rows = []
        for i, (outcome, probability) in enumerate(outcomes):
            fixed = self._evaluate(params)
            for node in _walk(fixed):
                if node.type == "chance" and node.name == chance_name:
                    for j, branch in enumerate(node.branches):
                        branch.probability = 1.0 if j == i else 0.0
            rows.append(
                {
                    "outcome": outcome,
                    "probability": probability,
                    "value": _Rollback(fixed, sign, None).value,
                }
            )
        table = pd.DataFrame(rows, columns=["outcome", "probability", "value"])
        best = None
        if kind == "information":
            with_event = math.fsum(r["probability"] * r["value"] for r in rows)
        else:
            b = 0
            for i in range(1, len(rows)):
                if _better(rows[i]["value"], rows[b]["value"], sign):
                    b = i
            best = rows[b]["outcome"]
            with_event = rows[b]["value"]
        return EventValue(
            event=chance_name,
            kind=kind,
            value_with=with_event,
            value_without=without,
            difference=sign * (with_event - without),
            outcomes=table,
            best_outcome=best,
        )

    # -- output -------------------------------------------------------------

    def _output_tree(self, solution: Solution | None) -> tuple[_Node, dict[str, float], dict]:
        if solution is not None and not isinstance(solution, Solution):
            raise TypeError(f"solution must be a Solution, got {type(solution).__name__}")
        params = self.parameters if solution is None else solution.parameters
        root = self._evaluate(self._resolve_parameters(params))
        if solution is None:
            return root, {}, {}
        values = dict(zip(solution.nodes["path"], solution.nodes["value"], strict=True))
        return root, values, solution.choices()

    def render(self, solution: Solution | None = None) -> str:
        """An indented plain text view of the tree.

        Each branch line shows the branch name, its probability (chance branches) and its own
        value, then the node it leads to, or ``end`` with the total value of the path. With a
        solution, nodes show their value and chosen decision branches are marked ``*``
        (other branches ``-``).
        """
        root, values, choices = self._output_tree(solution)
        title = f"{self.name} ({self.objective})"
        if solution is not None:
            title += f", value {_fmt(solution.value)}"
            if solution.utility is not None:
                title += (
                    f" (certainty equivalent, {solution.utility} utility, "
                    f"risk tolerance {_fmt(solution.risk_tolerance)})"  # type: ignore[arg-type]
                )
        lines = [title]

        def label(node: _Node) -> str:
            text = f"{node.name} [{node.type}]"
            return text + (f" = {_fmt(values[node.path])}" if values else "")

        def visit(node: _Node, base: float, indent: str) -> None:
            for branch in node.branches:
                chosen = choices.get(node.path) == branch.name
                text = f"{indent}{'*' if chosen else '-'} {branch.name}"
                if branch.probability is not None:
                    text += f"  p={_fmt(branch.probability)}"
                text += f"  value {_fmt(branch.value)}"
                total = base + branch.value
                if branch.node is None:
                    lines.append(f"{text} -> end = {_fmt(total)}")
                else:
                    lines.append(f"{text} -> {label(branch.node)}")
                    visit(branch.node, total, indent + "    ")

        lines.append(label(root))
        visit(root, 0.0, "  ")
        return "\n".join(lines) + "\n"

    def to_dot(self, solution: Solution | None = None) -> str:
        """Graphviz DOT text of the tree: boxes for decisions, circles for chance nodes and
        triangles for end points. With a solution, nodes show their value and chosen decision
        branches are drawn bold."""
        root, values, choices = self._output_tree(solution)
        lines = [f"digraph {_dot_quote(self.name)} {{", "  rankdir=LR;"]
        shapes = {"decision": "box", "chance": "circle", "end": "triangle"}
        counter = [0]

        def new_id() -> str:
            counter[0] += 1
            return f"n{counter[0] - 1}"

        def add_node(node_id: str, shape: str, text: str) -> None:
            lines.append(f"  {node_id} [shape={shape}, label={_dot_quote(text)}];")

        def visit(node: _Node, node_id: str, base: float) -> None:
            for branch in node.branches:
                total = base + branch.value
                child_id = new_id()
                if branch.node is None:
                    add_node(child_id, shapes["end"], _fmt(total))
                else:
                    text = branch.node.name
                    if values:
                        text += _DOT_BREAK + _fmt(values[branch.node.path])
                    add_node(child_id, shapes[branch.node.type], text)
                edge = branch.name
                if branch.probability is not None:
                    edge += f"{_DOT_BREAK}p={_fmt(branch.probability)}"
                edge += f"{_DOT_BREAK}{_fmt(branch.value)}"
                style = ", style=bold" if choices.get(node.path) == branch.name else ""
                lines.append(f"  {node_id} -> {child_id} [label={_dot_quote(edge)}{style}];")
                if branch.node is not None:
                    visit(branch.node, child_id, total)

        root_id = new_id()
        text = root.name + (_DOT_BREAK + _fmt(values[root.path]) if values else "")
        add_node(root_id, shapes[root.type], text)
        visit(root, root_id, 0.0)
        lines.append("}")
        return "\n".join(lines) + "\n"

    def __repr__(self) -> str:
        n = sum(1 for _ in _walk(self._evaluate(self.parameters)))
        return f"DecisionTree(name={self.name!r}, objective={self.objective!r}, nodes={n})"


def _walk(node: _Node):
    """Nodes in pre-order (end points excluded)."""
    yield node
    for branch in node.branches:
        if branch.node is not None:
            yield from _walk(branch.node)


# ---------------------------------------------------------------------------
# Rollback and solution
# ---------------------------------------------------------------------------


def _sign(objective: str) -> float:
    return 1.0 if objective == "maximize" else -1.0


def _check_utility(utility: str | None, risk_tolerance: Any) -> float | None:
    if utility is None:
        if risk_tolerance is not None:
            raise ValueError("risk_tolerance needs utility='exponential'")
        return None
    if utility not in UTILITIES:
        raise ValueError(f"unknown utility {utility!r}; choose from {', '.join(UTILITIES)}")
    if not _is_number(risk_tolerance) or risk_tolerance <= 0:
        raise ValueError(
            f"utility={utility!r} needs a positive finite risk_tolerance, got {risk_tolerance!r}"
        )
    return float(risk_tolerance)


def _better(candidate: float, incumbent: float, sign: float) -> bool:
    return sign * (candidate - incumbent) > TIE_TOLERANCE * max(1.0, abs(incumbent))


def _chance_value(values: list[float], probs: list[float], sign: float, risk: float | None):
    """Expected value, or certainty equivalent under exponential utility."""
    v = np.array([x for x, p in zip(values, probs, strict=True) if p > 0])
    p = np.array([q for q in probs if q > 0])
    mean = float(np.dot(p, v))
    if risk is None:
        return mean
    # CE = mean - sign * R * log(sum p * exp(z)), z = -sign * (v - mean) / R; shifting by the
    # mean keeps exp() small and expm1/log1p keep precision for large risk tolerances.
    z = -sign * (v - mean) / risk
    if z.max() < 700:
        log_sum = math.log1p(float(np.dot(p, np.expm1(z))))
    else:
        top = z.max()
        log_sum = top + math.log(float(np.dot(p, np.exp(z - top))))
    return mean - sign * risk * log_sum


class _Rollback:
    """Values of every node and end point, and the chosen branch of every decision node."""

    def __init__(self, root: _Node, sign: float, risk: float | None) -> None:
        self.sign = sign
        self.risk = risk
        self.values: dict[str, float] = {}  # node or end point path -> value
        self.choices: dict[str, int] = {}  # decision node path -> chosen branch index
        self.alternatives: dict[str, list[float]] = {}  # decision node path -> branch values
        self.value = self._roll(root, 0.0)

    def _roll(self, node: _Node, base: float) -> float:
        values = []
        for branch in node.branches:
            total = base + branch.value
            if branch.node is None:
                self.values[branch.path] = total
                values.append(total)
            else:
                values.append(self._roll(branch.node, total))
        if node.type == "chance":
            probs = [b.probability for b in node.branches]
            value = _chance_value(values, probs, self.sign, self.risk)  # type: ignore[arg-type]
        else:
            best = 0
            for i in range(1, len(values)):
                if _better(values[i], values[best], self.sign):
                    best = i
            self.choices[node.path] = best
            self.alternatives[node.path] = values
            value = values[best]
        self.values[node.path] = value
        return value


@dataclass(frozen=True)
class Solution:
    """The result of :meth:`DecisionTree.solve`.

    Attributes
    ----------
    value:
        Value of the root: an expected value, or a certainty equivalent with a utility.
    policy:
        One row per decision node: ``path``, ``node`` name, ``choice`` (the chosen branch),
        ``value`` (the node's value), ``alternatives`` (branch name to value) and
        ``probability`` (of reaching the node under the policy).
    nodes:
        One row per node and end point, in tree order: ``path``, ``name``, ``type``
        (``decision``, ``chance`` or ``end``), ``probability`` of being reached under the
        policy and ``value``.
    """

    value: float
    policy: pd.DataFrame
    nodes: pd.DataFrame
    objective: str
    parameters: dict[str, float]
    utility: str | None = None
    risk_tolerance: float | None = None

    @classmethod
    def _build(
        cls,
        root: _Node,
        rolled: _Rollback,
        objective: str,
        parameters: dict[str, float],
        utility: str | None,
        risk_tolerance: float | None,
    ) -> Solution:
        node_rows: list[dict[str, Any]] = []
        policy_rows: list[dict[str, Any]] = []

        def visit(node: _Node, reach: float) -> None:
            node_rows.append(
                {
                    "path": node.path,
                    "name": node.name,
                    "type": node.type,
                    "probability": reach,
                    "value": rolled.values[node.path],
                }
            )
            chosen = rolled.choices.get(node.path)
            if node.type == "decision":
                policy_rows.append(
                    {
                        "path": node.path,
                        "node": node.name,
                        "choice": node.branches[chosen].name,  # type: ignore[index]
                        "value": rolled.values[node.path],
                        "alternatives": dict(
                            zip(
                                (b.name for b in node.branches),
                                rolled.alternatives[node.path],
                                strict=True,
                            )
                        ),
                        "probability": reach,
                    }
                )
            for i, branch in enumerate(node.branches):
                if node.type == "decision":
                    p = reach if i == chosen else 0.0
                else:
                    p = reach * branch.probability  # type: ignore[operator]
                if branch.node is None:
                    node_rows.append(
                        {
                            "path": branch.path,
                            "name": branch.name,
                            "type": "end",
                            "probability": p,
                            "value": rolled.values[branch.path],
                        }
                    )
                else:
                    visit(branch.node, p)

        visit(root, 1.0)
        policy = pd.DataFrame(
            policy_rows,
            columns=["path", "node", "choice", "value", "alternatives", "probability"],
        )
        nodes = pd.DataFrame(node_rows, columns=["path", "name", "type", "probability", "value"])
        return cls(
            rolled.value, policy, nodes, objective, dict(parameters), utility, risk_tolerance
        )

    def choices(self) -> dict[str, str]:
        """Decision node path to chosen branch name."""
        return dict(zip(self.policy["path"], self.policy["choice"], strict=True))

    def risk_profile(self) -> pd.DataFrame:
        """Distribution of the end values reachable under the policy.

        Columns ``value``, ``probability`` and ``cumulative`` (probability of a value at or
        below this one), sorted by value. End points with equal values are merged.
        """
        ends = self.nodes[(self.nodes["type"] == "end") & (self.nodes["probability"] > 0)]
        ends = ends.sort_values("value", kind="stable")
        values: list[float] = []
        probs: list[float] = []
        for value, prob in zip(ends["value"], ends["probability"], strict=True):
            if values and value - values[-1] <= TIE_TOLERANCE * max(1.0, abs(values[-1])):
                probs[-1] += prob
            else:
                values.append(float(value))
                probs.append(float(prob))
        table = pd.DataFrame({"value": values, "probability": probs})
        table["cumulative"] = table["probability"].cumsum()
        return table

    def __repr__(self) -> str:
        choices = ", ".join(f"{k}={v}" for k, v in self.choices().items())
        kind = "" if self.utility is None else f", utility={self.utility!r}"
        return f"Solution(value={self.value:.6g}{kind}, policy: {choices})"


@dataclass(frozen=True)
class EventValue:
    """Value of information on, or control of, one chance event.

    Attributes
    ----------
    event, kind:
        The chance node name and ``"information"`` or ``"control"``.
    value_with:
        Root value with perfect information (expected over the outcomes) or with the best
        outcome chosen.
    value_without:
        Root value of the tree as it is.
    difference:
        How much better ``value_with`` is, in the direction of the objective; never negative.
    outcomes:
        One row per outcome: ``outcome``, ``probability`` and the root ``value`` with the event
        fixed to that outcome.
    best_outcome:
        For control, the outcome to choose; ``None`` for information.
    """

    event: str
    kind: str
    value_with: float
    value_without: float
    difference: float
    outcomes: pd.DataFrame
    best_outcome: str | None = None

    def __repr__(self) -> str:
        best = "" if self.best_outcome is None else f", best_outcome={self.best_outcome!r}"
        return (
            f"EventValue(event={self.event!r}, kind={self.kind!r}, "
            f"value_with={self.value_with:.6g}, value_without={self.value_without:.6g}, "
            f"difference={self.difference:.6g}{best})"
        )


def _fmt(x: float) -> str:
    text = f"{x:.6g}"
    return "0" if text == "-0" else text


_DOT_BREAK = "\\n"  # a line break inside a DOT label


def _dot_quote(text: str) -> str:
    """Quote a DOT string. Line breaks written as ``_DOT_BREAK`` stay line breaks."""
    escaped = text.replace('"', '\\"')
    return f'"{escaped}"'


def write_json_schema(path: str | PathLike[str]) -> None:
    """Write the decision tree JSON Schema to ``path``."""
    text = json.dumps(DecisionTree.json_schema(), indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
