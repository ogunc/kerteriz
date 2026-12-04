"""Decision trees: a YAML (or dict) file of decisions, chance events and values.

Example file::

    name: drill_or_not
    objective: maximize            # or minimize
    parameters:
      drill_cost: 70
      p_oil: 0.4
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

import yaml
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, ValidationError

from kerteriz.expressions import FUNCTIONS, Expression, parse
from kerteriz.model import ModelError, _UniqueKeyLoader

__all__ = [
    "BranchSpec",
    "DecisionTree",
    "NodeSpec",
    "TreeError",
    "TreeSpec",
]

PROBABILITY_TOLERANCE = 1e-9
SEPARATOR = "/"


class TreeError(ValueError):
    """A decision tree file or definition is invalid."""


# ---------------------------------------------------------------------------
# File format (pydantic)
# ---------------------------------------------------------------------------

Number = StrictInt | StrictFloat
Quantity = StrictInt | StrictFloat | str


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
    parameters: dict[str, Number] = Field(
        default_factory=dict, description="Named numbers used in values and probabilities."
    )
    tree: NodeSpec = Field(description="The root node.")


BranchSpec.model_rebuild()
NodeSpec.model_rebuild()
TreeSpec.model_rebuild()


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
        self._check()
        self._evaluate(self.parameters)  # probabilities and shared events with file values

    # -- construction -------------------------------------------------------

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DecisionTree:
        if not isinstance(d, Mapping):
            raise TreeError(f"decision tree must be a mapping, got {type(d).__name__}")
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
        """The parameter values of the file."""
        return dict(self.spec.parameters)

    # -- validation ---------------------------------------------------------

    def _check(self) -> None:
        """Checks that do not depend on parameter values; parses every expression."""
        for name in self.spec.parameters:
            if not name.isidentifier() or keyword.iskeyword(name):
                raise TreeError(f"parameter name {name!r} is not a valid identifier")
            if name in FUNCTIONS:
                raise TreeError(f"parameter name {name!r} is reserved for a function")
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
        params = {k: float(v) for k, v in self.spec.parameters.items()}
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

    def __repr__(self) -> str:
        n = sum(1 for _ in _walk(self._evaluate(self.parameters)))
        return f"DecisionTree(name={self.name!r}, objective={self.objective!r}, nodes={n})"


def _walk(node: _Node):
    """Nodes in pre-order (end points excluded)."""
    yield node
    for branch in node.branches:
        if branch.node is not None:
            yield from _walk(branch.node)


def write_json_schema(path: str | PathLike[str]) -> None:
    """Write the decision tree JSON Schema to ``path``."""
    text = json.dumps(DecisionTree.json_schema(), indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")
