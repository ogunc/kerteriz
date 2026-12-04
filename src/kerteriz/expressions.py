"""Safe arithmetic expressions over NumPy arrays.

Output formulas such as ``labour + material + delay * rate`` are parsed with Python's ``ast``
module, checked against a small whitelist and evaluated node by node. ``eval`` and ``exec`` are
never used, so a model file cannot run arbitrary code.

Allowed syntax
--------------
- numbers and names
- ``+ - * / ** %`` and unary minus (or plus)
- comparisons ``< <= > >= == !=`` (chains such as ``0 < x < 1`` included)
- ``and``, ``or``, ``not`` (elementwise)
- parentheses
- functions: ``abs, min, max, sqrt, exp, log, log10, floor, ceil, round, where, clip``

``min`` and ``max`` are elementwise across their arguments, ``where(cond, a, b)`` picks
elementwise, ``clip(x, low, high)`` bounds values and ``round(x, digits=0)`` rounds.
"""

from __future__ import annotations

import ast
import keyword
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["FUNCTIONS", "Expression", "evaluate", "names_in", "parse"]


def _round(x: Any, digits: Any = 0) -> Any:
    d = np.asarray(digits)
    if d.ndim != 0 or not float(d).is_integer():
        raise ValueError(f"round() digits must be a single integer, got {digits!r}")
    return np.round(_num(x), int(d))


def _num(x: Any) -> np.ndarray:
    """Arithmetic operand: booleans and integers become floats."""
    return np.asarray(x, dtype=float)


def _bool(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=bool)


# name -> (min args, max args, implementation)
FUNCTIONS: dict[str, tuple[int, int, Callable[..., Any]]] = {
    "abs": (1, 1, lambda x: np.abs(_num(x))),
    "min": (2, 64, lambda *xs: np.minimum.reduce(np.broadcast_arrays(*map(_num, xs)))),
    "max": (2, 64, lambda *xs: np.maximum.reduce(np.broadcast_arrays(*map(_num, xs)))),
    "sqrt": (1, 1, lambda x: np.sqrt(_num(x))),
    "exp": (1, 1, lambda x: np.exp(_num(x))),
    "log": (1, 1, lambda x: np.log(_num(x))),
    "log10": (1, 1, lambda x: np.log10(_num(x))),
    "floor": (1, 1, lambda x: np.floor(_num(x))),
    "ceil": (1, 1, lambda x: np.ceil(_num(x))),
    "round": (1, 2, _round),
    "where": (3, 3, lambda c, a, b: np.where(_bool(c), a, b)),
    "clip": (3, 3, lambda x, lo, hi: np.clip(_num(x), _num(lo), _num(hi))),
}

_BINOPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: lambda a, b: _num(a) + _num(b),
    ast.Sub: lambda a, b: _num(a) - _num(b),
    ast.Mult: lambda a, b: _num(a) * _num(b),
    ast.Div: lambda a, b: _num(a) / _num(b),
    ast.Pow: lambda a, b: _num(a) ** _num(b),
    ast.Mod: lambda a, b: np.mod(_num(a), _num(b)),
}

_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Lt: np.less,
    ast.LtE: np.less_equal,
    ast.Gt: np.greater,
    ast.GtE: np.greater_equal,
    ast.Eq: np.equal,
    ast.NotEq: np.not_equal,
}

_SYMBOLS: dict[type[ast.AST], str] = {
    ast.FloorDiv: "//",
    ast.MatMult: "@",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "^",
    ast.LShift: "<<",
    ast.RShift: ">>",
    ast.Invert: "~",
    ast.Is: "is",
    ast.IsNot: "is not",
    ast.In: "in",
    ast.NotIn: "not in",
}

_NODE_NAMES: dict[type[ast.AST], str] = {
    ast.Attribute: "attribute access",
    ast.Subscript: "subscript",
    ast.Lambda: "lambda",
    ast.IfExp: "conditional expression (use where(cond, a, b))",
    ast.List: "list",
    ast.Tuple: "tuple",
    ast.Dict: "dict",
    ast.Set: "set",
    ast.ListComp: "comprehension",
    ast.SetComp: "comprehension",
    ast.DictComp: "comprehension",
    ast.GeneratorExp: "comprehension",
    ast.JoinedStr: "string",
    ast.NamedExpr: "assignment expression",
    ast.Starred: "starred argument",
    ast.Await: "await",
}


def _segment(source: str, node: ast.AST) -> str:
    seg = ast.get_source_segment(source, node)
    return seg if seg is not None else ast.unparse(node)


def _reject(source: str, node: ast.AST, what: str) -> ValueError:
    return ValueError(f"{what} is not allowed in expression {source!r}: {_segment(source, node)!r}")


class _Checker(ast.NodeVisitor):
    """Walk the tree, reject anything outside the whitelist and collect names."""

    def __init__(self, source: str) -> None:
        self.source = source
        self.names: list[str] = []

    def generic_visit(self, node: ast.AST) -> None:
        what = _NODE_NAMES.get(type(node), f"syntax '{type(node).__name__}'")
        raise _reject(self.source, node, what)

    def visit_Expression(self, node: ast.Expression) -> None:
        self.visit(node.body)

    def visit_Constant(self, node: ast.Constant) -> None:
        v = node.value
        if isinstance(v, bool) or not isinstance(v, int | float):
            kind = "string" if isinstance(v, str | bytes) else f"constant {v!r}"
            raise _reject(self.source, node, kind)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FUNCTIONS:
            raise _reject(self.source, node, f"function name {node.id!r} used as a value")
        if node.id not in self.names:
            self.names.append(node.id)

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if type(node.op) not in _BINOPS:
            sym = _SYMBOLS.get(type(node.op), type(node.op).__name__)
            raise _reject(self.source, node, f"operator '{sym}'")
        self.visit(node.left)
        self.visit(node.right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        if not isinstance(node.op, ast.USub | ast.UAdd | ast.Not):
            sym = _SYMBOLS.get(type(node.op), type(node.op).__name__)
            raise _reject(self.source, node, f"operator '{sym}'")
        self.visit(node.operand)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        for value in node.values:
            self.visit(value)

    def visit_Compare(self, node: ast.Compare) -> None:
        for op in node.ops:
            if type(op) not in _COMPARE:
                sym = _SYMBOLS.get(type(op), type(op).__name__)
                raise _reject(self.source, node, f"comparison '{sym}'")
        self.visit(node.left)
        for comp in node.comparators:
            self.visit(comp)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            raise _reject(self.source, node.func, "calling anything but a plain function name")
        name = node.func.id
        if name not in FUNCTIONS:
            allowed = ", ".join(FUNCTIONS)
            raise ValueError(
                f"unknown function {name!r} in expression {self.source!r}; allowed: {allowed}"
            )
        if node.keywords:
            raise _reject(self.source, node, f"keyword arguments to {name}()")
        lo, hi, _ = FUNCTIONS[name]
        n = len(node.args)
        if not lo <= n <= hi:
            expected = str(lo) if lo == hi else f"{lo} to {hi}" if hi < 64 else f"at least {lo}"
            raise ValueError(
                f"{name}() takes {expected} argument(s), got {n} in expression {self.source!r}"
            )
        for arg in node.args:
            self.visit(arg)


def _eval(node: ast.AST, env: Mapping[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval(node.body, env)
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env[node.id]
    if isinstance(node, ast.BinOp):
        return _BINOPS[type(node.op)](_eval(node.left, env), _eval(node.right, env))
    if isinstance(node, ast.UnaryOp):
        v = _eval(node.operand, env)
        if isinstance(node.op, ast.Not):
            return np.logical_not(_bool(v))
        return -_num(v) if isinstance(node.op, ast.USub) else _num(v)
    if isinstance(node, ast.BoolOp):
        fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
        return fn.reduce(np.broadcast_arrays(*(_bool(_eval(v, env)) for v in node.values)))
    if isinstance(node, ast.Compare):
        left = _eval(node.left, env)
        result: Any = None
        for op, comp in zip(node.ops, node.comparators, strict=True):
            right = _eval(comp, env)
            part = _COMPARE[type(op)](left, right)
            result = part if result is None else np.logical_and(result, part)
            left = right
        return result
    if isinstance(node, ast.Call):
        fn = FUNCTIONS[node.func.id][2]  # type: ignore[attr-defined]
        return fn(*(_eval(a, env) for a in node.args))
    raise AssertionError(f"unchecked node {type(node).__name__}")  # pragma: no cover


@dataclass(frozen=True)
class Expression:
    """A parsed and checked expression. Build with :func:`parse`."""

    source: str
    tree: ast.Expression
    names: tuple[str, ...]

    def evaluate(self, env: Mapping[str, Any]) -> np.ndarray:
        """Evaluate over ``env`` (name to scalar or array). Returns a NumPy array."""
        missing = [n for n in self.names if n not in env]
        if missing:
            raise ValueError(
                f"undefined name(s) {', '.join(map(repr, missing))} in expression {self.source!r}"
            )
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.asarray(_eval(self.tree, env))

    def __str__(self) -> str:
        return self.source


def parse(source: str) -> Expression:
    """Parse and check an expression. Raises ``ValueError`` for anything not allowed."""
    if not isinstance(source, str):
        raise ValueError(f"expression must be a string, got {type(source).__name__}")
    text = source.strip()
    if not text:
        raise ValueError("expression must not be empty")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression {source!r}: {exc.msg}") from None
    checker = _Checker(text)
    checker.visit(tree)
    for name in checker.names:
        if keyword.iskeyword(name):  # pragma: no cover - the parser rejects these first
            raise ValueError(f"keyword {name!r} used as a name in expression {source!r}")
    return Expression(text, tree, tuple(checker.names))


def names_in(expression: str | Expression) -> tuple[str, ...]:
    """Names an expression depends on, in order of first appearance (functions excluded)."""
    expr = expression if isinstance(expression, Expression) else parse(expression)
    return expr.names


def evaluate(expression: str | Expression, env: Mapping[str, Any]) -> np.ndarray:
    """Parse (if needed) and evaluate an expression over ``env``."""
    expr = expression if isinstance(expression, Expression) else parse(expression)
    return expr.evaluate(env)
