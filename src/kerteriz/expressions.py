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

Statistic functions
-------------------
Expressions parsed with ``parse(source, statistics=True)`` (the sides of optimization
constraints) may also use ``mean(x)``, ``std(x)``, a percentile ``pNN(x)`` such as ``p95(x)``
(a whole number from 0 to 100) and ``prob(condition)``. Each reduces its argument over the
samples, the last array axis, keeping that axis with length 1. A statistic function stands at
the top of the expression or is combined with other terms by arithmetic only (``+ - * / ** %``
and unary minus); it cannot be nested in another statistic function or used inside another
function, a comparison or ``and``/``or``/``not``.
"""

from __future__ import annotations

import ast
import keyword
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "FUNCTIONS",
    "STATISTIC_FUNCTIONS",
    "Expression",
    "evaluate",
    "is_statistic_function",
    "names_in",
    "parse",
    "reducer",
]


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

STATISTIC_FUNCTIONS = ("mean", "std", "prob", "pNN")
"""Statistic functions of constraint expressions; ``pNN`` stands for ``p0`` to ``p100``."""

_PERCENTILE_CALL = re.compile(r"p(\d+)")
_PERCENTILE_STATISTIC = re.compile(r"p(\d+(?:\.\d+)?)")


def is_statistic_function(name: str) -> bool:
    """Whether ``name`` names a statistic function: ``mean``, ``std``, ``prob`` or ``pNN``."""
    return name in ("mean", "std", "prob") or _PERCENTILE_CALL.fullmatch(name) is not None


def reducer(statistic: str) -> Callable[[Any], np.ndarray]:
    """Function that reduces an array over its last axis (kept with length 1) to a statistic:
    ``"mean"``, ``"std"`` (``ddof=1``), a percentile such as ``"p90"`` or ``"p2.5"``, or
    ``"prob"`` (the fraction of true values of a condition). A 0-d value is returned as it is
    (as 0.0 or 1.0 for ``"prob"``). Raises ``ValueError`` for an unknown statistic."""
    if statistic == "mean":
        return _reduce(lambda x: np.mean(_num(x), axis=-1, keepdims=True))
    if statistic == "std":
        return _reduce(_std)
    if statistic == "prob":
        return _reduce(_probability)
    m = _PERCENTILE_STATISTIC.fullmatch(statistic) if isinstance(statistic, str) else None
    if m and 0 <= float(m.group(1)) <= 100:
        q = float(m.group(1))
        return _reduce(lambda x: np.percentile(_num(x), q, axis=-1, keepdims=True))
    raise ValueError(
        f"statistic must be 'mean', 'std' or a percentile such as 'p10', got {statistic!r}"
    )


def _reduce(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[Any], np.ndarray]:
    def apply(x: Any) -> np.ndarray:
        a = np.asarray(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            return fn(a[None])[0] if a.ndim == 0 else fn(a)

    return apply


def _std(x: np.ndarray) -> np.ndarray:
    """Sample standard deviation over the last axis; 0 for a value that does not vary with
    the samples (an axis of length 1, such as a decision only argument)."""
    if x.shape[-1] == 1:
        return np.zeros(x.shape, dtype=float)
    return np.std(_num(x), axis=-1, ddof=1, keepdims=True)


def _probability(x: np.ndarray) -> np.ndarray:
    if x.dtype != bool:
        raise ValueError(
            "prob() needs a condition with true/false values, such as prob(profit < 0)"
        )
    return np.mean(x, axis=-1, keepdims=True)


def is_condition(node: ast.AST) -> bool:
    """Whether a parsed node can give true/false values: a comparison, ``and``/``or``/``not``,
    a name (such as a boolean output) or ``where(...)``. Arithmetic and numbers cannot."""
    if isinstance(node, ast.Expression):
        node = node.body
    if isinstance(node, ast.Compare | ast.BoolOp | ast.Name):
        return True
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, ast.Not)
    return (
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "where"
    )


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
    """Walk the tree, reject anything outside the whitelist and collect names.

    With ``statistics`` the statistic functions are allowed where the module docstring says;
    ``outer_names`` then collects the names used outside them. With ``constraint`` a
    comparison at the root counts as the boundary between the two sides of a constraint."""

    def __init__(self, source: str, statistics: bool = False, constraint: bool = False) -> None:
        self.source = source
        self.names: list[str] = []
        self.outer_names: list[str] = []
        self.statistics_used: list[str] = []
        self.allow_statistics = statistics
        self.constraint = constraint
        self._context: str | None = None  # an enclosing construct that rules out a statistic
        self._statistic: str | None = None  # the statistic function being visited

    def _visit_in(self, node: ast.AST, context: str | None) -> None:
        saved = self._context
        self._context = context if context is not None else saved
        try:
            self.visit(node)
        finally:
            self._context = saved

    def generic_visit(self, node: ast.AST) -> None:
        what = _NODE_NAMES.get(type(node), f"syntax '{type(node).__name__}'")
        raise _reject(self.source, node, what)

    def visit_Expression(self, node: ast.Expression) -> None:
        if self.constraint and isinstance(node.body, ast.Compare):
            self.visit_Compare(node.body, root=True)
        else:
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
        if self._statistic is None and node.id not in self.outer_names:
            self.outer_names.append(node.id)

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
        self._visit_in(node.operand, "'not'" if isinstance(node.op, ast.Not) else None)

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        word = "'and'" if isinstance(node.op, ast.And) else "'or'"
        for value in node.values:
            self._visit_in(value, word)

    def visit_Compare(self, node: ast.Compare, root: bool = False) -> None:
        for op in node.ops:
            if type(op) not in _COMPARE:
                sym = _SYMBOLS.get(type(op), type(op).__name__)
                raise _reject(self.source, node, f"comparison '{sym}'")
        context = None if root else "a comparison"
        self._visit_in(node.left, context)
        for comp in node.comparators:
            self._visit_in(comp, context)

    def visit_Call(self, node: ast.Call) -> None:
        if not isinstance(node.func, ast.Name):
            raise _reject(self.source, node.func, "calling anything but a plain function name")
        name = node.func.id
        if name not in FUNCTIONS and is_statistic_function(name):
            self._visit_statistic(node, name)
            return
        if name not in FUNCTIONS:
            allowed = ", ".join(FUNCTIONS)
            raise ValueError(
                f"unknown function {name!r} in expression {self.source!r}; allowed: {allowed}"
            )
        if node.keywords:
            raise _reject(self.source, node, f"keyword arguments to {name}()")
        for arg in node.args:
            self._visit_in(arg, f"{name}()")
        lo, hi, _ = FUNCTIONS[name]
        n = len(node.args)
        if not lo <= n <= hi:
            expected = str(lo) if lo == hi else f"{lo} to {hi}" if hi < 64 else f"at least {lo}"
            raise ValueError(
                f"{name}() takes {expected} argument(s), got {n} in expression {self.source!r}"
            )

    def _visit_statistic(self, node: ast.Call, name: str) -> None:
        call = _segment(self.source, node)
        if not self.allow_statistics:
            raise ValueError(
                f"statistic function {name}() is only allowed in optimization constraints, "
                f"not in expression {self.source!r}"
            )
        m = _PERCENTILE_CALL.fullmatch(name)
        if m and int(m.group(1)) > 100:
            raise ValueError(
                f"percentile function {name}() must be p0 to p100 in expression {self.source!r}"
            )
        if self._statistic is not None:
            raise ValueError(
                f"statistic function {name}() cannot be nested inside {self._statistic}() in "
                f"expression {self.source!r}"
            )
        if self._context is not None:
            raise ValueError(
                f"statistic function {call!r} cannot be used inside {self._context} in "
                f"expression {self.source!r}; a statistic stands at the top of a constraint side "
                "or is combined with numbers and decisions by + - * / **"
            )
        if node.keywords or len(node.args) != 1:
            raise ValueError(
                f"{name}() takes exactly 1 argument, got {call!r} in expression {self.source!r}"
            )
        if name == "prob" and not is_condition(node.args[0]):
            raise ValueError(
                f"prob() needs a condition such as prob(profit < 0), got {call!r} in "
                f"expression {self.source!r}"
            )
        if name not in self.statistics_used:
            self.statistics_used.append(name)
        self._statistic = name
        try:
            self._visit_in(node.args[0], None)
        finally:
            self._statistic = None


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
        name = node.func.id  # type: ignore[attr-defined]
        if name not in FUNCTIONS:  # a statistic function, allowed by the checker
            statistic = "prob" if name == "prob" else name
            return reducer(statistic)(_eval(node.args[0], env))
        fn = FUNCTIONS[name][2]
        return fn(*(_eval(a, env) for a in node.args))
    raise AssertionError(f"unchecked node {type(node).__name__}")  # pragma: no cover


@dataclass(frozen=True)
class Expression:
    """A parsed and checked expression. Build with :func:`parse`.

    ``names`` lists every name used; ``outer_names`` those used outside statistic functions
    and ``statistics`` the statistic functions used (both only differ from the plain case for
    ``parse(..., statistics=True)``)."""

    source: str
    tree: ast.Expression
    names: tuple[str, ...]
    outer_names: tuple[str, ...] = ()
    statistics: tuple[str, ...] = ()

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


def parse(source: str, statistics: bool = False, *, _constraint: bool = False) -> Expression:
    """Parse and check an expression. Raises ``ValueError`` for anything not allowed.

    ``statistics=True`` allows the statistic functions ``mean``, ``std``, ``pNN`` and
    ``prob`` (see the module docstring)."""
    if not isinstance(source, str):
        raise ValueError(f"expression must be a string, got {type(source).__name__}")
    text = source.strip()
    if not text:
        raise ValueError("expression must not be empty")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"invalid expression {source!r}: {exc.msg}") from None
    checker = _Checker(text, statistics=statistics, constraint=_constraint)
    checker.visit(tree)
    for name in checker.names:
        if keyword.iskeyword(name):  # pragma: no cover - the parser rejects these first
            raise ValueError(f"keyword {name!r} used as a name in expression {source!r}")
    return Expression(
        text,
        tree,
        tuple(checker.names),
        tuple(checker.outer_names),
        tuple(checker.statistics_used),
    )


def names_in(expression: str | Expression) -> tuple[str, ...]:
    """Names an expression depends on, in order of first appearance (functions excluded)."""
    expr = expression if isinstance(expression, Expression) else parse(expression)
    return expr.names


def evaluate(expression: str | Expression, env: Mapping[str, Any]) -> np.ndarray:
    """Parse (if needed) and evaluate an expression over ``env``."""
    expr = expression if isinstance(expression, Expression) else parse(expression)
    return expr.evaluate(env)
