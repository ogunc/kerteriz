import math

import numpy as np
import pytest

from kerteriz.expressions import FUNCTIONS, Expression, evaluate, names_in, parse

A = np.array([1.0, -2.0, 3.0, 0.5])
B = np.array([2.0, 2.0, -1.0, 4.0])
F = np.array([True, False, True, False])
ENV = {"a": A, "b": B, "f": F, "k": 3}


def ev(text):
    return evaluate(text, ENV)


# -- allowed syntax ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2.5", 2.5),
        ("7", 7),
        ("1e3", 1000.0),
        ("a + b", A + B),
        ("a - b", A - B),
        ("a * b", A * B),
        ("a / b", A / B),
        ("a ** 2", A**2),
        ("b % 3", np.mod(B, 3)),
        ("-a", -A),
        ("+a", A),
        ("-(a + b) * k", -(A + B) * 3),
        ("(a + b) * (a - b)", (A + B) * (A - B)),
        ("2 ** -1", 0.5),
        ("k", 3),
    ],
)
def test_arithmetic(text, expected):
    np.testing.assert_allclose(ev(text), expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a < b", A < B),
        ("a <= 1", A <= 1),
        ("a > b", A > B),
        ("a >= 1", A >= 1),
        ("a == 3", A == 3),
        ("a != 3", A != 3),
        ("0 < a < 2", (A > 0) & (A < 2)),
        ("b > a >= 1", (B > A) & (A >= 1)),
    ],
)
def test_comparisons(text, expected):
    result = ev(text)
    assert result.dtype == bool
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("a > 0 and b > 0", (A > 0) & (B > 0)),
        ("a > 0 or b > 3", (A > 0) | (B > 3)),
        ("not f", ~F),
        ("not (a > 0) or f", ~(A > 0) | F),
        ("f and a > 0 and b > 0", F & (A > 0) & (B > 0)),
    ],
)
def test_logical_ops_are_elementwise(text, expected):
    np.testing.assert_array_equal(ev(text), expected)


def test_booleans_take_part_in_arithmetic():
    np.testing.assert_array_equal(ev("f * 10"), np.where(F, 10.0, 0.0))
    np.testing.assert_array_equal(ev("-f"), -F.astype(float))
    np.testing.assert_array_equal(ev("f - f"), np.zeros(4))
    np.testing.assert_array_equal(ev("(a > 0) + (b > 0)"), (A > 0) * 1.0 + (B > 0) * 1.0)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("abs(a)", np.abs(A)),
        ("min(a, b)", np.minimum(A, B)),
        ("min(a, b, 0)", np.minimum(np.minimum(A, B), 0)),
        ("max(a, b)", np.maximum(A, B)),
        ("max(a, 1)", np.maximum(A, 1)),
        ("sqrt(abs(a))", np.sqrt(np.abs(A))),
        ("exp(a)", np.exp(A)),
        ("log(abs(a))", np.log(np.abs(A))),
        ("log10(abs(b))", np.log10(np.abs(B))),
        ("floor(a * 1.5)", np.floor(A * 1.5)),
        ("ceil(a * 1.5)", np.ceil(A * 1.5)),
        ("round(a / 3)", np.round(A / 3)),
        ("round(a / 3, 2)", np.round(A / 3, 2)),
        ("where(a > 0, a, b)", np.where(A > 0, A, B)),
        ("where(f, 1, 0)", F.astype(int)),
        ("clip(a, 0, 2)", np.clip(A, 0, 2)),
        ("clip(a, b, 5)", np.clip(A, B, 5)),
    ],
)
def test_functions(text, expected):
    np.testing.assert_allclose(ev(text), expected)


def test_every_function_is_tested():
    assert set(FUNCTIONS) == {
        "abs",
        "min",
        "max",
        "sqrt",
        "exp",
        "log",
        "log10",
        "floor",
        "ceil",
        "round",
        "where",
        "clip",
    }


def test_division_by_zero_gives_inf_without_warning():
    with np.errstate(all="raise"):
        np.testing.assert_array_equal(
            evaluate("a / 0", {"a": np.array([1.0, -1.0])}), [math.inf, -math.inf]
        )


def test_scalars_only():
    assert ev("2 + 3 * 4") == 14
    assert isinstance(ev("1 + 1"), np.ndarray)


def test_whitespace_is_stripped():
    assert parse("  a + 1 \n").source == "a + 1"


# -- names ---------------------------------------------------------------------


def test_names_in_order_without_duplicates_or_functions():
    assert names_in("total * rate + max(total, floor(c)) - rate") == ("total", "rate", "c")
    assert names_in("3 + 4") == ()
    assert names_in(parse("x and not y")) == ("x", "y")


def test_parse_returns_expression():
    expr = parse("a + b")
    assert isinstance(expr, Expression)
    assert expr.names == ("a", "b")
    assert str(expr) == "a + b"
    np.testing.assert_allclose(expr.evaluate(ENV), A + B)


def test_undefined_name_at_evaluation():
    with pytest.raises(ValueError, match="undefined name.*'zz'"):
        ev("a + zz")


# -- rejected syntax -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("a.real", "attribute access.*a.real"),
        ("a[0]", "subscript.*a\\[0\\]"),
        ("lambda: 1", "lambda"),
        ("'text'", "string"),
        ("f'{a}'", "string"),
        ("b'x'", "string"),
        ("True", "constant True"),
        ("None", "constant None"),
        ("1j", "constant 1j"),
        ("foo(a)", "unknown function 'foo'"),
        ("__import__('os')", "unknown function '__import__'"),
        ("a.b()", "attribute access|calling"),
        ("(lambda x: x)(1)", "calling anything but a plain function name"),
        ("a // 2", "operator '//'"),
        ("a @ b", "operator '@'"),
        ("a & b", "operator '&'"),
        ("a | b", "operator '\\|'"),
        ("a ^ b", "operator '\\^'"),
        ("a << 1", "operator '<<'"),
        ("~a", "operator '~'"),
        ("a is b", "comparison 'is'"),
        ("a in b", "comparison 'in'"),
        ("a if f else b", "conditional expression"),
        ("[a, b]", "list"),
        ("(a, b)", "tuple"),
        ("{a: 1}", "dict"),
        ("{a}", "set"),
        ("[x for x in a]", "comprehension"),
        ("(y := 1)", "assignment expression"),
        ("max(*a)", "starred argument"),
        ("round(a, ndigits=2)", "keyword arguments"),
        ("max(a)", "max\\(\\) takes at least 2"),
        ("sqrt(a, b)", "sqrt\\(\\) takes 1 argument"),
        ("where(f, a)", "where\\(\\) takes 3"),
        ("round(a, 1, 2)", "round\\(\\) takes 1 to 2"),
        ("max + 1", "function name 'max' used as a value"),
        ("a +", "invalid expression"),
        ("a = 1", "invalid expression"),
        ("", "must not be empty"),
        ("   ", "must not be empty"),
    ],
)
def test_rejected(text, match):
    with pytest.raises(ValueError, match=match):
        parse(text)


def test_non_string_rejected():
    with pytest.raises(ValueError, match="must be a string"):
        parse(42)


def test_round_digits_must_be_integer():
    with pytest.raises(ValueError, match="digits must be a single integer"):
        ev("round(a, 1.5)")


def test_rejection_names_offending_part():
    with pytest.raises(ValueError) as info:
        parse("a + b.__class__")
    assert "b.__class__" in str(info.value)
