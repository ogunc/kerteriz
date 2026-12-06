"""Rank correlation between inputs.

A correlation is stated as Spearman rank correlations between pairs of inputs; pairs not listed
are 0. :func:`build_matrix` turns the pairs into a full symmetric matrix, :func:`is_valid`
checks that it is a correlation matrix (symmetric, unit diagonal, positive semidefinite) and
:func:`nearest_correlation` repairs one that is not.

:class:`Correlation` bundles the input names, the matrix, the dependence method and its
options; :func:`kerteriz.sample` takes it through its ``correlation`` argument.

Dependence methods
------------------
``iman_conover``
    Normal scores reordered with the Cholesky factor of the target (Iman and Conover, 1982).
``gaussian_copula``
    A multivariate normal sample.
``t_copula``
    A multivariate t sample with ``df`` degrees of freedom; more joint extremes in the tails.

All three work with normal (or t) scores, whose Pearson correlation ``r`` gives a rank
correlation of about ``6 / pi * arcsin(r / 2)``. Each Spearman value is therefore converted to
``r = 2 sin(pi rho / 6)`` first, so the achieved rank correlation matches the stated one.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

__all__ = [
    "DEPENDENCE_METHODS",
    "Correlation",
    "CorrelationEstimate",
    "build_matrix",
    "from_data",
    "is_valid",
    "nearest_correlation",
    "pearson_to_spearman",
    "spearman_to_pearson",
]

DEPENDENCE_METHODS = ("iman_conover", "gaussian_copula", "t_copula")

_TOL = 1e-10


def _pair_parts(pair: Any) -> tuple[Any, Any, Any]:
    """``{"between": [a, b], "value": v}`` or ``(a, b, v)``."""
    if isinstance(pair, Mapping):
        between = pair.get("between")
        if not isinstance(between, Sequence) or isinstance(between, str) or len(between) != 2:
            raise ValueError(f"correlation pair {dict(pair)!r}: 'between' must name two inputs")
        if "value" not in pair:
            raise ValueError(f"correlation pair {dict(pair)!r}: 'value' is missing")
        return between[0], between[1], pair["value"]
    if isinstance(pair, Sequence) and not isinstance(pair, str) and len(pair) == 3:
        return pair[0], pair[1], pair[2]
    raise ValueError(
        f"correlation pair must be {{between: [a, b], value: v}} or (a, b, v), got {pair!r}"
    )


def build_matrix(names: Sequence[str], pairs: Sequence[Any]) -> np.ndarray:
    """Full symmetric correlation matrix over ``names`` from ``pairs``; unlisted pairs are 0.

    Each pair is ``{"between": [a, b], "value": v}`` or ``(a, b, v)``. Raises ``ValueError``
    for an unknown name, an input paired with itself, a repeated pair or a value outside
    [-1, 1]. Positive semidefiniteness is not checked here; see :func:`is_valid`.
    """
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError(f"correlation names must be unique, got {names}")
    index = {name: i for i, name in enumerate(names)}
    matrix = np.eye(len(names))
    seen: dict[frozenset[str], tuple[str, str]] = {}
    for pair in pairs:
        a, b, value = _pair_parts(pair)
        for name in (a, b):
            if name not in index:
                known = ", ".join(names) or "(none)"
                raise ValueError(
                    f"correlation pair {a}-{b}: unknown input {name!r}; known: {known}"
                )
        if a == b:
            raise ValueError(f"correlation pair {a}-{b}: an input cannot be paired with itself")
        key = frozenset((a, b))
        if key in seen:
            raise ValueError(f"correlation pair {a}-{b} is given more than once")
        seen[key] = (a, b)
        if isinstance(value, bool) or not isinstance(value, int | float | np.number):
            raise ValueError(f"correlation pair {a}-{b}: value must be a number, got {value!r}")
        v = float(value)
        if not -1 <= v <= 1:
            raise ValueError(f"correlation pair {a}-{b}: value must be within [-1, 1], got {v}")
        matrix[index[a], index[b]] = matrix[index[b], index[a]] = v
    return matrix


def _square(matrix: Any) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    if m.ndim != 2 or m.shape[0] != m.shape[1]:
        raise ValueError(f"correlation matrix must be square, got shape {m.shape}")
    return m


def _problem(matrix: Any, tol: float = _TOL) -> str | None:
    """Why ``matrix`` is not a valid correlation matrix, or ``None`` if it is."""
    m = _square(matrix)
    if not np.all(np.isfinite(m)):
        return "it has non-finite entries"
    if not np.allclose(m, m.T, atol=tol, rtol=0):
        return "it is not symmetric"
    if not np.allclose(np.diag(m), 1, atol=tol, rtol=0):
        return "its diagonal is not all 1"
    if np.any(np.abs(m) > 1 + tol):
        return "it has entries outside [-1, 1]"
    smallest = float(np.linalg.eigvalsh(m).min()) if m.size else 0.0
    if smallest < -tol * max(1, m.shape[0]):
        return (
            f"it is not positive semidefinite (smallest eigenvalue {smallest:.4g}), "
            "so the pairs contradict each other"
        )
    return None


def is_valid(matrix: Any, tol: float = _TOL) -> bool:
    """True for a symmetric, positive semidefinite matrix with unit diagonal."""
    return _problem(matrix, tol) is None


def nearest_correlation(
    matrix: Any, tol: float = 1e-12, max_iterations: int = 1000, min_eigenvalue: float = 1e-10
) -> np.ndarray:
    """Nearest correlation matrix in the Frobenius norm (Higham, 2002).

    Alternating projections with Dykstra's correction onto the positive semidefinite matrices
    and the unit diagonal matrices. The result has a unit diagonal and eigenvalues of at least
    about ``min_eigenvalue``, so it can be factorized. A valid matrix comes back unchanged.
    """
    a = _square(matrix)
    a = (a + a.T) / 2
    if is_valid(a) and np.linalg.eigvalsh(a).min() >= min_eigenvalue:
        return a.copy()
    y = a.copy()
    correction = np.zeros_like(a)
    for _ in range(max_iterations):
        r = y - correction
        w, v = np.linalg.eigh(r)
        x = (v * np.maximum(w, min_eigenvalue)) @ v.T
        correction = x - r
        y_next = x.copy()
        np.fill_diagonal(y_next, 1.0)
        done = np.linalg.norm(y_next - y) <= tol * max(1.0, np.linalg.norm(y_next))
        y = y_next
        if done:
            break
    y = (y + y.T) / 2
    # rescale to a unit diagonal so tiny drifts in the last projection do not remain
    d = np.sqrt(np.diag(y))
    y = y / np.outer(d, d)
    np.fill_diagonal(y, 1.0)
    return np.clip(y, -1.0, 1.0)


def spearman_to_pearson(rho: Any) -> np.ndarray:
    """Pearson correlation of a bivariate normal with Spearman ``rho``: ``2 sin(pi rho / 6)``."""
    return 2 * np.sin(np.pi * np.asarray(rho, dtype=float) / 6)


def pearson_to_spearman(r: Any) -> np.ndarray:
    """Inverse of :func:`spearman_to_pearson`: ``6 / pi * arcsin(r / 2)``."""
    return 6 / np.pi * np.arcsin(np.asarray(r, dtype=float) / 2)


def factor(matrix: Any) -> np.ndarray:
    """``L`` with ``L @ L.T == matrix``: Cholesky, or a symmetric eigen factor when the matrix
    is only semidefinite (for example a correlation of exactly 1).

    Some runtimes (NumPy in Pyodide) return NaN from Cholesky instead of raising on a singular
    matrix, so a non finite factor takes the same eigenvalue fallback as a raised error."""
    m = _square(matrix)
    try:
        lower = np.linalg.cholesky(m)
    except np.linalg.LinAlgError:
        lower = None
    if lower is None or not np.isfinite(lower).all():
        w, v = np.linalg.eigh(m)
        return v * np.sqrt(np.maximum(w, 0))
    return lower


def _check_method(method: Any, df: Any) -> float | None:
    if method not in DEPENDENCE_METHODS:
        raise ValueError(f"correlation method must be one of {DEPENDENCE_METHODS}, got {method!r}")
    if method == "t_copula":
        if df is None:
            raise ValueError("correlation method 't_copula' needs 'df' (degrees of freedom)")
        if isinstance(df, bool) or not isinstance(df, int | float | np.number) or not df > 0:
            raise ValueError(f"correlation 'df' must be a positive number, got {df!r}")
        if not np.isfinite(df):
            raise ValueError("correlation 'df' must be finite; use gaussian_copula instead")
        return float(df)
    if df is not None:
        raise ValueError(f"correlation 'df' applies to 't_copula' only, not to {method!r}")
    return None


_ADJUST_HINT = "fix the values, or set adjust: true to use the nearest valid matrix"


@dataclass(frozen=True, eq=False)
class Correlation:
    """Rank correlation between some inputs, ready for :func:`kerteriz.sample`.

    Attributes
    ----------
    names:
        The correlated inputs, in matrix order. Other inputs stay independent.
    matrix:
        The Spearman matrix sampling aims for (the used matrix).
    method:
        ``"iman_conover"``, ``"gaussian_copula"`` or ``"t_copula"``.
    df:
        Degrees of freedom of the t copula; ``None`` otherwise.
    requested:
        The matrix as stated before any adjustment; equal to ``matrix`` when not adjusted.
    """

    names: tuple[str, ...]
    matrix: np.ndarray
    method: str = "iman_conover"
    df: float | None = None
    requested: np.ndarray | None = field(default=None)

    def __post_init__(self) -> None:
        names = tuple(self.names)
        if len(set(names)) != len(names):
            raise ValueError(f"correlation names must be unique, got {list(names)}")
        matrix = _square(self.matrix).copy()
        if matrix.shape[0] != len(names):
            raise ValueError(
                f"correlation matrix is {matrix.shape[0]}x{matrix.shape[1]} "
                f"but {len(names)} names are given"
            )
        df = _check_method(self.method, self.df)
        requested = matrix.copy() if self.requested is None else _square(self.requested).copy()
        if requested.shape != matrix.shape:
            raise ValueError("requested and used correlation matrices differ in shape")
        problem = _problem(matrix)
        if problem:
            raise ValueError(f"invalid correlation matrix for {', '.join(names)}: {problem}")
        problem = _problem(spearman_to_pearson(matrix))
        if problem:
            raise ValueError(
                f"invalid correlation matrix for {', '.join(names)} after converting the "
                f"Spearman values to Pearson: {problem}"
            )
        matrix.setflags(write=False)
        requested.setflags(write=False)
        object.__setattr__(self, "names", names)
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "df", df)
        object.__setattr__(self, "requested", requested)

    @classmethod
    def from_pairs(
        cls,
        names: Sequence[str],
        pairs: Sequence[Any],
        method: str = "iman_conover",
        df: float | None = None,
        adjust: bool = False,
    ) -> Correlation:
        """Build from pairs (see :func:`build_matrix`) and validate.

        An invalid matrix raises ``ValueError`` unless ``adjust`` is true; then the nearest
        valid matrix is used and the stated one is kept as :attr:`requested`.
        """
        _check_method(method, df)
        requested = build_matrix(names, pairs)
        used = requested
        problem = _problem(used)
        if problem:
            if not adjust:
                raise ValueError(
                    f"invalid correlation matrix for {', '.join(names)}: {problem}; {_ADJUST_HINT}"
                )
            used = nearest_correlation(used)
        pearson = spearman_to_pearson(used)
        problem = _problem(pearson)
        if problem:
            if not adjust:
                raise ValueError(
                    f"invalid correlation matrix for {', '.join(names)} after converting "
                    f"the Spearman values to Pearson: {problem}; {_ADJUST_HINT}"
                )
            used = pearson_to_spearman(nearest_correlation(pearson))
            np.fill_diagonal(used, 1.0)
        return cls(tuple(names), used, method, df, requested)

    @property
    def adjusted(self) -> bool:
        """True when the used matrix differs from the requested one."""
        assert self.requested is not None
        return not np.array_equal(self.matrix, self.requested)

    def dependence_matrix(self) -> np.ndarray:
        """Pearson matrix of the normal (or t) scores that drive the dependence sample:
        ``2 sin(pi rho / 6)`` of each Spearman value, for every method."""
        return spearman_to_pearson(self.matrix)

    def to_dict(self) -> dict[str, Any]:
        """JSON friendly form, for run information."""
        assert self.requested is not None
        return {
            "method": self.method,
            "df": self.df,
            "names": list(self.names),
            "adjusted": self.adjusted,
            "requested": self.requested.tolist(),
            "used": self.matrix.tolist(),
        }

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Correlation):
            return NotImplemented
        return (
            self.names == other.names
            and self.method == other.method
            and self.df == other.df
            and np.array_equal(self.matrix, other.matrix)
            and np.array_equal(self.requested, other.requested)
        )

    __hash__ = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Estimate from data
# ---------------------------------------------------------------------------


class CorrelationEstimate(NamedTuple):
    """Rank correlations estimated from a table.

    ``pairs`` is in the form of the model file's ``correlations.pairs``; ``matrix`` is the full
    Spearman matrix; ``rows_used`` and ``rows_dropped`` count the rows kept and the rows dropped
    for missing values.
    """

    pairs: list[dict[str, Any]]
    matrix: pd.DataFrame
    rows_used: int
    rows_dropped: int


def from_data(
    table: pd.DataFrame | Mapping[str, Any], columns: Sequence[str], decimals: int | None = None
) -> CorrelationEstimate:
    """Spearman rank correlations between ``columns`` of ``table``.

    Rows with a missing value in any of the columns are dropped; how many is reported in the
    result. Every pair of columns appears in ``pairs`` as ``{"between": [a, b], "value": v}``,
    ready for a model file's ``correlations`` section; ``decimals`` rounds the values.
    """
    frame = table if isinstance(table, pd.DataFrame) else pd.DataFrame(table)
    columns = list(columns)
    if len(columns) < 2:
        raise ValueError(f"from_data needs at least two columns, got {columns}")
    if len(set(columns)) != len(columns):
        raise ValueError(f"columns must not repeat, got {columns}")
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise ValueError(
            f"column(s) {', '.join(map(repr, missing))} not found; "
            f"available: {', '.join(map(str, frame.columns))}"
        )
    data = frame[columns]
    for c in columns:
        if not (pd.api.types.is_numeric_dtype(data[c]) or pd.api.types.is_bool_dtype(data[c])):
            raise ValueError(f"column {c!r} is not numeric")
    data = data.astype(float).replace([np.inf, -np.inf], np.nan)
    complete = data.dropna()
    dropped = len(data) - len(complete)
    if len(complete) < 3:
        raise ValueError(
            f"from_data needs at least 3 complete rows, got {len(complete)} "
            f"({dropped} dropped for missing values)"
        )
    constant = [c for c in columns if complete[c].nunique() < 2]
    if constant:
        raise ValueError(
            f"column(s) {', '.join(map(repr, constant))} have a single value; "
            "no rank correlation exists"
        )
    matrix = complete.corr(method="spearman")
    pairs = []
    for i, a in enumerate(columns):
        for b in columns[i + 1 :]:
            v = float(matrix.loc[a, b])
            pairs.append(
                {"between": [a, b], "value": v if decimals is None else round(v, decimals)}
            )
    return CorrelationEstimate(pairs, matrix, len(complete), dropped)
