"""Monte Carlo and Latin hypercube sampling, optionally with rank correlated inputs.

Both methods draw an ``(n, d)`` matrix of uniforms in [0, 1) and push each column through the
matching input's ``ppf``. Column order follows the order of the ``inputs`` dict.

With a :class:`kerteriz.correlation.Correlation`, the columns of the correlated inputs are then
reordered so that their ranks follow a dependence sample (Iman-Conover scores, a Gaussian copula
or a t copula). Reordering never changes the values, so every input keeps its distribution and
its Latin hypercube stratification exactly; only the pairing of values across inputs changes.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy import special
from scipy.stats import qmc

from kerteriz.correlation import Correlation, factor
from kerteriz.distributions import Distribution

__all__ = ["METHODS", "dependence_sample", "reorder", "sample", "uniforms"]

METHODS = ("mc", "lhs")

SeedLike = int | np.random.Generator | None


def uniforms(n: int, d: int, method: str = "lhs", seed: SeedLike = None) -> np.ndarray:
    """Return an ``(n, d)`` matrix of uniforms in [0, 1).

    ``"mc"`` draws independent uniforms from ``numpy.random.default_rng(seed)``.
    ``"lhs"`` draws a Latin hypercube from ``scipy.stats.qmc.LatinHypercube`` with the same seed.
    """
    if isinstance(n, bool) or not isinstance(n, int | np.integer) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if isinstance(d, bool) or not isinstance(d, int | np.integer) or d < 1:
        raise ValueError(f"d must be a positive integer, got {d!r}")
    if method == "mc":
        return np.random.default_rng(seed).random((int(n), int(d)))
    if method == "lhs":
        return qmc.LatinHypercube(d=int(d), rng=seed).random(int(n))
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def _dependence_rng(seed: SeedLike) -> np.random.Generator:
    """Random stream for the dependence sample, separate from the one for the marginals so the
    uncorrelated columns match an uncorrelated run with the same seed."""
    if isinstance(seed, np.random.Generator):
        return seed
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(np.random.SeedSequence(int(seed), spawn_key=(1,)))


# smallest eigenvalue below which the scores' own correlation counts as singular
SINGULAR_TOLERANCE = 1e-10


def dependence_sample(correlation: Correlation, n: int, rng: np.random.Generator) -> np.ndarray:
    """An ``(n, k)`` sample whose ranks carry the target dependence of ``correlation``.

    - ``iman_conover``: van der Waerden normal scores ``Phi^-1(i / (n + 1))``, permuted at
      random in each column, decorrelated with the Cholesky factor of their own correlation
      and then mixed with the Cholesky factor of the target matrix.
    - ``gaussian_copula``: multivariate normal with the Pearson equivalent of the target.
    - ``t_copula``: multivariate t with ``df`` degrees of freedom and the same matrix.
    """
    k = len(correlation.names)
    target = factor(correlation.dependence_matrix())
    if correlation.method == "iman_conover":
        scores = special.ndtri(np.arange(1, n + 1) / (n + 1))
        m = np.column_stack([rng.permutation(scores) for _ in range(k)])
        if n > k:
            own = np.corrcoef(m, rowvar=False).reshape(k, k)
            # identity correlation; skipped when the scores' own correlation is singular
            # (two columns drew the same permutation, which small samples can do)
            if np.linalg.eigvalsh(own).min() > SINGULAR_TOLERANCE:
                white = np.linalg.solve(factor(own), m.T).T
                if np.isfinite(white).all():
                    m = white
        return m @ target.T
    z = rng.standard_normal((n, k)) @ target.T
    if correlation.method == "gaussian_copula":
        return z
    assert correlation.df is not None
    w = rng.chisquare(correlation.df, size=n) / correlation.df
    return z / np.sqrt(w)[:, None]


def _ranks(x: np.ndarray) -> np.ndarray:
    """0 based ranks; ties (probability zero for continuous scores) broken by position."""
    ranks = np.empty(x.size, dtype=np.intp)
    ranks[np.argsort(x, kind="stable")] = np.arange(x.size)
    return ranks


def reorder(values: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """``values`` rearranged so that their ranks equal the ranks of ``scores``."""
    return np.sort(values, kind="stable")[_ranks(scores)]


def sample(
    inputs: Mapping[str, Distribution],
    n: int,
    method: str = "lhs",
    seed: SeedLike = None,
    correlation: Correlation | None = None,
) -> dict[str, np.ndarray]:
    """Sample inputs, independent or rank correlated.

    Parameters
    ----------
    inputs:
        Mapping of input name to distribution. Its order fixes the column order.
    n:
        Number of samples per input.
    method:
        ``"lhs"`` (Latin hypercube, default) or ``"mc"`` (plain Monte Carlo).
    seed:
        Integer seed, ``numpy.random.Generator`` or ``None``. The same seed, method, inputs and
        correlation give identical output.
    correlation:
        Optional :class:`kerteriz.correlation.Correlation` between some of the inputs. Inputs
        it does not name are sampled exactly as without it.

    Returns
    -------
    dict
        Mapping of input name to a 1D float array of length ``n``.
    """
    if not isinstance(inputs, Mapping) or not inputs:
        raise ValueError("inputs must be a non-empty mapping of name to Distribution")
    for name, dist in inputs.items():
        if not isinstance(dist, Distribution):
            raise ValueError(f"input {name!r} is not a Distribution: {dist!r}")
    if correlation is not None:
        if not isinstance(correlation, Correlation):
            raise ValueError(
                f"correlation must be a kerteriz Correlation, got {type(correlation).__name__}"
            )
        unknown = [c for c in correlation.names if c not in inputs]
        if unknown:
            raise ValueError(
                f"correlation names input(s) {', '.join(map(repr, unknown))} "
                "that are not being sampled"
            )
    u = uniforms(n, len(inputs), method=method, seed=seed)
    out = {
        name: np.asarray(dist.ppf(u[:, j]), dtype=float)
        for j, (name, dist) in enumerate(inputs.items())
    }
    if correlation is not None and len(correlation.names) > 1:
        scores = dependence_sample(correlation, int(n), _dependence_rng(seed))
        for j, name in enumerate(correlation.names):
            out[name] = reorder(out[name], scores[:, j])
    return out
