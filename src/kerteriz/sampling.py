"""Monte Carlo and Latin hypercube sampling of independent inputs.

Both methods draw an ``(n, d)`` matrix of uniforms in [0, 1) and push each column through the
matching input's ``ppf``. Column order follows the order of the ``inputs`` dict.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.stats import qmc

from kerteriz.distributions import Distribution

__all__ = ["METHODS", "sample", "uniforms"]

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


def sample(
    inputs: Mapping[str, Distribution],
    n: int,
    method: str = "lhs",
    seed: SeedLike = None,
) -> dict[str, np.ndarray]:
    """Sample independent inputs.

    Parameters
    ----------
    inputs:
        Mapping of input name to distribution. Its order fixes the column order.
    n:
        Number of samples per input.
    method:
        ``"lhs"`` (Latin hypercube, default) or ``"mc"`` (plain Monte Carlo).
    seed:
        Integer seed, ``numpy.random.Generator`` or ``None``. The same seed, method and inputs
        give identical output.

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
    u = uniforms(n, len(inputs), method=method, seed=seed)
    return {
        name: np.asarray(dist.ppf(u[:, j]), dtype=float)
        for j, (name, dist) in enumerate(inputs.items())
    }
