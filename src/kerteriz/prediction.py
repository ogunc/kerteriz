"""Tabular prediction: learn one column of a table from the others.

This module needs scikit-learn, an optional dependency: ``pip install kerteriz[predict]``.
"""

from __future__ import annotations

from typing import Any

INSTALL_HINT = "pip install kerteriz[predict]"


def _sklearn() -> Any:
    """The ``sklearn`` package, or ImportError with the install hint."""
    try:
        import sklearn
    except ImportError as exc:
        raise ImportError(
            f"prediction needs scikit-learn, an optional dependency; install it with {INSTALL_HINT}"
        ) from exc
    return sklearn
