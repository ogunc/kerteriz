"""Whether the installed libraries are the versions that uv.lock pins.

Output that comes from fitted forecasting and prediction models (statsmodels, scikit-learn,
on top of NumPy, SciPy and pandas) moves slightly between library releases and runtimes.
Tests that compare such output with a stored copy (the documented command output and the
chart gallery) compare it only when :func:`matches_lock` is true, so a run against other
supported versions, such as the CI job that installs the lowest allowed ones, does not fail
for that reason alone. Everything else is still compared.
"""

import tomllib
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

LOCK = Path(__file__).resolve().parent.parent / "uv.lock"
FITTING_LIBRARIES = ("numpy", "scipy", "pandas", "scikit-learn", "statsmodels")


@cache
def locked_versions() -> dict[str, frozenset[str]]:
    """Package name to the versions uv.lock pins for it (one per Python version range)."""
    if not LOCK.is_file():
        return {}
    found: dict[str, set[str]] = {}
    for package in tomllib.loads(LOCK.read_text(encoding="utf-8")).get("package", []):
        if "version" in package:
            found.setdefault(package["name"], set()).add(package["version"])
    return {name: frozenset(versions) for name, versions in found.items()}


@cache
def matches_lock(names: tuple[str, ...] = FITTING_LIBRARIES) -> bool:
    """Whether every package in ``names`` is installed at a version uv.lock pins."""
    locked = locked_versions()
    for name in names:
        try:
            installed = version(name)
        except PackageNotFoundError:
            return False
        if installed not in locked.get(name, ()):
            return False
    return True
