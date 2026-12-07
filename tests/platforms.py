"""Markers for tests that cannot run on every platform.

In Pyodide (``sys.platform == "emscripten"``) there are no child processes, no installed
console script, no threads to run the MCP server's async transport on, and the MCP SDK is
not available. Tests that need any of these carry :data:`needs_native`; on native Python the
marker never skips anything. A module whose imports already fail in a browser runtime calls
:func:`skip_module_in_browser` first, with the same reason.

Tests that create a symbolic link carry :data:`needs_symlinks`. An ordinary Windows account
may lack the privilege to create one (without Developer Mode, ``symlink_to`` fails with
WinError 1314); there they are skipped. On Linux and macOS links can always be made, so the
marker never skips anything there.
"""

import functools
import os
import sys
import tempfile

import pytest

BROWSER = sys.platform == "emscripten"

REASON = (
    "needs a subprocess, the installed console script, threads or the MCP server, "
    "which a browser runtime (Pyodide) does not have"
)

needs_native = pytest.mark.skipif(BROWSER, reason=REASON)


def skip_module_in_browser() -> None:
    """Skip a whole test module in a browser runtime before its imports can fail there."""
    if BROWSER:
        pytest.skip(REASON, allow_module_level=True)


@functools.cache
def can_symlink() -> bool:
    """Whether this account can create a symbolic link, tried once per run in a temporary folder."""
    with tempfile.TemporaryDirectory() as folder:
        target = os.path.join(folder, "target")
        os.mkdir(target)
        try:
            os.symlink(target, os.path.join(folder, "link"), target_is_directory=True)
        except OSError:
            return False
    return True


needs_symlinks = pytest.mark.skipif(
    not can_symlink(),
    reason="creates a symbolic link, which this account may not do "
    "(on Windows it needs the create symbolic link privilege or Developer Mode)",
)
