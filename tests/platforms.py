"""The marker for tests that cannot run in a browser runtime.

In Pyodide (``sys.platform == "emscripten"``) there are no child processes, no installed
console script, no threads to run the MCP server's async transport on, and the MCP SDK is
not available. Tests that need any of these carry :data:`needs_native`; on native Python the
marker never skips anything. A module whose imports already fail in a browser runtime calls
:func:`skip_module_in_browser` first, with the same reason.
"""

import sys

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
