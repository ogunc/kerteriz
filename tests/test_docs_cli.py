"""The command line output shown in the docs is the real output.

Every ``$ kerteriz ...`` line of a ``console`` block in docs/cli.md and README.md is run
through :func:`kerteriz.cli.main`, and what it prints (stdout, then stderr) is compared with
the lines under it. Commands run in order in one scratch folder that sees the repository's
``examples`` and ``tests/data``, so files they save stay out of the repository. The shell
forms used in the docs are emulated: ``; echo "exit $?"`` and ``| head -N``. Blocks for
``--help`` are skipped: argparse lays out help differently across Python versions.

Lines are compared word by word, and numbers to a relative tolerance of 1e-4: iterative fits
(such as ARIMA) can differ in the sixth digit between Python versions and platforms, which
also shifts the alignment of table columns.

The output of ``forecast`` and ``predict`` comes from fitted models whose numbers move between
library releases, so it is compared only when the installed libraries are the versions in
uv.lock (see ``locked_versions.py``); otherwise those commands must still succeed.
"""

import math
import re
import shlex
from pathlib import Path

import pytest

from kerteriz.cli import main
from locked_versions import matches_lock

ROOT = Path(__file__).resolve().parent.parent
FILES = ["docs/cli.md", "README.md"]
ECHO_EXIT = '; echo "exit $?"'
# commands whose output comes from fitted forecasting and prediction models
FITTED = ("kerteriz forecast ", "kerteriz predict ")


def documented(path: Path) -> list[tuple[str, list[str]]]:
    """``(command, expected output lines)`` for every command in the console blocks."""
    commands: list[tuple[str, list[str]]] = []
    for block in re.findall(r"```console\n(.*?)```", path.read_text(encoding="utf-8"), re.S):
        for line in block.splitlines():
            if line.startswith("$ "):
                commands.append((line[2:], []))
            elif commands:
                commands[-1][1].append(line)
    return commands


REL_TOL = 1e-4


def _same_word(expected: str, got: str) -> bool:
    if expected == got:
        return True
    try:
        a, b = float(expected.rstrip(",.")), float(got.rstrip(",."))
    except ValueError:
        return False
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-9)


def same_output(expected: list[str], got: list[str]) -> bool:
    """Whether the lines match word by word, numbers to :data:`REL_TOL`."""
    if len(expected) != len(got):
        return False
    for e, g in zip(expected, got, strict=True):
        ew, gw = e.split(), g.split()
        if len(ew) != len(gw) or not all(map(_same_word, ew, gw)):
            return False
    return True


def run(command: str, capsys) -> list[str]:
    echo = command.endswith(ECHO_EXIT)
    if echo:
        command = command[: -len(ECHO_EXIT)]
    head = None
    if "|" in command:
        command, pipe = (part.strip() for part in command.split("|", 1))
        match = re.fullmatch(r"head -(\d+)", pipe)
        assert match, f"unsupported pipe in the docs: {pipe!r}"
        head = int(match.group(1))
    argv = shlex.split(command)
    assert argv[0] == "kerteriz", command
    code = main(argv[1:])
    out, err = capsys.readouterr()
    lines = (out + err).rstrip("\n").splitlines() if (out + err).strip() else []
    if head is not None:
        lines = lines[:head]
    if echo:
        lines.append(f"exit {code}")
    else:
        assert code == 0, f"{command} exited with {code}: {err}"
    return lines


# fitting the forecast and prediction models takes several seconds, so the default run leaves
# those commands out and the slow run checks every command
@pytest.mark.parametrize(
    "fitted", [False, pytest.param(True, marks=pytest.mark.slow)], ids=["quick", "all"]
)
@pytest.mark.parametrize("name", FILES)
def test_documented_output_matches(name, fitted, tmp_path, monkeypatch, capsys):
    (tmp_path / "examples").symlink_to(ROOT / "examples", target_is_directory=True)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "data").symlink_to(ROOT / "tests" / "data", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    commands = [(c, e) for c, e in documented(ROOT / name) if "--help" not in c]
    assert commands, f"no commands found in {name}"
    if not fitted:
        commands = [(c, e) for c, e in commands if not c.startswith(FITTED)]
    mismatches = []
    for command, expected in commands:
        got = run(command, capsys)
        if command.startswith(FITTED) and not matches_lock():
            continue  # other library versions than the locked ones: run, but do not compare
        if not same_output(expected, got):
            mismatches.append(f"$ {command}\n--- documented\n" + "\n".join(expected))
            mismatches[-1] += "\n--- actual\n" + "\n".join(got)
    assert not mismatches, "\n\n".join(mismatches)
