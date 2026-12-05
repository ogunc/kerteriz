"""The ``kerteriz`` command: everything kerteriz does on a file, from a terminal.

The command line is a thin layer over the library: each command reads its files, calls the
library and prints the result, as text for a person or, with ``--json``, as one JSON document
for a program. No analysis happens here.

Conventions
-----------
- Exit codes: 0 success, 1 a failure while running (the inputs were valid but the analysis
  could not finish, or an optional extra is missing), 2 invalid input (a file that is missing
  or does not validate, a bad option).
- Errors: one line on stderr starting with ``error:``; with ``--json`` the JSON object
  ``{"error": {"type": ..., "message": ...}}`` on stdout instead. A traceback only with
  ``--debug``.
- Heavy modules are imported inside the command that needs them, so ``kerteriz --version``
  starts fast.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import sys
import traceback
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NoReturn, TextIO

from kerteriz import __version__

__all__ = ["EXIT_FAILURE", "EXIT_INVALID", "EXIT_OK", "detect_kind", "main", "to_jsonable"]

EXIT_OK = 0
EXIT_FAILURE = 1
EXIT_INVALID = 2

# top level key that marks each kind of YAML file
KIND_KEYS: dict[str, tuple[str, ...]] = {
    "tree": ("tree",),
    "diagram": ("nodes",),
    "schedule": ("tasks",),
    "model": ("inputs", "outputs"),
}
KINDS = tuple(KIND_KEYS)


class CliError(Exception):
    """An error reported to the user: a message, an exit code and an error type."""

    def __init__(self, message: str, code: int = EXIT_INVALID, type: str = "InvalidInput"):
        super().__init__(message)
        self.code = code
        self.type = type


def invalid(message: str, type: str = "InvalidInput") -> CliError:
    return CliError(message, EXIT_INVALID, type)


@contextmanager
def reading() -> Iterator[None]:
    """Report any error raised while reading and checking input as invalid input (exit 2)."""
    try:
        yield
    except (CliError, ImportError):
        raise
    except Exception as exc:
        raise CliError(str(exc), EXIT_INVALID, type(exc).__name__) from exc


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def to_jsonable(value: Any) -> Any:
    """``value`` as plain JSON values.

    DataFrames become lists of records (the index becomes the first field unless it is the
    default 0, 1, 2, ... index), Series and mappings become objects, NumPy scalars and arrays
    become numbers and lists, NaN and infinities become ``null``, dates and times ISO text,
    paths text. Anything else is converted with ``str``.
    """
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, set | frozenset):
        return [to_jsonable(v) for v in sorted(value, key=str)]
    if isinstance(value, Path):
        return str(value)

    pd = sys.modules.get("pandas")
    if pd is not None:
        if value is pd.NaT or value is pd.NA:
            return None
        if isinstance(value, pd.DataFrame):
            return _records(value, pd)
        if isinstance(value, pd.Series):
            return {str(k): to_jsonable(v) for k, v in value.items()}
        if isinstance(value, pd.Index):
            return [to_jsonable(v) for v in value]
    np = sys.modules.get("numpy")
    if np is not None:
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return to_jsonable(float(value))
        if isinstance(value, np.datetime64):
            return None if np.isnat(value) else str(value)
        if isinstance(value, np.ndarray):
            return [to_jsonable(v) for v in value.tolist()]
    if isinstance(value, dt.datetime | dt.date | dt.time):
        return value.isoformat()
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    return str(value)


def _records(frame: Any, pd: Any) -> list[dict[str, Any]]:
    index = frame.index
    default = (
        isinstance(index, pd.RangeIndex)
        and index.start == 0
        and index.step == 1
        and index.name is None
    )
    if not default:
        names = [n if n is not None else "index" for n in index.names]
        frame = frame.copy()
        frame.index = index.set_names(names)
        frame = frame.reset_index()
    columns = [str(c) for c in frame.columns]
    return [
        {c: to_jsonable(v) for c, v in zip(columns, row, strict=True)}
        for row in frame.itertuples(index=False, name=None)
    ]


def dumps(document: Any) -> str:
    """One JSON document, as text."""
    return json.dumps(to_jsonable(document), indent=2, ensure_ascii=False, allow_nan=False)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


class Output:
    """Where a command writes.

    ``print`` writes the human report (silenced by ``--quiet`` and ``--json``);
    ``artifact`` writes something the user asked for as text, such as a schema, DOT text or
    YAML (silenced only by ``--json``); ``note`` writes a line to stderr (silenced by
    ``--quiet`` and ``--json``).
    """

    def __init__(self, json_mode: bool, quiet: bool, stdout: TextIO, stderr: TextIO) -> None:
        self.json = json_mode
        self.quiet = quiet
        self.stdout = stdout
        self.stderr = stderr

    def print(self, *lines: str) -> None:
        if not (self.json or self.quiet):
            for line in lines:
                print(line, file=self.stdout)

    def table(self, frame: Any, title: str | None = None) -> None:
        if title is not None:
            self.print(title)
        self.print(table_text(frame))

    def artifact(self, text: str) -> None:
        if not self.json:
            self.stdout.write(text if text.endswith("\n") else text + "\n")

    def note(self, text: str) -> None:
        if not (self.json or self.quiet):
            print(text, file=self.stderr)


def number(value: Any) -> str:
    """A number for text output: six significant digits, ``n/a`` for a missing value."""
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    try:
        x = float(value)
    except (TypeError, ValueError):
        return str(value)
    return "n/a" if math.isnan(x) else f"{x:.6g}"


def table_text(frame: Any) -> str:
    """A DataFrame as aligned text, floats with six significant digits."""
    if len(frame) == 0:
        return "(none)"
    return frame.to_string(float_format=number, na_rep="n/a")


# ---------------------------------------------------------------------------
# Input files
# ---------------------------------------------------------------------------


def existing_file(path: str) -> Path:
    p = Path(path)
    if not p.exists():
        raise invalid(f"file not found: {path}", "FileNotFoundError")
    if not p.is_file():
        raise invalid(f"not a file: {path}", "FileNotFoundError")
    return p


def existing_folder(path: str) -> Path:
    p = Path(path)
    if not p.is_dir():
        raise invalid(f"folder not found: {path}", "FileNotFoundError")
    return p


def detect_kind(path: str | Path) -> str:
    """The kind of a kerteriz YAML file from its top level keys: ``tree`` (key ``tree``),
    ``diagram`` (``nodes``), ``schedule`` (``tasks``) or ``model`` (``inputs`` or
    ``outputs``). Raises :class:`CliError` (invalid input) when no kind or more than one
    matches."""
    import yaml

    p = existing_file(str(path))
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        first = str(exc).splitlines()[0] if str(exc) else "cannot parse"
        mark = getattr(exc, "problem_mark", None)
        where = f" (line {mark.line + 1})" if mark is not None else ""
        raise invalid(f"{p}: invalid YAML{where}: {first}", "YAMLError") from exc
    except UnicodeDecodeError as exc:
        raise invalid(f"{p}: not a text file", "UnicodeDecodeError") from exc
    if not isinstance(data, dict):
        raise invalid(f"{p}: expected a mapping of keys at the top level", "UnknownKind")
    keys = [str(k) for k in data]
    found = [kind for kind, marks in KIND_KEYS.items() if any(k in data for k in marks)]
    if len(found) == 1:
        return found[0]
    listed = ", ".join(keys) or "none"
    if not found:
        raise invalid(
            f"{p}: cannot tell what kind of file this is from its top level keys ({listed}); "
            "expected tree (tree), diagram (nodes), schedule (tasks) or model (inputs, outputs)",
            "UnknownKind",
        )
    raise invalid(
        f"{p}: ambiguous file, its top level keys ({listed}) match {' and '.join(found)}",
        "AmbiguousKind",
    )


def load(path: str, allowed: Sequence[str] | None = None) -> tuple[str, Any]:
    """Detect the kind of ``path``, check it is ``allowed`` and load it."""
    kind = detect_kind(path)
    if allowed is not None and kind not in allowed:
        raise invalid(
            f"{path} is a {kind} file; this command takes {' or '.join(allowed)} files",
            "WrongKind",
        )
    with reading():
        if kind == "model":
            from kerteriz.model import Model

            return kind, Model.from_yaml(path)
        if kind == "tree":
            from kerteriz.decision_tree import DecisionTree

            return kind, DecisionTree.from_yaml(path)
        if kind == "diagram":
            from kerteriz.influence_diagram import InfluenceDiagram

            return kind, InfluenceDiagram.from_yaml(path)
        from kerteriz.schedule import Schedule

        return kind, Schedule.from_yaml(path)


def load_data(path: str, columns: Sequence[str] = ()) -> Any:
    """A data table (CSV or Parquet), checking that ``columns`` are in it."""
    existing_file(path)
    with reading():
        from kerteriz.data import load_table

        table = load_table(path)
    missing = [c for c in columns if c is not None and c not in table.columns]
    if missing:
        raise invalid(
            f"unknown column(s) {', '.join(map(repr, missing))} in {path}; available columns: "
            f"{', '.join(map(str, table.columns))}",
            "UnknownColumn",
        )
    return table


# ---------------------------------------------------------------------------
# Option values
# ---------------------------------------------------------------------------


def number_list(text: str, what: str, count: int | None = None) -> list[float]:
    try:
        values = [float(part) for part in text.split(",") if part.strip()]
    except ValueError:
        raise invalid(f"{what} must be numbers separated by commas, got {text!r}") from None
    if not values or (count is not None and len(values) != count):
        size = f"{count} " if count else ""
        raise invalid(f"{what} must be {size}numbers separated by commas, got {text!r}")
    return values


def name_list(text: str | None) -> list[str] | None:
    if text is None:
        return None
    names = [part.strip() for part in text.split(",") if part.strip()]
    if not names:
        raise invalid(f"expected names separated by commas, got {text!r}")
    return names


def assignments(items: Sequence[str] | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items or ():
        name, sep, value = item.partition("=")
        if not sep or not name.strip():
            raise invalid(f"--set takes NAME=VALUE, got {item!r}")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            raise invalid(f"--set {name.strip()} needs a number, got {value!r}") from None
    return out


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    """An argument parser that raises instead of exiting on a bad option."""

    def error(self, message: str) -> NoReturn:
        raise CliError(f"{message} (see {self.prog} --help)", EXIT_INVALID, "UsageError")


def _common(suppress: bool) -> argparse.ArgumentParser:
    """The options every command takes. Sub commands use ``SUPPRESS`` defaults so a value
    given before the command name is not overwritten."""
    p = argparse.ArgumentParser(add_help=False)
    default: Any = argparse.SUPPRESS if suppress else False
    g = p.add_argument_group("output")
    g.add_argument(
        "--json",
        action="store_true",
        default=default,
        help="print one JSON document to stdout and nothing else",
    )
    g.add_argument(
        "--quiet", action="store_true", default=default, help="print no report, only errors"
    )
    g.add_argument(
        "--debug", action="store_true", default=default, help="show a traceback on errors"
    )
    g.add_argument("--version", action="store_true", default=default, help="print the version")
    return p


Handler = Callable[[argparse.Namespace, Output], dict[str, Any]]
COMMANDS: list[Callable[[Any, argparse.ArgumentParser], None]] = []


def command(register: Callable[[Any, argparse.ArgumentParser], None]):
    """Register a function that adds one sub command to the parser."""
    COMMANDS.append(register)
    return register


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="kerteriz",
        description="Risk and decision analysis under uncertainty, from the command line.",
        parents=[_common(suppress=False)],
        epilog="Exit codes: 0 success, 1 failure while running, 2 invalid input. "
        "Run 'kerteriz COMMAND --help' for the options of a command.",
    )
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", title="commands")
    common = _common(suppress=True)
    for register in COMMANDS:
        register(sub, common)
    return parser


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _flag(argv: Sequence[str], name: str) -> bool:
    """Whether ``name`` appears among the options (before a ``--``)."""
    for arg in argv:
        if arg == "--":
            return False
        if arg == name:
            return True
    return False


def _one_line(text: str) -> str:
    return "; ".join(line.strip() for line in text.splitlines() if line.strip()) or "error"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line with ``argv`` (default ``sys.argv[1:]``) and return the exit
    code."""
    args_list = list(sys.argv[1:] if argv is None else argv)
    stdout, stderr = sys.stdout, sys.stderr
    json_mode = _flag(args_list, "--json")
    debug = _flag(args_list, "--debug")

    if _flag(args_list, "--version"):
        if json_mode:
            print(dumps({"version": __version__}), file=stdout)
        else:
            print(f"kerteriz {__version__}", file=stdout)
        return EXIT_OK

    try:
        parser = build_parser()
        try:
            args = parser.parse_args(args_list)
        except SystemExit as exc:  # --help
            return int(exc.code or 0)
        if args.command is None:
            raise CliError(
                "a command is required (see kerteriz --help)", EXIT_INVALID, "UsageError"
            )
        out = Output(args.json, args.quiet, stdout, stderr)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            document = args.handler(args, out)
        messages = list(dict.fromkeys(str(w.message).splitlines()[0] for w in caught))
        if args.json:
            print(dumps({"command": args.command, **document, "warnings": messages}), file=stdout)
        else:
            for message in messages:
                out.note(f"warning: {message}")
        return EXIT_OK
    except CliError as exc:
        return _report(exc.type, str(exc), exc.code, json_mode, debug, stdout, stderr)
    except ImportError as exc:
        return _report("ImportError", str(exc), EXIT_FAILURE, json_mode, debug, stdout, stderr)
    except KeyboardInterrupt:
        return _report("Interrupted", "interrupted", 130, json_mode, debug, stdout, stderr)
    except Exception as exc:
        return _report(type(exc).__name__, str(exc), EXIT_FAILURE, json_mode, debug, stdout, stderr)


def _report(
    type: str,
    message: str,
    code: int,
    json_mode: bool,
    debug: bool,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    if debug:
        traceback.print_exc(file=stderr)
    message = _one_line(message)
    if json_mode:
        print(dumps({"error": {"type": type, "message": message}}), file=stdout)
    else:
        print(f"error: {message}", file=stderr)
    return code


def run() -> None:
    """Entry point of the ``kerteriz`` command."""
    sys.exit(main())
