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
    if math.isnan(x):
        return "n/a"
    return f"{x + 0.0:.6g}"  # + 0.0 turns -0.0 into 0.0


def table_text(frame: Any) -> str:
    """A DataFrame as aligned text, floats with six significant digits."""
    if len(frame) == 0:
        return "(none)"
    frame = frame.copy()
    for column in frame.columns:
        dtype = str(frame[column].dtype)
        if dtype == "object":
            frame[column] = frame[column].map(lambda v: "" if v is None else v)
        elif dtype in ("Int64", "Float64", "boolean"):  # nullable: show missing as n/a
            values = frame[column].astype(object)
            frame[column] = values.where(frame[column].notna(), "n/a")
    index = frame.index
    default = type(index).__name__ == "RangeIndex" and index.start == 0 and index.name is None
    return frame.to_string(float_format=number, na_rep="n/a", index=not default)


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


def _or(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} or {items[-1]}"


def load(path: str, allowed: Sequence[str] | None = None) -> tuple[str, Any]:
    """Detect the kind of ``path``, check it is ``allowed`` and load it."""
    kind = detect_kind(path)
    if allowed is not None and kind not in allowed:
        raise invalid(
            f"{path} is a {kind} file; this command takes {_or(allowed)} files",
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
        "--quiet",
        action="store_true",
        default=default,
        help="print no report; errors and requested text (schema, DOT, YAML) still print",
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
# Shared command pieces
# ---------------------------------------------------------------------------


def positive_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {text!r}")
    return value


def seed_value(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, got {text!r}")
    return value


def add_command(
    sub: Any, common: argparse.ArgumentParser, name: str, handler: Handler, help: str
) -> argparse.ArgumentParser:
    p = sub.add_parser(name, parents=[common], help=help, description=help + ".")
    p.set_defaults(handler=handler)
    return p


def add_sampling(p: argparse.ArgumentParser, n: int | None = 10_000) -> None:
    default = f" (default {n})" if n else ""
    p.add_argument("-n", type=positive_int, default=n, help=f"number of samples{default}")
    p.add_argument("--seed", type=seed_value, help="seed (default: drawn at random and reported)")


def run_lines(info: Mapping[str, Any]) -> list[str]:
    """The run information of a simulation as text lines."""
    lines = [f"model: {info.get('model')}"]
    kind = info.get("kind")
    if kind == "decision_tree":
        lines.append(f"kind: decision tree, mode {info.get('mode')}")
    elif kind == "schedule":
        lines.append("kind: schedule")
    lines.append(f"samples: {info.get('n')} ({info.get('method')}), seed {info.get('seed')}")
    return lines


def summary_text(summary: Any, percentiles: Sequence[float] | None = None) -> str:
    """The summary table with the columns a person reads first."""
    columns = ["mean", "std", "min"]
    columns += [
        c for c in summary.columns if c.startswith("p") and c[1:].replace(".", "").isdigit()
    ]
    columns.append("max")
    return table_text(summary[[c for c in columns if c in summary.columns]])


def check_outputs(name: str, available: Sequence[str], what: str = "output") -> None:
    if name not in available:
        raise invalid(
            f"unknown {what} {name!r}; available: {', '.join(available) or 'none'}",
            "UnknownName",
        )


def output_names(kind: str, obj: Any) -> tuple[str, ...]:
    if kind == "model":
        return tuple(obj.output_names)
    if kind == "schedule":
        return ("duration", "cost")
    return ("value",)


def simulate_file(kind: str, obj: Any, n: int, method: str, seed: int | None, mode: str) -> Any:
    """Simulate a model, schedule or tree; returns the :class:`kerteriz.Result`."""
    if kind == "model":
        from kerteriz.simulation import simulate

        return simulate(obj, n, method, seed)
    if kind == "schedule":
        return obj.simulate(n, method, seed).result
    return obj.simulate(n, method, seed, mode=mode).result


# ---------------------------------------------------------------------------
# validate, schema
# ---------------------------------------------------------------------------


def _count_tree(node: Mapping[str, Any], counts: dict[str, int]) -> None:
    counts[f"{node['type']}_nodes"] = counts.get(f"{node['type']}_nodes", 0) + 1
    for branch in node.get("branches", []):
        if branch.get("node"):
            _count_tree(branch["node"], counts)
        else:
            counts["end_points"] = counts.get("end_points", 0) + 1


def counts_of(kind: str, obj: Any) -> dict[str, int]:
    if kind == "model":
        return {
            "inputs": len(obj.input_names),
            "outputs": len(obj.output_names),
            "decisions": len(obj.decision_names),
            "constraints": len(obj.constraints()),
        }
    if kind == "tree":
        counts = {"parameters": len(obj.parameters), "decision_nodes": 0, "chance_nodes": 0}
        _count_tree(obj.to_dict()["tree"], counts)
        return counts
    if kind == "diagram":
        return {
            "parameters": len(obj.parameters),
            "decision_nodes": len(obj.nodes("decision")),
            "chance_nodes": len(obj.nodes("chance")),
            "value_nodes": len(obj.nodes("value")),
        }
    return {
        "parameters": len(obj.to_dict().get("parameters") or {}),
        "tasks": len(obj.task_names),
        "risks": len(obj.risk_names),
    }


def _validate(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    kind, obj = load(args.file)
    counts = counts_of(kind, obj)
    out.print(f"valid {kind} file: {args.file}", f"name: {obj.name}")
    out.print(*(f"{name.replace('_', ' ')}: {n}" for name, n in counts.items()))
    return {"file": args.file, "kind": kind, "name": obj.name, "counts": counts}


@command
def _register_validate(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub, common, "validate", _validate, "Check a model, tree, diagram or schedule file"
    )
    p.add_argument("file", help="a YAML file")


def _schema(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    if args.kind == "model":
        from kerteriz.model import Model as cls
    elif args.kind == "tree":
        from kerteriz.decision_tree import DecisionTree as cls
    elif args.kind == "diagram":
        from kerteriz.influence_diagram import InfluenceDiagram as cls
    else:
        from kerteriz.schedule import Schedule as cls
    schema = cls.json_schema()
    out.artifact(json.dumps(schema, indent=2, ensure_ascii=False))
    return {"kind": args.kind, "schema": schema}


@command
def _register_schema(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "schema", _schema, "Print the JSON Schema of a file kind")
    p.add_argument("kind", choices=KINDS, help="model, tree, diagram or schedule")


# ---------------------------------------------------------------------------
# simulate, show
# ---------------------------------------------------------------------------


def _simulate(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    kind, obj = load(args.file, ("model", "schedule", "tree"))
    if args.mode is not None and kind != "tree":
        raise invalid("--mode applies to tree files only")
    percentiles = number_list(args.percentiles, "--percentiles") if args.percentiles else None
    with reading():
        from kerteriz.model import parse_condition

        for expression in args.probability or ():
            parse_condition(expression)

    result = simulate_file(kind, obj, args.n, args.method, args.seed, args.mode or "policy")
    summary = result.summary(percentiles) if percentiles else result.summary()
    probabilities = {e: result.probability(e) for e in args.probability or ()}
    saved = str(result.save(args.save)) if args.save else None

    out.print(*run_lines(result.info), "")
    out.print(summary_text(summary))
    if probabilities:
        out.print("")
        out.print(*(f"P({e}) = {number(p)}" for e, p in probabilities.items()))
    if saved:
        out.print("", f"saved: {saved}")
    return {
        "file": args.file,
        "kind": kind,
        "run": result.info,
        "summary": summary,
        "probabilities": probabilities,
        "saved": saved,
    }


@command
def _register_simulate(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "simulate", _simulate, "Simulate a model, schedule or tree file")
    p.add_argument("file", help="a model, schedule or tree YAML file")
    add_sampling(p)
    p.add_argument("--method", choices=("lhs", "mc"), default="lhs", help="lhs (default) or mc")
    p.add_argument(
        "--probability",
        action="append",
        metavar="EXPR",
        help="print the probability of a condition, such as 'total > 200' (repeatable)",
    )
    p.add_argument("--percentiles", metavar="LIST", help="percentiles to report, such as 10,50,90")
    p.add_argument(
        "--mode",
        choices=("policy", "reoptimize"),
        help="tree files: policy (default) or reoptimize",
    )
    p.add_argument("--save", metavar="DIR", help="save the result to a folder")


def _show(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    folder = existing_folder(args.folder)
    if (folder / "samples.parquet").is_file():
        with reading():
            from kerteriz.simulation import Result

            result = Result.load(folder)
        summary = result.summary()
        out.print(f"saved simulation: {folder}", *run_lines(result.info))
        out.print("")
        out.print(summary_text(summary))
        return {"folder": str(folder), "type": "simulation", "run": result.info, "summary": summary}
    if (folder / "run.json").is_file():
        with reading():
            run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            info = run["run"]
            objective = info["objective"]
        out.print(
            f"saved optimization: {folder}",
            f"model: {info.get('model')}",
            f"method: {info.get('method')}, seed {info.get('seed')}",
            f"objective: {objective.get('label') or objective.get('output')} "
            f"({objective.get('goal')}) = {number(objective.get('value'))}",
            f"feasible: {info.get('feasible')}",
            "decisions: " + ", ".join(f"{k} = {number(v)}" for k, v in info["decisions"].items()),
        )
        return {"folder": str(folder), "type": "optimization", "run": info}
    if (folder / "info.json").is_file():
        with reading():
            info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
            target, chosen = info["target"], info["chosen"]
        out.print(
            f"saved predictor: {folder} (not loaded)",
            f"target: {target} ({info.get('kind')}) from {', '.join(info.get('features', []))}",
            f"method: {chosen}, seed {info.get('seed')}",
            "test: " + ", ".join(f"{k} {number(v)}" for k, v in info.get("test", {}).items()),
        )
        return {"folder": str(folder), "type": "predictor", "info": info}
    raise invalid(
        f"{folder} holds no saved result (samples.parquet, run.json or info.json)",
        "UnknownFolder",
    )


@command
def _register_show(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "show", _show, "Summarize a saved result folder")
    p.add_argument("folder", help="a folder written by --save")


# ---------------------------------------------------------------------------
# sensitivity, optimize
# ---------------------------------------------------------------------------


def _sensitivity(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    allowed = ("model", "schedule", "tree") if args.kind == "result" else ("model",)
    kind, obj = load(args.file, allowed)
    check_outputs(args.output, output_names(kind, obj))
    document: dict[str, Any] = {"file": args.file, "output": args.output, "method": args.kind}
    if args.kind == "result":
        result = simulate_file(kind, obj, args.n or 10_000, "lhs", args.seed, "policy")
        table = result.sensitivity(args.output)
        document.update(
            n=result.n,
            seed=result.seed,
            r_squared=table.attrs.get("r_squared"),
            r_squared_rank=table.attrs.get("r_squared_rank"),
        )
        out.print(
            f"sensitivity of {args.output} from {result.n} samples, seed {result.seed}",
            f"R squared: {number(table.attrs.get('r_squared'))} (values), "
            f"{number(table.attrs.get('r_squared_rank'))} (ranks)",
            "",
        )
    elif args.kind == "tornado":
        if args.n is not None or args.seed is not None:
            raise invalid("--kind tornado takes no -n or --seed: it samples nothing")
        from kerteriz.sensitivity import tornado

        table = tornado(obj, args.output)
        out.print(f"tornado of {args.output}: each input alone from its P10 to its P90", "")
    else:
        from kerteriz.sensitivity import sobol

        sob = sobol(obj, args.output, n=args.n or 1024, seed=args.seed)
        table = sob.table
        document.update(n=sob.n, seed=sob.seed, evaluations=sob.evaluations)
        out.print(
            f"Sobol indices of {args.output}: n {sob.n}, {sob.evaluations} evaluations, "
            f"seed {sob.seed}",
            "",
        )
    out.table(table)
    document["table"] = table
    return document


@command
def _register_sensitivity(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "sensitivity", _sensitivity, "Which inputs drive an output")
    p.add_argument("file", help="a model file (result kind: also schedule or tree)")
    p.add_argument("--output", required=True, metavar="NAME", help="the output to explain")
    p.add_argument(
        "--kind",
        choices=("result", "tornado", "sobol"),
        default="result",
        help="result: rank regression on a simulation (default); tornado: one input at a "
        "time; sobol: variance based indices (needs kerteriz[sobol])",
    )
    add_sampling(p, n=None)


def _optimize(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    kind, model = load(args.file, ("model",))
    if not model.decision_names:
        raise invalid(f"{args.file} has no decisions to optimize")
    options: dict[str, Any] = {"seed": args.seed}
    if args.method:
        options["method"] = args.method
    if args.frontier is not None:
        if args.save:
            raise invalid("--save does not apply with --frontier")
        from kerteriz.optimization import frontier

        points = args.points or 10
        front = frontier(model, args.frontier, points, **options)
        out.print(f"efficient frontier of {model.name}: risk {args.frontier}, {points} points", "")
        out.table(front.table)
        return {"file": args.file, "risk": args.frontier, "frontier": front.table}
    if args.points is not None:
        raise invalid("--points applies with --frontier only")

    from kerteriz.optimization import optimize

    result = optimize(model, **options)
    saved = str(result.save(args.save)) if args.save else None
    out.print(
        f"model: {model.name}",
        f"method: {result.method}, seed {result.seed}, {result.evaluations} evaluations",
        f"objective: {result.objective_label} ({result.goal}) = {number(result.objective)}",
    )
    if result.stochastic:
        out.print(f"  on {result.verify_n} fresh samples: {number(result.objective_out_of_sample)}")
    out.print(f"feasible: {result.feasible}", "decisions:")
    out.print(*(f"  {k} = {number(v)}" for k, v in result.decisions.items()))
    if len(result.constraints):
        out.print("constraints:")
        out.print(table_text(result.constraints))
    out.print(f"message: {result.message}")
    if saved:
        out.print(f"saved: {saved}")
    info = result.info
    info.pop("history", None)
    return {"file": args.file, "result": info, "saved": saved}


@command
def _register_optimize(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "optimize", _optimize, "Find the best decisions of a model")
    p.add_argument("file", help="a model file with decisions and an optimize section")
    p.add_argument("--method", choices=("evolution", "local"), help="evolution (default) or local")
    p.add_argument("--seed", type=seed_value, help="seed (default: drawn at random and reported)")
    p.add_argument("--save", metavar="DIR", help="save the optimized model and run to a folder")
    p.add_argument(
        "--frontier",
        metavar="RISK",
        help="trace the efficient frontier against a risk measure such as 'std(profit)'",
    )
    p.add_argument("--points", type=positive_int, help="frontier points (default 10)")


# ---------------------------------------------------------------------------
# solve, schedule, import-schedule
# ---------------------------------------------------------------------------


def positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}") from None
    if not value > 0 or not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}")
    return value


def _solve(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    kind, obj = load(args.file, ("tree", "diagram"))
    parameters = assignments(args.set)
    for name in parameters:
        check_outputs(name, list(obj.parameters), "parameter")
    options: dict[str, Any] = {}
    if args.risk_tolerance is not None:
        options = {"utility": "exponential", "risk_tolerance": args.risk_tolerance}
    if args.information is not None:
        chance = (
            obj.nodes("chance")
            if kind == "diagram"
            else list(dict.fromkeys(obj.solve().nodes.query("type == 'chance'")["name"]))
        )
        check_outputs(args.information, chance, "chance node")

    if kind == "tree":
        tree = obj
        solution = tree.solve(parameters or None, **options)
        dot = tree.to_dot(solution) if args.dot else None
    else:
        solution, tree = obj.solve(parameters or None, **options)
        dot = obj.to_dot() if args.dot else None
    document: dict[str, Any] = {"file": args.file, "kind": kind}
    if dot is not None:
        out.artifact(dot)
        document["dot"] = dot
        return document

    policy = solution.policy
    what = "certainty equivalent" if solution.utility else "expected value"
    out.print(f"{kind}: {obj.name} ({obj.objective})", f"value: {number(solution.value)} ({what})")
    if parameters:
        out.print(
            "parameters set: " + ", ".join(f"{k} = {number(v)}" for k, v in parameters.items())
        )
    out.print("", "policy:")
    shown = policy.drop(columns=["path", "alternatives"])
    shown["alternatives"] = [
        ", ".join(f"{k} {number(v)}" for k, v in alts.items()) for alts in policy["alternatives"]
    ]
    out.print(table_text(shown), "", tree.render(solution).rstrip("\n"))
    document.update(
        name=obj.name,
        objective=obj.objective,
        value=solution.value,
        utility=solution.utility,
        risk_tolerance=solution.risk_tolerance,
        parameters=solution.parameters,
        policy=policy,
        nodes=solution.nodes,
    )
    if args.information is not None:
        if kind == "tree":
            ev = obj.value_of_information(args.information, parameters or None)
            information = {
                "event": ev.event,
                "value_with": ev.value_with,
                "value_without": ev.value_without,
                "difference": ev.difference,
                "outcomes": ev.outcomes,
            }
        else:
            iv = obj.value_of_information(args.information, parameters=parameters or None)
            information = {
                "event": iv.chance,
                "decision": iv.decision,
                "value_with": iv.value_with,
                "value_without": iv.value_without,
                "difference": iv.difference,
            }
        out.print(
            "",
            f"value of information on {args.information}: {number(information['difference'])} "
            f"(value with it {number(information['value_with'])}, "
            f"without {number(information['value_without'])})",
        )
        document["information"] = information
    return document


@command
def _register_solve(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "solve", _solve, "Solve a decision tree or influence diagram")
    p.add_argument("file", help="a tree or diagram YAML file")
    p.add_argument(
        "--set",
        action="append",
        metavar="NAME=VALUE",
        help="override a parameter for this run (repeatable)",
    )
    p.add_argument(
        "--risk-tolerance",
        type=positive_float,
        metavar="R",
        help="solve with an exponential utility of this risk tolerance",
    )
    p.add_argument("--dot", action="store_true", help="print Graphviz DOT text only")
    p.add_argument(
        "--information",
        metavar="EVENT",
        help="value of perfect information on a chance node",
    )


def _schedule(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    kind, schedule = load(args.file, ("schedule",))
    if not args.simulate and (args.n is not None or args.seed is not None or args.save):
        raise invalid("-n, --seed and --save apply with --simulate only")
    cp = schedule.critical_path()
    out.print(
        f"schedule: {schedule.name}",
        f"baseline duration: {number(cp.duration)} working days"
        + (f", finish {cp.finish_date.isoformat()}" if cp.finish_date else ""),
        f"baseline cost: {number(cp.cost)}",
        f"critical path: {' -> '.join(cp.critical_tasks)}",
        "",
    )
    out.table(cp.table)
    document: dict[str, Any] = {
        "file": args.file,
        "name": schedule.name,
        "baseline": {
            "duration": cp.duration,
            "finish_date": cp.finish_date,
            "cost": cp.cost,
            "critical_tasks": cp.critical_tasks,
            "table": cp.table,
        },
    }
    if not args.simulate:
        return document

    sim = schedule.simulate(args.n or 10_000, "lhs", args.seed)
    result = sim.result
    durations = {f"p{q}": float(result.percentile("duration", q)) for q in (10, 50, 80, 90)}
    finish = sim.finish_dates() if schedule.start is not None else None
    saved = str(result.save(args.save)) if args.save else None
    out.print(
        "",
        f"simulation: {result.n} samples, seed {result.seed}",
        "duration: " + ", ".join(f"{k} {number(v)}" for k, v in durations.items()),
    )
    if finish is not None:
        out.print("finish: " + ", ".join(f"{k} {d.isoformat()}" for k, d in finish.items()))
    out.print(
        f"probability of finishing within the baseline: {number(sim.baseline_probability)}",
        "",
    )
    columns = ["mean_duration", "criticality", "cruciality", "finish_p50", "finish_p80"]
    tasks = sim.tasks
    out.table(tasks[[c for c in ["label", *columns] if c in tasks.columns]])
    if saved:
        out.print("", f"saved: {saved}")
    document["simulation"] = {
        "run": result.info,
        "duration": durations,
        "finish_dates": finish,
        "baseline_probability": sim.baseline_probability,
        "tasks": tasks,
        "saved": saved,
    }
    return document


@command
def _register_schedule(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "schedule", _schedule, "Critical path and schedule risk")
    p.add_argument("file", help="a schedule YAML file")
    p.add_argument("--simulate", action="store_true", help="also simulate the schedule")
    add_sampling(p, n=None)
    p.add_argument("--save", metavar="DIR", help="save the simulation to a folder")


def _import_schedule(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    import dataclasses

    path = existing_file(args.file)
    suffix = path.suffix.lower()
    if suffix not in (".xml", ".xer"):
        raise invalid(f"{path}: expected an .xml or .xer file, got {suffix or 'no extension'}")
    if suffix == ".xml" and args.project is not None:
        raise invalid("--project applies to .xer files only")
    factors = number_list(args.uncertainty, "--uncertainty", 3) if args.uncertainty else None
    from kerteriz.schedule_import import ScheduleImportError, read_mspdi, read_xer

    with reading():
        try:
            imported = read_mspdi(path) if suffix == ".xml" else read_xer(path, args.project)
        except ScheduleImportError as exc:
            if not exc.projects:
                raise
            listed = ", ".join(f"{name} (id {id_})" for name, id_ in exc.projects)
            raise invalid(
                f"{path} holds {len(exc.projects)} projects; choose one with --project NAME "
                f"or --project ID: {listed}",
                "ScheduleImportError",
            ) from exc
        schedule = imported.schedule
        if factors is not None:
            schedule = schedule.with_uncertainty(*factors)
    text = schedule.to_yaml()
    report = imported.report
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        out.print(report.text(), "", f"written: {args.output}")
    else:
        out.note(report.text())
        out.artifact(text)
    return {
        "file": args.file,
        "report": dataclasses.asdict(report),
        "schedule": schedule.to_dict(),
        "output": args.output,
    }


@command
def _register_import_schedule(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub,
        common,
        "import-schedule",
        _import_schedule,
        "Convert a project plan (XML exchange format or XER) to a schedule YAML file",
    )
    p.add_argument("file", help="an .xml or .xer file")
    p.add_argument("-o", "--output", metavar="OUT", help="write the YAML here (default: stdout)")
    p.add_argument("--project", metavar="ID", help="XER files: the project to read")
    p.add_argument(
        "--uncertainty",
        metavar="LOW,MODE,HIGH",
        help="give each fixed duration a PERT estimate at these factors, such as 0.9,1,1.3",
    )


# ---------------------------------------------------------------------------
# fit, describe, forecast, predict
# ---------------------------------------------------------------------------


def _fit(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    import yaml

    from kerteriz.datastats import is_numeric
    from kerteriz.fitting import CRITERIA, FAMILIES, fit

    table = load_data(args.data, [args.column])
    series = table[args.column]
    if not is_numeric(series):
        raise invalid(f"column {args.column!r} is not numeric (dtype {series.dtype})")
    candidates = name_list(args.candidates)
    unknown = [c for c in candidates or () if c not in FAMILIES]
    if unknown:
        raise invalid(
            f"unknown candidate(s) {', '.join(unknown)}; known families: {', '.join(FAMILIES)}"
        )
    assert args.criterion in CRITERIA
    values = series.dropna()
    result = fit(values.to_numpy(dtype=float), candidates, args.criterion)
    best = result.best.to_dict()
    paste = yaml.safe_dump(
        {args.column: best}, default_flow_style=None, sort_keys=False, width=math.inf
    )
    out.print(
        f"fit of {args.column}: {len(values)} values"
        + (f", {len(series) - len(values)} missing dropped" if len(values) < len(series) else "")
        + f", ranked by {args.criterion}",
        "",
    )
    columns = ["rank", "k", "log_likelihood", "aic", "bic", "ks", "test", "p_value", "skipped"]
    out.table(result.table[[c for c in columns if c in result.table.columns]])
    out.print("", f"best: {result.best_name}; as a model input:", paste.rstrip("\n"))
    return {
        "data": args.data,
        "column": args.column,
        "n": len(values),
        "dropped": len(series) - len(values),
        "criterion": args.criterion,
        "table": result.table,
        "best_name": result.best_name,
        "best": best,
    }


@command
def _register_fit(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "fit", _fit, "Fit distributions to a column of a data file")
    p.add_argument("data", help="a CSV or Parquet file")
    p.add_argument("--column", required=True, metavar="C", help="the column to fit")
    p.add_argument("--candidates", metavar="LIST", help="families to try, such as normal,gamma")
    p.add_argument(
        "--criterion", choices=("aic", "bic", "ks"), default="aic", help="ranking (default aic)"
    )


def _describe(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    from kerteriz.datastats import describe

    columns = name_list(args.columns)
    table = load_data(args.data, columns or [])
    d = describe(table, columns)
    out.print(d.text())
    return {"data": args.data, "numeric": d.numeric, "categorical": d.categorical}


@command
def _register_describe(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "describe", _describe, "Describe the columns of a data file")
    p.add_argument("data", help="a CSV or Parquet file")
    p.add_argument("--columns", metavar="LIST", help="columns to describe (default all)")


def _forecast(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    table = load_data(args.data, [args.value, args.time])
    from kerteriz.forecasting import forecast

    options: dict[str, Any] = {"time": args.time, "seed": args.seed}
    if args.horizon is not None:
        options["horizon"] = args.horizon
    if args.method is not None:
        options["method"] = args.method
    f = forecast(table, args.value, **options)
    out.print(f.text(), "")
    out.table(f.table, "forecast:")
    out.print("")
    out.table(f.accuracy, "accuracy on the holdout:")
    return {
        "data": args.data,
        "value": args.value,
        "chosen": f.chosen,
        "seed": f.seed,
        "text": f.text(),
        "table": f.table,
        "accuracy": f.accuracy,
    }


@command
def _register_forecast(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub, common, "forecast", _forecast, "Forecast a time series (needs kerteriz[stats])"
    )
    p.add_argument("data", help="a CSV or Parquet file")
    p.add_argument("--value", required=True, metavar="C", help="the column to forecast")
    p.add_argument("--time", metavar="T", help="the time column (default: rows in order)")
    p.add_argument("--horizon", type=positive_int, metavar="H", help="steps ahead (default 12)")
    p.add_argument(
        "--method",
        choices=("auto", "naive", "seasonal_naive", "drift", "ets", "arima"),
        help="method (default auto: the best on the holdout)",
    )
    p.add_argument("--seed", type=seed_value, help="seed (default: drawn at random and reported)")


def _predict(args: argparse.Namespace, out: Output) -> dict[str, Any]:
    features = name_list(args.features)
    table = load_data(args.data, [args.target, *(features or [])])
    from kerteriz.prediction import train

    p = train(table, args.target, features, seed=args.seed)
    saved = str(p.save(args.save)) if args.save else None
    text = p.text()
    out.print(text, "")
    out.table(  # fit times vary from run to run; the JSON document keeps them
        p.comparison.drop(columns="fit_seconds"),
        f"cross validation ({p.metric}, lower is better):",
    )
    test = {k: v for k, v in p.test.items() if k != "confusion"}
    out.print("", "test:", *(f"  {k}: {number(v)}" for k, v in test.items()))
    if "confusion" in p.test:
        out.print("", "confusion (actual by row, predicted by column):")
        out.print(table_text(p.test["confusion"]))
    if saved:
        out.print("", f"saved: {saved}")
    return {
        "data": args.data,
        "target": p.target,
        "kind": p.kind,
        "features": list(p.features),
        "dropped": p.dropped,
        "chosen": p.chosen,
        "metric": p.metric,
        "seed": p.seed,
        "text": text,
        "comparison": p.comparison,
        "test": p.test,
        "saved": saved,
    }


@command
def _register_predict(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub,
        common,
        "predict",
        _predict,
        "Learn to predict a column from the others (needs kerteriz[predict])",
    )
    p.add_argument("data", help="a CSV or Parquet file")
    p.add_argument("--target", required=True, metavar="C", help="the column to predict")
    p.add_argument("--features", metavar="LIST", help="columns to use (default: all others)")
    p.add_argument("--seed", type=seed_value, help="seed (default: drawn at random and reported)")
    p.add_argument("--save", metavar="DIR", help="save the predictor to a folder")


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
