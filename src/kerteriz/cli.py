"""The ``kerteriz`` command: everything kerteriz does on a file, from a terminal.

The command line is a thin layer over :mod:`kerteriz.commands`: each command turns its
options into plain arguments, calls the command function and prints the result, as text for a
person or, with ``--json``, as one JSON document for a program. No analysis happens here.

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
import math
import sys
import traceback
from collections.abc import Callable, Sequence
from typing import Any, NoReturn, TextIO

from kerteriz import __version__
from kerteriz import commands as cmd
from kerteriz.commands import (
    EXIT_FAILURE,
    EXIT_INVALID,
    EXIT_OK,
    KINDS,
    CommandError,
    Report,
    assignments,
    detect_kind,
    dumps,
    name_list,
    number_list,
    table_text,
    to_jsonable,
)

__all__ = ["EXIT_FAILURE", "EXIT_INVALID", "EXIT_OK", "detect_kind", "main", "to_jsonable"]

# the error the command line reports; the same class as the command layer's
CliError = CommandError


class Output(Report):
    """Where a command writes, as it runs.

    ``print`` writes the human report (silenced by ``--quiet`` and ``--json``);
    ``artifact`` writes something the user asked for as text, such as a schema, DOT text or
    YAML (silenced only by ``--json``); ``note`` writes a line to stderr (silenced by
    ``--quiet`` and ``--json``).
    """

    def __init__(self, json_mode: bool, quiet: bool, stdout: TextIO, stderr: TextIO) -> None:
        super().__init__()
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


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


class _Parser(argparse.ArgumentParser):
    """An argument parser that raises instead of exiting on a bad option."""

    def error(self, message: str) -> NoReturn:
        raise CommandError(f"{message} (see {self.prog} --help)", EXIT_INVALID, "UsageError")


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


Handler = Callable[[argparse.Namespace], dict[str, Any]]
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
# Option types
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


def positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}") from None
    if not value > 0 or not math.isfinite(value):
        raise argparse.ArgumentTypeError(f"expected a positive number, got {text!r}")
    return value


# ---------------------------------------------------------------------------
# Commands: each turns its options into the arguments of the command function
# ---------------------------------------------------------------------------


def _validate(args: argparse.Namespace) -> dict[str, Any]:
    return {"file": args.file}


def _schema(args: argparse.Namespace) -> dict[str, Any]:
    return {"kind": args.kind}


def _simulate(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "file": args.file,
        "n": args.n,
        "method": args.method,
        "seed": args.seed,
        "probability": args.probability,
        "percentiles": (
            number_list(args.percentiles, "--percentiles") if args.percentiles else None
        ),
        "mode": args.mode,
        "save": args.save,
    }


def _show(args: argparse.Namespace) -> dict[str, Any]:
    return {"folder": args.folder}


def _sensitivity(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "file": args.file,
        "output": args.output,
        "kind": args.kind,
        "n": args.n,
        "seed": args.seed,
    }


def _optimize(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "file": args.file,
        "method": args.method,
        "seed": args.seed,
        "save": args.save,
        "frontier": args.frontier,
        "points": args.points,
    }


def _solve(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "file": args.file,
        "set": assignments(args.set),
        "risk_tolerance": args.risk_tolerance,
        "dot": args.dot,
        "information": args.information,
        "control": args.control,
    }


def _schedule(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "file": args.file,
        "simulate": args.simulate,
        "n": args.n,
        "seed": args.seed,
        "save": args.save,
    }


def _import_schedule(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "file": args.file,
        "output": args.output,
        "project": args.project,
        "uncertainty": (
            number_list(args.uncertainty, "--uncertainty", 3) if args.uncertainty else None
        ),
    }


def _fit(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "data": args.data,
        "column": args.column,
        "candidates": name_list(args.candidates),
        "criterion": args.criterion,
        "refit": args.refit,
    }


def _describe(args: argparse.Namespace) -> dict[str, Any]:
    return {"data": args.data, "columns": name_list(args.columns)}


def _forecast(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "data": args.data,
        "value": args.value,
        "time": args.time,
        "horizon": args.horizon,
        "method": args.method,
        "seed": args.seed,
    }


def _predict(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "data": args.data,
        "target": args.target,
        "features": name_list(args.features),
        "seed": args.seed,
        "save": args.save,
    }


@command
def _register_validate(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub, common, "validate", _validate, "Check a model, tree, diagram or schedule file"
    )
    p.add_argument("file", help="a YAML file")


@command
def _register_schema(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "schema", _schema, "Print the JSON Schema of a file kind")
    p.add_argument("kind", choices=KINDS, help="model, tree, diagram or schedule")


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


@command
def _register_show(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "show", _show, "Summarize a saved result folder")
    p.add_argument("folder", help="a folder written by --save")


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
    p.add_argument(
        "--control",
        metavar="EVENT",
        help="value of choosing the outcome of a chance node (trees only)",
    )


@command
def _register_schedule(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "schedule", _schedule, "Critical path and schedule risk")
    p.add_argument("file", help="a schedule YAML file")
    p.add_argument("--simulate", action="store_true", help="also simulate the schedule")
    add_sampling(p, n=None)
    p.add_argument("--save", metavar="DIR", help="save the simulation to a folder")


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


@command
def _register_fit(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "fit", _fit, "Fit distributions to a column of a data file")
    p.add_argument("data", help="a CSV or Parquet file")
    p.add_argument("--column", required=True, metavar="C", help="the column to fit")
    p.add_argument("--candidates", metavar="LIST", help="families to try, such as normal,gamma")
    p.add_argument(
        "--criterion", choices=("aic", "bic", "ks"), default="aic", help="ranking (default aic)"
    )
    p.add_argument(
        "--refit",
        choices=("best", "all"),
        help="above 200000 values: fit the best family (best) or every family (all) again "
        "to all values; by default parameters come from a 200000 value subsample",
    )


@command
def _register_describe(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "describe", _describe, "Describe the columns of a data file")
    p.add_argument("data", help="a CSV or Parquet file")
    p.add_argument("--columns", metavar="LIST", help="columns to describe (default all)")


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


def _report_command(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source": args.source,
        "output": args.output,
        "title": args.title,
        "n": args.n,
        "seed": args.seed,
        "method": args.method,
    }


def _chart_command(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source": args.source,
        "kind": args.kind,
        "name": args.name,
        "output": args.output,
        "title": args.title,
        "n": args.n,
        "seed": args.seed,
        "method": args.method,
    }


def _add_source(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "source",
        help="a saved result folder, or a model, tree, diagram or schedule YAML file",
    )
    add_sampling(p, n=None)
    p.add_argument(
        "--method", choices=("lhs", "mc"), default="lhs", help="sampling: lhs (default) or mc"
    )
    p.add_argument("--title", metavar="T", help="title (default: from the source)")


@command
def _register_report(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub, common, "report", _report_command, "Write a self contained HTML report of a result"
    )
    _add_source(p)
    p.add_argument("-o", "--output", metavar="OUT", help="write the HTML here (default: stdout)")


@command
def _register_chart(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(sub, common, "chart", _chart_command, "Draw one chart of a result as SVG")
    _add_source(p)
    p.add_argument(
        "--kind",
        required=True,
        metavar="K",
        help="simulation: histogram, cumulative, overlay, convergence, tornado, contribution, "
        "spider, scatter; tree: tree, risk_profile; diagram: diagram, tree, risk_profile; "
        "schedule: plan (not simulated), bars, criticality, finish (and the simulation kinds); "
        "saved optimization: "
        "history; saved predictor: comparison",
    )
    p.add_argument(
        "--name",
        metavar="N",
        help="the variable to chart (default: the first output); X,Y for scatter, A,B,... for "
        "overlay",
    )
    p.add_argument("-o", "--output", metavar="OUT", help="write the SVG here (default: stdout)")


def _mcp(args: argparse.Namespace) -> dict[str, Any]:
    """Serve the MCP server over stdio until the client disconnects; not a command of
    :mod:`kerteriz.commands`, so it returns nothing to print."""
    if args.root is None:
        raise CommandError(
            "mcp needs --root DIR, the folder the server may read and write (see kerteriz mcp "
            "--help)",
            EXIT_INVALID,
            "UsageError",
        )
    from kerteriz.mcp_server import serve

    serve(args.root, args.max_samples, args.max_evaluations)
    return {}


@command
def _register_mcp(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub,
        common,
        "mcp",
        _mcp,
        "Serve kerteriz to AI agents over the Model Context Protocol (stdio; needs kerteriz[mcp])",
    )
    p.set_defaults(serve=True)
    p.add_argument(
        "--root",
        metavar="DIR",
        help="the folder the server may read and write; every path must lie inside it (required)",
    )
    p.add_argument(
        "--max-samples",
        type=positive_int,
        default=200_000,
        metavar="N",
        help="largest number of samples a tool may ask for (default 200000)",
    )
    p.add_argument(
        "--max-evaluations",
        type=positive_int,
        default=50_000,
        metavar="N",
        help="largest number of model evaluations of an optimization or Sobol analysis "
        "(default 50000)",
    )


def _ui(args: argparse.Namespace) -> dict[str, Any]:
    """Serve the web app against the local engine until Ctrl+C; not a command of
    :mod:`kerteriz.commands`, so it returns nothing to print."""
    from kerteriz.ui_server import serve

    serve(args.root, open_browser=not args.no_browser)
    return {}


@command
def _register_ui(sub: Any, common: argparse.ArgumentParser) -> None:
    p = add_command(
        sub,
        common,
        "ui",
        _ui,
        "Open the web app with the local engine: this computer's Python runs the analyses",
    )
    p.set_defaults(serve=True)
    p.add_argument(
        "--root",
        metavar="DIR",
        default=".",
        help="the folder the engine may read and write; every path must lie inside it "
        "(default: the current folder)",
    )
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="print the address without opening the default browser",
    )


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
            raise CommandError(
                "a command is required (see kerteriz --help)", EXIT_INVALID, "UsageError"
            )
        if getattr(args, "serve", False):
            args.handler(args)
            return EXIT_OK
        out = Output(args.json, args.quiet, stdout, stderr)
        document = cmd.execute(args.command, report=out, **args.handler(args))
        if args.json:
            print(dumps(document), file=stdout)
        else:
            for message in document["warnings"]:
                out.note(f"warning: {message}")
        return EXIT_OK
    except KeyboardInterrupt:
        return _report("Interrupted", "interrupted", 130, json_mode, debug, stdout, stderr)
    except Exception as exc:
        code, kind, message = cmd.classify(exc)
        return _report(kind, message, code, json_mode, debug, stdout, stderr)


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
    message = cmd.one_line(message)
    if json_mode:
        print(dumps({"error": {"type": type, "message": message}}), file=stdout)
    else:
        print(f"error: {message}", file=stderr)
    return code


def run() -> None:
    """Entry point of the ``kerteriz`` command."""
    sys.exit(main())
