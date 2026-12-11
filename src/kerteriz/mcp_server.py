"""A Model Context Protocol server: kerteriz for AI agents, without shell access.

The server is a thin layer over :mod:`kerteriz.commands`, the functions the command line
uses: each tool runs one command and returns the same JSON document as ``kerteriz COMMAND
--json`` (as structured content) and the same text the command line prints (as a text part).
Errors come back as tool errors carrying the type and message of the command line's JSON
error.

Everything happens inside one folder, the root. Every path a tool takes is resolved (``..``
and symbolic links included) and must lie inside it, and so must the data files a model
reads and the files a saved result points to. ``read_file`` and ``write_file`` handle text
files only (.yaml, .yml, .csv, .json and .md, at most 1 MB), and no tool loads a pickled
file: ``show`` describes a saved predictor from its info.json.

Start it with ``kerteriz mcp --root DIR`` (stdio transport). It needs the optional extra
``mcp``: ``pip install kerteriz[mcp]``.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field

from kerteriz import __version__
from kerteriz import commands as cmd
from kerteriz.commands import Report, invalid

__all__ = [
    "DEFAULT_MAX_EVALUATIONS",
    "DEFAULT_MAX_SAMPLES",
    "MAX_FILE_BYTES",
    "TEXT_EXTENSIONS",
    "create_server",
    "data_folder",
    "serve",
]

DEFAULT_MAX_SAMPLES = 200_000
DEFAULT_MAX_EVALUATIONS = 50_000
MAX_FILE_BYTES = 1_000_000
MAX_LISTED_FILES = 1000
TEXT_EXTENSIONS = (".yaml", ".yml", ".csv", ".json", ".md")
MIME_TYPES = {
    ".md": "text/markdown",
    ".yaml": "application/yaml",
    ".yml": "application/yaml",
    ".csv": "text/csv",
    ".json": "application/json",
}
INSTALL_HINT = (
    "the MCP server needs the optional extra mcp; install it with `pip install kerteriz[mcp]`"
)

INSTRUCTIONS = """\
kerteriz does risk and decision analysis under uncertainty: Monte Carlo simulation of models,
decision trees, influence diagrams and project schedules, sensitivity, optimization, and
fitting, describing, forecasting and predicting from data files.

Work inside the root folder: list_files, read_file and write_file handle the files, and every
path is relative to the root. Read the JSON Schema resources (kerteriz://schema/model, tree,
diagram, schedule) before writing a file, run validate before anything else, and give a seed
to every tool that samples so the results can be reproduced. Each tool returns the same JSON
document as the kerteriz command line with --json, and its text report."""

Path_ = Annotated[
    str | None,
    Field(description="path of the YAML file, relative to the root; give this or content"),
]
Content = Annotated[
    str | None,
    Field(
        description="the YAML text itself, instead of path; its data paths are relative to the root"
    ),
]
Seed = Annotated[int | None, Field(ge=0, description="seed; default drawn at random and reported")]
Save = Annotated[
    str | None, Field(description="folder to save the result to, relative to the root")
]
Data = Annotated[str, Field(description="a CSV or Parquet file, relative to the root")]


def _require_mcp() -> Any:
    try:
        import mcp.server.mcpserver as mcpserver
    except ImportError as exc:
        raise ImportError(INSTALL_HINT) from exc
    return mcpserver


def data_folder() -> Path:
    """The folder holding the packaged ``docs`` and ``examples``: ``kerteriz/_data`` in an
    installed wheel, the repository root in a source checkout."""
    here = Path(__file__).resolve().parent
    packaged = here / "_data"
    if (packaged / "docs").is_dir():
        return packaged
    checkout = here.parent.parent
    if (checkout / "docs").is_dir() and (checkout / "examples").is_dir():
        return checkout
    return packaged


class Root:
    """The folder the server works in, and the checks that keep every path inside it."""

    def __init__(self, folder: str | Path) -> None:
        path = Path(folder).expanduser()
        if not path.is_dir():
            raise invalid(f"root {folder} is not a folder", "RootNotFound")
        self.path = path.resolve()

    def resolve(self, path: str | Path, what: str = "path") -> Path:
        """``path`` (relative to the root, or absolute) resolved, symbolic links and ``..``
        included; raises unless it lies inside the root."""
        if not isinstance(path, str | Path) or not str(path):
            raise invalid(f"{what} must be a non-empty path")
        p = Path(path).expanduser()
        resolved = (p if p.is_absolute() else self.path / p).resolve()
        if not resolved.is_relative_to(self.path):
            raise invalid(
                f"{what} {path} is outside the root {self.path}; every path must lie inside it",
                "PathOutsideRoot",
            )
        return resolved

    def relative(self, path: Path) -> str:
        return path.relative_to(self.path).as_posix() or "."

    def text_file(self, path: str, what: str = "path") -> Path:
        resolved = self.resolve(path, what)
        if resolved.suffix.lower() not in TEXT_EXTENSIONS:
            raise invalid(
                f"{path}: only {', '.join(TEXT_EXTENSIONS)} files can be read or written here",
                "FileTypeNotAllowed",
            )
        return resolved

    def check_model_data(self, data: Any, base: Path, where: str) -> None:
        """Every ``data`` source path of a parsed model must resolve inside the root."""
        if not isinstance(data, dict) or not isinstance(data.get("data"), dict):
            return
        for source, entry in data["data"].items():
            if isinstance(entry, dict) and isinstance(entry.get("path"), str) and entry["path"]:
                p = Path(entry["path"]).expanduser()
                resolved = (p if p.is_absolute() else base / p).resolve()
                if not resolved.is_relative_to(self.path):
                    raise invalid(
                        f"{where}: data source {source!r} ({entry['path']}) is outside the root "
                        f"{self.path}",
                        "PathOutsideRoot",
                    )

    def check_yaml_file(self, path: Path) -> None:
        import yaml

        if not path.is_file():
            return  # the command reports the missing file
        try:
            data = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeDecodeError, OSError):
            return  # the command reports the parse error
        self.check_model_data(data, path.parent, str(path))

    def check_saved(self, folder: Path) -> None:
        """The files a saved simulation points to (run.json) must lie inside the root, and so
        must the data of a saved model."""
        run_file = folder / "run.json"
        if not run_file.is_file() or not (folder / "samples.parquet").is_file():
            return
        try:
            run = json.loads(run_file.read_text(encoding="utf-8"))
        except (ValueError, OSError, UnicodeDecodeError):
            return  # the command reports it
        if not isinstance(run, dict):
            return
        for key in ("model_file", "tree_file", "schedule_file"):
            name = run.get(key)
            if isinstance(name, str) and name:
                target = self.resolve(folder / name, f"{key} in {run_file}")
                self.check_yaml_file(target)


def _ok(document: dict[str, Any], report: Report) -> Any:
    from mcp.types import CallToolResult, TextContent

    text = report.text()
    lines = [f"warning: {message}" for message in document.get("warnings", [])]
    text = "\n".join([text, *lines]) if text and lines else text or "\n".join(lines)
    return CallToolResult(
        content=[TextContent(type="text", text=text or cmd.dumps(document))],
        structured_content=cmd.to_jsonable(document),
    )


def _error(exc: BaseException) -> Any:
    from mcp.types import CallToolResult, TextContent

    _, kind, message = cmd.classify(exc)
    document = {"error": {"type": kind, "message": message}}
    return CallToolResult(
        content=[TextContent(type="text", text=cmd.dumps(document))],
        structured_content=document,
        is_error=True,
    )


class Tools:
    """The tool functions, bound to a root and to the limits."""

    def __init__(self, root: Root, max_samples: int, max_evaluations: int) -> None:
        self.root = root
        self.max_samples = max_samples
        self.max_evaluations = max_evaluations
        # commands record warnings with warnings.catch_warnings, which is process wide: run
        # one command at a time
        self._lock = threading.Lock()

    # -- helpers ------------------------------------------------------------------------

    def run(self, name: str, prepare: Callable[[], dict[str, Any]]) -> Any:
        """Check the arguments with ``prepare`` and run command ``name`` with what it
        returns; a tool result either way."""
        report = Report()
        try:
            kwargs = prepare()
            with self._lock:
                document = cmd.execute(name, report=report, **kwargs)
        except Exception as exc:
            return _error(exc)
        return _ok(document, report)

    def source(self, path: str | None, content: str | None) -> dict[str, Any]:
        """The ``file``/``content``/``base_dir`` arguments of a command that reads YAML."""
        import yaml

        if (path is None) == (content is None):
            raise invalid("give either path or content, not both or neither")
        if path is not None:
            file = self.root.resolve(path)
            self.root.check_yaml_file(file)
            return {"file": str(file)}
        try:
            data = yaml.safe_load(content)  # type: ignore[arg-type]
        except yaml.YAMLError:
            data = None  # the command reports the parse error
        self.root.check_model_data(data, self.root.path, "content")
        return {"content": content, "base_dir": self.root.path}

    def output(self, path: str | None, what: str) -> str | None:
        return None if path is None else str(self.root.resolve(path, what))

    def samples(self, n: int | None, what: str = "n") -> None:
        if n is not None and n > self.max_samples:
            raise invalid(
                f"{what} {n} is above this server's limit of {self.max_samples} samples",
                "LimitExceeded",
            )

    def evaluations(self, count: int, what: str) -> None:
        if count > self.max_evaluations:
            raise invalid(
                f"{what} needs {count} evaluations, above this server's limit of "
                f"{self.max_evaluations} evaluations",
                "LimitExceeded",
            )

    # -- the commands -------------------------------------------------------------------

    def validate(self, path: Path_ = None, content: Content = None) -> Any:
        return self.run("validate", lambda: self.source(path, content))

    def schema(
        self,
        kind: Annotated[
            Literal["model", "tree", "diagram", "schedule"], Field(description="the file kind")
        ],
    ) -> Any:
        return self.run("schema", lambda: {"kind": kind})

    def simulate(
        self,
        path: Path_ = None,
        content: Content = None,
        n: Annotated[int, Field(ge=1, description="number of samples")] = cmd.DEFAULT_SAMPLES,
        method: Annotated[
            Literal["lhs", "mc"], Field(description="Latin hypercube (lhs) or plain Monte Carlo")
        ] = "lhs",
        seed: Seed = None,
        probability: Annotated[
            list[str] | None,
            Field(description="conditions to report the probability of, such as 'total > 200'"),
        ] = None,
        percentiles: Annotated[
            list[float] | None, Field(description="percentiles to report, such as [10, 50, 90]")
        ] = None,
        mode: Annotated[
            Literal["policy", "reoptimize"] | None,
            Field(description="tree files only: policy (default) or reoptimize"),
        ] = None,
        save: Save = None,
    ) -> Any:
        def prepare() -> dict[str, Any]:
            self.samples(n)
            return {
                **self.source(path, content),
                "n": n,
                "method": method,
                "seed": seed,
                "probability": probability,
                "percentiles": percentiles,
                "mode": mode,
                "save": self.output(save, "save"),
            }

        return self.run("simulate", prepare)

    def show(
        self,
        folder: Annotated[str, Field(description="a folder written by save, relative to the root")],
    ) -> Any:
        def prepare() -> dict[str, Any]:
            resolved = self.root.resolve(folder, "folder")
            self.root.check_saved(resolved)
            return {"folder": str(resolved)}

        return self.run("show", prepare)

    def sensitivity(
        self,
        output: Annotated[str, Field(description="the output to explain")],
        path: Path_ = None,
        content: Content = None,
        kind: Annotated[
            Literal["result", "tornado", "sobol"],
            Field(
                description="result: rank regression on a simulation; tornado: one input at a "
                "time; sobol: variance based indices"
            ),
        ] = "result",
        n: Annotated[
            int | None,
            Field(ge=1, description="samples (result: default 10000; sobol: a power of 2, 1024)"),
        ] = None,
        seed: Seed = None,
    ) -> Any:
        def prepare() -> dict[str, Any]:
            self.samples(n)
            arguments = self.source(path, content)
            if kind == "sobol":
                count = n or cmd.DEFAULT_SOBOL_N
                _, model = cmd.load(
                    arguments.get("file"),
                    ("model",),
                    content=arguments.get("content"),
                    base_dir=arguments.get("base_dir"),
                )
                self.evaluations(count * (len(model.distributions()) + 2), "sobol")
            return {**arguments, "output": output, "kind": kind, "n": n, "seed": seed}

        return self.run("sensitivity", prepare)

    def optimize(
        self,
        path: Path_ = None,
        content: Content = None,
        method: Annotated[
            Literal["evolution", "local"] | None,
            Field(description="evolution (default) or local"),
        ] = None,
        seed: Seed = None,
        save: Save = None,
        frontier: Annotated[
            str | None,
            Field(
                description="trace the efficient frontier against a risk measure such as "
                "'std(profit)'"
            ),
        ] = None,
        points: Annotated[int | None, Field(ge=1, description="frontier points (default 10)")] = (
            None
        ),
        max_evaluations: Annotated[
            int | None,
            Field(ge=1, description="evaluations per search (default and cap: the server limit)"),
        ] = None,
    ) -> Any:
        def prepare() -> dict[str, Any]:
            if max_evaluations is not None:
                self.evaluations(max_evaluations, "max_evaluations")
            return {
                **self.source(path, content),
                "method": method,
                "seed": seed,
                "save": self.output(save, "save"),
                "frontier": frontier,
                "points": points,
                "max_evaluations": max_evaluations or self.max_evaluations,
            }

        return self.run("optimize", prepare)

    def solve(
        self,
        path: Path_ = None,
        content: Content = None,
        set: Annotated[
            dict[str, float] | None,
            Field(description="parameter values for this run, such as {'oil_price': 80}"),
        ] = None,
        risk_tolerance: Annotated[
            float | None,
            Field(gt=0, description="solve with an exponential utility of this risk tolerance"),
        ] = None,
        dot: Annotated[bool, Field(description="return Graphviz DOT text only")] = False,
        information: Annotated[
            str | None, Field(description="value of perfect information on this chance node")
        ] = None,
        control: Annotated[
            str | None,
            Field(description="value of choosing the outcome of this chance node (trees only)"),
        ] = None,
    ) -> Any:
        return self.run(
            "solve",
            lambda: {
                **self.source(path, content),
                "set": set,
                "risk_tolerance": risk_tolerance,
                "dot": dot,
                "information": information,
                "control": control,
            },
        )

    def schedule(
        self,
        path: Path_ = None,
        content: Content = None,
        simulate: Annotated[bool, Field(description="also simulate the schedule")] = False,
        n: Annotated[int | None, Field(ge=1, description="samples (default 10000)")] = None,
        seed: Seed = None,
        save: Save = None,
    ) -> Any:
        def prepare() -> dict[str, Any]:
            self.samples(n)
            return {
                **self.source(path, content),
                "simulate": simulate,
                "n": n,
                "seed": seed,
                "save": self.output(save, "save"),
            }

        return self.run("schedule", prepare)

    def import_schedule(
        self,
        path: Annotated[str, Field(description="an .xml or .xer file, relative to the root")],
        output: Annotated[
            str | None,
            Field(description="write the schedule YAML here (default: return it as text)"),
        ] = None,
        project: Annotated[str | None, Field(description="XER files: the project to read")] = None,
        uncertainty: Annotated[
            list[float] | None,
            Field(
                description="give each fixed duration a PERT estimate at these three factors, "
                "such as [0.9, 1, 1.3]"
            ),
        ] = None,
    ) -> Any:
        return self.run(
            "import-schedule",
            lambda: {
                "file": str(self.root.resolve(path)),
                "output": self.output(output, "output"),
                "project": project,
                "uncertainty": uncertainty,
            },
        )

    def fit(
        self,
        data: Data,
        column: Annotated[str, Field(description="the column to fit")],
        candidates: Annotated[
            list[str] | None, Field(description="families to try, such as ['normal', 'gamma']")
        ] = None,
        criterion: Annotated[
            Literal["aic", "bic", "ks"], Field(description="ranking criterion")
        ] = "aic",
    ) -> Any:
        return self.run(
            "fit",
            lambda: {
                "data": str(self.root.resolve(data, "data")),
                "column": column,
                "candidates": candidates,
                "criterion": criterion,
            },
        )

    def describe(
        self,
        data: Data,
        columns: Annotated[
            list[str] | None, Field(description="columns to describe (default all)")
        ] = None,
    ) -> Any:
        return self.run(
            "describe",
            lambda: {"data": str(self.root.resolve(data, "data")), "columns": columns},
        )

    def forecast(
        self,
        data: Data,
        value: Annotated[str, Field(description="the column to forecast")],
        time: Annotated[
            str | None, Field(description="the time column (default: rows in order)")
        ] = None,
        horizon: Annotated[int | None, Field(ge=1, description="steps ahead (default 12)")] = None,
        method: Annotated[
            Literal["auto", "naive", "seasonal_naive", "drift", "ets", "arima"] | None,
            Field(description="method (default auto: the best on the holdout)"),
        ] = None,
        seed: Seed = None,
    ) -> Any:
        return self.run(
            "forecast",
            lambda: {
                "data": str(self.root.resolve(data, "data")),
                "value": value,
                "time": time,
                "horizon": horizon,
                "method": method,
                "seed": seed,
            },
        )

    def predict(
        self,
        data: Data,
        target: Annotated[str, Field(description="the column to predict")],
        features: Annotated[
            list[str] | None, Field(description="columns to use (default: all others)")
        ] = None,
        seed: Seed = None,
        save: Save = None,
    ) -> Any:
        return self.run(
            "predict",
            lambda: {
                "data": str(self.root.resolve(data, "data")),
                "target": target,
                "features": features,
                "seed": seed,
                "save": self.output(save, "save"),
            },
        )

    # -- report and chart --------------------------------------------------------------

    def analysis(self, path: str | None, content: str | None, n: int | None) -> dict[str, Any]:
        """The source arguments of report and chart: a saved folder or a YAML file (path),
        or YAML text (content), every path inside the root."""
        self.samples(n)
        if path is not None and content is None:
            resolved = self.root.resolve(path)
            if resolved.is_dir():
                self.root.check_saved(resolved)
                return {"source": str(resolved)}
            self.root.check_yaml_file(resolved)
            return {"source": str(resolved)}
        arguments = self.source(path, content)
        return {"content": arguments["content"], "base_dir": arguments["base_dir"]}

    def written(self, path: str | None, suffix: str) -> str | None:
        if path is None:
            return None
        resolved = self.root.resolve(path, "output")
        if resolved.suffix.lower() != suffix:
            raise invalid(f"{path}: this tool writes {suffix} files only", "FileTypeNotAllowed")
        return str(resolved)

    def report(
        self,
        path: Annotated[
            str | None,
            Field(
                description="a folder saved by simulate, optimize or predict, or a model, tree, "
                "diagram or schedule YAML file, relative to the root; give this or content"
            ),
        ] = None,
        content: Content = None,
        output: Annotated[
            str | None,
            Field(description="write the HTML here (.html, inside the root); default: return it"),
        ] = None,
        title: Annotated[str | None, Field(description="title of the report")] = None,
        n: Annotated[
            int | None, Field(ge=1, description="samples for a model or schedule (default 10000)")
        ] = None,
        seed: Seed = None,
        method: Annotated[
            Literal["lhs", "mc"], Field(description="Latin hypercube (lhs) or plain Monte Carlo")
        ] = "lhs",
    ) -> Any:
        def prepare() -> dict[str, Any]:
            return {
                **self.analysis(path, content, n),
                "output": self.written(output, ".html"),
                "title": title,
                "n": n,
                "seed": seed,
                "method": method,
            }

        return self.run("report", prepare)

    def chart(
        self,
        kind: Annotated[
            str,
            Field(
                description="simulation: histogram, cumulative, overlay, convergence, tornado, "
                "contribution, spider, scatter; tree: tree, risk_profile; diagram: diagram, "
                "tree, risk_profile; schedule: plan (not simulated), bars, criticality, finish; "
                "saved optimization: "
                "history; saved predictor: comparison"
            ),
        ],
        path: Annotated[
            str | None,
            Field(
                description="a saved result folder or a model, tree, diagram or schedule YAML "
                "file, relative to the root; give this or content"
            ),
        ] = None,
        content: Content = None,
        name: Annotated[
            str | None,
            Field(description="the variable (default: first output); 'x,y' for scatter"),
        ] = None,
        output: Annotated[
            str | None,
            Field(description="write the SVG here (.svg, inside the root); default: return it"),
        ] = None,
        title: Annotated[str | None, Field(description="title of the chart")] = None,
        n: Annotated[
            int | None, Field(ge=1, description="samples for a model or schedule (default 10000)")
        ] = None,
        seed: Seed = None,
        method: Annotated[
            Literal["lhs", "mc"], Field(description="Latin hypercube (lhs) or plain Monte Carlo")
        ] = "lhs",
    ) -> Any:
        def prepare() -> dict[str, Any]:
            return {
                **self.analysis(path, content, n),
                "kind": kind,
                "name": name,
                "output": self.written(output, ".svg"),
                "title": title,
                "n": n,
                "seed": seed,
                "method": method,
            }

        return self.run("chart", prepare)

    # -- files --------------------------------------------------------------------------

    def file_tool(self, name: str, work: Callable[[], tuple[dict[str, Any], str]]) -> Any:
        try:
            fields, text = work()
        except Exception as exc:
            return _error(exc)
        report = Report()
        report.print(text)
        return _ok({"command": name, **fields, "warnings": []}, report)

    def write_file(
        self,
        path: Annotated[
            str,
            Field(
                description="where to write, relative to the root (.yaml, .yml, .csv, .json or .md)"
            ),
        ],
        content: Annotated[str, Field(description="the text to write (at most 1 MB)")],
    ) -> Any:
        def work() -> tuple[dict[str, Any], str]:
            target = self.root.text_file(path)
            data = content.encode("utf-8")
            if len(data) > MAX_FILE_BYTES:
                raise invalid(
                    f"content is {len(data)} bytes, above the limit of {MAX_FILE_BYTES} bytes",
                    "LimitExceeded",
                )
            if target.is_dir():
                raise invalid(f"{path} is a folder")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            relative = self.root.relative(target)
            return {
                "path": relative,
                "bytes": len(data),
            }, f"written: {relative} ({len(data)} bytes)"

        return self.file_tool("write_file", work)

    def read_file(
        self,
        path: Annotated[
            str,
            Field(
                description="the file to read, relative to the root (.yaml, .yml, .csv, "
                ".json or .md)"
            ),
        ],
    ) -> Any:
        def work() -> tuple[dict[str, Any], str]:
            target = self.root.text_file(path)
            if not target.is_file():
                raise invalid(f"file not found: {path}", "FileNotFoundError")
            size = target.stat().st_size
            if size > MAX_FILE_BYTES:
                raise invalid(
                    f"{path} is {size} bytes, above the limit of {MAX_FILE_BYTES} bytes",
                    "LimitExceeded",
                )
            try:
                text = target.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                raise invalid(f"{path}: not a UTF-8 text file", "UnicodeDecodeError") from None
            return {"path": self.root.relative(target), "content": text}, text

        return self.file_tool("read_file", work)

    def list_files(
        self,
        pattern: Annotated[
            str, Field(description="a glob pattern relative to the root, such as '**/*.yaml'")
        ] = "**/*",
    ) -> Any:
        def work() -> tuple[dict[str, Any], str]:
            if not pattern or Path(pattern).is_absolute() or ".." in Path(pattern).parts:
                raise invalid(
                    f"pattern {pattern!r} must be relative to the root, without '..'",
                    "PathOutsideRoot",
                )
            files = []
            for p in sorted(self.root.path.glob(pattern)):
                if not p.is_file() or not p.resolve().is_relative_to(self.root.path):
                    continue
                relative = self.root.relative(p)
                if any(part.startswith(".") for part in Path(relative).parts):
                    continue  # hidden files and folders
                files.append({"path": relative, "bytes": p.stat().st_size})
                if len(files) >= MAX_LISTED_FILES:
                    break
            truncated = len(files) >= MAX_LISTED_FILES
            lines = [f"{f['path']} ({f['bytes']} bytes)" for f in files]
            if truncated:
                lines.append(f"(stopped at {MAX_LISTED_FILES} files; narrow the pattern)")
            text = "\n".join(lines) or f"no files match {pattern}"
            return {"pattern": pattern, "files": files, "truncated": truncated}, text

        return self.file_tool("list_files", work)


# ---------------------------------------------------------------------------
# Descriptions, written for an agent choosing between tools
# ---------------------------------------------------------------------------

DESCRIPTIONS: dict[str, str] = {
    "validate": "Check a model, decision tree, influence diagram or schedule YAML file (path or "
    "content) before running it. Returns its kind, name and counts, or an error that says "
    "what to fix.",
    "schema": "Get the JSON Schema of a file kind (model, tree, diagram or schedule). Use it "
    "before writing a file of that kind.",
    "simulate": "Run a Monte Carlo simulation of a model, schedule or decision tree file. "
    "Returns the run information (seed included), a summary of every output and the "
    "requested probabilities; save keeps the samples for show.",
    "show": "Summarize a folder saved by simulate, optimize or predict. Returns the saved run "
    "and summary; a saved predictor is described from its info.json and never loaded.",
    "sensitivity": "Find which inputs drive an output of a model: rank regression on a "
    "simulation (result), one input at a time (tornado) or Sobol indices. Returns a table "
    "ranking the inputs.",
    "optimize": "Search for the decision values of a model that best meet its optimize "
    "section, or trace the efficient frontier against a risk measure. Returns the decisions, "
    "objective and constraints.",
    "solve": "Roll back a decision tree or influence diagram to its best policy. Returns the "
    "expected value or certainty equivalent, the policy table and the rendered tree, "
    "optionally the value of information and, for a tree, the value of control.",
    "schedule": "Compute the critical path of a project schedule and, with simulate, its "
    "schedule risk. Returns the baseline duration, cost and critical tasks, and duration "
    "percentiles and task criticality when simulated.",
    "import_schedule": "Convert a project plan in the XML exchange format or XER to a kerteriz "
    "schedule. Returns the import report and the schedule, written as YAML to output when "
    "given.",
    "fit": "Fit probability distributions to a numeric column of a CSV or Parquet file. "
    "Returns the ranking and the best fit as a ready to paste model input.",
    "describe": "Describe the columns of a CSV or Parquet file: counts, missing values, "
    "statistics and categories. Use it to understand data before fitting or modelling.",
    "forecast": "Forecast a time series column of a CSV or Parquet file. Returns the chosen "
    "method, the forecast with prediction intervals and the accuracy on a holdout.",
    "predict": "Train and compare models that predict one column of a CSV or Parquet file "
    "from the others. Returns the chosen method, the cross validation comparison and the test "
    "scores.",
    "report": "Make a self contained HTML report (charts, key numbers, tables, no script, no "
    "external address) of a saved result folder, or of a model, tree, diagram or schedule file "
    "run first. Writes it to output (.html) or returns the HTML.",
    "chart": "Draw one chart of a saved result folder, or of a model, tree, diagram or schedule "
    "file, as SVG text. Writes it to output (.svg) or returns the SVG and the numbers drawn.",
    "write_file": "Write a text file (.yaml, .yml, .csv, .json or .md, at most 1 MB) inside the "
    "root, such as a model you drafted. Returns the path and size written.",
    "read_file": "Read a text file (.yaml, .yml, .csv, .json or .md, at most 1 MB) inside the "
    "root. Returns its content.",
    "list_files": "List the files inside the root that match a glob pattern. Returns their "
    "paths relative to the root and their sizes.",
}

TOOL_NAMES = tuple(DESCRIPTIONS)


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def build_risk_model(
    description: Annotated[str, Field(description="the situation to model, in plain words")],
) -> str:
    return f"""\
Build a validated, simulated kerteriz model of this situation:

{description}

Work step by step with the kerteriz tools:
1. Read the resource kerteriz://schema/model, and kerteriz://docs/model for the explanation
   and examples. If the situation is a sequence of decisions and chance events, use a
   decision tree (kerteriz://schema/tree) instead; for a project plan, a schedule.
2. List the uncertain quantities, the outputs and the questions to answer. Choose a
   distribution for each uncertain quantity from what is known about it: bounded ones
   (pert, triangular, uniform, beta) for physical quantities that cannot be negative or
   unlimited, and a correlation for quantities that move together. If data files are
   in the root (list_files), describe and fit them instead of guessing.
3. Draft the model YAML and write it with write_file, then run validate on it.
4. If validate reports an error, read the message, fix the file and validate again until it
   is valid.
5. Run simulate with an explicit seed and enough samples (at least 10000), with probability
   conditions for the questions asked. Run it again with a different seed, or more samples,
   to check that the numbers you report are stable.
6. Report the results: the key percentiles and probabilities, the assumptions behind each
   distribution, the file you wrote, and the seed and sample count, so anyone can reproduce
   the run.
"""


def review_model(
    path: Annotated[str, Field(description="the model file to review, relative to the root")],
) -> str:
    return f"""\
Review the kerteriz model {path} for common weaknesses and suggest concrete fixes.

1. Read it with read_file and validate it with validate. Read kerteriz://docs/model and
   kerteriz://docs/distributions for what each choice means.
2. Check each input:
   - unbounded distributions (normal, lognormal, ...) for physical quantities that cannot be
     negative or exceed a limit (durations, costs, quantities, rates): propose a bounded
     family or truncation;
   - point values (constants) for quantities that are in fact uncertain;
   - parameters that look guessed when data could be fitted (fit on a data file).
3. Check the dependencies: inputs that should move together (prices, quantities driven by the
   same cause) but have no correlation, and correlations whose sign or size looks wrong.
4. Check the sampling: simulate with a seed and at least 10000 samples; flag sample counts that
   are too few for the probabilities or tail percentiles reported.
5. Check convergence: simulate again with a different seed (or twice the samples) and compare
   the key percentiles and probabilities; report how much they move.
6. Run sensitivity on the main output to see which inputs matter, and spend the review effort
   on those.
Report each finding with the evidence (tool output) and the change you recommend.
"""


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


def _resources(server: Any) -> None:
    from mcp.server.mcpserver.resources import FunctionResource

    def schema_text(kind: str) -> Callable[[], str]:
        return lambda: json.dumps(cmd.schema(kind)["schema"], indent=2, ensure_ascii=False)

    for kind in cmd.KINDS:
        server.add_resource(
            FunctionResource(
                uri=f"kerteriz://schema/{kind}",
                name=f"schema/{kind}",
                description=f"JSON Schema of a kerteriz {kind} YAML file",
                mime_type="application/schema+json",
                fn=schema_text(kind),
            )
        )

    def reader(path: Path) -> Callable[[], str]:
        return lambda: path.read_text(encoding="utf-8")

    base = data_folder()
    for page in sorted((base / "docs").glob("*.md")):
        first = page.read_text(encoding="utf-8").splitlines()[:1]
        title = first[0].lstrip("# ").strip() if first else page.stem
        server.add_resource(
            FunctionResource(
                uri=f"kerteriz://docs/{page.stem}",
                name=f"docs/{page.stem}",
                description=f"kerteriz documentation: {title}",
                mime_type="text/markdown",
                fn=reader(page),
            )
        )
    examples = base / "examples"
    for file in sorted(examples.rglob("*")):
        if not file.is_file() or file.suffix.lower() not in MIME_TYPES:
            continue
        relative = file.relative_to(examples).as_posix()
        server.add_resource(
            FunctionResource(
                uri=f"kerteriz://examples/{relative}",
                name=f"examples/{relative}",
                description=f"kerteriz example file {relative}",
                mime_type=MIME_TYPES[file.suffix.lower()],
                fn=reader(file),
            )
        )


def create_server(
    root: str | Path,
    max_samples: int = DEFAULT_MAX_SAMPLES,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
) -> Any:
    """The MCP server (an ``MCPServer`` of the MCP Python SDK) for the folder ``root``.

    Raises :class:`ImportError` naming ``pip install kerteriz[mcp]`` when the SDK is missing,
    and :class:`kerteriz.commands.CommandError` when ``root`` is not a folder or a limit is
    not a positive integer."""
    mcpserver = _require_mcp()
    cmd.check_int(max_samples, "max_samples", 1)
    cmd.check_int(max_evaluations, "max_evaluations", 1)
    tools = Tools(Root(root), max_samples, max_evaluations)
    server = mcpserver.MCPServer(
        "kerteriz",
        title="kerteriz",
        description="Risk and decision analysis under uncertainty",
        instructions=INSTRUCTIONS,
        version=__version__,
    )
    for name, description in DESCRIPTIONS.items():
        server.add_tool(getattr(tools, name), name=name, description=description)
    _resources(server)
    server.prompt(
        description="Guide the building of a validated, simulated risk model from a plain "
        "description: read the schema, draft, validate, fix, simulate and report with the seed."
    )(build_risk_model)
    server.prompt(
        description="Check an existing model for common weaknesses: unbounded distributions "
        "for physical quantities, missing correlations, too few samples, no convergence check."
    )(review_model)
    return server


def serve(
    root: str | Path,
    max_samples: int = DEFAULT_MAX_SAMPLES,
    max_evaluations: int = DEFAULT_MAX_EVALUATIONS,
) -> None:
    """Serve over stdio until the client closes the connection."""
    create_server(root, max_samples, max_evaluations).run("stdio")
