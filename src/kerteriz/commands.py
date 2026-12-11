"""The kerteriz commands as functions, shared by the command line and the MCP server.

Each command takes plain arguments, calls the library and returns its JSON document as a
dict (tables as DataFrames, turned into records by :func:`to_jsonable`). What a person reads
goes to an optional :class:`Report`: the command line prints it as it comes, the MCP server
collects it as the text part of a tool result. :func:`execute` runs a command by name and adds
the ``command`` and ``warnings`` fields; :func:`classify` turns any exception into the exit
code, type and message both front ends report. No analysis happens here.

Commands that read a model, tree, diagram or schedule take either ``file`` (a path) or
``content`` (the YAML text, whose relative data paths resolve against ``base_dir``).

Heavy modules are imported inside the command that needs them, so importing this module (and
so ``kerteriz --version``) stays fast.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sys
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

__all__ = [
    "COMMANDS",
    "EXIT_FAILURE",
    "EXIT_INVALID",
    "EXIT_OK",
    "CommandError",
    "Report",
    "classify",
    "detect_kind",
    "execute",
    "to_jsonable",
]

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
SIMULATION_METHODS = ("lhs", "mc")
TREE_MODES = ("policy", "reoptimize")
SENSITIVITY_KINDS = ("result", "tornado", "sobol")
OPTIMIZE_METHODS = ("evolution", "local")
FIT_CRITERIA = ("aic", "bic", "ks")
FORECAST_METHODS = ("auto", "naive", "seasonal_naive", "drift", "ets", "arima")
DEFAULT_SAMPLES = 10_000
DEFAULT_SOBOL_N = 1024
DEFAULT_POINTS = 10


class CommandError(Exception):
    """An error reported to the user: a message, an exit code and an error type."""

    def __init__(self, message: str, code: int = EXIT_INVALID, type: str = "InvalidInput"):
        super().__init__(message)
        self.code = code
        self.type = type


def invalid(message: str, type: str = "InvalidInput") -> CommandError:
    return CommandError(message, EXIT_INVALID, type)


@contextmanager
def reading() -> Iterator[None]:
    """Report any error raised while reading and checking input as invalid input (exit 2)."""
    try:
        yield
    except (CommandError, ImportError):
        raise
    except Exception as exc:
        raise CommandError(str(exc), EXIT_INVALID, type(exc).__name__) from exc


def one_line(text: str) -> str:
    return "; ".join(line.strip() for line in text.splitlines() if line.strip()) or "error"


def classify(exc: BaseException) -> tuple[int, str, str]:
    """Exit code, error type and one line message of an exception raised by a command."""
    if isinstance(exc, CommandError):
        return exc.code, exc.type, one_line(str(exc))
    if isinstance(exc, ImportError):
        return EXIT_FAILURE, "ImportError", one_line(str(exc))
    return EXIT_FAILURE, type(exc).__name__, one_line(str(exc))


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
# Report
# ---------------------------------------------------------------------------


class Report:
    """What a command shows a person, collected.

    ``print`` adds lines of the report, ``artifact`` text the user asked for as such (a
    schema, DOT text, YAML) and ``note`` a line meant for stderr. Subclasses can write each
    piece as it comes, as the command line does.
    """

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.artifacts: list[str] = []
        self.notes: list[str] = []

    def print(self, *lines: str) -> None:
        self.lines.extend(lines)

    def table(self, frame: Any, title: str | None = None) -> None:
        if title is not None:
            self.print(title)
        self.print(table_text(frame))

    def artifact(self, text: str) -> None:
        self.artifacts.append(text if text.endswith("\n") else text + "\n")

    def note(self, text: str) -> None:
        self.notes.append(text)

    def text(self) -> str:
        """Everything collected as one text: notes, report lines, then artifacts."""
        parts = [*self.notes, *self.lines]
        text = "\n".join(parts)
        if self.artifacts:
            text = (text + "\n" if text else "") + "".join(self.artifacts).rstrip("\n")
        return text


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


def _parse_error(where: str, exc: Exception) -> CommandError:
    import yaml

    if isinstance(exc, UnicodeDecodeError):
        return invalid(f"{where}: not a text file", "UnicodeDecodeError")
    first = str(exc).splitlines()[0] if str(exc) else "cannot parse"
    mark = getattr(exc, "problem_mark", None)
    where_line = f" (line {mark.line + 1})" if mark is not None else ""
    assert isinstance(exc, yaml.YAMLError)
    return invalid(f"{where}: invalid YAML{where_line}: {first}", "YAMLError")


def kind_of(data: Any, where: str) -> str:
    """The kind of parsed YAML ``data`` from its top level keys; see :func:`detect_kind`."""
    if not isinstance(data, dict):
        raise invalid(f"{where}: expected a mapping of keys at the top level", "UnknownKind")
    keys = [str(k) for k in data]
    found = [kind for kind, marks in KIND_KEYS.items() if any(k in data for k in marks)]
    if len(found) == 1:
        return found[0]
    listed = ", ".join(keys) or "none"
    if not found:
        raise invalid(
            f"{where}: cannot tell what kind of file this is from its top level keys "
            f"({listed}); expected tree (tree), diagram (nodes), schedule (tasks) or model "
            "(inputs, outputs)",
            "UnknownKind",
        )
    raise invalid(
        f"{where}: ambiguous file, its top level keys ({listed}) match {' and '.join(found)}",
        "AmbiguousKind",
    )


def detect_kind(path: str | Path) -> str:
    """The kind of a kerteriz YAML file from its top level keys: ``tree`` (key ``tree``),
    ``diagram`` (``nodes``), ``schedule`` (``tasks``) or ``model`` (``inputs`` or
    ``outputs``). Raises :class:`CommandError` (invalid input) when no kind or more than one
    matches."""
    import yaml

    p = existing_file(str(path))
    try:
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (yaml.YAMLError, UnicodeDecodeError) as exc:
        raise _parse_error(str(p), exc) from exc
    return kind_of(data, str(p))


def _or(items: Sequence[str]) -> str:
    items = list(items)
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} or {items[-1]}"


def load(
    path: str | None = None,
    allowed: Sequence[str] | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
) -> tuple[str, Any]:
    """Detect the kind of the file at ``path``, or of the YAML text ``content``, check it is
    ``allowed`` and load it. Data paths in ``content`` resolve against ``base_dir``."""
    import yaml

    if (path is None) == (content is None):
        raise invalid("give either a file or its content, not both or neither")
    where = str(path) if path is not None else "content"
    data: Any = None
    if content is not None:
        if not isinstance(content, str):
            raise invalid(f"content must be YAML text, got {type(content).__name__}")
        try:
            kind = kind_of(yaml.safe_load(content), where)
        except yaml.YAMLError as exc:
            raise _parse_error(where, exc) from exc
    else:
        kind = detect_kind(path)  # type: ignore[arg-type]
    if allowed is not None and kind not in allowed:
        raise invalid(
            f"{where} is a {kind} file; this command takes {_or(allowed)} files",
            "WrongKind",
        )
    with reading():
        if content is not None:
            from kerteriz.model import _UniqueKeyLoader

            data = yaml.load(content, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader
        if kind == "model":
            from kerteriz.model import Model

            if data is not None:
                return kind, Model.from_dict(data, base_dir=base_dir)
            return kind, Model.from_yaml(path)  # type: ignore[arg-type]
        if kind == "tree":
            from kerteriz.decision_tree import DecisionTree as cls
        elif kind == "diagram":
            from kerteriz.influence_diagram import InfluenceDiagram as cls
        else:
            from kerteriz.schedule import Schedule as cls
        if data is not None:
            return kind, cls.from_dict(data)
        return kind, cls.from_yaml(path)  # type: ignore[arg-type]


def load_data(path: str, columns: Sequence[str | None] = (), *, select: bool = False) -> Any:
    """A data table (CSV or Parquet), checking that ``columns`` are in it. With ``select``
    only ``columns`` are read."""
    existing_file(path)
    wanted = [c for c in columns if c is not None]
    with reading():
        from kerteriz.data import load_table, table_columns

        available = table_columns(path)
        missing = [c for c in wanted if c not in available]
        if missing:
            raise invalid(
                f"unknown column(s) {', '.join(map(repr, missing))} in {path}; available "
                f"columns: {', '.join(map(str, available))}",
                "UnknownColumn",
            )
        return load_table(path, wanted if select and wanted else None)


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
# Shared command pieces
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Argument checks (the command line checks these in its parser already)
# ---------------------------------------------------------------------------


def check_int(value: Any, name: str, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        what = "a positive integer" if minimum == 1 else f"an integer of at least {minimum}"
        raise invalid(f"{name} must be {what}, got {value!r}")
    return value


def check_choice(value: Any, choices: Sequence[str], name: str) -> Any:
    if value is not None and value not in choices:
        raise invalid(f"{name} must be one of {', '.join(choices)}, got {value!r}")
    return value


def check_optional_int(value: Any, name: str, minimum: int) -> int | None:
    return None if value is None else check_int(value, name, minimum)


# ---------------------------------------------------------------------------
# validate, schema
# ---------------------------------------------------------------------------


def validate(
    file: str | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Load and check a model, tree, diagram or schedule; its kind, name and counts."""
    out = report or Report()
    kind, obj = load(file, content=content, base_dir=base_dir)
    counts = counts_of(kind, obj)
    out.print(f"valid {kind} file: {file if file is not None else 'content'}", f"name: {obj.name}")
    out.print(*(f"{name.replace('_', ' ')}: {n}" for name, n in counts.items()))
    return {"file": file, "kind": kind, "name": obj.name, "counts": counts}


def schema(kind: str, *, report: Report | None = None) -> dict[str, Any]:
    """The JSON Schema of a file kind: model, tree, diagram or schedule."""
    out = report or Report()
    if kind not in KINDS:
        raise invalid(f"kind must be one of {', '.join(KINDS)}, got {kind!r}")
    if kind == "model":
        from kerteriz.model import Model as cls
    elif kind == "tree":
        from kerteriz.decision_tree import DecisionTree as cls
    elif kind == "diagram":
        from kerteriz.influence_diagram import InfluenceDiagram as cls
    else:
        from kerteriz.schedule import Schedule as cls
    document_schema = cls.json_schema()
    out.artifact(json.dumps(document_schema, indent=2, ensure_ascii=False))
    return {"kind": kind, "schema": document_schema}


# ---------------------------------------------------------------------------
# The model as a document, for a form (not on the command line)
# ---------------------------------------------------------------------------


def _validation(content: str, base_dir: str | Path | None) -> dict[str, Any]:
    """What :func:`validate` gives for ``content``: ``valid`` with its document's ``kind``,
    ``name`` and ``counts``, or not ``valid`` with its JSON error document's ``error``."""
    try:
        document = validate(content=content, base_dir=base_dir)
    except Exception as exc:  # noqa: BLE001 - every failure is a validation answer here
        _, kind, message = classify(exc)
        return {"valid": False, "error": {"type": kind, "message": message}}
    return {"valid": True, **{k: document[k] for k in ("kind", "name", "counts")}}


def has_comments(text: str) -> bool:
    """Whether YAML ``text`` holds a comment: a ``#`` outside every scalar."""
    import yaml

    spans = [
        (token.start_mark.index, token.end_mark.index)
        for token in yaml.scan(text)
        if isinstance(token, yaml.ScalarToken)
    ]
    at = text.find("#")
    while at != -1:
        if not any(start <= at < end for start, end in spans):
            return True
        at = text.find("#", at + 1)
    return False


def model_to_document(
    content: str, *, base_dir: str | Path | None = None, report: Report | None = None
) -> dict[str, Any]:
    """The model text ``content`` as its dict form (``document``), with ``has_comments`` and
    its ``validation`` as :func:`validate` gives it. The document is the text as written, also
    when it is not a valid model, so a form can show and fix it; empty text is an empty model.
    Text that cannot be parsed, is not a mapping or is a file of another kind is an error."""
    import yaml

    from kerteriz.model import _UniqueKeyLoader

    if not isinstance(content, str):
        raise invalid(f"content must be YAML text, got {type(content).__name__}")
    try:
        data = yaml.load(content, Loader=_UniqueKeyLoader)  # noqa: S506 - safe loader
        comments = has_comments(content)
    except yaml.YAMLError as exc:
        raise _parse_error("content", exc) from exc
    except ValueError as exc:  # a duplicate key, reported as validate reports it
        raise invalid(str(exc), type(exc).__name__) from exc
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise invalid("content: expected a mapping of keys at the top level", "UnknownKind")
    others = [k for k in ("tree", "diagram", "schedule") if any(m in data for m in KIND_KEYS[k])]
    if others:
        raise invalid(f"content is a {others[0]} file; the form edits model files", "WrongKind")
    (report or Report()).print("model document of content")
    return {
        "document": to_jsonable(data),
        "has_comments": comments,
        "validation": _validation(content, base_dir),
    }


def model_from_document(
    document: Mapping[str, Any],
    *,
    base_dir: str | Path | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """The model text (``content``) of a model ``document``, written as
    :meth:`kerteriz.Model.to_yaml` writes it, and its ``validation`` as :func:`validate`
    gives it for that text. A document that is not a valid model still gives its text, so a
    form can keep editing it; its validation holds the error document that validate gives."""
    from kerteriz.model import yaml_text

    if not isinstance(document, Mapping):
        raise invalid(f"document must be a mapping, got {type(document).__name__}")
    with reading():
        content = yaml_text(document)
    (report or Report()).artifact(content)
    return {"content": content, "validation": _validation(content, base_dir)}


def distribution_catalog(*, report: Report | None = None) -> dict[str, Any]:
    """Every distribution type with its description and parameters, see
    :func:`kerteriz.distribution_catalog`."""
    from kerteriz.distributions import distribution_catalog as catalog

    types = catalog()
    (report or Report()).print(*(f"{t['type']}: {t['description']}" for t in types))
    return {"types": types}


def preview_distribution(
    distribution: Mapping[str, Any], *, report: Report | None = None
) -> dict[str, Any]:
    """What one input's distribution looks like, for a form: ``mean``, ``std``, ``p5``,
    ``p50`` and ``p95``, the ``support`` (``lower`` and ``upper``, ``null`` where unbounded)
    and ``svg``, the compact chart of :meth:`kerteriz.Distribution.chart`. A mean or std that
    is infinite is ``null`` and named in ``infinite`` with its sign (``inf`` or ``-inf``).
    Parameters that make no distribution are an error."""
    import numpy as np

    from kerteriz.distributions import from_dict

    if not isinstance(distribution, Mapping):
        raise invalid(f"distribution must be a mapping, got {type(distribution).__name__}")
    with reading():
        dist = from_dict(dict(distribution))
        moments = {"mean": dist.mean(), "std": dist.std()}
        p5, p50, p95 = (float(v) for v in np.asarray(dist.ppf([0.05, 0.5, 0.95]), dtype=float))
        lower, upper = dist.support()
        svg = dist.chart(compact=True).svg
    infinite = {k: "inf" if v > 0 else "-inf" for k, v in moments.items() if math.isinf(v)}
    out = report or Report()
    out.print(
        f"{dist.type_name}: "
        + ", ".join(f"{k} {'infinite' if k in infinite else number(v)}" for k, v in moments.items())
        + f", P5 {number(p5)}, P50 {number(p50)}, P95 {number(p95)}"
    )

    def finite(value: float) -> float | None:
        return value if math.isfinite(value) else None

    return {
        "type": dist.type_name,
        "mean": finite(moments["mean"]),
        "std": finite(moments["std"]),
        "p5": p5,
        "p50": p50,
        "p95": p95,
        "support": {"lower": finite(lower), "upper": finite(upper)},
        "infinite": infinite,
        "svg": svg,
    }


def estimate_input(
    points: Any,
    lower: float | None = None,
    upper: float | None = None,
    *,
    report: Report | None = None,
) -> dict[str, Any]:
    """The distributions that match percentile estimates, for a form, see
    :func:`kerteriz.candidates_from_percentiles`. ``points`` maps percentiles to values, or is
    a list of ``[percentile, value]`` pairs; ``lower`` and ``upper`` are optional hard limits.

    Gives the ``points`` as checked (``percentile`` and ``value``, in order), the limits, the
    ``matches`` in order of preference, each with its ``family``, ``parameters`` (the number of
    free parameters), ``distribution`` (its dict form), ``achieved`` (its values at the
    requested percentiles), ``miss`` (the largest miss as a fraction of the spread) and
    ``preview`` (what :func:`preview_distribution` gives for it), the ``close`` matches
    (missing by more than ``tolerance`` but at most ``close_tolerance`` of the spread) with
    the same fields, and ``not_offered``, each
    with its ``family``, ``kind`` and ``reason`` (and, for ``no_match``, ``achieved`` and
    ``miss`` of the closest fit)."""
    from kerteriz.fitting import candidates_from_percentiles

    with reading():
        result = candidates_from_percentiles(points, lower=lower, upper=upper)

    def offered(m: Any) -> dict[str, Any]:
        assert m.distribution is not None
        spec = m.distribution.to_dict()
        return {
            "family": m.family,
            "parameters": m.parameters,
            "distribution": to_jsonable(spec),
            "achieved": list(m.achieved or ()),
            "miss": m.miss,
            "preview": preview_distribution(spec),
        }

    matches = [offered(m) for m in result.matches]
    close = [offered(m) for m in result.close]
    not_offered = [
        {
            "family": c.family,
            "parameters": c.parameters,
            "kind": c.kind,
            "reason": c.reason,
            **({"achieved": list(c.achieved), "miss": c.miss} if c.achieved is not None else {}),
        }
        for c in result.not_offered
    ]
    out = report or Report()
    if matches:
        out.print(*(f"{m['family']}: largest miss {m['miss']:.3g}" for m in matches))
    else:
        out.print("no family matches the estimates")
    out.print(*(f"close match: {m['family']}: largest miss {m['miss']:.3g}" for m in close))
    out.print(*(f"not offered: {c['family']}: {c['reason']}" for c in not_offered))
    return {
        "points": [
            {"percentile": q, "value": v}
            for q, v in zip(result.percentiles, result.values, strict=True)
        ],
        "lower": result.lower,
        "upper": result.upper,
        "tolerance": result.tolerance,
        "close_tolerance": result.close_tolerance,
        "matches": matches,
        "close": close,
        "not_offered": not_offered,
    }


# ---------------------------------------------------------------------------
# simulate, show
# ---------------------------------------------------------------------------


def simulate(
    file: str | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
    n: int = DEFAULT_SAMPLES,
    method: str = "lhs",
    seed: int | None = None,
    probability: Sequence[str] | None = None,
    percentiles: Sequence[float] | None = None,
    mode: str | None = None,
    save: str | Path | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Simulate a model, schedule or tree: run information, summary and probabilities."""
    out = report or Report()
    check_int(n, "n", 1)
    check_choice(method, SIMULATION_METHODS, "method")
    check_optional_int(seed, "seed", 0)
    check_choice(mode, TREE_MODES, "mode")
    kind, obj = load(file, ("model", "schedule", "tree"), content=content, base_dir=base_dir)
    if mode is not None and kind != "tree":
        raise invalid("--mode applies to tree files only")
    percentiles = list(percentiles) if percentiles else None
    with reading():
        from kerteriz.model import parse_condition

        for expression in probability or ():
            parse_condition(expression)

    result = simulate_file(kind, obj, n, method, seed, mode or "policy")
    summary = result.summary(percentiles) if percentiles else result.summary()
    probabilities = {e: result.probability(e) for e in probability or ()}
    saved = str(result.save(save)) if save else None

    out.print(*run_lines(result.info), "")
    out.print(summary_text(summary))
    if probabilities:
        out.print("")
        out.print(*(f"P({e}) = {number(p)}" for e, p in probabilities.items()))
    if saved:
        out.print("", f"saved: {saved}")
    return {
        "file": file,
        "kind": kind,
        "run": result.info,
        "summary": summary,
        "probabilities": probabilities,
        "saved": saved,
    }


def show(folder: str | Path, *, report: Report | None = None) -> dict[str, Any]:
    """Summarize a saved simulation, optimization or predictor folder. A saved predictor is
    described from its info.json only; its pickled model is never loaded."""
    out = report or Report()
    path = existing_folder(str(folder))
    if (path / "samples.parquet").is_file():
        with reading():
            from kerteriz.simulation import Result

            result = Result.load(path)
        summary = result.summary()
        out.print(f"saved simulation: {path}", *run_lines(result.info))
        out.print("")
        out.print(summary_text(summary))
        return {"folder": str(path), "type": "simulation", "run": result.info, "summary": summary}
    if (path / "run.json").is_file():
        with reading():
            run = json.loads((path / "run.json").read_text(encoding="utf-8"))
            info = run["run"]
            objective = info["objective"]
        out.print(
            f"saved optimization: {path}",
            f"model: {info.get('model')}",
            f"method: {info.get('method')}, seed {info.get('seed')}",
            f"objective: {objective.get('label') or objective.get('output')} "
            f"({objective.get('goal')}) = {number(objective.get('value'))}",
            f"feasible: {info.get('feasible')}",
            "decisions: " + ", ".join(f"{k} = {number(v)}" for k, v in info["decisions"].items()),
        )
        return {"folder": str(path), "type": "optimization", "run": info}
    if (path / "info.json").is_file():
        with reading():
            info = json.loads((path / "info.json").read_text(encoding="utf-8"))
            target, chosen = info["target"], info["chosen"]
        out.print(
            f"saved predictor: {path} (not loaded)",
            f"target: {target} ({info.get('kind')}) from {', '.join(info.get('features', []))}",
            f"method: {chosen}, seed {info.get('seed')}",
            "test: " + ", ".join(f"{k} {number(v)}" for k, v in info.get("test", {}).items()),
        )
        return {"folder": str(path), "type": "predictor", "info": info}
    raise invalid(
        f"{path} holds no saved result (samples.parquet, run.json or info.json)",
        "UnknownFolder",
    )


def _saved_simulation(source: str | Path | None, content: str | None = None) -> Any:
    """The saved simulation in folder ``source``, or ``None`` when ``source`` is not a
    folder. A folder without ``samples.parquet`` is an error."""
    if source is None or content is not None or not Path(source).is_dir():
        return None
    folder = Path(source)
    if not (folder / "samples.parquet").is_file():
        raise invalid(f"{folder} holds no saved simulation (samples.parquet)", "UnknownFolder")
    with reading():
        from kerteriz.simulation import Result

        return Result.load(folder)


def _saved_result(folder: str | Path) -> Any:
    path = existing_folder(str(folder))
    result = _saved_simulation(path)
    assert result is not None
    return result


def export_samples(
    folder: str | Path,
    *,
    columns: Sequence[str] | str | None = None,
    limit: int | None = None,
    output: str | Path | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """The samples of a saved simulation as CSV text: one row per sample, one column per
    input and output (or only ``columns``, in that order), the first ``limit`` rows when
    given. Written to ``output``, else returned as ``csv``. Gives ``rows`` (written) and
    ``total`` (rows in the result), ``columns`` and ``bytes``."""
    out = report or Report()
    check_optional_int(limit, "limit", 1)
    result = _saved_result(folder)
    names = name_list(columns) if isinstance(columns, str) else columns
    if names is not None:
        names = [str(c) for c in names]
        if not names:
            raise invalid("columns must name at least one variable")
        for name in names:
            check_outputs(name, list(result.names), "variable")
        if len(set(names)) != len(names):
            raise invalid("columns names a variable twice")
    else:
        names = list(result.names)
    total = result.n
    frame = result.samples[names]
    if limit is not None:
        frame = frame.iloc[:limit]
    text = frame.to_csv(index=False, lineterminator="\n")
    document: dict[str, Any] = {
        "folder": str(folder),
        "columns": names,
        "rows": len(frame),
        "total": total,
        "bytes": len(text.encode("utf-8")),
        "output": None,
    }
    if output is not None:
        document["output"] = _write(output, text)
        out.print(f"samples: {len(frame)} of {total} rows, {len(names)} columns")
        out.print(f"written: {document['output']}")
    else:
        out.artifact(text)
        document["csv"] = text
    return document


def convergence(
    folder: str | Path,
    *,
    name: str,
    percentile: float = 90,
    tolerance: float = 0.01,
    steps: int = 20,
    report: Report | None = None,
) -> dict[str, Any]:
    """Whether the mean and one percentile of a variable of a saved simulation have settled.

    For the ``mean`` and ``p<percentile>``: the running value at ``steps`` sample counts
    (``table``, rows of ``n`` and ``value``), the ``final`` value, ``change``, the largest
    change over the last quarter of the run relative to the final value (absolute when the
    final value is 0), and ``converged``, whether that change is at most ``tolerance``, as
    :meth:`kerteriz.Result.is_converged` decides."""
    import numpy as np

    from kerteriz import statistics as stats

    out = report or Report()
    check_int(steps, "steps", 1)
    if isinstance(percentile, bool) or not isinstance(percentile, int | float):
        raise invalid(f"percentile must be a number, got {percentile!r}")
    if not 0 < percentile < 100:
        raise invalid(f"percentile must be between 0 and 100, got {percentile!r}")
    if isinstance(tolerance, bool) or not isinstance(tolerance, int | float) or not tolerance > 0:
        raise invalid(f"tolerance must be a number above 0, got {tolerance!r}")
    result = _saved_result(folder)
    check_outputs(name, list(result.names), "variable")
    values = result.values(name)
    statistics_out = []
    for statistic in ("mean", f"p{percentile:g}"):
        with reading():
            table = stats.convergence(values, statistic, steps)
            converged = stats.is_converged(values, statistic, tolerance, steps)
        total = int(table["n"].iloc[-1])
        tail = table.loc[table["n"] >= 0.75 * total, "value"].to_numpy()
        final = float(tail[-1])
        change: float | None = None
        if np.all(np.isfinite(tail)):
            diff = np.abs(tail - final)
            change = float(np.max(diff / abs(final) if final != 0 else diff))
        statistics_out.append(
            {
                "statistic": statistic,
                "final": final,
                "change": change,
                "converged": converged,
                "table": table,
            }
        )
        out.print(
            f"{name} {statistic}: {number(final)}, change over the last quarter "
            f"{number(change)}, {'settled' if converged else 'not settled'} within "
            f"{number(tolerance)}"
        )
    return {
        "folder": str(folder),
        "name": name,
        "n": result.n,
        "tolerance": float(tolerance),
        "steps": steps,
        "statistics": statistics_out,
    }


# ---------------------------------------------------------------------------
# sensitivity, optimize
# ---------------------------------------------------------------------------


def sensitivity(
    file: str | None = None,
    *,
    output: str,
    content: str | None = None,
    base_dir: str | Path | None = None,
    kind: str = "result",
    n: int | None = None,
    seed: int | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Which inputs drive an output: rank regression on a simulation, tornado or Sobol.

    ``file`` may be a folder saved by ``simulate`` (``save``): ``result`` then uses its samples
    without simulating again, and ``tornado`` and ``sobol`` its ``model.yaml``."""
    out = report or Report()
    check_choice(kind, SENSITIVITY_KINDS, "kind")
    check_optional_int(n, "n", 1)
    check_optional_int(seed, "seed", 0)
    saved = _saved_simulation(file, content)
    if saved is not None:
        if kind == "result" and (n is not None or seed is not None):
            raise invalid("-n and --seed apply to model files, not a saved folder")
        if kind != "result" and saved.model is None:
            raise invalid(
                f"--kind {kind} needs the model, and the folder {file} holds no model.yaml"
            )
        check_outputs(output, saved.output_names)
        file_kind, obj = "model", saved.model
    else:
        allowed = ("model", "schedule", "tree") if kind == "result" else ("model",)
        file_kind, obj = load(file, allowed, content=content, base_dir=base_dir)
        check_outputs(output, output_names(file_kind, obj))
    document: dict[str, Any] = {"file": file, "output": output, "method": kind}
    if kind == "result":
        if saved is not None:
            result = saved
        else:
            result = simulate_file(file_kind, obj, n or DEFAULT_SAMPLES, "lhs", seed, "policy")
        table = result.sensitivity(output)
        document.update(
            n=result.n,
            seed=result.seed,
            r_squared=table.attrs.get("r_squared"),
            r_squared_rank=table.attrs.get("r_squared_rank"),
        )
        out.print(
            f"sensitivity of {output} from {result.n} samples, seed {result.seed}",
            f"R squared: {number(table.attrs.get('r_squared'))} (values), "
            f"{number(table.attrs.get('r_squared_rank'))} (ranks)",
            "",
        )
    elif kind == "tornado":
        if n is not None or seed is not None:
            raise invalid("--kind tornado takes no -n or --seed: it samples nothing")
        from kerteriz.sensitivity import tornado

        table = tornado(obj, output)
        out.print(f"tornado of {output}: each input alone from its P10 to its P90", "")
    else:
        from kerteriz.sensitivity import sobol

        sob = sobol(obj, output, n=n or DEFAULT_SOBOL_N, seed=seed)
        table = sob.table
        document.update(n=sob.n, seed=sob.seed, evaluations=sob.evaluations)
        out.print(
            f"Sobol indices of {output}: n {sob.n}, {sob.evaluations} evaluations, seed {sob.seed}",
            "",
        )
    out.table(table)
    document["table"] = table
    return document


def optimize(
    file: str | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
    method: str | None = None,
    seed: int | None = None,
    save: str | Path | None = None,
    frontier: str | None = None,
    points: int | None = None,
    max_evaluations: int | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Best decisions of a model, or with ``frontier`` the efficient frontier against a risk
    measure. ``max_evaluations`` caps the search (default: the library's)."""
    out = report or Report()
    check_choice(method, OPTIMIZE_METHODS, "method")
    check_optional_int(seed, "seed", 0)
    check_optional_int(points, "points", 1)
    check_optional_int(max_evaluations, "max_evaluations", 1)
    kind, model = load(file, ("model",), content=content, base_dir=base_dir)
    if not model.decision_names:
        raise invalid(f"{file if file is not None else 'content'} has no decisions to optimize")
    options: dict[str, Any] = {"seed": seed}
    if method:
        options["method"] = method
    if max_evaluations is not None:
        options["max_evaluations"] = max_evaluations
    if frontier is not None:
        if save:
            raise invalid("--save does not apply with --frontier")
        from kerteriz.optimization import frontier as efficient_frontier

        count = points or DEFAULT_POINTS
        front = efficient_frontier(model, frontier, count, **options)
        out.print(f"efficient frontier of {model.name}: risk {frontier}, {count} points", "")
        out.table(front.table)
        return {"file": file, "risk": frontier, "frontier": front.table}
    if points is not None:
        raise invalid("--points applies with --frontier only")

    from kerteriz.optimization import optimize as search

    result = search(model, **options)
    saved = str(result.save(save)) if save else None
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
    return {"file": file, "result": info, "saved": saved}


# ---------------------------------------------------------------------------
# solve, schedule, import-schedule
# ---------------------------------------------------------------------------


def solve(
    file: str | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
    set: Mapping[str, float] | None = None,
    risk_tolerance: float | None = None,
    dot: bool = False,
    information: str | None = None,
    control: str | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Roll back a decision tree or influence diagram: value, policy and rendered tree.
    ``information`` adds the value of perfect information on a chance node; ``control``, of a
    tree only, the value of choosing the outcome of a chance node."""
    out = report or Report()
    if risk_tolerance is not None and (
        isinstance(risk_tolerance, bool)
        or not isinstance(risk_tolerance, int | float)
        or not math.isfinite(risk_tolerance)
        or risk_tolerance <= 0
    ):
        raise invalid(f"risk_tolerance must be a positive number, got {risk_tolerance!r}")
    kind, obj = load(file, ("tree", "diagram"), content=content, base_dir=base_dir)
    parameters = dict(set or {})
    for name, value in parameters.items():
        check_outputs(name, list(obj.parameters), "parameter")
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise invalid(f"--set {name} needs a number, got {value!r}")
    options: dict[str, Any] = {}
    if risk_tolerance is not None:
        options = {"utility": "exponential", "risk_tolerance": risk_tolerance}
    if control is not None and kind != "tree":
        raise invalid("control applies to decision tree files, not to an influence diagram")
    if information is not None or control is not None:
        chance = (
            obj.nodes("chance")
            if kind == "diagram"
            else list(dict.fromkeys(obj.solve().nodes.query("type == 'chance'")["name"]))
        )
        for event in (information, control):
            if event is not None:
                check_outputs(event, chance, "chance node")

    if kind == "tree":
        tree = obj
        solution = tree.solve(parameters or None, **options)
        dot_text = tree.to_dot(solution) if dot else None
    else:
        solution, tree = obj.solve(parameters or None, **options)
        dot_text = obj.to_dot() if dot else None
    document: dict[str, Any] = {"file": file, "kind": kind}
    if dot_text is not None:
        out.artifact(dot_text)
        document["dot"] = dot_text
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
    if information is not None:
        if kind == "tree":
            ev = obj.value_of_information(information, parameters or None)
            value_of_information = {
                "event": ev.event,
                "value_with": ev.value_with,
                "value_without": ev.value_without,
                "difference": ev.difference,
                "outcomes": ev.outcomes,
            }
        else:
            iv = obj.value_of_information(information, parameters=parameters or None)
            value_of_information = {
                "event": iv.chance,
                "decision": iv.decision,
                "value_with": iv.value_with,
                "value_without": iv.value_without,
                "difference": iv.difference,
            }
        out.print(
            "",
            f"value of information on {information}: "
            f"{number(value_of_information['difference'])} "
            f"(value with it {number(value_of_information['value_with'])}, "
            f"without {number(value_of_information['value_without'])})",
        )
        document["information"] = value_of_information
    if control is not None:
        cv = obj.value_of_control(control, parameters or None)
        document["control"] = {
            "event": cv.event,
            "value_with": cv.value_with,
            "value_without": cv.value_without,
            "difference": cv.difference,
            "best_outcome": cv.best_outcome,
            "outcomes": cv.outcomes,
        }
        out.print(
            "",
            f"value of control of {control}: {number(cv.difference)} "
            f"(choosing {cv.best_outcome}: value {number(cv.value_with)}, "
            f"without {number(cv.value_without)})",
        )
    return document


def schedule(
    file: str | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
    simulate: bool = False,
    n: int | None = None,
    seed: int | None = None,
    save: str | Path | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Baseline critical path of a schedule and, with ``simulate``, its schedule risk."""
    out = report or Report()
    check_optional_int(n, "n", 1)
    check_optional_int(seed, "seed", 0)
    kind, plan = load(file, ("schedule",), content=content, base_dir=base_dir)
    if not simulate and (n is not None or seed is not None or save):
        raise invalid("-n, --seed and --save apply with --simulate only")
    cp = plan.critical_path()
    out.print(
        f"schedule: {plan.name}",
        f"baseline duration: {number(cp.duration)} working days"
        + (f", finish {cp.finish_date.isoformat()}" if cp.finish_date else ""),
        f"baseline cost: {number(cp.cost)}",
        f"critical path: {' -> '.join(cp.critical_tasks)}",
        "",
    )
    out.table(cp.table)
    document: dict[str, Any] = {
        "file": file,
        "name": plan.name,
        "baseline": {
            "duration": cp.duration,
            "finish_date": cp.finish_date,
            "cost": cp.cost,
            "critical_tasks": cp.critical_tasks,
            "table": cp.table,
        },
    }
    if not simulate:
        return document

    sim = plan.simulate(n or DEFAULT_SAMPLES, "lhs", seed)
    result = sim.result
    durations = {f"p{q}": float(result.percentile("duration", q)) for q in (10, 50, 80, 90)}
    finish = sim.finish_dates() if plan.start is not None else None
    saved = str(result.save(save)) if save else None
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


def import_schedule(
    file: str,
    *,
    output: str | Path | None = None,
    project: str | None = None,
    uncertainty: Sequence[float] | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Read a plan in the XML exchange format or XER; the import report and the schedule,
    written as YAML to ``output`` when given."""
    import dataclasses

    out = report or Report()
    path = existing_file(str(file))
    suffix = path.suffix.lower()
    if suffix not in (".xml", ".xer"):
        raise invalid(f"{path}: expected an .xml or .xer file, got {suffix or 'no extension'}")
    if suffix == ".xml" and project is not None:
        raise invalid("--project applies to .xer files only")
    factors = list(uncertainty) if uncertainty is not None else None
    if factors is not None and (
        len(factors) != 3
        or any(isinstance(f, bool) or not isinstance(f, int | float) for f in factors)
    ):
        raise invalid(f"--uncertainty must be 3 numbers separated by commas, got {uncertainty!r}")
    from kerteriz.schedule_import import ScheduleImportError, read_mspdi, read_xer

    with reading():
        try:
            imported = read_mspdi(path) if suffix == ".xml" else read_xer(path, project)
        except ScheduleImportError as exc:
            if not exc.projects:
                raise
            listed = ", ".join(f"{name} (id {id_})" for name, id_ in exc.projects)
            raise invalid(
                f"{path} holds {len(exc.projects)} projects; choose one with --project NAME "
                f"or --project ID: {listed}",
                "ScheduleImportError",
            ) from exc
        plan = imported.schedule
        if factors is not None:
            plan = plan.with_uncertainty(*factors)
    text = plan.to_yaml()
    import_report = imported.report
    if output:
        Path(output).write_text(text, encoding="utf-8")
        out.print(import_report.text(), "", f"written: {output}")
    else:
        out.note(import_report.text())
        out.artifact(text)
    return {
        "file": file,
        "report": dataclasses.asdict(import_report),
        "schedule": plan.to_dict(),
        "output": output,
    }


# ---------------------------------------------------------------------------
# fit, describe, forecast, predict
# ---------------------------------------------------------------------------


def fit(
    data: str,
    *,
    column: str,
    candidates: Sequence[str] | None = None,
    criterion: str = "aic",
    refit: str | None = None,
    charts: bool = False,
    report: Report | None = None,
) -> dict[str, Any]:
    """Fit distributions to a column of a data file; the ranking and the best fit. With
    ``charts``, also ``charts``: for each fitted family, the SVG of the histogram of every
    value with that family's density drawn over it (see :func:`kerteriz.charts.fit_chart`)."""
    import yaml

    from kerteriz.datastats import is_numeric
    from kerteriz.fitting import FAMILIES
    from kerteriz.fitting import fit as fit_values

    out = report or Report()
    check_choice(criterion, FIT_CRITERIA, "criterion")
    check_choice(refit, ("best", "all"), "refit")
    table = load_data(data, [column], select=True)
    series = table[column]
    if not is_numeric(series):
        raise invalid(f"column {column!r} is not numeric (dtype {series.dtype})")
    candidates = list(candidates) if candidates is not None else None
    unknown = [c for c in candidates or () if c not in FAMILIES]
    if unknown:
        raise invalid(
            f"unknown candidate(s) {', '.join(unknown)}; known families: {', '.join(FAMILIES)}"
        )
    values = series.dropna()
    result = fit_values(values.to_numpy(dtype=float), candidates, criterion, refit=refit)
    best = result.best.to_dict()
    paste = yaml.safe_dump({column: best}, default_flow_style=None, sort_keys=False, width=math.inf)
    out.print(
        f"fit of {column}: {len(values)} values"
        + (f", {len(series) - len(values)} missing dropped" if len(values) < len(series) else "")
        + f", ranked by {criterion}",
        "",
    )
    if result.subsample is not None:
        sub = result.subsample
        again = (
            f"{sub['refitted'][0]} fitted again to all values"
            if sub["refitted"]
            else "parameters from the subsample"
        )
        out.print(
            f"fitted and ranked on a random subsample of {sub['size']} values (seed "
            f"{sub['seed']}); {again}; {result.best_name} on all values: statistic "
            f"{number(sub['statistic_all'])}, p value {number(sub['p_value_all'])}",
            "",
        )
    columns = [
        "rank", "k", "log_likelihood", "aic", "bic", "ks", "test", "p_value", "p_value_all",
        "skipped", "subsample",
    ]  # fmt: skip
    out.table(result.table[[c for c in columns if c in result.table.columns]])
    out.print("", f"best: {result.best_name}; as a model input:", paste.rstrip("\n"))
    doc = {
        "data": data,
        "column": column,
        "n": len(values),
        "dropped": len(series) - len(values),
        "criterion": criterion,
        "table": result.table,
        "best_name": result.best_name,
        "best": best,
    }
    if result.subsample is not None:
        doc["subsample"] = result.subsample
    if charts:
        from kerteriz.charts import fit_chart

        x = values.to_numpy(dtype=float)
        fitted = result.table[result.table["skipped"].isna()].index
        doc["charts"] = {
            str(family): fit_chart(
                x,
                {str(family): result.distribution(str(family))},
                name=column,
                title=f"{family} fitted to {column}",
            ).svg
            for family in fitted
        }
    return doc


def describe(
    data: str, *, columns: Sequence[str] | None = None, report: Report | None = None
) -> dict[str, Any]:
    """Describe the columns of a data file."""
    from kerteriz.datastats import describe as describe_table

    out = report or Report()
    columns = list(columns) if columns is not None else None
    table = load_data(data, columns or [], select=columns is not None)
    d = describe_table(table, columns)
    out.print(d.text())
    return {"data": data, "numeric": d.numeric, "categorical": d.categorical}


def inspect_table(data: str, *, limit: int = 20, report: Report | None = None) -> dict[str, Any]:
    """A look at a data file: its columns with a plain type and a missing count each, the row
    count and the first ``limit`` rows (see :func:`kerteriz.data.inspect_table`)."""
    from kerteriz.data import inspect_table as inspect

    out = report or Report()
    check_int(limit, "limit", 0)
    existing_file(data)
    with reading():
        found = inspect(data, limit)
    head = found.head
    out.print(
        f"{data}: {found.rows:,} rows, {len(found.columns)} columns "
        f"({found.format}, {found.bytes:,} bytes, {found.seconds:.2f} s)"
    )
    for column in found.columns:
        out.print(f"  {column['name']}: {column['type']}, {column['missing']:,} missing")
    return {
        "data": data,
        "format": found.format,
        "bytes": found.bytes,
        "rows": found.rows,
        "columns": found.columns,
        "head": {
            "columns": [str(c) for c in head.columns],
            "rows": [list(row) for row in head.itertuples(index=False, name=None)],
        },
        "seconds": found.seconds,
        "source": found.source,
    }


def column_chart(
    data: str,
    *,
    column: str,
    bins: int = 40,
    top: int = 15,
    title: str | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """The chart of one column of a data file, reading only that column: a histogram for a
    numeric column, else the bars of its most frequent values."""
    from kerteriz.charts import column_chart as draw

    out = report or Report()
    check_int(bins, "bins", 1)
    check_int(top, "top", 1)
    table = load_data(data, [column], select=True)
    series = table[column]
    if int(series.notna().sum()) == 0:
        raise invalid(f"column {column!r} has no values to chart", "NoValues")
    with reading():
        made = draw(series, column, bins=bins, top=top, title=title)
    out.artifact(made.svg)
    return {
        "data": data,
        "column": column,
        "kind": made.kind,
        "title": made.title,
        "bytes": len(made.svg.encode("utf-8")),
        "table": made.data,
        "svg": made.svg,
    }


def forecast(
    data: str,
    *,
    value: str,
    time: str | None = None,
    horizon: int | None = None,
    method: str | None = None,
    seed: int | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Forecast a time series: summary, forecast table and holdout accuracy."""
    out = report or Report()
    check_optional_int(horizon, "horizon", 1)
    check_choice(method, FORECAST_METHODS, "method")
    check_optional_int(seed, "seed", 0)
    table = load_data(data, [value, time], select=True)
    from kerteriz.forecasting import forecast as forecast_series

    options: dict[str, Any] = {"time": time, "seed": seed}
    if horizon is not None:
        options["horizon"] = horizon
    if method is not None:
        options["method"] = method
    f = forecast_series(table, value, **options)
    out.print(f.text(), "")
    out.table(f.table, "forecast:")
    out.print("")
    out.table(f.accuracy, "accuracy on the holdout:")
    return {
        "data": data,
        "value": value,
        "chosen": f.chosen,
        "seed": f.seed,
        "text": f.text(),
        "table": f.table,
        "accuracy": f.accuracy,
    }


def predict(
    data: str,
    *,
    target: str,
    features: Sequence[str] | None = None,
    seed: int | None = None,
    save: str | Path | None = None,
    report: Report | None = None,
) -> dict[str, Any]:
    """Train a predictor of one column from the others: summary, comparison and test."""
    out = report or Report()
    check_optional_int(seed, "seed", 0)
    features = list(features) if features is not None else None
    table = load_data(data, [target, *(features or [])], select=features is not None)
    from kerteriz.prediction import train

    p = train(table, target, features, seed=seed)
    saved = str(p.save(save)) if save else None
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
        "data": data,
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


# ---------------------------------------------------------------------------
# report, chart
# ---------------------------------------------------------------------------

CHART_KINDS: dict[str, tuple[str, ...]] = {
    "simulation": (
        "histogram",
        "cumulative",
        "overlay",
        "convergence",
        "tornado",
        "contribution",
        "spider",
        "scatter",
    ),
    "optimization": ("history",),
    "predictor": ("comparison",),
    "tree": ("tree", "risk_profile"),
    "diagram": ("diagram", "tree", "risk_profile"),
    "schedule": ("plan", "bars", "criticality", "finish"),
}


def _analysis(
    source: str | None,
    content: str | None,
    base_dir: str | Path | None,
    n: int | None,
    seed: int | None,
    method: str,
    plan: bool = False,
) -> tuple[str, Any, str | None, str | None]:
    """What a report or chart is made of: ``(kind, object, file, text)``. A folder gives
    its saved result (a path for :func:`kerteriz.report.build_report`); a model or schedule
    file is simulated, a tree or diagram file is solved by the report itself. With
    ``plan``, a schedule file is not simulated: the object is the :class:`Schedule`."""
    check_optional_int(n, "n", 1)
    check_optional_int(seed, "seed", 0)
    check_choice(method, SIMULATION_METHODS, "method")
    if source is not None and content is None and Path(source).is_dir():
        if n is not None or seed is not None:
            raise invalid("-n and --seed apply to model and schedule files, not a saved folder")
        folder = Path(source)
        if (folder / "samples.parquet").is_file():
            return "simulation", folder, str(folder), None
        if (folder / "run.json").is_file():
            return "optimization", folder, str(folder), None
        if (folder / "info.json").is_file():
            return "predictor", folder, str(folder), None
        raise invalid(
            f"{folder} holds no saved result (samples.parquet, run.json or info.json)",
            "UnknownFolder",
        )
    kind, obj = load(source, content=content, base_dir=base_dir)
    text = content if content is not None else Path(source).read_text(encoding="utf-8")  # type: ignore[arg-type]
    if kind in ("tree", "diagram"):
        if n is not None or seed is not None:
            raise invalid("-n and --seed apply to model and schedule files; a tree is solved")
        return kind, obj, source, text
    if kind == "schedule":
        if plan:
            if n is not None or seed is not None:
                raise invalid("-n and --seed do not apply to a plan chart; it is not simulated")
            return kind, obj, source, text
        return kind, obj.simulate(n or DEFAULT_SAMPLES, method, seed), source, text
    from kerteriz.simulation import simulate as run

    return "simulation", run(obj, n or DEFAULT_SAMPLES, method, seed), source, text


def _write(output: str | Path, text: str) -> str:
    path = Path(output)
    if path.is_dir():
        raise invalid(f"{output} is a folder; give a file name")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return str(path)


def report(
    source: str | None = None,
    *,
    content: str | None = None,
    base_dir: str | Path | None = None,
    output: str | Path | None = None,
    title: str | None = None,
    n: int | None = None,
    seed: int | None = None,
    method: str = "lhs",
    report: Report | None = None,
) -> dict[str, Any]:
    """A self contained HTML report of a saved result folder, or of a model, tree, diagram
    or schedule file (run first: models and schedules simulated with ``n``, ``method`` and
    ``seed``, trees and diagrams solved). Written to ``output``, else returned as text."""
    from kerteriz.report import chart_count
    from kerteriz.report import content as report_content

    out = report or Report()
    kind, obj, file, text = _analysis(source, content, base_dir, n, seed, method)
    with reading():
        document_report = report_content(obj, file=file, text=text)
    if title is not None:
        document_report.title = str(title)
    html = document_report.html()
    charts = chart_count(html)
    document: dict[str, Any] = {
        "source": source if source is not None else "content",
        "kind": document_report.kind,
        "title": document_report.title,
        "charts": charts,
        "bytes": len(html.encode("utf-8")),
        "output": None,
    }
    if output is not None:
        document["output"] = _write(output, html)
        out.print(
            f"report: {document_report.title} ({document_report.kind}, {charts} charts, "
            f"{document['bytes']:,} bytes)",
            f"written: {document['output']}",
        )
    else:
        out.artifact(html)
        document["html"] = html
    return document


def chart(
    source: str | None = None,
    *,
    kind: str,
    name: str | None = None,
    content: str | None = None,
    base_dir: str | Path | None = None,
    output: str | Path | None = None,
    title: str | None = None,
    n: int | None = None,
    seed: int | None = None,
    method: str = "lhs",
    target: float | None = None,
    statistic: str | None = None,
    one_at_a_time: bool = False,
    report: Report | None = None,
) -> dict[str, Any]:
    """One chart of a saved result folder, or of a model, tree, diagram or schedule file (run
    as for :func:`report`), as SVG text: written to ``output``, else returned. ``name`` is
    the variable of a simulation chart (``x,y`` for a scatter).

    Options of the simulation charts: ``target``, a value marked on a histogram or a
    cumulative curve with the probability on each side (also given as ``target`` with
    ``value``, ``below`` and ``above``); ``statistic``, the running statistic of a
    convergence chart (``mean``, ``std`` or a percentile such as ``p90``) or the statistic of
    a tornado from the samples; ``one_at_a_time``, a tornado of the model, each input alone
    from its P10 to its P90, in place of the tornado from the samples (needs the model, as a
    spider chart does). A scatter chart also gives ``correlation``, the achieved rank
    correlation of the two variables."""
    out = report or Report()
    if target is not None and (
        isinstance(target, bool) or not isinstance(target, int | float) or not math.isfinite(target)
    ):
        raise invalid(f"target must be a finite number, got {target!r}")
    options: dict[str, Any] = {}
    if target is not None:
        if kind not in ("histogram", "cumulative"):
            raise invalid("target applies to histogram and cumulative charts")
        options["target"] = float(target)
    if statistic is not None:
        if kind not in ("convergence", "tornado") or one_at_a_time:
            raise invalid("statistic applies to convergence charts and tornados of the samples")
        options["statistic"] = str(statistic)
    if one_at_a_time:
        if kind != "tornado":
            raise invalid("one_at_a_time applies to tornado charts")
        options["method"] = "one_at_a_time"
    what, obj, _, _ = _analysis(source, content, base_dir, n, seed, method, plan=kind == "plan")
    kinds = CHART_KINDS[what]
    if what == "schedule":
        kinds = kinds + CHART_KINDS["simulation"]
    if kind not in kinds:
        raise invalid(f"a {what} has the chart kinds {', '.join(kinds)}; got {kind!r}")
    if options and what not in ("simulation", "schedule"):
        raise invalid(f"target, statistic and one_at_a_time apply to simulations, not a {what}")
    with reading():
        made = _make_chart(what, obj, kind, name, title, options)
    document: dict[str, Any] = {
        "source": source if source is not None else "content",
        "kind": kind,
        "title": made.title,
        "bytes": len(made.svg.encode("utf-8")),
        "data": made.data,
        "output": None,
    }
    if kind == "scatter" and "correlation" in made.data.attrs:
        document["correlation"] = made.data.attrs["correlation"]
    if target is not None:
        attrs = made.data.attrs
        document["target"] = {
            "value": attrs["target"],
            "below": attrs["below"],
            "above": attrs["above"],
        }
    if output is not None:
        document["output"] = _write(output, made.svg)
        out.print(f"chart: {made.title} ({kind}, {document['bytes']:,} bytes)")
        out.print(f"written: {document['output']}")
    else:
        out.artifact(made.svg)
        document["svg"] = made.svg
    return document


def _make_chart(
    what: str,
    obj: Any,
    kind: str,
    name: str | None,
    title: str | None,
    extra: Mapping[str, Any] | None = None,
) -> Any:
    if name is not None and what not in ("simulation", "schedule"):
        raise invalid(f"--name applies to simulation charts, not to a {what}")
    if what == "simulation" and isinstance(obj, Path):
        from kerteriz.simulation import Result

        obj = Result.load(obj)
    if what == "optimization":
        from kerteriz.charts import history_chart

        info = json.loads((obj / "run.json").read_text(encoding="utf-8"))["run"]
        import pandas as pd

        objective = info["objective"]
        label = objective.get("label") or objective.get("output") or "objective"
        return history_chart(pd.DataFrame(info["history"]), objective=label, title=title)
    if what == "predictor":
        import pandas as pd

        from kerteriz.charts import comparison_chart

        info = json.loads((obj / "info.json").read_text(encoding="utf-8"))
        cv = info.get("cross_validation") or {}
        table = pd.DataFrame(
            {"cv_mean": [float(v) for v in cv.values()]}, index=[str(k) for k in cv]
        )
        metric = "log loss" if info.get("kind") == "classification" else "root mean squared error"
        return comparison_chart(table, metric=metric, chosen=str(info.get("chosen")), title=title)
    if what == "tree":
        return obj.chart(kind, title=title)
    if what == "diagram":
        return obj.chart(kind, title=title)
    if what == "schedule" and kind == "plan":
        return obj.chart(title=title)
    if what == "schedule" and kind in CHART_KINDS["schedule"]:
        return obj.chart(kind, title=title)
    result = obj.result if what == "schedule" else obj
    options: dict[str, Any] = {"title": title, **(extra or {})}
    if kind == "scatter":
        names = name_list(name) or []
        if len(names) != 2:
            raise invalid("a scatter chart needs --name X,Y: two variables")
        name, options["y"] = names
    elif kind == "overlay":
        names = name_list(name) or []
        if len(names) < 2:
            raise invalid("an overlay chart needs --name A,B,...: two or more variables")
        name, options["compare"] = names[0], names[1:]
    if name is not None and kind != "scatter" and kind != "overlay":
        check_outputs(name, list(result.names), "variable")
    if name is None and what == "schedule":
        name = "duration"
    return result.chart(name, kind, **options)


# ---------------------------------------------------------------------------
# Running a command
# ---------------------------------------------------------------------------

COMMANDS: dict[str, Callable[..., dict[str, Any]]] = {
    "validate": validate,
    "schema": schema,
    "simulate": simulate,
    "show": show,
    "sensitivity": sensitivity,
    "optimize": optimize,
    "solve": solve,
    "schedule": schedule,
    "import-schedule": import_schedule,
    "fit": fit,
    "describe": describe,
    "forecast": forecast,
    "predict": predict,
    "report": report,
    "chart": chart,
    # for the web app's form; not on the command line or the MCP server
    "model_to_document": model_to_document,
    "model_from_document": model_from_document,
    "distribution_catalog": distribution_catalog,
    "preview_distribution": preview_distribution,
    "estimate_input": estimate_input,
    # for the web app's results screen; not on the command line or the MCP server
    "export_samples": export_samples,
    "convergence": convergence,
    # for the web app's data tab; not on the command line or the MCP server
    "inspect_table": inspect_table,
    "column_chart": column_chart,
}


def execute(
    name: str, /, *args: Any, report: Report | None = None, **kwargs: Any
) -> dict[str, Any]:
    """Run command ``name`` and return its full JSON document: ``command``, the command's
    fields and ``warnings`` (the messages of the Python warnings the run raised)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        document = COMMANDS[name](*args, report=report, **kwargs)
    messages = list(dict.fromkeys(str(w.message).splitlines()[0] for w in caught))
    return {"command": name, **document, "warnings": messages}
