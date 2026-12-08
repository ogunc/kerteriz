"""The MCP server: tools, resources, prompts, the root rule and the limits.

Most tests talk to the server in process through the SDK's own client (``Client(server)``);
one starts ``kerteriz mcp`` as a child process over stdio and stops it before it ends.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from platforms import needs_symlinks, skip_module_in_browser

skip_module_in_browser()

import anyio  # noqa: E402

pytest.importorskip("mcp")

from mcp import Client  # noqa: E402

from kerteriz import commands as cmd  # noqa: E402
from kerteriz.cli import main  # noqa: E402
from kerteriz.mcp_server import (  # noqa: E402
    DESCRIPTIONS,
    MAX_FILE_BYTES,
    create_server,
    data_folder,
)

REPO = Path(__file__).resolve().parent.parent
TOOLS = {
    "validate",
    "schema",
    "simulate",
    "show",
    "sensitivity",
    "optimize",
    "solve",
    "schedule",
    "import_schedule",
    "fit",
    "describe",
    "forecast",
    "predict",
    "report",
    "chart",
    "write_file",
    "read_file",
    "list_files",
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A root folder holding a copy of the examples and of the plan files of tests/data."""
    folder = tmp_path / "root"
    shutil.copytree(REPO / "examples", folder / "examples")
    shutil.copytree(REPO / "tests" / "data", folder / "plans")
    return folder


def session(server: Any, work: Any) -> Any:
    """Run ``await work(client)`` against ``server`` in process and return its result."""
    result: list[Any] = []

    async def go() -> None:
        async with Client(server) as client:
            result.append(await work(client))

    anyio.run(go)
    return result[0]


def call(server: Any, name: str, arguments: dict[str, Any]) -> Any:
    return session(server, lambda client: client.call_tool(name, arguments))


def ok(result: Any) -> dict[str, Any]:
    assert not result.is_error, result.content[0].text
    assert result.content[0].type == "text" and result.content[0].text
    return result.structured_content


def error(result: Any) -> dict[str, str]:
    assert result.is_error
    document = result.structured_content
    assert json.loads(result.content[0].text) == document
    return document["error"]


def same(document: dict[str, Any], expected: dict[str, Any]) -> None:
    """``document`` equals ``expected`` (a command layer document) once turned into JSON."""

    def plain(value: Any) -> Any:
        return untimed(json.loads(json.dumps(cmd.to_jsonable(value))))

    assert plain(document) == plain(expected)


TIMINGS = {"runtime_seconds", "fit_seconds", "timestamp"}


def untimed(value: Any) -> Any:
    """``value`` without the run times and time stamps, which differ from run to run."""
    if isinstance(value, dict):
        return {k: untimed(v) for k, v in value.items() if k not in TIMINGS}
    if isinstance(value, list):
        return [untimed(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# What the server offers
# ---------------------------------------------------------------------------


def test_lists_tools_resources_and_prompts(root):
    server = create_server(root)

    async def work(client):
        return (
            await client.list_tools(),
            await client.list_resources(),
            await client.list_prompts(),
        )

    tools, resources, prompts = session(server, work)
    assert {t.name for t in tools.tools} == TOOLS == set(DESCRIPTIONS)
    for tool in tools.tools:
        assert tool.description and len(tool.description) > 40, tool.name
        assert tool.input_schema["type"] == "object", tool.name
        for name, field in tool.input_schema.get("properties", {}).items():
            assert field.get("description"), (tool.name, name)

    uris = {str(r.uri) for r in resources.resources}
    assert {f"kerteriz://schema/{k}" for k in cmd.KINDS} <= uris
    pages = {p.stem for p in (REPO / "docs").glob("*.md")}
    assert {f"kerteriz://docs/{p}" for p in pages} <= uris
    files = {
        p.relative_to(REPO / "examples").as_posix()
        for p in (REPO / "examples").rglob("*")
        if p.is_file()
    }
    assert {f"kerteriz://examples/{f}" for f in files} <= uris
    assert all(r.description for r in resources.resources)

    by_name = {p.name: p for p in prompts.prompts}
    assert set(by_name) == {"build_risk_model", "review_model"}
    assert [a.name for a in by_name["build_risk_model"].arguments] == ["description"]
    assert [a.name for a in by_name["review_model"].arguments] == ["path"]
    assert all(p.description for p in prompts.prompts)


def test_resources_read(root):
    server = create_server(root)

    async def work(client):
        return {
            uri: (await client.read_resource(uri)).contents[0].text
            for uri in (
                "kerteriz://schema/model",
                "kerteriz://schema/schedule",
                "kerteriz://docs/cli",
                "kerteriz://examples/project_cost/model.yaml",
                "kerteriz://examples/project_cost/data/history.csv",
            )
        }

    texts = session(server, work)
    assert json.loads(texts["kerteriz://schema/model"]) == cmd.schema("model")["schema"]
    assert json.loads(texts["kerteriz://schema/schedule"]) == cmd.schema("schedule")["schema"]
    assert texts["kerteriz://docs/cli"] == (REPO / "docs" / "cli.md").read_text(encoding="utf-8")
    model = (REPO / "examples" / "project_cost" / "model.yaml").read_text(encoding="utf-8")
    assert texts["kerteriz://examples/project_cost/model.yaml"] == model
    assert texts["kerteriz://examples/project_cost/data/history.csv"].startswith(
        "project,delay_days"
    )


def test_prompts_render(root):
    server = create_server(root)

    async def work(client):
        build = await client.get_prompt("build_risk_model", {"description": "a roof repair"})
        review = await client.get_prompt("review_model", {"path": "examples/x/model.yaml"})
        return build.messages[0].content.text, review.messages[0].content.text

    build, review = session(server, work)
    assert "a roof repair" in build
    for step in ("kerteriz://schema/model", "write_file", "validate", "simulate", "seed"):
        assert step in build
    assert "examples/x/model.yaml" in review
    for check in ("unbounded", "correlation", "samples", "seed"):
        assert check in review


# ---------------------------------------------------------------------------
# Every tool on the repository examples, equal to the command layer
# ---------------------------------------------------------------------------

YAML_CASES = [
    ("validate", "examples/project_cost/model.yaml", {}),
    ("validate", "examples/drill_or_not/tree.yaml", {}),
    ("validate", "examples/drill_or_not/diagram.yaml", {}),
    ("validate", "examples/small_build/schedule.yaml", {}),
    ("simulate", "examples/project_cost/model.yaml", {"n": 2000, "seed": 1}),
    (
        "simulate",
        "examples/order_quantity/model.yaml",
        {"n": 1000, "seed": 2, "method": "mc", "percentiles": [5, 95]},
    ),
    ("simulate", "examples/drill_or_not/tree.yaml", {"n": 1000, "seed": 3, "mode": "policy"}),
    ("simulate", "examples/small_build/schedule.yaml", {"n": 500, "seed": 4}),
    ("sensitivity", "examples/project_cost/model.yaml", {"output": "total", "n": 1000, "seed": 5}),
    ("sensitivity", "examples/project_cost/model.yaml", {"output": "total", "kind": "tornado"}),
    (
        "sensitivity",
        "examples/order_quantity/model.yaml",
        {"output": "profit", "kind": "sobol", "n": 64, "seed": 6},
    ),
    ("optimize", "examples/production_mix/model.yaml", {"seed": 7, "max_evaluations": 300}),
    ("solve", "examples/drill_or_not/tree.yaml", {"information": "Test result"}),
    ("solve", "examples/drill_or_not/tree.yaml", {"control": "Oil"}),
    ("solve", "examples/drill_or_not/diagram.yaml", {"risk_tolerance": 500.0}),
    ("solve", "examples/drill_or_not/tree.yaml", {"dot": True}),
    ("schedule", "examples/small_build/schedule.yaml", {}),
    ("schedule", "examples/small_build/schedule.yaml", {"simulate": True, "n": 300, "seed": 8}),
]


def _content(root: Path, path: str) -> str:
    """The file's text with its data paths made relative to the root, as content expects."""
    text = (root / path).read_text(encoding="utf-8")
    return text.replace("path: data/", f"path: {Path(path).parent.as_posix()}/data/")


@pytest.mark.parametrize(("tool", "path", "options"), YAML_CASES)
def test_yaml_tools_by_path_and_content(root, tool, path, options):
    if options.get("kind") == "sobol":
        pytest.importorskip("SALib")
    if tool == "solve" and options.get("information"):
        # the chance node to value must exist in this tree
        tree = (root / path).read_text(encoding="utf-8")
        if "Test result" not in tree:
            options = {}
    server = create_server(root)
    by_path = ok(call(server, tool, {"path": path, **options}))
    same(by_path, cmd.execute(tool, str((root / path).resolve()), **options))

    content = _content(root, path)
    by_content = ok(call(server, tool, {"content": content, **options}))
    same(by_content, cmd.execute(tool, content=content, base_dir=root.resolve(), **options))
    assert by_content["file"] is None


DATA_CASES = [
    ("fit", {"data": "examples/project_cost/data/history.csv", "column": "delay_days"}),
    (
        "fit",
        {
            "data": "examples/site_productivity/data.csv",
            "column": "output_m2",
            "candidates": ["normal", "gamma"],
            "criterion": "bic",
        },
    ),
    ("describe", {"data": "examples/site_productivity/data.csv"}),
    ("describe", {"data": "examples/site_productivity/data.csv", "columns": ["shift"]}),
    ("forecast", {"data": "examples/monthly_demand/data.csv", "value": "demand", "seed": 1}),
    (
        "forecast",
        {
            "data": "examples/monthly_demand/data.csv",
            "value": "demand",
            "time": "month",
            "horizon": 6,
            "method": "naive",
            "seed": 1,
        },
    ),
    ("predict", {"data": "examples/site_productivity/data.csv", "target": "output_m2", "seed": 1}),
    ("import_schedule", {"path": "plans/plan.xml"}),
    ("import_schedule", {"path": "plans/plan.xer", "uncertainty": [0.9, 1, 1.3]}),
]


@pytest.mark.parametrize(("tool", "arguments"), DATA_CASES)
def test_data_tools(root, tool, arguments):
    if tool == "forecast":
        pytest.importorskip("statsmodels")
    if tool == "predict":
        pytest.importorskip("sklearn")
    server = create_server(root)
    document = ok(call(server, tool, arguments))
    expected = dict(arguments)
    if tool == "import_schedule":
        expected["file"] = str((root / expected.pop("path")).resolve())
    else:
        expected["data"] = str((root / expected["data"]).resolve())
    command = "import-schedule" if tool == "import_schedule" else tool
    same(document, cmd.execute(command, **expected))


def test_schema_tool(root):
    server = create_server(root)
    for kind in cmd.KINDS:
        result = call(server, "schema", {"kind": kind})
        same(ok(result), cmd.execute("schema", kind))
        assert json.loads(result.content[0].text) == cmd.schema(kind)["schema"]


def test_saving_tools_write_inside_the_root_and_show_reads_them(root):
    server = create_server(root)
    model = "examples/project_cost/model.yaml"
    sim = ok(call(server, "simulate", {"path": model, "n": 500, "seed": 1, "save": "out/sim"}))
    assert Path(sim["saved"]) == (root / "out" / "sim").resolve()
    shown = ok(call(server, "show", {"folder": "out/sim"}))
    same(shown, cmd.execute("show", str((root / "out" / "sim").resolve())))
    assert shown["type"] == "simulation" and shown["run"]["seed"] == 1

    opt = ok(
        call(
            server,
            "optimize",
            {
                "path": "examples/production_mix/model.yaml",
                "seed": 1,
                "max_evaluations": 200,
                "save": "out/opt",
            },
        )
    )
    assert opt["saved"]
    assert ok(call(server, "show", {"folder": "out/opt"}))["type"] == "optimization"

    sched = "examples/small_build/schedule.yaml"
    args = {"path": sched, "simulate": True, "n": 200, "seed": 2, "save": "out/sched"}
    assert ok(call(server, "schedule", args))["simulation"]["saved"]

    written = ok(call(server, "import_schedule", {"path": "plans/plan.xml", "output": "plan.yaml"}))
    assert Path(written["output"]) == (root / "plan.yaml").resolve()
    assert ok(call(server, "validate", {"path": "plan.yaml"}))["kind"] == "schedule"


def test_text_part_is_the_cli_report(root, capsys):
    server = create_server(root)
    path = "examples/project_cost/model.yaml"
    result = call(server, "simulate", {"path": path, "n": 500, "seed": 1})
    capsys.readouterr()
    assert main(["simulate", str((root / path).resolve()), "-n", "500", "--seed", "1"]) == 0
    assert result.content[0].text == capsys.readouterr().out.rstrip("\n")


# ---------------------------------------------------------------------------
# An agent's session from start to end
# ---------------------------------------------------------------------------

MODEL = """\
name: roof_repair
inputs:
  area: {type: pert, low: 80, mode: 100, high: 140}
  rate: {type: triangular, low: 40, mode: 45, high: 60}
outputs:
  cost: area * rate
"""


def test_agent_flow(root):
    server = create_server(root)

    async def work(client):
        schema = await client.read_resource("kerteriz://schema/model")
        assert "inputs" in json.loads(schema.contents[0].text)["properties"]
        written = await client.call_tool("write_file", {"path": "work/roof.yaml", "content": MODEL})
        valid = await client.call_tool("validate", {"path": "work/roof.yaml"})
        simulated = await client.call_tool(
            "simulate",
            {
                "path": "work/roof.yaml",
                "n": 2000,
                "seed": 42,
                "probability": ["cost > 6000"],
                "save": "work/roof_run",
            },
        )
        shown = await client.call_tool("show", {"folder": "work/roof_run"})
        listed = await client.call_tool("list_files", {"pattern": "work/**/*.yaml"})
        return written, valid, simulated, shown, listed

    written, valid, simulated, shown, listed = session(server, work)
    assert ok(written) == {
        "command": "write_file",
        "path": "work/roof.yaml",
        "bytes": len(MODEL),
        "warnings": [],
    }
    assert ok(valid)["counts"]["inputs"] == 2
    run = ok(simulated)
    assert run["run"]["seed"] == 42 and run["run"]["n"] == 2000
    assert 0 < run["probabilities"]["cost > 6000"] < 1
    view = ok(shown)
    assert view["type"] == "simulation" and view["run"]["seed"] == 42
    assert view["summary"] == run["summary"]
    assert "work/roof.yaml" in [f["path"] for f in ok(listed)["files"]]


# ---------------------------------------------------------------------------
# The root rule
# ---------------------------------------------------------------------------


@pytest.fixture
def outside(tmp_path: Path) -> Path:
    """A folder next to the root with a model, a data file and a text file."""
    folder = tmp_path / "outside"
    folder.mkdir()
    (folder / "secret.md").write_text("secret\n", encoding="utf-8")
    (folder / "history.csv").write_text("delay_days\n1\n2\n3\n4\n5\n", encoding="utf-8")
    shutil.copy(REPO / "examples" / "order_quantity" / "model.yaml", folder / "model.yaml")
    return folder


def _outside_paths(root: Path, outside: Path, name: str) -> list[str]:
    (root / "link").symlink_to(outside, target_is_directory=True)
    (root / f"link_{name}").symlink_to(outside / name)
    return [str(outside / name), f"../outside/{name}", f"link/{name}", f"link_{name}"]


@needs_symlinks
def test_reading_outside_the_root_is_refused(root, outside):
    server = create_server(root)
    for path in _outside_paths(root, outside, "secret.md"):
        assert error(call(server, "read_file", {"path": path}))["type"] == "PathOutsideRoot"
    for path in [str(outside / "model.yaml"), "../outside/model.yaml", "link/model.yaml"]:
        for tool in ("validate", "simulate"):
            assert error(call(server, tool, {"path": path}))["type"] == "PathOutsideRoot"
    for data in [str(outside / "history.csv"), "../outside/history.csv", "link/history.csv"]:
        found = error(call(server, "describe", {"data": data}))
        assert found["type"] == "PathOutsideRoot" and "outside the root" in found["message"]
    assert error(call(server, "show", {"folder": "link"}))["type"] == "PathOutsideRoot"
    assert error(call(server, "list_files", {"pattern": "../*"}))["type"] == "PathOutsideRoot"
    listed = ok(call(server, "list_files", {"pattern": "**/*.md"}))
    assert all("secret" not in f["path"] for f in listed["files"])


@needs_symlinks
def test_writing_outside_the_root_is_refused(root, outside):
    server = create_server(root)
    for path in _outside_paths(root, outside, "secret.md"):
        refused = error(call(server, "write_file", {"path": path, "content": "changed\n"}))
        assert refused["type"] == "PathOutsideRoot"
    new = [str(outside / "new.md"), "../outside/new.md", "link/new.md", "../new.md"]
    for path in new:
        refused = error(call(server, "write_file", {"path": path, "content": "x\n"}))
        assert refused["type"] == "PathOutsideRoot"
    assert (outside / "secret.md").read_text(encoding="utf-8") == "secret\n"
    assert not (outside / "new.md").exists() and not (root.parent / "new.md").exists()

    model = "examples/project_cost/model.yaml"
    for save in [str(outside / "run"), "../outside/run", "link/run"]:
        refused = error(call(server, "simulate", {"path": model, "n": 100, "save": save}))
        assert refused["type"] == "PathOutsideRoot"
        refused = error(
            call(server, "import_schedule", {"path": "plans/plan.xml", "output": f"{save}.yaml"})
        )
        assert refused["type"] == "PathOutsideRoot"
    assert sorted(p.name for p in outside.iterdir()) == ["history.csv", "model.yaml", "secret.md"]


@needs_symlinks
def test_model_data_outside_the_root_is_refused(root, outside):
    server = create_server(root)
    model = (root / "examples" / "project_cost" / "model.yaml").read_text(encoding="utf-8")
    (root / "link").symlink_to(outside, target_is_directory=True)
    for data in [str(outside / "history.csv"), "../outside/history.csv", "link/history.csv"]:
        content = model.replace("path: data/history.csv", f"path: {data}")
        refused = error(call(server, "validate", {"content": content}))
        assert (
            refused["type"] == "PathOutsideRoot" and "data source 'history'" in refused["message"]
        )
    # the same in a file: data paths are relative to the file's folder
    escaping = model.replace("path: data/history.csv", "path: ../../../outside/history.csv")
    (root / "examples" / "project_cost" / "escape.yaml").write_text(escaping, encoding="utf-8")
    refused = error(call(server, "simulate", {"path": "examples/project_cost/escape.yaml"}))
    assert refused["type"] == "PathOutsideRoot"


def test_saved_result_pointing_outside_the_root_is_refused(root, outside):
    server = create_server(root)
    model = "examples/project_cost/model.yaml"
    ok(call(server, "simulate", {"path": model, "n": 100, "seed": 1, "save": "run"}))
    run_file = root / "run" / "run.json"
    run = json.loads(run_file.read_text(encoding="utf-8"))
    run["model_file"] = str(outside / "model.yaml")
    ok(call(server, "write_file", {"path": "run/run.json", "content": json.dumps(run)}))
    assert error(call(server, "show", {"folder": "run"}))["type"] == "PathOutsideRoot"


def test_file_types_and_sizes(root):
    server = create_server(root)
    for path in ("tool.py", "model.parquet", "predictor.joblib", "noext", "x.pkl"):
        refused = error(call(server, "write_file", {"path": path, "content": "x"}))
        assert refused["type"] == "FileTypeNotAllowed", path
        assert ".yaml" in refused["message"]
    (root / "data.parquet").write_bytes(b"PAR1")
    assert error(call(server, "read_file", {"path": "data.parquet"}))["type"] == (
        "FileTypeNotAllowed"
    )

    big = "x" * (MAX_FILE_BYTES + 1)
    refused = error(call(server, "write_file", {"path": "big.md", "content": big}))
    assert refused["type"] == "LimitExceeded" and str(MAX_FILE_BYTES) in refused["message"]
    assert not (root / "big.md").exists()
    (root / "big.md").write_text(big, encoding="utf-8")
    refused = error(call(server, "read_file", {"path": "big.md"}))
    assert refused["type"] == "LimitExceeded"

    fine = ok(call(server, "write_file", {"path": "notes/a.md", "content": "# notes\n"}))
    assert fine["path"] == "notes/a.md"
    assert ok(call(server, "read_file", {"path": "notes/a.md"}))["content"] == "# notes\n"
    assert error(call(server, "read_file", {"path": "missing.md"}))["type"] == ("FileNotFoundError")


# ---------------------------------------------------------------------------
# Limits, errors, pickles
# ---------------------------------------------------------------------------


def test_limits(root):
    server = create_server(root, max_samples=1000, max_evaluations=500)
    model = "examples/project_cost/model.yaml"
    refused = error(call(server, "simulate", {"path": model, "n": 1001}))
    assert refused["type"] == "LimitExceeded" and "limit of 1000 samples" in refused["message"]
    assert ok(call(server, "simulate", {"path": model, "n": 1000, "seed": 1}))["run"]["n"] == 1000
    refused = error(call(server, "sensitivity", {"path": model, "output": "total", "n": 5000}))
    assert "limit of 1000 samples" in refused["message"]
    sched = {"path": "examples/small_build/schedule.yaml", "simulate": True, "n": 2000}
    assert "limit of 1000 samples" in error(call(server, "schedule", sched))["message"]

    mix = "examples/production_mix/model.yaml"
    refused = error(call(server, "optimize", {"path": mix, "max_evaluations": 501}))
    assert refused["type"] == "LimitExceeded" and "limit of 500 evaluations" in refused["message"]
    used = ok(call(server, "optimize", {"path": mix, "seed": 1}))
    assert used["result"]["max_evaluations"] == 500

    pytest.importorskip("SALib")
    sobol = {"path": "examples/order_quantity/model.yaml", "output": "profit", "kind": "sobol"}
    refused = error(call(server, "sensitivity", {**sobol, "n": 512}))
    assert refused["type"] == "LimitExceeded" and "limit of 500 evaluations" in refused["message"]


BAD_MODEL = "name: x\ninputs:\n  a: {type: normal, mean: 0}\noutputs: {b: a}\n"


def test_errors_come_back_as_tool_errors(root):
    server = create_server(root)
    refused = error(call(server, "validate", {"content": BAD_MODEL}))
    expected = None
    try:
        cmd.execute("validate", content=BAD_MODEL, base_dir=root)
    except cmd.CommandError as exc:
        expected = cmd.classify(exc)
    assert expected is not None and (refused["type"], refused["message"]) == expected[1:]

    assert error(call(server, "validate", {"content": "a: [1"}))["type"] == "YAMLError"
    assert error(call(server, "validate", {}))["message"] == (
        "give either path or content, not both or neither"
    )
    both = {"path": "examples/project_cost/model.yaml", "content": "x: 1"}
    assert error(call(server, "validate", both))["type"] == "InvalidInput"
    missing = error(call(server, "simulate", {"path": "nope.yaml"}))
    assert missing["type"] == "FileNotFoundError" and "nope.yaml" in missing["message"]
    wrong = error(call(server, "solve", {"path": "examples/project_cost/model.yaml"}))
    assert wrong["type"] == "WrongKind"
    unknown = error(
        call(server, "fit", {"data": "examples/monthly_demand/data.csv", "column": "x"})
    )
    assert "x" in unknown["message"]
    bad = call(server, "simulate", {"path": "examples/project_cost/model.yaml", "n": 0})
    assert bad.is_error  # rejected by the input schema


def test_no_tool_loads_a_pickled_predictor(root, monkeypatch):
    pytest.importorskip("sklearn")
    import pickle

    import joblib

    server = create_server(root)
    data = "examples/site_productivity/data.csv"
    args = {"data": data, "target": "output_m2", "seed": 1, "save": "pred"}
    ok(call(server, "predict", args))
    assert (root / "pred" / "predictor.joblib").is_file()

    def refuse(*args, **kwargs):
        raise AssertionError("a pickled file was loaded")

    monkeypatch.setattr(joblib, "load", refuse)
    monkeypatch.setattr(pickle, "load", refuse)
    monkeypatch.setattr(pickle, "loads", refuse)
    shown = ok(call(server, "show", {"folder": "pred"}))
    assert shown["type"] == "predictor" and shown["info"]["target"] == "output_m2"
    assert "(not loaded)" in call(server, "show", {"folder": "pred"}).content[0].text
    refused = error(call(server, "read_file", {"path": "pred/predictor.joblib"}))
    assert refused["type"] == "FileTypeNotAllowed"
    for tool in ("validate", "simulate"):
        assert error(call(server, tool, {"path": "pred/predictor.joblib"}))


# ---------------------------------------------------------------------------
# Starting the server
# ---------------------------------------------------------------------------


def test_missing_extra_names_the_install_command(root, monkeypatch, capsys):
    for name in [m for m in sys.modules if m == "mcp" or m.startswith("mcp.")]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(ImportError, match=r"pip install kerteriz\[mcp\]"):
        create_server(root)
    assert main(["mcp", "--root", str(root)]) == 1
    assert "pip install kerteriz[mcp]" in capsys.readouterr().err


def test_starting_without_root_fails(tmp_path, capsys):
    assert main(["mcp"]) == 2
    assert "--root" in capsys.readouterr().err
    assert main(["mcp", "--root", str(tmp_path / "missing")]) == 2
    assert "not a folder" in capsys.readouterr().err
    assert main(["mcp", "--root", str(tmp_path), "--max-samples", "0"]) == 2
    assert main(["--json", "mcp"]) == 2
    assert json.loads(capsys.readouterr().out)["error"]["type"] == "UsageError"


def _children() -> set[int]:
    """Process ids whose parent is this process (Linux only)."""
    found = set()
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                stat = (entry / "stat").read_text()
            except OSError:
                continue
            if int(stat.rsplit(")", 1)[1].split()[1]) == os.getpid():
                found.add(int(entry.name))
    return found


@pytest.mark.skipif(not Path("/proc").is_dir(), reason="needs /proc to check child processes")
def test_stdio_server_in_a_child_process(root):
    """``kerteriz mcp`` as a child process over stdio; closing the client stops it."""
    from mcp import StdioServerParameters

    before = _children()
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "kerteriz", "mcp", "--root", str(root), "--max-samples", "5000"],
        cwd=str(root),
    )
    found: dict[str, Any] = {}

    async def go():
        with anyio.fail_after(180):
            async with Client(params, read_timeout_seconds=120) as client:
                found["running"] = _children() - before
                found["tools"] = await client.list_tools()
                found["valid"] = await client.call_tool(
                    "validate", {"path": "examples/project_cost/model.yaml"}
                )
                found["big"] = await client.call_tool(
                    "simulate", {"path": "examples/project_cost/model.yaml", "n": 5001}
                )

    anyio.run(go)
    assert found["running"], "the server did not run as a child process"
    assert not (_children() - before), "the server is still running"
    assert {t.name for t in found["tools"].tools} == TOOLS
    assert ok(found["valid"])["kind"] == "model"
    assert "limit of 5000 samples" in error(found["big"])["message"]


# ---------------------------------------------------------------------------
# Packaging
# ---------------------------------------------------------------------------


def test_docs_and_examples_ship_in_the_wheel(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("needs uv to build the wheel")
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(tmp_path / "dist"), str(REPO)],
        check=True,
        capture_output=True,
        timeout=300,
    )
    (wheel,) = (tmp_path / "dist").glob("kerteriz-*.whl")
    names = set(zipfile.ZipFile(wheel).namelist())
    assert "kerteriz/_data/docs/model.md" in names
    assert "kerteriz/_data/examples/project_cost/model.yaml" in names
    assert "kerteriz/_data/examples/project_cost/data/history.csv" in names

    site = tmp_path / "site"
    zipfile.ZipFile(wheel).extractall(site)
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "import kerteriz.mcp_server as m;"
        "d = m.data_folder();"
        "print(m.__file__); print(d);"
        "print(len(list((d / 'docs').glob('*.md'))));"
        "print((d / 'examples' / 'project_cost' / 'model.yaml').is_file())"
    )
    out = subprocess.run(
        [sys.executable, "-I", "-c", script, str(site)],
        check=True,
        capture_output=True,
        text=True,
        timeout=120,
    ).stdout.splitlines()
    assert Path(out[0]).is_relative_to(site) and Path(out[1]).is_relative_to(site)
    assert int(out[2]) == len(list((REPO / "docs").glob("*.md")))
    assert out[3] == "True"
    assert data_folder() in (REPO, REPO / "src" / "kerteriz" / "_data")


# ---------------------------------------------------------------------------
# report, chart
# ---------------------------------------------------------------------------


def test_report_and_chart_by_path_and_content(root):
    server = create_server(root)
    tree = "examples/drill_or_not/tree.yaml"
    written = ok(call(server, "report", {"path": tree, "output": "out/tree.html"}))
    assert Path(written["output"]) == (root / "out" / "tree.html").resolve()
    html = (root / "out" / "tree.html").read_text(encoding="utf-8")
    assert written["charts"] == 2 and written["bytes"] == len(html.encode("utf-8"))

    content = _content(root, "examples/project_cost/model.yaml")
    returned = ok(call(server, "report", {"content": content, "n": 300, "seed": 1}))
    assert returned["kind"] == "simulation" and returned["html"].startswith("<!DOCTYPE html>")
    assert returned["output"] is None

    sched = "examples/small_build/schedule.yaml"
    arguments = {"path": sched, "kind": "bars", "n": 200, "seed": 1, "output": "bars.svg"}
    chart = ok(call(server, "chart", arguments))
    assert (root / "bars.svg").read_text(encoding="utf-8").startswith("<svg")
    assert chart["data"]
    by_content = ok(call(server, "chart", {"content": _content(root, tree), "kind": "tree"}))
    assert by_content["svg"].startswith("<svg") and by_content["output"] is None

    ok(call(server, "simulate", {"path": "examples/project_cost/model.yaml", "n": 300,
                                 "seed": 1, "save": "out/sim"}))  # fmt: skip
    assert ok(call(server, "report", {"path": "out/sim"}))["charts"] == 6
    assert ok(call(server, "chart", {"path": "out/sim", "kind": "cumulative"}))["svg"]


@needs_symlinks
def test_report_and_chart_stay_inside_the_root(root, outside):
    server = create_server(root)
    tree = "examples/drill_or_not/tree.yaml"
    (root / "link").symlink_to(outside, target_is_directory=True)
    for output in [str(outside / "r.html"), "../outside/r.html", "link/r.html", "../r.html"]:
        refused = error(call(server, "report", {"path": tree, "output": output}))
        assert refused["type"] == "PathOutsideRoot"
        svg = output.replace(".html", ".svg")
        refused = error(call(server, "chart", {"path": tree, "kind": "tree", "output": svg}))
        assert refused["type"] == "PathOutsideRoot"
    for source in [str(outside / "model.yaml"), "../outside/model.yaml", "link/model.yaml"]:
        refused = error(call(server, "report", {"path": source, "n": 100}))
        assert refused["type"] == "PathOutsideRoot"
    assert sorted(p.name for p in outside.iterdir()) == ["history.csv", "model.yaml", "secret.md"]

    wrong = error(call(server, "report", {"path": tree, "output": "r.svg"}))
    assert wrong["type"] == "FileTypeNotAllowed"
    wrong = error(call(server, "chart", {"path": tree, "kind": "tree", "output": "c.html"}))
    assert wrong["type"] == "FileTypeNotAllowed"
    assert not (root / "r.svg").exists() and not (root / "c.html").exists()
    refused = error(call(server, "chart", {"path": tree, "kind": "histogram"}))
    assert "risk_profile" in refused["message"]
