import datetime as dt
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from kerteriz import (
    DecisionTree,
    InfluenceDiagram,
    Model,
    Schedule,
    describe,
    fit,
    load_table,
    optimize,
    simulate,
    tornado,
)
from kerteriz.cli import CliError, detect_kind, main, to_jsonable
from platforms import needs_native

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "examples"
MODEL = str(EX / "project_cost" / "model.yaml")
ORDER = str(EX / "order_quantity" / "model.yaml")
MIX = str(EX / "production_mix" / "model.yaml")
TREE = str(EX / "drill_or_not" / "tree.yaml")
DIAGRAM = str(EX / "drill_or_not" / "diagram.yaml")
SCHEDULE = str(EX / "small_build" / "schedule.yaml")
HISTORY = str(EX / "project_cost" / "data" / "history.csv")
SITE = str(EX / "site_productivity" / "data.csv")
DEMAND = str(EX / "monthly_demand" / "data.csv")
DATA = Path(__file__).resolve().parent / "data"


def run(capsys, *argv):
    code = main([str(a) for a in argv])
    out, err = capsys.readouterr()
    return code, out, err


def run_json(capsys, *argv, code=0):
    got, out, err = run(capsys, "--json", *argv)
    assert got == code, (out, err)
    assert err == ""
    return json.loads(out)  # the whole of stdout is exactly one JSON document


def by(records, key):
    return {r[key]: r for r in records}


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


# ---------------------------------------------------------------------------
# Serializer
# ---------------------------------------------------------------------------


def test_serializer_numbers_and_dates():
    data = {
        "nan": math.nan,
        "inf": math.inf,
        "ninf": -math.inf,
        "np_nan": np.float64("nan"),
        "np_int": np.int64(3),
        "np_float": np.float32(1.5),
        "np_bool": np.bool_(True),
        "array": np.array([1.0, np.nan, np.inf]),
        "date": dt.date(2027, 3, 1),
        "datetime": dt.datetime(2027, 3, 1, 12, 30),
        "timestamp": pd.Timestamp("2027-03-01"),
        "nat": pd.NaT,
        "na": pd.NA,
        "path": Path("a") / "b",
        "set": {"b", "a"},
        "tuple": (1, None),
    }
    got = to_jsonable(data)
    assert got == {
        "nan": None,
        "inf": None,
        "ninf": None,
        "np_nan": None,
        "np_int": 3,
        "np_float": 1.5,
        "np_bool": True,
        "array": [1.0, None, None],
        "date": "2027-03-01",
        "datetime": "2027-03-01T12:30:00",
        "timestamp": "2027-03-01T00:00:00",
        "nat": None,
        "na": None,
        "path": str(Path("a") / "b"),
        "set": ["a", "b"],
        "tuple": [1, None],
    }
    assert isinstance(got["np_int"], int) and isinstance(got["np_bool"], bool)
    json.dumps(got, allow_nan=False)


def test_serializer_tables():
    plain = pd.DataFrame({"x": [1.0, np.nan], "when": pd.to_datetime(["2027-01-01", None])})
    named = pd.DataFrame({"v": [1, 2]}, index=pd.Index(["a", "b"], name="name"))
    unnamed = pd.DataFrame({"v": [1]}, index=["r"])
    nested = {"outer": [{"table": named}], "series": pd.Series({"p10": 1.0, "p90": np.inf})}
    assert to_jsonable(plain) == [
        {"x": 1.0, "when": "2027-01-01T00:00:00"},
        {"x": None, "when": None},
    ]
    assert to_jsonable(named) == [{"name": "a", "v": 1}, {"name": "b", "v": 2}]
    assert to_jsonable(unnamed) == [{"index": "r", "v": 1}]
    assert to_jsonable(nested) == {
        "outer": [{"table": [{"name": "a", "v": 1}, {"name": "b", "v": 2}]}],
        "series": {"p10": 1.0, "p90": None},
    }
    json.dumps(to_jsonable(nested), allow_nan=False)


# ---------------------------------------------------------------------------
# Kind detection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "path, kind",
    [(MODEL, "model"), (TREE, "tree"), (DIAGRAM, "diagram"), (SCHEDULE, "schedule")],
)
def test_detect_kind(path, kind):
    assert detect_kind(path) == kind


def test_detect_kind_ambiguous_and_unknown(tmp_path):
    both = write(tmp_path, "both.yaml", "name: x\ntasks: {}\ninputs: {}\n")
    with pytest.raises(CliError, match=r"ambiguous.*name, tasks, inputs.*schedule and model") as e:
        detect_kind(both)
    assert e.value.code == 2
    none = write(tmp_path, "none.yaml", "name: x\nsomething: 1\n")
    with pytest.raises(CliError, match=r"cannot tell.*\(name, something\)"):
        detect_kind(none)
    listing = write(tmp_path, "list.yaml", "- 1\n- 2\n")
    with pytest.raises(CliError, match="mapping"):
        detect_kind(listing)


# ---------------------------------------------------------------------------
# validate, schema
# ---------------------------------------------------------------------------


def test_validate_text(capsys):
    code, out, err = run(capsys, "validate", MIX)
    assert code == 0 and err == ""
    assert "valid model file" in out
    for line in ("name: production_mix", "inputs: 7", "outputs: 10", "decisions: 4"):
        assert line in out


@pytest.mark.parametrize("path", [MODEL, TREE, DIAGRAM, SCHEDULE])
def test_validate_json(capsys, path):
    doc = run_json(capsys, "validate", path)
    assert doc["command"] == "validate" and doc["warnings"] == []
    kind = doc["kind"]
    cls = {"model": Model, "tree": DecisionTree, "diagram": InfluenceDiagram}.get(kind, Schedule)
    obj = cls.from_yaml(path)
    assert doc["name"] == obj.name
    if kind == "model":
        assert doc["counts"]["inputs"] == len(obj.input_names)
        assert doc["counts"]["outputs"] == len(obj.output_names)
    elif kind == "tree":
        assert doc["counts"] == {
            "parameters": 5,
            "decision_nodes": 4,
            "chance_nodes": 4,
            "end_points": 9,
        }
    elif kind == "diagram":
        assert doc["counts"]["decision_nodes"] == len(obj.nodes("decision"))
    else:
        assert doc["counts"]["tasks"] == len(obj.task_names)
        assert doc["counts"]["risks"] == len(obj.risk_names)


@pytest.mark.parametrize(
    "kind, cls",
    [
        ("model", Model),
        ("tree", DecisionTree),
        ("diagram", InfluenceDiagram),
        ("schedule", Schedule),
    ],
)
def test_schema(capsys, kind, cls):
    code, out, _ = run(capsys, "schema", kind)
    assert code == 0 and json.loads(out) == cls.json_schema()
    assert run_json(capsys, "schema", kind)["schema"] == cls.json_schema()


# ---------------------------------------------------------------------------
# simulate, show
# ---------------------------------------------------------------------------


def test_simulate_model_text(capsys):
    code, out, _ = run(
        capsys, "simulate", MODEL, "-n", 1000, "--seed", 3, "--probability", "total > 200"
    )
    assert code == 0
    assert "model: project_cost" in out
    assert "samples: 1000 (lhs), seed 3" in out
    assert "P(total > 200) = " in out
    assert "total" in out and "p90" in out


def test_simulate_model_json(capsys):
    doc = run_json(
        capsys,
        "simulate",
        MODEL,
        "-n",
        1000,
        "--seed",
        3,
        "--method",
        "mc",
        "--probability",
        "total > 200",
        "--percentiles",
        "10,90",
    )
    expected = simulate(Model.from_yaml(MODEL), 1000, "mc", 3)
    summary = by(doc["summary"], "variable")
    reference = expected.summary([10, 90])
    assert set(summary["total"]) == {"variable", *reference.columns}
    for name in ("total", "labour"):
        for column in ("mean", "std", "p10", "p90"):
            assert summary[name][column] == pytest.approx(reference.loc[name, column])
    assert doc["probabilities"]["total > 200"] == expected.probability("total > 200")
    assert doc["run"]["seed"] == 3 and doc["run"]["method"] == "mc"
    assert doc["saved"] is None


def test_simulate_tree_and_schedule(capsys):
    doc = run_json(capsys, "simulate", TREE, "-n", 500, "--seed", 2, "--mode", "reoptimize")
    expected = DecisionTree.from_yaml(TREE).simulate(500, seed=2, mode="reoptimize").result
    assert by(doc["summary"], "variable")["value"]["mean"] == pytest.approx(
        expected.summary().loc["value", "mean"]
    )
    assert doc["run"]["mode"] == "reoptimize"
    doc = run_json(capsys, "simulate", SCHEDULE, "-n", 500, "--seed", 2)
    expected = Schedule.from_yaml(SCHEDULE).simulate(500, seed=2).result
    assert by(doc["summary"], "variable")["duration"]["p50"] == pytest.approx(
        expected.summary().loc["duration", "p50"]
    )


def test_save_then_show(capsys, tmp_path):
    folder = tmp_path / "run"
    doc = run_json(capsys, "simulate", MODEL, "-n", 500, "--seed", 4, "--save", folder)
    assert Path(doc["saved"]) == folder
    shown = run_json(capsys, "show", folder)
    assert shown["type"] == "simulation"
    assert shown["summary"] == doc["summary"]
    assert shown["run"]["seed"] == 4
    code, out, _ = run(capsys, "show", folder)
    assert code == 0 and "saved simulation" in out and "seed 4" in out


def test_show_unknown_folder(capsys, tmp_path):
    code, _, err = run(capsys, "show", tmp_path)
    assert code == 2 and "holds no saved result" in err


# ---------------------------------------------------------------------------
# sensitivity, optimize
# ---------------------------------------------------------------------------


def test_sensitivity_result(capsys):
    doc = run_json(capsys, "sensitivity", MODEL, "--output", "total", "-n", 1000, "--seed", 5)
    expected = simulate(Model.from_yaml(MODEL), 1000, seed=5).sensitivity("total")
    rows = by(doc["table"], "input")
    for row in expected.itertuples():
        assert rows[row.input]["srrc"] == pytest.approx(row.srrc)
    code, out, _ = run(capsys, "sensitivity", MODEL, "--output", "total", "-n", 500)
    assert code == 0 and "R squared" in out and "contribution" in out


def test_sensitivity_tornado(capsys):
    doc = run_json(capsys, "sensitivity", MODEL, "--output", "total", "--kind", "tornado")
    expected = tornado(Model.from_yaml(MODEL), "total")
    assert [r["input"] for r in doc["table"]] == list(expected["input"])
    assert doc["table"][0]["swing"] == pytest.approx(expected["swing"].iloc[0])


def test_sensitivity_sobol(capsys):
    pytest.importorskip("SALib")
    from kerteriz import sobol

    args = ("--output", "profit", "--kind", "sobol", "-n", 64, "--seed", 1)
    doc = run_json(capsys, "sensitivity", ORDER, *args)
    expected = sobol(Model.from_yaml(ORDER), "profit", n=64, seed=1)
    assert doc["evaluations"] == expected.evaluations
    assert by(doc["table"], "input")["demand"]["total"] == pytest.approx(
        expected.table.set_index("input").loc["demand", "total"]
    )


def test_sensitivity_unknown_output(capsys):
    code, _, err = run(capsys, "sensitivity", MODEL, "--output", "nope")
    assert code == 2 and "unknown output 'nope'" in err


def test_optimize(capsys, tmp_path):
    doc = run_json(capsys, "optimize", MIX, "--seed", 1, "--save", tmp_path / "opt")
    expected = optimize(Model.from_yaml(MIX), seed=1)
    assert doc["result"]["decisions"] == expected.decisions
    assert doc["result"]["objective"]["value"] == pytest.approx(expected.objective)
    assert doc["result"]["feasible"] is True
    shown = run_json(capsys, "show", tmp_path / "opt")
    assert shown["type"] == "optimization"
    assert shown["run"]["decisions"] == expected.decisions
    code, out, _ = run(capsys, "optimize", MIX, "--seed", 1)
    assert code == 0 and "objective: profit (maximize)" in out and "units_a = " in out


def test_optimize_frontier(capsys):
    args = ("--seed", 1, "--frontier", "std(profit)", "--points", 3)
    doc = run_json(capsys, "optimize", ORDER, *args)
    assert len(doc["frontier"]) == 3
    assert {"risk_limit", "risk", "objective", "order_quantity"} <= set(doc["frontier"][0])


# ---------------------------------------------------------------------------
# solve, schedule, import-schedule
# ---------------------------------------------------------------------------


def test_solve_tree(capsys):
    code, out, _ = run(capsys, "solve", TREE)
    assert code == 0
    assert "value: 39.2 (expected value)" in out
    assert "* seismic_test" in out  # the rendered tree
    tree = DecisionTree.from_yaml(TREE)
    doc = run_json(capsys, "solve", TREE, "--set", "p_oil=0.5", "--information", "Oil")
    assert doc["value"] == pytest.approx(tree.solve({"p_oil": 0.5}).value)
    ev = tree.value_of_information("Oil", {"p_oil": 0.5})
    assert doc["information"]["difference"] == pytest.approx(ev.difference)
    assert [p["choice"] for p in doc["policy"]] == list(tree.solve({"p_oil": 0.5}).policy["choice"])


def test_solve_control(capsys):
    tree = DecisionTree.from_yaml(TREE)
    code, out, _ = run(capsys, "solve", TREE, "--control", "Test result")
    assert code == 0
    assert "value of control of Test result: 62.6182 (choosing good" in out
    doc = run_json(
        capsys, "solve", TREE, "--set", "p_oil=0.5", "--information", "Oil", "--control", "Oil"
    )
    cv = tree.value_of_control("Oil", {"p_oil": 0.5})
    assert doc["control"]["difference"] == pytest.approx(cv.difference)
    assert doc["control"]["best_outcome"] == cv.best_outcome == "oil"
    assert doc["control"]["value_with"] == pytest.approx(cv.value_with)
    assert [r["outcome"] for r in doc["control"]["outcomes"]] == ["oil", "dry"]
    assert doc["information"]["difference"] == pytest.approx(
        tree.value_of_information("Oil", {"p_oil": 0.5}).difference
    )
    assert "control" not in run_json(capsys, "solve", TREE)


def test_solve_control_errors(capsys):
    code, _, err = run(capsys, "solve", TREE, "--control", "Weather")
    assert code == 2 and "unknown chance node 'Weather'" in err
    code, _, err = run(capsys, "solve", DIAGRAM, "--control", "Oil")
    assert code == 2 and "control applies to decision tree files" in err


def test_solve_risk_tolerance_and_dot(capsys):
    tree = DecisionTree.from_yaml(TREE)
    doc = run_json(capsys, "solve", TREE, "--risk-tolerance", 100)
    assert doc["value"] == pytest.approx(
        tree.solve(utility="exponential", risk_tolerance=100).value
    )
    assert doc["utility"] == "exponential"
    code, out, _ = run(capsys, "solve", TREE, "--dot")
    assert code == 0 and out == tree.to_dot(tree.solve())


def test_solve_diagram(capsys):
    diagram = InfluenceDiagram.from_yaml(DIAGRAM)
    doc = run_json(capsys, "solve", DIAGRAM, "--information", "Oil")
    assert doc["value"] == pytest.approx(diagram.solve()[0].value)
    assert doc["information"]["difference"] == pytest.approx(
        diagram.value_of_information("Oil").difference
    )
    code, out, _ = run(capsys, "solve", DIAGRAM, "--dot")
    assert code == 0 and out == diagram.to_dot()


def test_solve_unknown_names(capsys):
    code, _, err = run(capsys, "solve", TREE, "--set", "nope=1")
    assert code == 2 and "unknown parameter 'nope'" in err
    code, _, err = run(capsys, "solve", TREE, "--information", "Weather")
    assert code == 2 and "unknown chance node 'Weather'" in err
    code, _, err = run(capsys, "solve", TREE, "--set", "p_oil")
    assert code == 2 and "NAME=VALUE" in err


def test_schedule(capsys):
    schedule = Schedule.from_yaml(SCHEDULE)
    cp = schedule.critical_path()
    code, out, _ = run(capsys, "schedule", SCHEDULE)
    assert code == 0
    assert f"baseline duration: {cp.duration:g} working days, finish 2027-07-26" in out
    assert "critical path: design -> permits" in out
    doc = run_json(capsys, "schedule", SCHEDULE, "--simulate", "-n", 500, "--seed", 6)
    assert doc["baseline"]["duration"] == pytest.approx(cp.duration)
    assert doc["baseline"]["finish_date"] == "2027-07-26"
    sim = schedule.simulate(500, seed=6)
    assert doc["simulation"]["baseline_probability"] == pytest.approx(sim.baseline_probability)
    assert doc["simulation"]["finish_dates"]["p80"] == sim.finish_date(80).isoformat()
    tasks = by(doc["simulation"]["tasks"], "task")
    assert tasks["foundation"]["criticality"] == pytest.approx(
        sim.tasks.loc["foundation", "criticality"]
    )


def test_schedule_options_need_simulate(capsys):
    code, _, err = run(capsys, "schedule", SCHEDULE, "-n", 100)
    assert code == 2 and "--simulate" in err


def test_import_schedule_to_stdout_and_file(capsys, tmp_path):
    code, out, err = run(capsys, "import-schedule", DATA / "plan.xml", "--uncertainty", "0.9,1,1.3")
    assert code == 0
    assert "format: project XML exchange format" in err  # the report goes to stderr here
    schedule = Schedule.from_dict(yaml.safe_load(out))
    assert schedule.simulate(200, seed=1).result.n == 200
    target = tmp_path / "plan.yaml"
    code, out, err = run(capsys, "import-schedule", DATA / "plan.xer", "-o", target)
    assert code == 0 and "read: 10 tasks" in out and f"written: {target}" in out
    loaded = Schedule.from_yaml(target)
    assert loaded.simulate(200, seed=1).result.summary().loc["duration", "mean"] > 0
    doc = run_json(capsys, "import-schedule", DATA / "two_projects.xer", "--project", "SHED")
    assert doc["report"]["project"] and doc["schedule"]["tasks"]
    assert doc["output"] is None


def test_import_schedule_errors(capsys, tmp_path):
    code, _, err = run(capsys, "import-schedule", DATA / "two_projects.xer")
    assert code == 2 and "2 projects" in err
    assert "choose one with --project NAME or --project ID: SHED (id 1), GARAGE (id 2)" in err
    assert "project=" not in err
    doc = run_json(capsys, "import-schedule", DATA / "two_projects.xer", code=2)
    assert doc["error"]["type"] == "ScheduleImportError"
    assert "--project" in doc["error"]["message"]
    other = write(tmp_path, "plan.txt", "x")
    code, _, err = run(capsys, "import-schedule", other)
    assert code == 2 and ".xml or .xer" in err
    code, _, err = run(capsys, "import-schedule", DATA / "plan.xml", "--uncertainty", "1,2")
    assert code == 2 and "3 numbers" in err


# ---------------------------------------------------------------------------
# fit, describe, forecast, predict
# ---------------------------------------------------------------------------


def test_fit(capsys):
    code, out, _ = run(capsys, "fit", HISTORY, "--column", "delay_days")
    assert code == 0
    assert "best: negative_binomial; as a model input:" in out
    paste = [line for line in out.splitlines() if line.startswith("delay_days: ")]
    assert len(paste) == 1 and paste[0].startswith("delay_days: {type: negative_binomial")
    assert paste[0].endswith("}")  # one line, ready to paste into a model file
    doc = run_json(capsys, "fit", HISTORY, "--column", "overrun_pct", "--criterion", "bic")
    expected = fit(load_table(HISTORY)["overrun_pct"].to_numpy(), criterion="bic")
    assert doc["best_name"] == expected.best_name
    assert doc["best"] == to_jsonable(expected.best.to_dict())
    assert [r["family"] for r in doc["table"]] == list(expected.table.index)


def test_fit_bad_input(capsys):
    code, _, err = run(capsys, "fit", HISTORY, "--column", "project")
    assert code == 2 and "not numeric" in err
    code, _, err = run(capsys, "fit", HISTORY, "--column", "delay_days", "--candidates", "zeta")
    assert code == 2 and "unknown candidate" in err


def test_describe(capsys):
    code, out, _ = run(capsys, "describe", SITE)
    assert code == 0 and "Numeric columns" in out and "output_m2" in out
    doc = run_json(capsys, "describe", SITE, "--columns", "output_m2,shift")
    expected = describe(SITE, ["output_m2", "shift"])
    assert by(doc["numeric"], "column")["output_m2"]["mean"] == pytest.approx(
        expected.numeric.loc["output_m2", "mean"]
    )
    assert by(doc["categorical"], "column")["shift"]["distinct"] == 3


# the automatic choice fits every ETS form and ARIMA order, several seconds; a named method is
# quick and goes through the same command
@pytest.mark.parametrize(
    "method", ["naive", pytest.param("auto", marks=pytest.mark.slow)], ids=lambda m: m
)
def test_forecast(capsys, method):
    pytest.importorskip("statsmodels")
    from kerteriz import forecast

    args = ("--value", "demand", "--time", "month", "--horizon", 3, "--seed", 7)
    if method != "auto":  # auto is the default
        args += ("--method", method)
    doc = run_json(capsys, "forecast", DEMAND, *args)
    expected = forecast(DEMAND, "demand", time="month", horizon=3, seed=7, method=method)
    assert doc["chosen"] == expected.chosen
    assert [r["mean"] for r in doc["table"]] == pytest.approx(list(expected.table["mean"]))
    assert doc["table"][0]["time"].startswith("2025-01-01")
    code, out, _ = run(capsys, "forecast", DEMAND, *args)
    assert code == 0 and "Forecast of demand" in out and "accuracy on the holdout" in out


def test_predict(capsys, tmp_path):
    pytest.importorskip("sklearn")
    from kerteriz import train

    features = "crew_size,experience_years,temperature_c,shift"
    args = ("--target", "output_m2", "--features", features, "--seed", 7)
    doc = run_json(capsys, "predict", SITE, *args, "--save", tmp_path / "p")
    expected = train(SITE, "output_m2", features.split(","), seed=7)
    assert doc["chosen"] == expected.chosen
    assert doc["test"]["rmse"] == pytest.approx(expected.test["rmse"])
    rows = by(doc["comparison"], "method")
    assert rows["linear"]["cv_mean"] == pytest.approx(expected.comparison.loc["linear", "cv_mean"])
    shown = run_json(capsys, "show", tmp_path / "p")
    assert shown["type"] == "predictor" and shown["info"]["seed"] == 7
    code, out, _ = run(capsys, "predict", SITE, *args)
    assert code == 0 and "Prediction of output_m2" in out and "cross validation" in out


def test_unknown_column(capsys):
    code, _, err = run(capsys, "predict", SITE, "--target", "nope")
    assert code == 2 and "unknown column(s) 'nope'" in err


# ---------------------------------------------------------------------------
# Exit codes, errors, JSON contract
# ---------------------------------------------------------------------------


def test_missing_file(capsys, tmp_path):
    code, out, err = run(capsys, "validate", tmp_path / "nope.yaml")
    assert code == 2 and out == ""
    assert err.startswith("error: file not found") and err.count("\n") == 1


def test_invalid_yaml(capsys, tmp_path):
    bad = write(tmp_path, "bad.yaml", "name: x\ninputs: [1, 2\n")
    code, _, err = run(capsys, "validate", bad)
    assert code == 2 and "invalid YAML" in err


def test_validation_error(capsys, tmp_path):
    bad = write(
        tmp_path,
        "model.yaml",
        "name: x\ninputs:\n  a: {type: normal, mean: 1, std: -1}\noutputs:\n  b: a * 2\n",
    )
    code, _, err = run(capsys, "validate", bad)
    assert code == 2 and err.startswith("error: ") and err.count("\n") == 1


def test_ambiguous_file_exit_code(capsys, tmp_path):
    both = write(tmp_path, "both.yaml", "tree: {}\nnodes: {}\n")
    doc = run_json(capsys, "validate", both, code=2)
    assert doc["error"]["type"] == "AmbiguousKind"


def test_wrong_kind(capsys):
    code, _, err = run(capsys, "simulate", DIAGRAM)
    assert code == 2 and "model, schedule or tree files" in err


@pytest.mark.parametrize(
    "argv",
    [
        ("simulate", MODEL, "--bogus"),
        ("simulate", MODEL, "-n", "zero"),
        ("simulate", MODEL, "--seed", "-1"),
        ("frobnicate",),
        (),
    ],
)
def test_usage_errors(capsys, argv):
    code, _, err = run(capsys, *argv)
    assert code == 2 and err.startswith("error: ")
    doc = run_json(capsys, *argv, code=2)
    assert doc["error"]["type"] == "UsageError"


def test_failing_run(capsys):
    pytest.importorskip("SALib")
    # Sobol indices need independent inputs; this model's inputs are correlated
    code, out, err = run(capsys, "sensitivity", MODEL, "--output", "total", "--kind", "sobol")
    assert code == 1 and out == "" and "correlations" in err
    assert "Traceback" not in err


def test_failing_schedule_run(capsys, tmp_path):
    bad = write(
        tmp_path,
        "schedule.yaml",
        "name: bad\ntasks:\n  a: {duration: {type: normal, mean: 1, std: 5}}\n",
    )
    doc = run_json(capsys, "simulate", bad, "-n", 200, "--seed", 1, code=1)
    assert "negative" in doc["error"]["message"]


@pytest.mark.parametrize(
    "module, argv, hint",
    [
        ("SALib", ("sensitivity", ORDER, "--output", "profit", "--kind", "sobol"), "sobol"),
        ("statsmodels", ("forecast", DEMAND, "--value", "demand"), "stats"),
        ("sklearn", ("predict", SITE, "--target", "output_m2"), "predict"),
    ],
)
def test_missing_extra(capsys, monkeypatch, module, argv, hint):
    for name in list(sys.modules):
        if name == module or name.startswith(module + "."):
            monkeypatch.delitem(sys.modules, name)
    monkeypatch.setitem(sys.modules, module, None)
    if module == "statsmodels":
        monkeypatch.setitem(sys.modules, "statsmodels.api", None)
    code, _, err = run(capsys, *argv)
    assert code == 1 and f"pip install kerteriz[{hint}]" in err
    doc = run_json(capsys, *argv, code=1)
    assert doc["error"]["type"] == "ImportError"


def test_traceback_only_with_debug(capsys, tmp_path):
    missing = tmp_path / "nope.yaml"
    _, _, err = run(capsys, "validate", missing)
    assert "Traceback" not in err
    code, out, err = run(capsys, "validate", missing, "--debug")
    assert (
        code == 2
        and "Traceback" in err
        and err.rstrip().endswith("file not found: " + str(missing))
    )
    code, out, err = run(capsys, "--json", "--debug", "validate", missing)
    assert json.loads(out)["error"]["type"] == "FileNotFoundError" and "Traceback" in err


def test_json_error_document(capsys, tmp_path):
    code, out, err = run(capsys, "--json", "simulate", tmp_path / "nope.yaml")
    assert code == 2 and err == ""
    assert json.loads(out) == {
        "error": {
            "type": "FileNotFoundError",
            "message": f"file not found: {tmp_path / 'nope.yaml'}",
        }
    }


def test_json_option_after_command(capsys):
    doc = json.loads(run(capsys, "validate", TREE, "--json")[1])
    assert doc["kind"] == "tree"


def test_quiet(capsys, tmp_path):
    code, out, err = run(capsys, "--quiet", "simulate", MODEL, "-n", 200, "--save", tmp_path / "r")
    assert code == 0 and out == "" and err == ""
    assert (tmp_path / "r" / "run.json").is_file()
    code, out, _ = run(capsys, "schema", "model", "--quiet")
    assert code == 0 and json.loads(out) == Model.json_schema()  # requested output still prints


def test_version_and_help(capsys):
    from kerteriz import __version__

    code, out, _ = run(capsys, "--version")
    assert code == 0 and out == f"kerteriz {__version__}\n"
    assert run_json(capsys, "--version") == {"version": __version__}
    code, out, _ = run(capsys, "--help")
    assert code == 0 and "simulate" in out and "Exit codes" in out
    code, out, _ = run(capsys, "simulate", "--help")
    assert code == 0 and "--probability" in out


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------


@needs_native
def test_installed_entry_point():
    exe = shutil.which("kerteriz", path=str(Path(sys.executable).parent))
    assert exe is not None, "the kerteriz entry point is not installed"
    out = subprocess.run(
        [exe, "--json", "validate", TREE], capture_output=True, text=True, timeout=60
    )
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout)["name"] == "drill_or_not"
    bad = subprocess.run([exe, "validate", "nope.yaml"], capture_output=True, text=True)
    assert bad.returncode == 2 and bad.stderr.startswith("error: file not found")


@needs_native
def test_python_dash_m():
    out = subprocess.run(
        [sys.executable, "-m", "kerteriz", "validate", SCHEDULE],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert out.returncode == 0, out.stderr
    assert "valid schedule file" in out.stdout


@needs_native
def test_version_imports_nothing_heavy():
    code = (
        "import sys\n"
        "from kerteriz.cli import main\n"
        "assert main(['--version']) == 0\n"
        "heavy = ('numpy', 'pandas', 'scipy', 'sklearn', 'statsmodels', 'SALib', 'pydantic', "
        "'yaml')\n"
        "print(sorted(m for m in heavy if m in sys.modules))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.splitlines()[-1] == "[]"


# ---------------------------------------------------------------------------
# report, chart
# ---------------------------------------------------------------------------


def test_report_writes_html(capsys, tmp_path):
    out = tmp_path / "tree.html"
    code, text, _ = run(capsys, "report", TREE, "-o", out, "--title", "Drill")
    assert code == 0 and "2 charts" in text and str(out) in text
    html = out.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "<h1>Drill</h1>" in html
    doc = run_json(capsys, "report", TREE)
    assert doc["kind"] == "tree" and doc["charts"] == 2 and doc["output"] is None
    assert doc["bytes"] == len(doc["html"].encode("utf-8"))


def test_report_of_model_schedule_and_folder(capsys, tmp_path):
    doc = run_json(capsys, "report", MODEL, "-n", 300, "--seed", 1, "-o", tmp_path / "m.html")
    assert doc["kind"] == "simulation" and doc["charts"] == 6
    assert Path(doc["output"]).is_file()
    doc = run_json(capsys, "report", SCHEDULE, "-n", 300, "--seed", 1)
    assert doc["kind"] == "schedule" and doc["charts"] == 4
    folder = tmp_path / "run"
    run_json(capsys, "simulate", MODEL, "-n", 300, "--seed", 2, "--save", folder)
    doc = run_json(capsys, "report", folder)
    assert doc["kind"] == "simulation" and "html" in doc


def test_chart_writes_svg(capsys, tmp_path):
    out = tmp_path / "risk.svg"
    code, _, _ = run(capsys, "chart", TREE, "--kind", "risk_profile", "-o", out)
    assert code == 0 and out.read_text(encoding="utf-8").startswith("<svg")
    code, text, _ = run(capsys, "chart", SCHEDULE, "--kind", "bars", "-n", 200, "--seed", 1)
    assert code == 0 and text.startswith("<svg") and "</svg>" in text
    doc = run_json(capsys, "chart", MODEL, "--kind", "tornado", "-n", 300, "--seed", 1)
    assert doc["svg"].startswith("<svg") and doc["data"]


def test_plan_chart_of_a_schedule_is_not_simulated(capsys):
    doc = run_json(capsys, "chart", SCHEDULE, "--kind", "plan")
    assert doc["kind"] == "plan" and doc["svg"].startswith("<svg")
    assert [row["task"] for row in doc["data"]][0] == "design"
    plan = Schedule.from_yaml(SCHEDULE).critical_path()
    critical = [row["task"] for row in doc["data"] if row["critical"]]
    assert set(critical) == set(plan.critical_tasks)
    error = run_json(capsys, "chart", SCHEDULE, "--kind", "plan", "--seed", 1, code=2)["error"]
    assert "not simulated" in error["message"]
    error = run_json(capsys, "chart", MODEL, "--kind", "plan", code=2)["error"]
    assert "histogram" in error["message"]


def test_report_and_chart_errors(capsys, tmp_path):
    error = run_json(capsys, "chart", TREE, "--kind", "histogram", code=2)["error"]
    assert "tree, risk_profile" in error["message"]
    error = run_json(capsys, "chart", MODEL, "--kind", "scatter", "--name", "a", code=2)["error"]
    assert "X,Y" in error["message"]
    code, _, err = run(capsys, "report", TREE, "-n", 100)
    assert code == 2 and err
    code, _, err = run(capsys, "report", tmp_path)
    assert code == 2 and "holds no saved result" in err
