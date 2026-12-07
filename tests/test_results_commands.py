"""The commands the web app's results screen uses on the saved folder of a run: sample export,
convergence, and sensitivity, charts and reports from the folder without simulating again."""

import csv
import io

import pytest

from kerteriz import Model, commands, simulate
from kerteriz.commands import CommandError

MODEL = "examples/project_cost/model.yaml"
N = 2000
SEED = 1


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    path = tmp_path_factory.mktemp("results") / "latest"
    commands.execute("simulate", MODEL, n=N, seed=SEED, save=str(path))
    return str(path)


@pytest.fixture(scope="module")
def result():
    return simulate(Model.from_yaml(MODEL), N, "lhs", SEED)


def run(command, /, *args, **kwargs):
    return commands.execute(command, *args, **kwargs)


# -- export_samples -------------------------------------------------------------------------------


def test_export_gives_every_sample_and_variable(folder, result):
    document = run("export_samples", folder)
    assert document["rows"] == N and document["total"] == N
    assert document["columns"] == list(result.names)
    rows = list(csv.reader(io.StringIO(document["csv"])))
    assert rows[0] == list(result.names)
    assert len(rows) == N + 1
    first = result.samples.iloc[0]
    for name, text in zip(rows[0], rows[1], strict=True):
        if result.samples[name].dtype == bool:
            assert text == str(bool(first[name]))
        else:
            assert float(text) == pytest.approx(float(first[name]))
    assert document["bytes"] == len(document["csv"].encode("utf-8"))
    assert commands.dumps(document)


def test_export_takes_columns_in_order_and_a_limit(folder, result):
    document = run("export_samples", folder, columns=["total", "material"], limit=5)
    assert document["rows"] == 5 and document["total"] == N
    rows = list(csv.reader(io.StringIO(document["csv"])))
    assert rows[0] == ["total", "material"]
    assert len(rows) == 6
    assert float(rows[5][0]) == pytest.approx(result.values("total")[4])
    as_text = run("export_samples", folder, columns="total,material", limit=5)
    assert as_text["csv"] == document["csv"]
    beyond = run("export_samples", folder, limit=10 * N)
    assert beyond["rows"] == N


def test_export_writes_a_file(folder, tmp_path):
    path = tmp_path / "out" / "samples.csv"
    document = run("export_samples", folder, limit=3, output=str(path))
    assert document["output"] == str(path) and "csv" not in document
    assert path.read_text(encoding="utf-8").count("\n") == 4


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"columns": ["nope"]}, "unknown variable 'nope'"),
        ({"columns": []}, "at least one variable"),
        ({"columns": ["total", "total"]}, "twice"),
        ({"limit": 0}, "limit"),
    ],
)
def test_export_errors(folder, kwargs, match):
    with pytest.raises(CommandError, match=match):
        run("export_samples", folder, **kwargs)


def test_export_needs_a_saved_simulation(tmp_path):
    with pytest.raises(CommandError, match="no saved simulation"):
        run("export_samples", str(tmp_path))
    with pytest.raises(CommandError):
        run("export_samples", str(tmp_path / "missing"))


# -- convergence ----------------------------------------------------------------------------------


def test_convergence_gives_the_table_and_the_flag_of_the_library(folder, result):
    document = run("convergence", folder, name="total", percentile=90, tolerance=0.01)
    assert document["n"] == N and document["tolerance"] == 0.01
    mean, p90 = document["statistics"]
    assert mean["statistic"] == "mean" and p90["statistic"] == "p90"
    for entry in (mean, p90):
        table = result.convergence("total", entry["statistic"])
        assert entry["table"]["value"].tolist() == pytest.approx(table["value"].tolist())
        assert entry["table"]["n"].tolist() == table["n"].tolist()
        assert entry["converged"] == result.is_converged("total", entry["statistic"], 0.01)
        assert entry["final"] == pytest.approx(table["value"].iloc[-1])
        assert entry["change"] >= 0
        assert entry["converged"] == (entry["change"] <= 0.01)
    assert commands.dumps(document)


def test_convergence_with_few_samples_and_a_tight_tolerance(tmp_path):
    path = tmp_path / "few"
    run("simulate", MODEL, n=50, seed=SEED, save=str(path))
    document = run("convergence", str(path), name="total", tolerance=0.001)
    assert not any(s["converged"] for s in document["statistics"])
    loose = run("convergence", str(path), name="total", tolerance=1.0)
    assert all(s["converged"] for s in loose["statistics"])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"name": "nope"}, "unknown variable"),
        ({"name": "total", "percentile": 100}, "between 0 and 100"),
        ({"name": "total", "tolerance": 0}, "above 0"),
        ({"name": "total", "steps": 0}, "steps"),
    ],
)
def test_convergence_errors(folder, kwargs, match):
    with pytest.raises(CommandError, match=match):
        run("convergence", folder, **kwargs)


# -- sensitivity, charts and reports from the saved folder ----------------------------------------


def test_sensitivity_of_the_folder_equals_the_sensitivity_of_its_run(folder, result):
    document = run("sensitivity", folder, output="total")
    assert document["n"] == N and document["seed"] == SEED
    expected = result.sensitivity("total")
    assert document["table"]["input"].tolist() == expected["input"].tolist()
    assert document["table"]["spearman"].tolist() == pytest.approx(expected["spearman"].tolist())
    assert document["r_squared_rank"] == pytest.approx(expected.attrs["r_squared_rank"])


def test_sensitivity_of_the_folder_does_not_simulate(folder, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("simulated again")

    monkeypatch.setattr(commands, "simulate_file", refuse)
    run("sensitivity", folder, output="total")
    tornado = run("sensitivity", folder, output="total", kind="tornado")
    assert tornado["table"]["input"].iloc[0] == "delay"


def test_sensitivity_of_the_folder_errors(folder, tmp_path):
    with pytest.raises(CommandError, match="not a saved folder"):
        run("sensitivity", folder, output="total", seed=2)
    with pytest.raises(CommandError, match="unknown output"):
        run("sensitivity", folder, output="nope")
    with pytest.raises(CommandError, match="no saved simulation"):
        run("sensitivity", str(tmp_path), output="total")


def test_sensitivity_of_a_folder_without_its_model(folder, tmp_path):
    import shutil

    copy = tmp_path / "copy"
    shutil.copytree(folder, copy)
    (copy / "model.yaml").unlink()
    run_json = copy / "run.json"
    run_json.write_text(
        run_json.read_text(encoding="utf-8").replace(
            '"model_file": "model.yaml"', '"model_file": null'
        ),
        encoding="utf-8",
    )
    assert run("sensitivity", str(copy), output="total")["table"] is not None
    with pytest.raises(CommandError, match="needs the model"):
        run("sensitivity", str(copy), output="total", kind="tornado")


def test_chart_target_gives_the_probability_on_each_side(folder, result):
    below = float((result.values("total") <= 250).mean())
    for kind in ("histogram", "cumulative"):
        document = run("chart", folder, kind=kind, name="total", target=250)
        assert document["target"]["value"] == 250
        assert document["target"]["below"] == pytest.approx(below)
        assert document["target"]["above"] == pytest.approx(1 - below)
        assert "P(≤)" in document["svg"]
    assert "target" not in run("chart", folder, kind="histogram", name="total")


def test_chart_one_at_a_time_tornado_and_statistic(folder):
    samples = run("chart", folder, kind="tornado", name="total")
    model = run("chart", folder, kind="tornado", name="total", one_at_a_time=True)
    assert samples["svg"] != model["svg"]
    p90 = run("chart", folder, kind="convergence", name="total", statistic="p90")
    assert "p90" in p90["title"]
    spider = run("chart", folder, kind="spider", name="total")
    assert spider["svg"].startswith("<svg")
    scatter = run("chart", folder, kind="scatter", name="material,total")
    assert scatter["svg"].startswith("<svg")
    from kerteriz.simulation import Result

    expected = Result.load(folder).correlation("spearman", ["material", "total"]).iloc[0, 1]
    assert scatter["correlation"] == pytest.approx(expected)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kind": "tornado", "target": 1}, "target applies"),
        ({"kind": "histogram", "target": float("nan")}, "finite"),
        ({"kind": "histogram", "statistic": "mean"}, "statistic applies"),
        ({"kind": "histogram", "one_at_a_time": True}, "one_at_a_time applies"),
    ],
)
def test_chart_option_errors(folder, kwargs, match):
    with pytest.raises(CommandError, match=match):
        run("chart", folder, name="total", **kwargs)


def test_report_of_the_folder(folder):
    document = run("report", folder)
    assert document["kind"] == "simulation"
    assert "project_cost" in document["html"]


def test_the_new_commands_are_not_on_the_command_line():
    from kerteriz import cli

    help_text = cli.build_parser().format_help()
    assert "export_samples" not in help_text and "convergence" not in help_text
