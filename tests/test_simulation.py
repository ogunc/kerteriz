import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kerteriz
from kerteriz import Model, Result, sample, simulate

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "project_cost" / "model.yaml"

SIMPLE = {
    "name": "simple",
    "inputs": {
        "x": {"type": "uniform", "low": 0, "high": 10},
        "y": {"type": "normal", "mean": 5, "std": 1},
        "rate": 2,
    },
    "outputs": {"total": "x * rate + y", "big": "total > 12"},
}


def simple():
    return Model.from_dict(SIMPLE)


def example():
    return Model.from_yaml(EXAMPLE)


# -- running ---------------------------------------------------------------------


def test_samples_layout_and_info():
    r = simulate(simple(), n=500, method="mc", seed=3)
    assert list(r.samples.columns) == ["x", "y", "total", "big"]
    assert "rate" not in r.samples.columns
    assert len(r.samples) == 500
    assert r.samples["big"].dtype == bool
    assert r.info["model"] == "simple"
    assert r.info["n"] == 500 and r.n == 500
    assert r.info["method"] == "mc" and r.method == "mc"
    assert r.info["seed"] == 3 and r.seed == 3
    assert r.info["kerteriz_version"] == kerteriz.__version__
    assert r.info["inputs"] == ["x", "y"] and r.input_names == ("x", "y")
    assert r.info["outputs"] == ["total", "big"] and r.output_names == ("total", "big")
    assert r.info["constants"] == {"rate": 2}
    stamp = datetime.fromisoformat(r.info["timestamp"])
    assert stamp.utcoffset() is not None and stamp.utcoffset().total_seconds() == 0
    assert "simple" in repr(r)


def test_samples_match_sample_and_evaluate():
    m = simple()
    r = simulate(m, n=200, method="lhs", seed=11)
    draws = sample(m.distributions(), 200, method="lhs", seed=11)
    out = m.evaluate(draws)
    for name in ("x", "y"):
        np.testing.assert_array_equal(r.samples[name], draws[name])
    for name in ("total", "big"):
        np.testing.assert_array_equal(r.samples[name], out[name])


@pytest.mark.parametrize("method", ["lhs", "mc"])
def test_same_seed_gives_identical_samples(method):
    a = simulate(simple(), n=1000, method=method, seed=42)
    b = simulate(simple(), n=1000, method=method, seed=42)
    pd.testing.assert_frame_equal(a.samples, b.samples)
    c = simulate(simple(), n=1000, method=method, seed=43)
    assert not a.samples.equals(c.samples)


def test_seed_is_drawn_and_recorded_when_none():
    a = simulate(simple(), n=300)
    b = simulate(simple(), n=300)
    assert isinstance(a.seed, int) and a.seed >= 0
    assert a.seed != b.seed
    again = simulate(simple(), n=300, method=a.method, seed=a.seed)
    pd.testing.assert_frame_equal(a.samples, again.samples)


def test_rerun_gives_identical_samples():
    r = simulate(simple(), n=400)
    again = r.rerun()
    assert again.seed == r.seed
    pd.testing.assert_frame_equal(again.samples, r.samples)


def test_model_without_distributions_broadcasts_outputs():
    m = Model.from_dict({"name": "fixed", "inputs": {"a": 2}, "outputs": {"b": "a * 3"}})
    r = simulate(m, n=5, seed=1)
    assert list(r.samples.columns) == ["b"]
    np.testing.assert_array_equal(r.samples["b"], [6.0] * 5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 0}, "n must be a positive integer"),
        ({"n": 2.5}, "n must be a positive integer"),
        ({"n": True}, "n must be a positive integer"),
        ({"method": "sobol"}, "method must be one of"),
        ({"seed": -1}, "seed must be a non-negative integer"),
        ({"seed": 1.5}, "seed must be a non-negative integer"),
        ({"seed": np.random.default_rng(1)}, "seed must be a non-negative integer"),
    ],
)
def test_simulate_rejects_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        simulate(simple(), **kwargs)


def test_simulate_requires_model():
    with pytest.raises(ValueError, match="kerteriz Model"):
        simulate(SIMPLE)


def test_values_of_unknown_or_constant_name():
    r = simulate(simple(), n=10, seed=1)
    with pytest.raises(KeyError, match="'nope'"):
        r.values("nope")
    with pytest.raises(KeyError, match="a constant"):
        r.percentile("rate", 50)


# -- save, load, rerun --------------------------------------------------------------


def test_save_writes_expected_files(tmp_path):
    r = simulate(example(), n=500, seed=5)
    folder = r.save(tmp_path / "run")
    assert folder == tmp_path / "run"
    names = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()}
    assert names == {"samples.parquet", "run.json", "model.yaml", "data/history.csv"}
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["run"] == r.info
    assert run["model_file"] == "model.yaml"
    assert run["model_note"] is None
    assert run["data_files"]["history"]["path"] == "data/history.csv"
    assert run["data_files"]["history"]["original_path"] == "data/history.csv"
    assert len(run["data_files"]["history"]["sha256"]) == 64
    assert set(run["summary"]) == {"labour", "material", "delay", "total", "over_budget"}
    assert run["summary"]["total"]["mean"] == pytest.approx(r.samples["total"].mean())
    saved = Model.from_yaml(folder / "model.yaml")
    assert saved.to_dict()["data"]["history"]["path"] == "data/history.csv"
    assert saved.base_dir == folder


def test_save_load_round_trip(tmp_path):
    r = simulate(example(), n=800, seed=9)
    loaded = Result.load(r.save(tmp_path))
    pd.testing.assert_frame_equal(loaded.samples, r.samples)
    assert loaded.info == r.info
    assert loaded.model is not None
    pd.testing.assert_frame_equal(loaded.summary(), r.summary())
    assert loaded.probability("total > 200") == r.probability("total > 200")
    assert loaded.percentile("total", 90) == r.percentile("total", 90)
    assert loaded.confidence_interval("total") == r.confidence_interval("total")
    np.testing.assert_array_equal(loaded.histogram("total").counts, r.histogram("total").counts)
    np.testing.assert_array_equal(loaded.cdf("delay").values, r.cdf("delay").values)
    pd.testing.assert_frame_equal(loaded.convergence("total"), r.convergence("total"))
    assert loaded.is_converged("total") == r.is_converged("total")


def test_loaded_result_reruns_identically_from_any_working_folder(tmp_path, monkeypatch):
    r = simulate(example(), n=600)
    r.save(tmp_path / "saved")
    monkeypatch.chdir(tmp_path)
    loaded = Result.load("saved")
    again = loaded.rerun()
    assert again.seed == r.seed
    pd.testing.assert_frame_equal(again.samples, r.samples)


def test_saved_folder_is_self_contained(tmp_path):
    # the model reads its data from a folder that disappears after saving
    src = tmp_path / "src"
    (src / "data").mkdir(parents=True)
    pd.DataFrame({"days": [1, 2, 2, 5]}).to_parquet(src / "data" / "hist.parquet")
    m = Model.from_dict(
        {
            "name": "moved",
            "data": {"hist": {"path": "data/hist.parquet"}},
            "inputs": {"delay": {"type": "empirical", "data": "hist", "column": "days"}},
            "outputs": {"cost": "delay * 10"},
        },
        base_dir=src,
    )
    r = simulate(m, n=50, seed=2)
    folder = r.save(tmp_path / "out")
    (src / "data" / "hist.parquet").unlink()
    loaded = Result.load(folder)
    pd.testing.assert_frame_equal(loaded.rerun().samples, r.samples)


def test_rerun_refuses_changed_data_file(tmp_path):
    folder = simulate(example(), n=100, seed=1).save(tmp_path)
    loaded = Result.load(folder)
    with (folder / "data" / "history.csv").open("a", encoding="utf-8") as f:
        f.write("P99,1,0.0\n")
    with pytest.raises(ValueError, match="changed since the result was saved"):
        loaded.rerun()


def test_callable_output_is_saved_without_model_yaml(tmp_path):
    m = simple()
    m.add_output("margin", lambda total, rate: 30 - total - rate)
    r = simulate(m, n=300, seed=4)
    assert r.rerun().samples.equals(r.samples)  # in memory the model is still there
    folder = r.save(tmp_path)
    assert not (folder / "model.yaml").exists()
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["model_file"] is None
    assert "margin" in run["model_note"] and "Python callable" in run["model_note"]
    assert "margin" in run["summary"]

    loaded = Result.load(folder)
    assert loaded.model is None
    pd.testing.assert_frame_equal(loaded.samples, r.samples)
    assert loaded.probability("margin > 5") == pytest.approx(np.mean(r.samples["margin"] > 5))
    pd.testing.assert_frame_equal(loaded.summary(), r.summary())
    with pytest.raises(ValueError, match="cannot be rerun.*Python callable"):
        loaded.rerun()


def test_save_over_previous_result_removes_stale_model(tmp_path):
    simulate(simple(), n=10, seed=1).save(tmp_path)
    assert (tmp_path / "model.yaml").exists()
    m = simple().add_output("extra", lambda x: x)
    simulate(m, n=10, seed=1).save(tmp_path)
    assert not (tmp_path / "model.yaml").exists()
    assert Result.load(tmp_path).model is None


def test_run_json_has_no_nan(tmp_path):
    # a constant output gives NaN skewness; run.json must stay valid JSON
    m = Model.from_dict(
        {
            "name": "c",
            "inputs": {"x": {"type": "uniform", "low": 0, "high": 1}},
            "outputs": {"one": "x * 0 + 1"},
        }
    )
    folder = simulate(m, n=20, seed=1).save(tmp_path)
    text = (folder / "run.json").read_text(encoding="utf-8")
    assert "NaN" not in text
    assert json.loads(text)["summary"]["one"]["skewness"] is None


def test_load_missing_folder(tmp_path):
    with pytest.raises(FileNotFoundError, match="run.json"):
        Result.load(tmp_path / "nothing")


# -- example ----------------------------------------------------------------------------


def test_example_model_end_to_end(tmp_path):
    r = simulate(example(), n=10_000, seed=42)
    table = r.summary()
    assert list(table.index) == ["labour", "material", "delay", "total", "over_budget"]
    total = r.samples["total"]
    np.testing.assert_allclose(
        total, r.samples["labour"] + r.samples["material"] + r.samples["delay"] * 12.5
    )
    assert table.loc["total", "mean"] == pytest.approx(total.mean())
    p = r.probability("total > 200")
    assert 0 < p < 1
    assert p == pytest.approx(table.loc["over_budget", "mean"])
    assert r.is_converged("total")
    loaded = Result.load(r.save(tmp_path))
    pd.testing.assert_frame_equal(loaded.rerun().samples, r.samples)


# -- correlated inputs --------------------------------------------------------------------

CORRELATED = {
    "name": "correlated",
    "inputs": {
        "x": {"type": "normal", "mean": 10, "std": 2},
        "y": {"type": "gamma", "shape": 2, "scale": 3},
        "z": {"type": "uniform", "low": 0, "high": 1},
        "rate": 2,
    },
    "correlations": {"pairs": [{"between": ["x", "y"], "value": 0.7}]},
    "outputs": {"total": "x * rate + y", "big": "total > 30"},
}


def correlated(**changes):
    d = json.loads(json.dumps(CORRELATED))
    d["correlations"].update(changes)
    return Model.from_dict(d)


def test_simulate_honours_correlation_and_records_it():
    r = simulate(correlated(), n=20_000, seed=6)
    info = r.info["correlation"]
    assert info == {
        "method": "iman_conover",
        "df": None,
        "names": ["x", "y"],
        "adjusted": False,
        "requested": [[1.0, 0.7], [0.7, 1.0]],
        "used": [[1.0, 0.7], [0.7, 1.0]],
    }
    achieved = r.correlation()
    assert list(achieved.columns) == ["x", "y", "z", "total", "big"]
    assert achieved.loc["x", "y"] == pytest.approx(0.7, abs=0.02)
    assert abs(achieved.loc["x", "z"]) < 0.03
    plain = simulate(Model.from_dict({**CORRELATED, "correlations": None}), n=20_000, seed=6)
    assert plain.info["correlation"] is None
    np.testing.assert_array_equal(r.samples["z"], plain.samples["z"])
    np.testing.assert_array_equal(np.sort(r.samples["x"]), np.sort(plain.samples["x"]))


def test_result_correlation_kinds():
    r = simulate(correlated(), n=3000, seed=2)
    s = r.samples.astype(float)
    sp = r.correlation(names=["x", "y", "big"])
    pe = r.correlation("pearson", names=["x", "y"])
    assert list(sp.columns) == ["x", "y", "big"]
    assert sp.loc["x", "y"] == pytest.approx(s["x"].rank().corr(s["y"].rank()))
    assert sp.loc["x", "big"] == pytest.approx(s["x"].rank().corr(s["big"].rank()))
    assert pe.loc["x", "y"] == pytest.approx(np.corrcoef(s["x"], s["y"])[0, 1])
    with pytest.raises(ValueError, match="kind must be"):
        r.correlation("kendall")
    with pytest.raises(KeyError, match="'nope'"):
        r.correlation(names=["x", "nope"])


def test_adjusted_correlation_runs_and_records_both_matrices():
    pairs = [
        {"between": ["x", "y"], "value": 0.9},
        {"between": ["x", "z"], "value": 0.9},
        {"between": ["y", "z"], "value": -0.9},
    ]
    r = simulate(correlated(pairs=pairs, adjust=True), n=5000, seed=1)
    info = r.info["correlation"]
    assert info["adjusted"] is True
    assert info["requested"][0] == [1.0, 0.9, 0.9]
    assert info["used"] != info["requested"]
    used = np.array(info["used"])
    assert np.linalg.eigvalsh(used).min() > 0
    np.testing.assert_allclose(r.correlation(names=["x", "y", "z"]).to_numpy(), used, atol=0.05)


@pytest.mark.parametrize(
    "changes", [{}, {"method": "gaussian_copula"}, {"method": "t_copula", "df": 3}]
)
def test_save_load_rerun_with_correlation(tmp_path, changes):
    r = simulate(correlated(**changes), n=2000, seed=12)
    folder = r.save(tmp_path)
    saved = Model.from_yaml(folder / "model.yaml")
    assert saved.to_dict()["correlations"] == r.model.to_dict()["correlations"]
    loaded = Result.load(folder)
    assert loaded.info == r.info
    pd.testing.assert_frame_equal(loaded.correlation(), r.correlation())
    pd.testing.assert_frame_equal(loaded.rerun().samples, r.samples)


# -- fitted inputs ---------------------------------------------------------------------------


def test_fitted_inputs_simulate_save_and_rerun(tmp_path):
    rng = np.random.default_rng(8)
    (tmp_path / "src").mkdir()
    pd.DataFrame({"cost": rng.gamma(4, 5, 400), "days": rng.poisson(2, 400)}).to_parquet(
        tmp_path / "src" / "hist.parquet"
    )
    m = Model.from_dict(
        {
            "name": "fitted",
            "data": {"hist": {"path": "hist.parquet"}},
            "inputs": {
                "cost": {"type": "fit", "data": "hist", "column": "cost", "criterion": "bic"},
                "days": {"type": "fit", "data": "hist", "column": "days"},
            },
            "outputs": {"total": "cost + 3 * days"},
        },
        base_dir=tmp_path / "src",
    )
    r = simulate(m, n=3000, seed=10)
    fits = r.info["fits"]
    assert fits["cost"]["family"] == m.fits()["cost"].best_name
    assert fits["cost"]["parameters"] == m.distributions()["cost"].params
    assert fits["cost"]["criterion"] == "bic"
    assert fits["cost"]["n_values"] == 400
    assert fits["days"] == {
        "family": "poisson",
        "parameters": {"rate": pytest.approx(m.fits()["days"].values.mean())},
        "criterion": "aic",
        "n_values": 400,
    }

    folder = r.save(tmp_path / "run")
    saved = yaml_load(folder / "model.yaml")
    assert saved["inputs"]["cost"] == {
        "type": "fit",
        "data": "hist",
        "column": "cost",
        "criterion": "bic",
    }
    loaded = Result.load(folder)
    assert loaded.info == r.info
    assert loaded.model.distributions() == m.distributions()
    pd.testing.assert_frame_equal(loaded.rerun().samples, r.samples)


def test_runs_without_fits_record_an_empty_mapping():
    assert simulate(simple(), n=10, seed=1).info["fits"] == {}


def yaml_load(path):
    import yaml

    return yaml.safe_load(path.read_text(encoding="utf-8"))


# -- negative binomial and metalog inputs ---------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "check"),
    [
        (
            {"type": "negative_binomial", "mean": 2.5, "dispersion": 1.2},
            lambda x: np.all(x >= 0) and np.all(x == np.round(x)),
        ),
        (
            {"type": "metalog", "coefficients": [4.6, 0.14, 0.1], "lower": 0.0},
            lambda x: np.all(x > 0),
        ),
    ],
    ids=["negative_binomial", "metalog"],
)
def test_new_input_types_load_round_trip_simulate_and_rerun(tmp_path, spec, check):
    d = {
        "name": "new_types",
        "inputs": {"x": spec, "base": {"type": "normal", "mean": 100, "std": 10}, "k": 12.5},
        "correlations": {"pairs": [{"between": ["x", "base"], "value": 0.4}]},
        "outputs": {"total": "base + x * k"},
    }
    m = Model.from_dict(d)
    assert m.to_dict() == d
    path = tmp_path / "model.yaml"
    m.to_yaml(path)
    loaded = Model.from_yaml(path)
    assert loaded.to_dict() == d
    assert loaded.distributions() == m.distributions()

    r = simulate(loaded, n=4000, seed=21)
    assert check(r.samples["x"].to_numpy())
    pd.testing.assert_frame_equal(simulate(m, n=4000, seed=21).samples, r.samples)
    pd.testing.assert_frame_equal(r.rerun().samples, r.samples)
    folder = r.save(tmp_path / "run")
    saved = Result.load(folder)
    assert saved.model.distributions() == m.distributions()
    pd.testing.assert_frame_equal(saved.rerun().samples, r.samples)
