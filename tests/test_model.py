import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from kerteriz import Empirical, Model, ModelError, Normal, sample
from kerteriz.model import write_json_schema

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "project_cost" / "model.yaml"
SCHEMA = ROOT / "docs" / "model.schema.json"

BASIC = {
    "name": "basic",
    "description": "hand checked model",
    "inputs": {
        "x": {"type": "uniform", "low": 0, "high": 10},
        "y": {"type": "normal", "mean": 5, "std": 1},
        "rate": 2,
        "fee": 0.5,
    },
    "outputs": {
        "total": "x * rate + y + fee",
        "big": "total > 10",
        "capped": "min(total, 12)",
        "double": "capped * 2",
    },
}


def basic():
    return Model.from_dict(BASIC)


@pytest.fixture
def data_model(tmp_path):
    (tmp_path / "data").mkdir()
    pd.DataFrame({"days": [1, 2, 2, 5], "label": list("abcd")}).to_csv(
        tmp_path / "data" / "hist.csv", index=False
    )
    pd.DataFrame({"cost": [10.0, 20.0, 30.0]}).to_parquet(tmp_path / "data" / "costs.parquet")
    d = {
        "name": "with_data",
        "data": {
            "hist": {"path": "data/hist.csv"},
            "costs": {"path": "data/costs.parquet"},
        },
        "inputs": {
            "delay": {"type": "empirical", "data": "hist", "column": "days"},
            "cost": {"type": "empirical", "data": "costs", "column": "cost"},
            "rate": 10,
        },
        "outputs": {"total": "cost + delay * rate"},
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return path, d


# -- loading and accessors -------------------------------------------------------


def test_from_dict_accessors():
    m = basic()
    assert m.name == "basic"
    assert m.description == "hand checked model"
    assert m.input_names == ("x", "y", "rate", "fee")
    assert m.output_names == ("total", "big", "capped", "double")
    assert m.constants() == {"rate": 2, "fee": 0.5}
    dists = m.distributions()
    assert list(dists) == ["x", "y"]
    assert dists["y"] == Normal(5, 1)


def test_minimal_model():
    m = Model.from_dict({"name": "empty"})
    assert m.distributions() == {}
    assert m.evaluate({}) == {}


def test_from_yaml_with_csv_and_parquet(data_model):
    path, _ = data_model
    m = Model.from_yaml(path)
    dists = m.distributions()
    assert isinstance(dists["delay"], Empirical)
    np.testing.assert_array_equal(dists["delay"].values, [1, 2, 2, 5])
    np.testing.assert_array_equal(dists["cost"].values, [10, 20, 30])
    out = m.evaluate({"delay": np.array([1.0, 5.0]), "cost": np.array([10.0, 30.0])})
    np.testing.assert_array_equal(out["total"], [20.0, 80.0])


def test_data_path_resolves_against_model_folder(data_model, monkeypatch, tmp_path):
    path, _ = data_model
    monkeypatch.chdir(tmp_path.parent)
    assert Model.from_yaml(path).base_dir == path.parent


def test_absolute_data_path(data_model):
    path, d = data_model
    d = json.loads(json.dumps(d))
    d["data"]["hist"]["path"] = str(path.parent / "data" / "hist.csv")
    d["data"]["costs"]["path"] = str(path.parent / "data" / "costs.parquet")
    assert Model.from_dict(d).distributions()["delay"].mean() == 2.5


def test_empirical_with_inline_values():
    m = Model.from_dict({"name": "v", "inputs": {"d": {"type": "empirical", "values": [1, 2, 3]}}})
    assert m.distributions()["d"].mean() == 2.0


# -- round trip ----------------------------------------------------------------------


def test_dict_round_trip():
    m = basic()
    assert m.to_dict() == BASIC
    assert Model.from_dict(m.to_dict()).to_dict() == BASIC


def test_yaml_round_trip(tmp_path):
    m = basic()
    path = tmp_path / "basic.yaml"
    text = m.to_yaml(path)
    assert path.read_text(encoding="utf-8") == text
    assert yaml.safe_load(text) == BASIC
    again = Model.from_yaml(path)
    assert again.to_dict() == BASIC
    assert again.to_yaml() == text


def test_yaml_round_trip_preserves_key_order_and_number_types(tmp_path):
    text = basic().to_yaml()
    assert list(yaml.safe_load(text)["inputs"]) == ["x", "y", "rate", "fee"]
    assert "rate: 2\n" in text
    assert "fee: 0.5\n" in text


def test_example_yaml_round_trip(tmp_path):
    m = Model.from_yaml(EXAMPLE)
    original = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    assert m.to_dict() == original
    assert yaml.safe_load(m.to_yaml()) == original


# -- evaluation ------------------------------------------------------------------


def test_evaluate_against_hand_computed_values():
    m = basic()
    out = m.evaluate({"x": np.array([0.0, 2.0, 5.0]), "y": np.array([4.0, 5.0, 6.0])})
    assert list(out) == ["total", "big", "capped", "double"]
    # total = x * 2 + y + 0.5
    np.testing.assert_allclose(out["total"], [4.5, 9.5, 16.5])
    np.testing.assert_array_equal(out["big"], [False, False, True])
    np.testing.assert_allclose(out["capped"], [4.5, 9.5, 12.0])
    np.testing.assert_allclose(out["double"], [9.0, 19.0, 24.0])
    for v in out.values():
        assert v.shape == (3,)


def test_evaluate_outputs_in_dependency_order_not_file_order():
    m = Model.from_dict(
        {
            "name": "order",
            "inputs": {"x": {"type": "uniform", "low": 0, "high": 1}},
            "outputs": {"c": "b + 1", "b": "a * 2", "a": "x + 1"},
        }
    )
    out = m.evaluate({"x": np.array([1.0, 2.0])})
    assert list(out) == ["c", "b", "a"]
    np.testing.assert_allclose(out["c"], [5.0, 7.0])


def test_constant_output_is_broadcast():
    m = Model.from_dict(
        {
            "name": "const",
            "inputs": {"x": {"type": "uniform", "low": 0, "high": 1}, "k": 4},
            "outputs": {"five": "5", "kk": "k * 2"},
        }
    )
    out = m.evaluate({"x": np.zeros(3)})
    np.testing.assert_array_equal(out["five"], [5, 5, 5])
    np.testing.assert_array_equal(out["kk"], [8, 8, 8])


def test_evaluate_rejects_bad_samples():
    m = basic()
    with pytest.raises(ModelError, match="missing samples.*'y'"):
        m.evaluate({"x": np.zeros(3)})
    with pytest.raises(ModelError, match="unknown or constant.*'rate'"):
        m.evaluate({"x": np.zeros(3), "y": np.zeros(3), "rate": np.zeros(3)})
    with pytest.raises(ModelError, match="equal length"):
        m.evaluate({"x": np.zeros(3), "y": np.zeros(4)})
    with pytest.raises(ModelError, match="1D"):
        m.evaluate({"x": np.zeros((3, 2)), "y": np.zeros((3, 2))})


# -- callable outputs --------------------------------------------------------------


def test_callable_output():
    m = basic()
    m.add_output("margin", lambda total, fee: 20 - total - fee)
    assert m.output_names[-1] == "margin"
    out = m.evaluate({"x": np.array([0.0, 2.0]), "y": np.array([4.0, 5.0])})
    np.testing.assert_allclose(out["margin"], [15.0, 10.0])


def test_callable_output_with_kwargs_gets_all_inputs():
    seen = {}

    def black_box(**kw):
        seen.update(kw)
        return kw["x"] + kw["rate"]

    m = basic().add_output("bb", black_box)
    out = m.evaluate({"x": np.array([1.0]), "y": np.array([2.0])})
    assert set(seen) == {"x", "y", "rate", "fee"}
    np.testing.assert_allclose(out["bb"], [3.0])


def test_callable_can_build_on_callable():
    m = basic()
    m.add_output("a", lambda x: x + 1).add_output("b", lambda a, double: a + double)
    out = m.evaluate({"x": np.array([0.0]), "y": np.array([4.0])})
    np.testing.assert_allclose(out["b"], [1.0 + 9.0])


def test_callable_output_cannot_be_written_to_yaml(tmp_path):
    m = basic().add_output("margin", lambda total: -total)
    with pytest.raises(ModelError, match="'margin'.*Python callables.*cannot be written to YAML"):
        m.to_yaml(tmp_path / "x.yaml")
    assert not (tmp_path / "x.yaml").exists()
    assert "margin" not in m.to_dict()["outputs"]


@pytest.mark.parametrize(
    ("name", "fn", "match"),
    [
        ("total", lambda x: x, "already used"),
        ("x", lambda x: x, "already used"),
        ("1bad", lambda x: x, "not a valid identifier"),
        ("new", lambda nope: nope, "'nope' do not name an input, decision or output"),
        ("new", lambda new: new, "circular reference"),
        ("new", 42, "must be callable"),
        ("new", lambda x, /: x, "positional only"),
    ],
)
def test_callable_output_errors(name, fn, match):
    with pytest.raises(ModelError, match=match):
        basic().add_output(name, fn)


def test_callable_wrong_shape():
    m = basic().add_output("bad", lambda x: np.zeros(7))
    with pytest.raises(ModelError, match="'bad' has shape"):
        m.evaluate({"x": np.zeros(3), "y": np.zeros(3)})


# -- validation errors ---------------------------------------------------------------


def _with(**changes):
    d = json.loads(json.dumps(BASIC))
    for key, value in changes.items():
        d[key] = value
    return d


@pytest.mark.parametrize(
    ("d", "match"),
    [
        # unknown keys
        (_with(extra=1), "extra: Extra inputs are not permitted"),
        (_with(data={"h": {"path": "a.csv", "sep": ";"}}), "data.h.sep"),
        ({"description": "no name"}, "name: Field required"),
        (_with(outputs={"t": 1}), "outputs.t"),
        # names
        (_with(inputs={"1x": 1}), "input name '1x' is not a valid identifier"),
        (_with(inputs={"my-x": 1}), "'my-x' is not a valid identifier"),
        (_with(inputs={"class": 1}), "'class' is not a valid identifier"),
        (_with(outputs={"sqrt": "1"}), "output name 'sqrt' is reserved"),
        (
            _with(inputs={"a": 1}, outputs={"a": "2"}),
            "'a' used for both an input and an output",
        ),
        # undefined names
        (_with(outputs={"t": "x + nope"}), "output 't' uses undefined name.*'nope'"),
        # cycles
        (_with(outputs={"t": "t + 1"}), "circular reference between outputs: t -> t"),
        (
            _with(outputs={"a": "b + x", "b": "c", "c": "a"}),
            "circular reference between outputs: .*a.*b.*c|circular reference",
        ),
        # bad expressions
        (_with(outputs={"t": "x.real"}), "output 't': attribute access"),
        # distributions
        (
            _with(inputs={"x": {"type": "normal", "mean": 1, "std": -1}}),
            "input 'x': std must be > 0",
        ),
        (_with(inputs={"x": {"type": "normal", "mean": 1}}), "input 'x': invalid parameters"),
        (_with(inputs={"x": {"type": "normal", "mean": 1, "std": 1, "foo": 2}}), "input 'x'"),
        (
            _with(inputs={"x": {"type": "lognormalish"}}),
            "input 'x': .*unknown distribution type 'lognormalish'",
        ),
        (_with(inputs={"x": {"low": 1}}), "input 'x': .*must contain a 'type' key"),
        (_with(inputs={"x": True}), "input 'x': got True"),
        (_with(inputs={"x": "3"}), "input 'x': got '3'"),
        (_with(inputs={"x": float("inf")}), "constant must be finite"),
        # empirical inputs
        (
            _with(inputs={"d": {"type": "empirical", "data": "nope", "column": "c"}}),
            "input 'd': data source 'nope' is not defined",
        ),
        (
            _with(inputs={"d": {"type": "empirical", "data": "nope"}}),
            "needs both 'data' and 'column'",
        ),
    ],
)
def test_validation_errors(d, match):
    with pytest.raises(ModelError, match=match):
        Model.from_dict(d)


@pytest.mark.parametrize(
    ("value", "parts"),
    [
        ("abc", ["got 'abc' (str)", "expected a number (constant) or a distribution dict"]),
        ([1, 2], ["got [1, 2] (list)", "expected a number"]),
        (None, ["got None (NoneType)", "expected a number"]),
        (True, ["got True (bool)", "expected a number"]),
        (
            {"type": "nope", "mean": 1},
            [
                "got {'type': 'nope', 'mean': 1} (dict)",
                "unknown distribution type 'nope'",
                "known types: ",
            ],
        ),
        ({"mean": 1}, ["got {'mean': 1} (dict)", "distribution dict must contain a 'type' key"]),
        ({"type": 3}, ["distribution 'type' must be a string, got 3"]),
    ],
)
def test_invalid_input_error_is_short_and_specific(value, parts):
    with pytest.raises(ModelError) as info:
        Model.from_dict(_with(inputs={"x": value}))
    message = str(info.value)
    assert message.startswith("input 'x': ")
    assert "\n" not in message
    for part in parts:
        assert part in message
    # no pydantic union noise
    assert "DistributionSpec" not in message
    assert "valid integer" not in message


def test_invalid_input_error_from_yaml(tmp_path):
    path = tmp_path / "model.yaml"
    path.write_text("name: m\ninputs:\n  cost: {type: normall, mean: 1, std: 2}\n", "utf-8")
    with pytest.raises(ModelError, match=r"^input 'cost': .*unknown distribution type 'normall'"):
        Model.from_yaml(path)


def test_long_invalid_input_is_truncated():
    with pytest.raises(ModelError) as info:
        Model.from_dict(_with(inputs={"x": "a" * 500}))
    assert len(str(info.value)) < 200


CORRELATED = {
    **BASIC,
    "inputs": {**BASIC["inputs"], "z": {"type": "gamma", "shape": 2, "scale": 1}},
    "correlations": {
        "method": "t_copula",
        "df": 4,
        "pairs": [
            {"between": ["x", "y"], "value": 0.5},
            {"between": ["z", "x"], "value": -0.3},
        ],
    },
}


def _correlated(**changes):
    d = json.loads(json.dumps(CORRELATED))
    d["correlations"].update(changes)
    return d


def test_correlation_from_model():
    m = Model.from_dict(CORRELATED)
    c = m.correlation()
    assert c.names == ("x", "y", "z")  # input order, not pair order
    assert c.method == "t_copula" and c.df == 4
    np.testing.assert_array_equal(c.matrix, [[1, 0.5, -0.3], [0.5, 1, 0], [-0.3, 0, 1]])
    assert not c.adjusted
    assert basic().correlation() is None


def test_correlation_defaults():
    d = _correlated()
    d["correlations"] = {"pairs": [{"between": ["x", "y"], "value": 0.2}]}
    c = Model.from_dict(d).correlation()
    assert c.method == "iman_conover" and c.df is None and c.names == ("x", "y")


def test_correlation_yaml_round_trip(tmp_path):
    m = Model.from_dict(CORRELATED)
    path = tmp_path / "m.yaml"
    m.to_yaml(path)
    again = Model.from_yaml(path)
    assert again.to_dict() == m.to_dict() == CORRELATED
    assert again.correlation() == m.correlation()


def test_correlation_adjust_in_model():
    pairs = [
        {"between": ["x", "y"], "value": 0.9},
        {"between": ["x", "z"], "value": 0.9},
        {"between": ["y", "z"], "value": -0.9},
    ]
    with pytest.raises(ModelError, match="correlations: .*not positive semidefinite.*adjust"):
        Model.from_dict(_correlated(method="iman_conover", df=None, pairs=pairs))
    d = _correlated(method="iman_conover", pairs=pairs, adjust=True)
    del d["correlations"]["df"]
    c = Model.from_dict(d).correlation()
    assert c.adjusted
    np.testing.assert_array_equal(c.requested[0], [1, 0.9, 0.9])


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"pairs": [{"between": ["x", "rate"], "value": 0.5}]}, "'rate' is a constant"),
        ({"pairs": [{"between": ["x", "total"], "value": 0.5}]}, "'total' is not an input"),
        ({"pairs": [{"between": ["x", "nope"], "value": 0.5}]}, "'nope' is not an input"),
        ({"pairs": [{"between": ["x", "x"], "value": 0.5}]}, "paired with itself"),
        (
            {
                "pairs": [
                    {"between": ["x", "y"], "value": 0.5},
                    {"between": ["y", "x"], "value": 0.1},
                ]
            },
            "given more than once",
        ),
        ({"pairs": [{"between": ["x", "y"], "value": 1.2}]}, "less than or equal to 1"),
        ({"pairs": [{"between": ["x", "y"], "value": "0.5"}]}, "valid number"),
        ({"pairs": [{"between": ["x", "y"], "value": True}]}, "valid number"),
        ({"pairs": [{"between": ["x"], "value": 0.5}]}, "correlations.pairs.0.between"),
        ({"pairs": [{"between": ["x", "y"], "value": 0.5, "kind": 1}]}, "kind"),
        ({"pairs": []}, "correlations.pairs"),
        ({"method": "copula"}, "correlations.method"),
        ({"df": None}, "needs 'df'"),
        ({"df": -1}, "correlations.df"),
        ({"method": "gaussian_copula"}, "applies to 't_copula' only"),
        ({"adjust": "yes"}, "correlations.adjust"),
        ({"extra": 1}, "correlations.extra"),
    ],
)
def test_correlation_validation_errors(changes, match):
    with pytest.raises(ModelError, match=match):
        Model.from_dict(_correlated(**changes))


# -- fitted inputs ---------------------------------------------------------------------------


@pytest.fixture
def fit_model(tmp_path):
    rng = np.random.default_rng(5)
    pd.DataFrame(
        {
            "cost": np.round(rng.lognormal(4, 0.3, 300), 3),
            "days": rng.poisson(3, 300),
            "neg": rng.normal(0, 1, 300),
        }
    ).to_csv(tmp_path / "hist.csv", index=False)
    d = {
        "name": "fitted",
        "data": {"hist": {"path": "hist.csv"}},
        "inputs": {
            "cost": {
                "type": "fit",
                "data": "hist",
                "column": "cost",
                "candidates": ["normal", "lognormal", "gamma"],
                "criterion": "bic",
            },
            "days": {"type": "fit", "data": "hist", "column": "days"},
            "rate": 10,
        },
        "correlations": {"pairs": [{"between": ["cost", "days"], "value": 0.3}]},
        "outputs": {"total": "cost + days * rate"},
    }
    path = tmp_path / "model.yaml"
    path.write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")
    return path, d


def test_fit_input_resolves_on_load(fit_model):
    from kerteriz import FitResult, LogNormal, Poisson, fit

    path, _ = fit_model
    m = Model.from_yaml(path)
    dists = m.distributions()
    assert isinstance(dists["cost"], LogNormal)
    assert isinstance(dists["days"], Poisson)
    fits = m.fits()
    assert set(fits) == {"cost", "days"}
    assert isinstance(fits["cost"], FitResult)
    assert fits["cost"].criterion == "bic"
    assert list(fits["cost"].table.index) == ["lognormal", "gamma", "normal"]
    table = pd.read_csv(path.parent / "hist.csv")
    direct = fit(table["cost"], ["normal", "lognormal", "gamma"], "bic")
    assert dists["cost"] == direct.best
    assert m.correlation().names == ("cost", "days")
    assert basic().fits() == {}


def test_fit_input_round_trips_as_specification(fit_model, tmp_path):
    path, d = fit_model
    m = Model.from_yaml(path)
    written = yaml.safe_load(m.to_yaml())
    assert written == d
    assert written["inputs"]["cost"]["type"] == "fit"
    assert "mu" not in written["inputs"]["cost"]
    copy = tmp_path / "copy.yaml"
    m.to_yaml(copy)
    assert Model.from_yaml(copy).distributions() == m.distributions()


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        ({"type": "fit", "data": "hist"}, "fit needs both 'data' and 'column'"),
        ({"type": "fit", "column": "cost"}, "fit needs both 'data' and 'column'"),
        ({"type": "fit", "data": "nope", "column": "cost"}, "data source 'nope' is not defined"),
        ({"type": "fit", "data": "hist", "column": "nope"}, "column 'nope' not found"),
        (
            {"type": "fit", "data": "hist", "column": "cost", "candidates": ["normal", "gauss"]},
            "input 'x': column 'cost': unknown candidate",
        ),
        ({"type": "fit", "data": "hist", "column": "cost", "candidates": "normal"}, "a list"),
        ({"type": "fit", "data": "hist", "column": "cost", "criterion": "r2"}, "criterion"),
        ({"type": "fit", "data": "hist", "column": "cost", "bins": 5}, "unknown key.*bins"),
        (
            {"type": "fit", "data": "hist", "column": "neg", "candidates": ["gamma"]},
            "no candidate family could be fitted",
        ),
    ],
)
def test_fit_input_errors(fit_model, spec, match):
    path, d = fit_model
    d = json.loads(json.dumps(d))
    d["inputs"] = {"x": spec}
    d.pop("correlations")
    d["outputs"] = {"t": "x * 2"}
    with pytest.raises(ModelError, match=match):
        Model.from_dict(d, base_dir=path.parent)


def test_empirical_missing_column(data_model):
    path, d = data_model
    d["inputs"]["delay"]["column"] = "dayz"
    with pytest.raises(ModelError, match="input 'delay': column 'dayz' not found.*hist.csv"):
        Model.from_dict(d, base_dir=path.parent)


def test_empirical_non_numeric_column(data_model):
    path, d = data_model
    d["inputs"]["delay"]["column"] = "label"
    with pytest.raises(ModelError, match="not numeric"):
        Model.from_dict(d, base_dir=path.parent)


def test_empirical_missing_file(data_model):
    path, d = data_model
    d["data"]["hist"]["path"] = "data/missing.csv"
    with pytest.raises(ModelError, match="input 'delay': data file not found.*missing.csv"):
        Model.from_dict(d, base_dir=path.parent)


def test_empirical_values_and_data_together(data_model):
    path, d = data_model
    d["inputs"]["delay"]["values"] = [1, 2]
    with pytest.raises(ModelError, match="either 'values' or 'data' and 'column'"):
        Model.from_dict(d, base_dir=path.parent)


def test_empirical_column_with_missing_values(tmp_path):
    pd.DataFrame({"v": [1.0, None, 3.0]}).to_csv(tmp_path / "h.csv", index=False)
    d = {
        "name": "nan",
        "data": {"h": {"path": "h.csv"}},
        "inputs": {"v": {"type": "empirical", "data": "h", "column": "v"}},
    }
    with pytest.raises(ModelError, match="input 'v'.*finite"):
        Model.from_dict(d, base_dir=tmp_path)


def test_yaml_duplicate_keys_rejected(tmp_path):
    path = tmp_path / "dup.yaml"
    path.write_text("name: d\ninputs:\n  a: 1\n  a: 2\n", encoding="utf-8")
    with pytest.raises(ModelError, match="duplicate key 'a'"):
        Model.from_yaml(path)


def test_yaml_errors(tmp_path):
    with pytest.raises(ModelError, match="model file not found"):
        Model.from_yaml(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: [unclosed\n", encoding="utf-8")
    with pytest.raises(ModelError, match="invalid YAML"):
        Model.from_yaml(bad)
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ModelError, match="mapping at the top level"):
        Model.from_yaml(bad)


def test_from_dict_requires_mapping():
    with pytest.raises(ModelError, match="must be a mapping"):
        Model.from_dict(["name"])


def test_model_error_is_value_error():
    assert issubclass(ModelError, ValueError)


# -- example and schema ----------------------------------------------------------


def test_example_model_loads_and_evaluates_with_sampling():
    m = Model.from_yaml(EXAMPLE)
    assert m.name == "project_cost"
    assert list(m.distributions()) == ["labour", "material", "delay"]
    assert m.constants() == {"rate": 12.5}
    draws = sample(m.distributions(), 10000, method="lhs", seed=42)
    out = m.evaluate(draws)
    expected = draws["labour"] + draws["material"] + draws["delay"] * 12.5
    np.testing.assert_allclose(out["total"], expected)
    np.testing.assert_array_equal(out["over_budget"], expected > 200)
    delay = m.distributions()["delay"]
    assert m.fits()["delay"].best_name == "negative_binomial"  # overdispersed delay days
    history = pd.read_csv(EXAMPLE.parent / "data" / "history.csv")
    assert delay.mean() == pytest.approx(history["delay_days"].mean())
    assert np.all(draws["delay"] == np.round(draws["delay"]))
    assert out["total"].mean() == pytest.approx(
        m.distributions()["labour"].mean() + 50 + delay.mean() * 12.5, rel=0.01
    )


def test_example_data_has_about_30_rows():
    table = pd.read_csv(EXAMPLE.parent / "data" / "history.csv")
    assert 25 <= len(table) <= 40
    assert "delay_days" in table.columns


def test_json_schema_shape():
    schema = Model.json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {
        "name",
        "description",
        "data",
        "inputs",
        "correlations",
        "decisions",
        "outputs",
        "optimize",
    }
    assert schema["required"] == ["name"]


def test_json_schema_file_is_up_to_date(tmp_path):
    fresh = tmp_path / "model.schema.json"
    write_json_schema(fresh)
    assert json.loads(SCHEMA.read_text(encoding="utf-8")) == json.loads(
        fresh.read_text(encoding="utf-8")
    ), "docs/model.schema.json is out of date; regenerate it with kerteriz.model.write_json_schema"
