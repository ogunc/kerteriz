import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.optimize import linprog

from kerteriz import Model, ModelError, OptimizationResult, optimize, simulate
from kerteriz.model import parse_constraint, write_json_schema

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "production_mix" / "model.yaml"
PROJECT = ROOT / "examples" / "project_cost" / "model.yaml"
SCHEMA = ROOT / "docs" / "model.schema.json"

SPEC = {
    "name": "spec",
    "inputs": {"price": {"type": "normal", "mean": 10, "std": 1}, "rate": 2},
    "decisions": {
        "units_a": {"type": "integer", "low": 0, "high": 200, "value": 50},
        "units_b": {"type": "continuous", "low": 0, "high": 150},
        "supplier": {"type": "choice", "options": [1, 2, 3]},
    },
    "outputs": {
        "profit": "price * (units_a + units_b) - rate * supplier * units_a",
        "machine_hours": "2 * units_a + units_b",
    },
    "optimize": {
        "objective": {"output": "profit", "goal": "maximize"},
        "constraints": ["machine_hours <= 400", "units_a + units_b >= 60"],
    },
}


def spec(**changes):
    d = yaml.safe_load(yaml.safe_dump(SPEC))  # deep copy
    for path, value in changes.items():
        keys = path.split("__")
        target = d
        for key in keys[:-1]:
            target = target[key]
        if value is None:
            del target[keys[-1]]
        else:
            target[keys[-1]] = value
    return d


def continuous(*names, low=-5, high=5, outputs=None):
    return Model.from_dict(
        {
            "name": "c",
            "decisions": {n: {"type": "continuous", "low": low, "high": high} for n in names},
            "outputs": outputs or {},
        }
    )


# -- model: decisions and optimize section ------------------------------------------------------


def test_decisions_load_with_defaults():
    model = Model.from_dict(SPEC)
    assert model.decision_names == ("units_a", "units_b", "supplier")
    assert model.decisions() == {"units_a": 50, "units_b": 75.0, "supplier": 1}
    assert [str(c) for c in model.constraints()] == [
        "machine_hours <= 400",
        "units_a + units_b >= 60",
    ]
    assert "decisions=['units_a', 'units_b', 'supplier']" in repr(model)


def test_integer_default_is_rounded_midpoint():
    model = Model.from_dict(
        {"name": "m", "decisions": {"n": {"type": "integer", "low": 0, "high": 3}}}
    )
    assert model.decisions() == {"n": 2}
    assert isinstance(model.decisions()["n"], int)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"decisions__price": {"type": "continuous", "low": 0, "high": 1}}, "input and a decision"),
        (
            {"decisions__profit": {"type": "continuous", "low": 0, "high": 1}},
            "decision and an output",
        ),
        ({"decisions__1x": {"type": "continuous", "low": 0, "high": 1}}, "not a valid identifier"),
        ({"decisions__units_b__low": 150}, r"low \(150\) must be less than high \(150\)"),
        ({"decisions__units_a__high": -1}, "must be less than high"),
        ({"decisions__units_a__value": 201}, "outside the range"),
        ({"decisions__units_b__value": -0.5}, "outside the range"),
        ({"decisions__units_a__value": 2.5}, "must be whole"),
        ({"decisions__units_a__low": 0.5}, "must be whole"),
        ({"decisions__supplier__options": []}, "at least 1 item"),
        ({"decisions__supplier__options": [1, "two"]}, "options"),
        ({"decisions__supplier__options": [1, 2, 1]}, "option 1 is listed more than once"),
        ({"decisions__supplier__value": 4}, "not one of the options"),
        ({"decisions__supplier__type": "list"}, "supplier"),
        ({"decisions__supplier__step": 1}, "step"),
        ({"optimize__objective__output": "nope"}, "objective output 'nope' is not an output"),
        ({"optimize__objective__goal": "best"}, "goal"),
        ({"optimize__objective__goal": None}, "goal"),
        ({"optimize__constraints": ["machine_hours"]}, "must be one comparison"),
        ({"optimize__constraints": ["machine_hours < 400"]}, "must use <=, >= or =="),
        ({"optimize__constraints": ["machine_hours != 400"]}, "must use <=, >= or =="),
        ({"optimize__constraints": ["0 <= units_a <= 5"]}, "must be one comparison"),
        ({"optimize__constraints": ["hours <= 400"]}, "undefined name"),
        ({"optimize__constraints": ["machine_hours <= x.y"]}, "attribute access"),
    ],
)
def test_validation_errors(changes, match):
    with pytest.raises(ModelError, match=match):
        Model.from_dict(spec(**changes))


def test_optimize_section_needs_decisions():
    d = {
        "name": "plain",
        "inputs": {"x": 1},
        "outputs": {"y": "2 * x"},
        "optimize": {"objective": {"output": "y", "goal": "maximize"}},
    }
    with pytest.raises(ModelError, match="no decisions to optimize"):
        Model.from_dict(d)


def test_constraint_parsing():
    c = parse_constraint("units_a + units_b >= 2 * units_c")
    assert (c.left.source, c.op, c.right.source) == ("units_a + units_b", ">=", "2 * units_c")
    assert c.names == ("units_a", "units_b", "units_c")
    assert repr(c) == "Constraint('units_a + units_b >= 2 * units_c')"
    assert c.slack(10, 4) == 6 and c.violation(10, 4) == 0
    assert c.slack(3, 4) == -1 and c.violation(3, 4) == 1
    eq = parse_constraint("x == 3")
    assert eq.violation(2.5, 3) == 0.5 and eq.slack(3.5, 3) == -0.5


def test_yaml_round_trip(tmp_path):
    model = Model.from_dict(SPEC)
    path = tmp_path / "model.yaml"
    model.to_yaml(path)
    loaded = Model.from_yaml(path)
    assert loaded.to_dict() == model.to_dict() == SPEC
    changed = model.with_decisions({"units_a": 7, "units_b": 1.5, "supplier": 3})
    changed.to_yaml(tmp_path / "changed.yaml")
    again = Model.from_yaml(tmp_path / "changed.yaml")
    assert again.decisions() == {"units_a": 7, "units_b": 1.5, "supplier": 3}
    assert again.to_dict() == changed.to_dict()


def test_schema_file_is_up_to_date_and_describes_decisions(tmp_path):
    fresh = tmp_path / "model.schema.json"
    write_json_schema(fresh)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema == json.loads(fresh.read_text(encoding="utf-8"))
    assert {"decisions", "optimize"} <= set(schema["properties"])
    assert {"IntegerDecisionSpec", "ContinuousDecisionSpec", "ChoiceDecisionSpec"} <= set(
        schema["$defs"]
    )


def test_models_without_decisions_are_unchanged():
    model = Model.from_yaml(PROJECT)
    assert model.decision_names == () and model.decisions() == {} and model.constraints() == []
    assert "decisions" not in model.to_dict() and "optimize" not in model.to_dict()
    assert "decisions" not in repr(model)
    result = simulate(model, n=500, seed=3)
    assert "decisions" not in result.info
    with pytest.raises(ValueError, match="no decisions"):
        optimize(model, objective="total", goal="minimize")


def test_evaluate_uses_current_decisions_and_overrides():
    model = Model.from_dict(SPEC)
    out = model.evaluate({"price": [10.0, 12.0]})
    # units_a 50, units_b 75, supplier 1
    assert out["profit"].tolist() == [10 * 125 - 2 * 50, 12 * 125 - 2 * 50]
    out = model.evaluate({"price": [10.0, 10.0]}, decisions={"units_a": [0, 10], "supplier": 3})
    assert out["machine_hours"].tolist() == [75, 95]
    assert out["profit"].tolist() == [750, 850 - 60]
    with pytest.raises(ModelError, match="unknown decision"):
        model.evaluate({"price": [1.0]}, decisions={"nope": 1})
    with pytest.raises(ModelError, match="equal length"):
        model.evaluate({"price": [1.0, 2.0]}, decisions={"units_a": [1, 2, 3]})


def test_with_decisions():
    model = Model.from_dict(SPEC)
    changed = model.with_decisions({"units_a": 10.0, "supplier": 2})
    assert changed.decisions() == {"units_a": 10, "units_b": 75.0, "supplier": 2}
    assert isinstance(changed.decisions()["units_a"], int)
    assert model.decisions()["units_a"] == 50  # the original is untouched
    assert changed.to_dict()["decisions"]["units_a"]["value"] == 10
    for values, match in [
        ({"nope": 1}, "unknown decision"),
        ({"units_a": 500}, "outside the range"),
        ({"units_a": 1.5}, "must be whole"),
        ({"supplier": 5}, "not one of the options"),
        ({"units_b": "a"}, "must be a number"),
        ({"units_b": True}, "must be a number"),
    ]:
        with pytest.raises(ModelError, match=match):
            model.with_decisions(values)


def test_callable_outputs_see_decisions_and_are_kept():
    model = Model.from_dict(SPEC)
    model.add_output("bonus", lambda units_a, supplier: units_a * supplier)
    changed = model.with_decisions({"units_a": 4, "supplier": 3})
    assert changed.evaluate({"price": [1.0]})["bonus"].tolist() == [12]
    with pytest.raises(ModelError, match="already used"):
        model.add_output("units_a", lambda price: price)


# -- optimizer: known answers -------------------------------------------------------------------


@pytest.mark.parametrize("method", ["evolution", "local"])
def test_unconstrained_quadratic(method):
    model = continuous("x", "y", outputs={"f": "(x - 1) ** 2 + (y + 2) ** 2 + 3"})
    result = optimize(model, method, seed=1, objective="f", goal="minimize")
    assert isinstance(result, OptimizationResult)
    assert result.feasible
    assert result.objective == pytest.approx(3, abs=1e-8)
    assert result.decisions["x"] == pytest.approx(1, abs=1e-4)
    assert result.decisions["y"] == pytest.approx(-2, abs=1e-4)
    assert result.constraints.empty
    assert list(result.constraints.columns) == ["expression", "left", "right", "satisfied", "slack"]


@pytest.mark.parametrize("method", ["evolution", "local"])
def test_linear_problem_matches_linprog(method):
    model = continuous("x", "y", "z", low=0, high=20, outputs={"f": "3 * x + 5 * y + 4 * z"})
    constraints = ["x + 2 * y + z <= 14", "3 * x - y >= 0", "x - y <= 2", "y + 2 * z <= 10"]
    result = optimize(
        model, method, seed=4, objective="f", goal="maximize", constraints=constraints
    )
    reference = linprog(
        c=[-3, -5, -4],
        A_ub=[[1, 2, 1], [-3, 1, 0], [1, -1, 0], [0, 1, 2]],
        b_ub=[14, 0, 2, 10],
        bounds=[(0, 20)] * 3,
    )
    assert reference.status == 0
    assert result.feasible
    assert result.objective == pytest.approx(-reference.fun, rel=1e-6)
    np.testing.assert_allclose(list(result.decisions.values()), reference.x, atol=1e-4)
    assert result.constraints["satisfied"].all()


def test_integer_knapsack_matches_brute_force():
    values = [10, 13, 7, 8, 12, 4]
    weights = [5, 7, 3, 4, 6, 2]
    capacity = 15
    names = [f"take_{i}" for i in range(len(values))]
    model = Model.from_dict(
        {
            "name": "knapsack",
            "decisions": {n: {"type": "integer", "low": 0, "high": 1} for n in names},
            "outputs": {
                "value": " + ".join(f"{v} * {n}" for v, n in zip(values, names, strict=True)),
                "weight": " + ".join(f"{w} * {n}" for w, n in zip(weights, names, strict=True)),
            },
            "optimize": {
                "objective": {"output": "value", "goal": "maximize"},
                "constraints": [f"weight <= {capacity}"],
            },
        }
    )
    best = max(
        sum(v * t for v, t in zip(values, take, strict=True))
        for take in itertools.product([0, 1], repeat=len(values))
        if sum(w * t for w, t in zip(weights, take, strict=True)) <= capacity
    )
    result = optimize(model, seed=7)
    assert result.feasible and result.objective == best
    assert all(v in (0, 1) and isinstance(v, int) for v in result.decisions.values())


@pytest.mark.parametrize(("goal", "expected"), [("maximize", 7), ("minimize", -1)])
def test_choice_picks_the_best_option(goal, expected):
    model = Model.from_dict(
        {
            "name": "choice",
            "decisions": {"pick": {"type": "choice", "options": [3, -1, 7, 2.5]}},
            "outputs": {"f": "pick"},
            "optimize": {"objective": {"output": "f", "goal": goal}},
        }
    )
    result = optimize(model, seed=1)
    assert result.decisions == {"pick": expected}
    assert result.objective == expected
    assert result.model.decisions() == {"pick": expected}


def test_choice_with_a_single_option_and_mixed_types():
    model = Model.from_dict(
        {
            "name": "mixed",
            "decisions": {
                "fixed": {"type": "choice", "options": [4]},
                "n": {"type": "integer", "low": -3, "high": 3},
                "x": {"type": "continuous", "low": 0, "high": 1},
            },
            "outputs": {"f": "fixed * n - (x - 0.25) ** 2"},
            "optimize": {"objective": {"output": "f", "goal": "maximize"}},
        }
    )
    result = optimize(model, seed=2)
    assert result.decisions["fixed"] == 4 and result.decisions["n"] == 3
    assert result.decisions["x"] == pytest.approx(0.25, abs=1e-4)


def test_infeasible_problem_returns_least_violation():
    model = continuous("x", "y", outputs={"f": "(x - 1) ** 2 + y ** 2"})
    result = optimize(
        model, seed=3, objective="f", goal="minimize", constraints=["x + y >= 20", "x <= 4"]
    )
    assert result.feasible is False
    assert "no feasible point found" in result.message
    # the least total violation: x + y as large as possible within x <= 4, that is x = 4, y = 5
    assert result.decisions["x"] == pytest.approx(4, abs=1e-6)
    assert result.decisions["y"] == pytest.approx(5, abs=1e-6)
    table = result.constraints.set_index("expression")
    assert not table.loc["x + y >= 20", "satisfied"]
    assert table.loc["x + y >= 20", "slack"] == pytest.approx(-11, abs=1e-6)
    assert table.loc["x <= 4", "satisfied"]


def test_bounds_and_integrality_are_respected():
    model = Model.from_dict(
        {
            "name": "bounds",
            "decisions": {
                "a": {"type": "integer", "low": -4, "high": 9},
                "b": {"type": "continuous", "low": 0.5, "high": 2.5},
                "c": {"type": "integer", "low": 2, "high": 6},
            },
            # unconstrained optimum far outside the bounds, and a fractional pull on a
            "outputs": {"f": "(a - 3.6) ** 2 + (b - 10) ** 2 + (c + 5) ** 2 + a * b"},
            "optimize": {"objective": {"output": "f", "goal": "minimize"}},
        }
    )
    for seed in range(3):
        result = optimize(model, seed=seed, max_evaluations=3000)
        d = result.decisions
        assert isinstance(d["a"], int) and -4 <= d["a"] <= 9
        assert isinstance(d["c"], int) and d["c"] == 2
        assert 0.5 <= d["b"] <= 2.5
        assert d["b"] == pytest.approx(2.5)
        history = result.history
        assert (history["evaluations"].diff().dropna() >= 0).all()


@pytest.mark.parametrize("method", ["evolution", "local"])
def test_equality_constraint_is_met(method):
    model = continuous("x", "y", outputs={"f": "(x - 1) ** 2 + (y + 2) ** 2"})
    result = optimize(
        model, method, seed=5, objective="f", goal="minimize", constraints=["x + y == 1"]
    )
    assert result.feasible
    row = result.constraints.iloc[0]
    assert abs(row["left"] - row["right"]) <= 1e-6
    assert result.decisions["x"] == pytest.approx(2, abs=1e-4)
    assert result.objective == pytest.approx(2, abs=1e-6)


def test_local_method_needs_continuous_decisions():
    with pytest.raises(ValueError, match="'units_a', 'supplier' are integer or choice"):
        optimize(Model.from_dict(SPEC), "local")


def test_local_method_starts_from_current_values():
    # two local minima; the start decides which one the gradient search finds
    model = continuous("x", outputs={"f": "(x ** 2 - 4) ** 2 + x"})
    left = optimize(model.with_decisions({"x": -3}), "local", objective="f", goal="minimize")
    right = optimize(model.with_decisions({"x": 3}), "local", objective="f", goal="minimize")
    assert left.decisions["x"] < 0 < right.decisions["x"]


# -- optimizer: run settings ---------------------------------------------------------------------


def test_same_seed_gives_identical_results_and_seed_is_recorded():
    model = Model.from_yaml(EXAMPLE)
    a = optimize(model, seed=11, max_evaluations=2000)
    b = optimize(model, seed=11, max_evaluations=2000)
    assert a.seed == 11
    assert a.decisions == b.decisions and a.objective == b.objective
    assert a.evaluations == b.evaluations
    pd.testing.assert_frame_equal(a.history, b.history)
    pd.testing.assert_frame_equal(a.constraints, b.constraints)
    drawn = optimize(model, max_evaluations=500)
    assert isinstance(drawn.seed, int) and drawn.seed >= 0
    again = optimize(model, seed=drawn.seed, max_evaluations=500)
    assert again.decisions == drawn.decisions


@pytest.mark.parametrize("budget", [10, 100, 1000, 3000])
def test_max_evaluations_respected_within_one_population(budget):
    model = Model.from_yaml(EXAMPLE)
    population = 15 * len(model.decision_names)
    result = optimize(model, seed=1, max_evaluations=budget)
    assert result.evaluations <= budget + population
    assert result.history["evaluations"].iloc[-1] == result.evaluations


def test_local_budget_is_a_hard_limit():
    model = continuous("x", "y", outputs={"f": "(x - 1) ** 2 + (y + 2) ** 2 + x * y"})
    result = optimize(model, "local", objective="f", goal="minimize", max_evaluations=5)
    assert result.evaluations <= 5
    assert "budget" in result.message


def test_python_callable_output():
    model = continuous("x", "y", outputs={"g": "x + y"})
    calls = []

    def f(x, y, g):
        calls.append(np.size(x))
        return (x - 0.5) ** 2 + (y - 1.5) ** 2 + 0 * g

    model.add_output("f", f)
    result = optimize(model, seed=3, objective="f", goal="minimize", constraints=["g <= 1"])
    assert set(calls) == {1}  # one call per candidate
    assert result.feasible
    # the objective is flat along the constraint, so the decisions are less exact than it
    assert result.decisions["x"] == pytest.approx(0, abs=1e-3)
    assert result.decisions["y"] == pytest.approx(1, abs=1e-3)
    assert result.objective == pytest.approx(0.5, abs=1e-5)
    local = optimize(model, "local", objective="f", goal="minimize", constraints=["g <= 1"])
    assert local.objective == pytest.approx(0.5, abs=1e-5)


def test_population_is_evaluated_in_one_array_call():
    model = Model.from_dict(SPEC)
    sizes = []
    original = model.evaluate

    def counting(samples, decisions=None):
        sizes.append(len(next(iter(samples.values()))))
        return original(samples, decisions)

    model.evaluate = counting
    optimize(model, seed=1, max_evaluations=500)
    assert max(sizes) >= 15 * 3 - 5  # a population, minus rows already in the cache


def test_inputs_are_held_at_their_means():
    model = Model.from_dict(
        {
            "name": "means",
            "inputs": {"demand": {"type": "triangular", "low": 0, "mode": 30, "high": 90}},
            "decisions": {"order": {"type": "continuous", "low": 0, "high": 100}},
            "outputs": {"shortfall": "(demand - order) ** 2"},
            "optimize": {"objective": {"output": "shortfall", "goal": "minimize"}},
        }
    )
    result = optimize(model, seed=1)
    assert result.inputs == {"demand": pytest.approx(40)}
    assert result.decisions["order"] == pytest.approx(40, abs=1e-4)
    assert "means" in result.note and result.info["note"] == result.note


def test_argument_overrides_and_errors():
    model = Model.from_dict(SPEC)
    hours = optimize(model, seed=1, objective="machine_hours", goal="minimize", constraints=[])
    assert hours.objective == 0 and hours.objective_output == "machine_hours"
    assert hours.goal == "minimize"
    plain = Model.from_dict(spec(optimize=None))
    with pytest.raises(ValueError, match="give the objective"):
        optimize(plain)
    with pytest.raises(ValueError, match="give goal"):
        optimize(plain, objective="profit")
    for kwargs, match in [
        ({"objective": "nope"}, "not an output"),
        ({"goal": "most"}, "goal must be"),
        ({"constraints": "profit >= 0"}, "list of formulas"),
        ({"constraints": ["nope >= 0"]}, "undefined name"),
        ({"constraints": ["profit > 0"]}, "<=, >= or =="),
        ({"method": "grid"}, "method must be"),
        ({"max_evaluations": 0}, "max_evaluations"),
        ({"tolerance": -1.0}, "tolerance"),
        ({"seed": -1}, "seed"),
    ]:
        with pytest.raises(ValueError, match=match):
            optimize(model, **kwargs)
    with pytest.raises(ValueError, match="kerteriz Model"):
        optimize("model.yaml")


# -- result: model, save, simulate --------------------------------------------------------------


def test_result_model_save_and_simulate(tmp_path):
    model = Model.from_yaml(EXAMPLE)
    result = optimize(model, seed=1, max_evaluations=3000)
    assert result.model.decisions() == result.decisions
    assert model.decisions() != result.decisions  # the input model is untouched

    folder = result.save(tmp_path / "run")
    saved = Model.from_yaml(folder / "model.yaml")
    assert saved.decisions() == result.decisions
    assert saved.to_dict()["optimize"] == model.to_dict()["optimize"]
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    info = run["run"]
    assert run["model_file"] == "model.yaml"
    assert info["decisions"] == result.decisions
    assert info["objective"] == {
        "output": "profit",
        "goal": "maximize",
        "value": pytest.approx(result.objective),
    }
    assert info["seed"] == 1 and info["method"] == "evolution"
    assert info["evaluations"] == result.evaluations
    assert info["feasible"] is True and info["message"] == result.message
    assert len(info["constraints"]) == 2 and len(info["history"]) == len(result.history)
    assert info["inputs"]["price_b"] == pytest.approx(70)
    assert "means" in info["note"]

    sim = simulate(result.model, n=2000, seed=5)
    assert sim.info["decisions"] == result.decisions
    hours = 1.5 * result.decisions["units_a"] + 2 * result.decisions["units_b"]
    hours += 3 * result.decisions["units_c"]
    assert np.all(sim.values("machine_hours") == hours)
    assert sim.values("machine_hours")[0] <= 400


def test_save_with_callable_output_skips_model_file(tmp_path):
    model = continuous("x")
    model.add_output("f", lambda x: (x - 1) ** 2)
    result = optimize(model, seed=1, objective="f", goal="minimize", max_evaluations=300)
    folder = result.save(tmp_path / "run")
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert run["model_file"] is None and "Python callables" in run["model_note"]
    assert not (folder / "model.yaml").exists()


def test_save_copies_data_files(tmp_path):
    data = tmp_path / "src" / "data"
    data.mkdir(parents=True)
    pd.DataFrame({"v": [1.0, 2.0, 3.0, 6.0]}).to_csv(data / "obs.csv", index=False)
    model = Model.from_dict(
        {
            "name": "data",
            "data": {"obs": {"path": "data/obs.csv"}},
            "inputs": {"v": {"type": "empirical", "data": "obs", "column": "v"}},
            "decisions": {"x": {"type": "continuous", "low": 0, "high": 10}},
            "outputs": {"f": "(x - v) ** 2"},
            "optimize": {"objective": {"output": "f", "goal": "minimize"}},
        },
        base_dir=tmp_path / "src",
    )
    result = optimize(model, seed=1, max_evaluations=500)
    assert result.decisions["x"] == pytest.approx(3, abs=1e-4)
    folder = result.save(tmp_path / "out")
    assert (folder / "data" / "obs.csv").is_file()
    assert Model.from_yaml(folder / "model.yaml").decisions()["x"] == result.decisions["x"]


# -- the example ---------------------------------------------------------------------------------


def test_example_beats_a_coarse_grid():
    model = Model.from_yaml(EXAMPLE)
    result = optimize(model, seed=1)
    assert result.feasible and result.constraints["satisfied"].all()
    assert len(result.constraints) == 2

    means = {name: dist.mean() for name, dist in model.distributions().items()}
    grid = np.array(
        list(itertools.product(range(0, 201, 10), range(0, 151, 10), range(0, 101, 10), [1, 2, 3])),
        dtype=float,
    )
    n = len(grid)
    out = model.evaluate(
        {name: np.full(n, m) for name, m in means.items()},
        decisions={
            "units_a": grid[:, 0],
            "units_b": grid[:, 1],
            "units_c": grid[:, 2],
            "supplier": grid[:, 3],
        },
    )
    ok = (out["machine_hours"] <= 400) & (out["labour_hours"] <= 300)
    assert ok.any()
    assert result.objective >= out["profit"][ok].max() - 1e-9
    assert result.objective == pytest.approx(
        model.with_decisions(result.decisions).evaluate({name: [m] for name, m in means.items()})[
            "profit"
        ][0]
    )
