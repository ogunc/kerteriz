import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from scipy.optimize import linprog

from kerteriz import Model, ModelError, OptimizationResult, frontier, optimize, simulate
from kerteriz.model import parse_constraint, write_json_schema
from kerteriz.optimization import search_samples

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


# -- optimization under uncertainty --------------------------------------------------------------

ORDER = ROOT / "examples" / "order_quantity" / "model.yaml"

STOCH = {
    "name": "stoch",
    "inputs": {"demand": {"type": "normal", "mean": 100, "std": 10}, "rate": 2},
    "decisions": {
        "q": {"type": "continuous", "low": 0, "high": 200},
        "shift": {"type": "integer", "low": 0, "high": 3},
    },
    "outputs": {"profit": "rate * min(q, demand) - q", "hours": "2 * q + shift"},
    "optimize": {
        "objective": {"output": "profit", "goal": "maximize", "statistic": "mean"},
        "constraints": [
            "prob(profit < 0) <= 0.05",
            "p95(hours) <= 400",
            "q + shift >= 10",
            "2 * mean(profit) - shift >= 1",
        ],
        "simulation": {"n": 500, "method": "lhs", "seed": 1},
    },
}


def stoch(**changes):
    d = yaml.safe_load(yaml.safe_dump(STOCH))  # deep copy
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


def order_model(extra_outputs=None):
    d = Model.from_yaml(ORDER).to_dict()
    d["outputs"].update(extra_outputs or {"quantity": "order_quantity"})
    return Model.from_dict(d, base_dir=ORDER.parent)


def order_profit(samples, q):
    """Profit of the order quantity example for quantities ``q`` (k, 1) on the samples."""
    return (
        samples["price"] * np.minimum(q, samples["demand"])
        + samples["salvage"] * np.maximum(q - samples["demand"], 0)
        - samples["unit_cost"] * q
    )


ALLOCATION = {
    "name": "allocation",
    "inputs": {
        "return_a": {"type": "normal", "mean": 0.10, "std": 0.20},
        "return_b": {"type": "normal", "mean": 0.06, "std": 0.10},
    },
    "correlations": {
        "method": "gaussian_copula",
        "pairs": [{"between": ["return_a", "return_b"], "value": 0.3}],
    },
    "decisions": {
        "weight_a": {"type": "continuous", "low": 0, "high": 1, "value": 0.5},
        "weight_b": {"type": "continuous", "low": 0, "high": 1, "value": 0.5},
    },
    "outputs": {"portfolio": "weight_a * return_a + weight_b * return_b"},
    "optimize": {
        "objective": {"output": "portfolio", "goal": "maximize", "statistic": "mean"},
        "constraints": ["weight_a + weight_b <= 1"],
        "simulation": {"n": 2000, "method": "lhs", "seed": 3},
    },
}


def test_models_without_statistics_behave_as_before():
    model = Model.from_yaml(EXAMPLE)
    result = optimize(model, seed=42)
    # the numbers documented for the deterministic optimizer
    assert result.decisions == {"units_a": 120, "units_b": 71, "units_c": 26, "supplier": 3}
    assert result.objective == pytest.approx(6398.933333333332, rel=1e-12)
    assert result.stochastic is False and result.simulation is None
    assert result.objective_label == "profit" and result.statistic is None
    assert result.model_runs == result.evaluations
    assert list(result.constraints.columns) == ["expression", "left", "right", "satisfied", "slack"]
    assert "stochastic" not in result.info and "model_runs" not in result.info
    assert set(result.info["objective"]) == {"output", "goal", "value"}
    assert result.inputs["price_b"] == pytest.approx(70) and "means" in result.note
    for kwargs in ({"n": 100}, {"sampling": "mc"}, {"simulation_seed": 1}, {"verify_seed": 2}):
        with pytest.raises(ValueError, match="apply only when"):
            optimize(model, seed=1, max_evaluations=10, **kwargs)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"optimize__objective__statistic": "p101"}, "statistic must be 'mean', 'std'"),
        ({"optimize__objective__statistic": "median"}, "statistic must be 'mean', 'std'"),
        ({"optimize__objective__statistic": 5}, "statistic"),
        ({"optimize__objective__probability": "profit > 1"}, "either an output or a probab"),
        (
            {"optimize__objective__output": None, "optimize__objective__probability": "q > 1"},
            "a probability objective takes no statistic",
        ),
        (
            {"optimize__objective__output": None, "optimize__objective__statistic": None},
            "needs an output or a probability",
        ),
        (
            {
                "optimize__objective__output": None,
                "optimize__objective__statistic": None,
                "optimize__objective__probability": "profit + 1",
            },
            "must be a condition",
        ),
        (
            {
                "optimize__objective__output": None,
                "optimize__objective__statistic": None,
                "optimize__objective__probability": "loss > 1",
            },
            "undefined name",
        ),
        (
            {
                "optimize__objective__output": None,
                "optimize__objective__statistic": None,
                "optimize__objective__probability": "mean(profit) > 1",
            },
            r"statistic function mean\(\) is only allowed in optimization constraints",
        ),
        ({"optimize__constraints": ["profit >= 0"]}, r"uses the uncertain 'profit' outside"),
        ({"optimize__constraints": ["profit >= 0"]}, r"wrap it in mean\(\.\.\.\)"),
        ({"optimize__constraints": ["mean(profit) + demand >= 0"]}, "move it inside"),
        ({"optimize__constraints": ["mean(profit) >= demand"]}, r"uses the uncertain 'demand'"),
        ({"optimize__constraints": ["max(mean(profit), 1) >= 0"]}, r"inside max\(\)"),
        ({"optimize__constraints": ["mean(mean(profit)) >= 0"]}, "cannot be nested"),
        ({"optimize__constraints": ["mean(p95(profit) + 1) >= 0"]}, "cannot be nested"),
        ({"optimize__constraints": ["prob(profit < 0 and mean(q) > 1) <= 1"]}, "nested"),
        ({"optimize__constraints": ["where(q > 1, mean(profit), 0) >= 0"]}, r"inside where"),
        ({"optimize__constraints": ["(not prob(profit < 0)) >= 0"]}, "inside 'not'"),
        ({"optimize__constraints": ["(mean(profit) > 1) >= 0"]}, "inside a comparison"),
        ({"optimize__constraints": ["prob(profit + 1) <= 0.1"]}, "needs a condition"),
        ({"optimize__constraints": ["p101(profit) <= 1"]}, "p0 to p100"),
        ({"optimize__constraints": ["mean(profit, q) <= 1"]}, "exactly 1 argument"),
        ({"optimize__constraints": ["mean() <= 1"]}, "exactly 1 argument"),
        ({"optimize__constraints": ["mean(loss) <= 1"]}, "undefined name"),
        ({"optimize__constraints": ["median(profit) <= 1"]}, "unknown function 'median'"),
        ({"optimize__constraints": ["mean(profit) < 1"]}, "must use <=, >= or =="),
        (
            {"optimize__objective__statistic": None},
            "objective 'profit' depends on uncertain inputs",
        ),
        (
            {
                "optimize__objective__statistic": None,
                "optimize__constraints": ["q + shift >= 10"],
            },
            "simulation settings are used only",
        ),
        ({"optimize__simulation__n": 0}, "greater than or equal to 1"),
        ({"optimize__simulation__n": 1.5}, "simulation.n"),
        ({"optimize__simulation__method": "sobol"}, "'lhs' or 'mc'"),
        ({"optimize__simulation__seed": -1}, "greater than or equal to 0"),
        ({"optimize__simulation__size": 10}, "size"),
        ({"outputs__avg": "mean(profit)"}, "only allowed in optimization constraints"),
    ],
)
def test_statistic_validation_errors(changes, match):
    with pytest.raises(ModelError, match=match):
        Model.from_dict(stoch(**changes))


def test_statistic_forms_that_are_allowed():
    model = Model.from_dict(STOCH)
    statistical = [c.statistical for c in model.constraints()]
    assert statistical == [True, True, False, True]
    c = model.constraints()[3]
    assert c.left.statistics == ("mean",) and c.left.outer_names == ("shift",)
    # a probability objective, a deterministic objective with statistic constraints, a percentile
    for objective in (
        {"probability": "profit > 50 and q < 150", "goal": "maximize"},
        {"output": "hours", "goal": "minimize"},
        {"output": "profit", "goal": "maximize", "statistic": "p2.5"},
        {"output": "profit", "goal": "maximize", "statistic": "std"},
    ):
        Model.from_dict(stoch(optimize__objective=objective))
    # arithmetic between statistics, numbers and decisions
    Model.from_dict(stoch(optimize__constraints=["-mean(profit) * (1 + p5(q)) / shift <= 0"]))
    # inputs, decisions and outputs named like statistic functions are plain names
    Model.from_dict(
        {
            "name": "names",
            "inputs": {"mean": {"type": "normal", "mean": 0, "std": 1}, "p10": 2},
            "decisions": {"std": {"type": "continuous", "low": 0, "high": 1}},
            "outputs": {"prob": "mean + p10 * std"},
            "optimize": {
                "objective": {"output": "prob", "goal": "maximize", "statistic": "mean"},
                "constraints": ["p10(prob) >= std - 5", "mean(mean) <= p10"],
            },
        }
    )


def test_optimize_argument_errors_under_uncertainty():
    model = Model.from_dict(STOCH)
    for kwargs, match in [
        ({"n": 0}, "n must be a positive integer"),
        ({"sampling": "sobol"}, "sampling must be one of"),
        ({"simulation_seed": -2}, "seed"),
        ({"verify_n": 0}, "verify_n"),
        ({"chunk_size": 0}, "chunk_size"),
        ({"verify_seed": 1}, "verify_seed must differ"),
        ({"statistic": "median"}, "statistic must be"),
        ({"objective": "std(profit) + demand"}, "outside a statistic"),
        ({"objective": "profit + 1"}, "statistic expression such as"),
        ({"objective": "std(profit)", "statistic": "mean"}, "give no statistic"),
        ({"objective": "profit", "probability": "profit > 1"}, "not both"),
        ({"statistic": "mean", "probability": "profit > 1"}, "takes no statistic"),
        ({"probability": "profit + 1"}, "must be a condition"),
        ({"probability": "loss > 1"}, "undefined name"),
        ({"constraints": ["mean(loss) >= 1"]}, "undefined name"),
        ({"constraints": ["profit >= 1"]}, "wrap it"),
        ({"constraints": ["prob(profit) <= 0.1"]}, "needs a condition with true/false values"),
    ]:
        with pytest.raises(ValueError, match=match):
            optimize(model, seed=1, max_evaluations=50, **kwargs)
    numeric = Model.from_dict(stoch(outputs__flag="where(profit > 0, 1, 0)"))
    with pytest.raises(ValueError, match="must give true/false values"):
        optimize(numeric, seed=1, max_evaluations=50, probability="flag")


def test_statistics_yaml_round_trip_and_schema(tmp_path):
    model = Model.from_dict(STOCH)
    model.to_yaml(tmp_path / "model.yaml")
    loaded = Model.from_yaml(tmp_path / "model.yaml")
    assert loaded.to_dict() == model.to_dict() == STOCH
    probability = Model.from_dict(
        stoch(optimize__objective={"probability": "profit > 50", "goal": "maximize"})
    )
    probability.to_yaml(tmp_path / "probability.yaml")
    assert Model.from_yaml(tmp_path / "probability.yaml").to_dict() == probability.to_dict()

    fresh = tmp_path / "model.schema.json"
    write_json_schema(fresh)
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema == json.loads(fresh.read_text(encoding="utf-8"))
    assert {"statistic", "probability", "output"} <= set(
        schema["$defs"]["ObjectiveSpec"]["properties"]
    )
    assert "simulation" in schema["$defs"]["OptimizeSpec"]["properties"]
    assert {"n", "method", "seed"} == set(schema["$defs"]["SimulationSpec"]["properties"])


def test_order_quantity_mean_profit_matches_the_critical_ratio():
    model = Model.from_yaml(ORDER)
    result = optimize(model, seed=1)
    assert result.stochastic and result.feasible
    assert result.objective_label == "mean(profit)" and result.statistic == "mean"
    # critical ratio (price - cost) / (price - salvage) with mean prices, independent of demand
    ratio = (12 - 5) / (12 - 2)
    closed = stats.norm.ppf(ratio, 500, 100)
    # over seeds the optimum of 1000 samples varies by about 0.4 units; allow five times that
    assert result.decisions["order_quantity"] == pytest.approx(closed, abs=2.0)
    # the local method finds the same optimum from the model's current value
    local = optimize(model, "local", seed=1)
    assert local.decisions["order_quantity"] == pytest.approx(closed, abs=2.0)
    assert local.objective == pytest.approx(result.objective, rel=1e-6)


def test_smallest_quantity_for_a_service_level_is_the_95th_percentile():
    model = order_model()
    result = optimize(
        model,
        seed=2,
        objective="quantity",
        goal="minimize",
        constraints=["prob(demand > order_quantity) <= 0.05"],
    )
    assert result.feasible and result.objective_label == "quantity"
    q = result.decisions["order_quantity"]
    demand = np.sort(search_samples(model, 1000, "lhs", 1)["demand"])
    # in sample: just above the 950th of 1000 sorted demands
    assert demand[949] <= q < demand[949] + 0.01
    assert result.constraints.loc[0, "left"] == pytest.approx(0.05)
    # the Latin hypercube puts that sample within one 1/1000 stratum of the true percentile,
    # about 1 unit wide here
    assert q == pytest.approx(stats.norm.ppf(0.95, 500, 100), abs=1.0)


@pytest.mark.parametrize("form", ["p10", "probability"])
def test_percentile_and_probability_objectives_match_a_grid_search(form):
    model = Model.from_yaml(ORDER)
    if form == "p10":
        result = optimize(model, seed=1, statistic="p10")
    else:
        result = optimize(model, seed=1, probability="profit > 2800")
    samples = search_samples(model, 1000, "lhs", 1)
    grid = np.linspace(0, 1000, 4001)[:, None]
    profit = order_profit(samples, grid)
    values = np.percentile(profit, 10, axis=1) if form == "p10" else (profit > 2800).mean(axis=1)
    q = result.decisions["order_quantity"]
    at_q = order_profit(samples, np.array([[q]]))[0]
    direct = np.percentile(at_q, 10) if form == "p10" else (at_q > 2800).mean()
    assert result.objective == pytest.approx(direct, rel=1e-12)
    # at least as good as every grid point (the optimum may lie between grid points)
    assert result.objective >= values.max() - 1e-9
    if form == "p10":
        assert result.objective_label == "p10(profit)"
        assert q == pytest.approx(grid[values.argmax(), 0], abs=0.5)
    else:
        assert result.objective_label == "prob(profit > 2800)"
        assert result.probability == "profit > 2800" and result.statistic is None
        assert result.objective_output is None


def test_two_asset_minimum_std_for_a_target_mean():
    model = Model.from_dict(ALLOCATION)
    result = optimize(
        model,
        seed=1,
        objective="portfolio",
        goal="minimize",
        statistic="std",
        constraints=["mean(portfolio) >= 0.07", "weight_a + weight_b <= 1"],
    )
    assert result.feasible
    weights = np.array([result.decisions["weight_a"], result.decisions["weight_b"]])
    target = 0.07

    def analytic(mu, cov):
        inv_mu = np.linalg.solve(cov, mu)
        return target * inv_mu / (mu @ inv_mu)

    # with the moments of the shared samples the in sample optimum is exact
    samples = search_samples(model, 2000, "lhs", 3)
    x = np.column_stack([samples["return_a"], samples["return_b"]])
    np.testing.assert_allclose(weights, analytic(x.mean(axis=0), np.cov(x.T)), atol=1e-3)
    # against the true moments (Pearson correlation of the Gaussian copula), within the
    # sampling error of 2000 samples
    pearson = 2 * np.sin(np.pi * 0.3 / 6)
    cov = np.array([[0.04, pearson * 0.02], [pearson * 0.02, 0.01]])
    np.testing.assert_allclose(weights, analytic(np.array([0.10, 0.06]), cov), atol=0.01)
    assert result.objective == pytest.approx(np.sqrt(weights @ cov @ weights), rel=0.02)


def test_efficient_frontier_of_two_assets():
    model = Model.from_dict(ALLOCATION)
    table, results = frontier(model, "std(portfolio)", points=6, seed=1)
    assert isinstance(table, pd.DataFrame) and len(results) == 6
    assert list(table.columns) == [
        "risk_limit",
        "risk",
        "objective",
        "feasible",
        "dominated",
        "weight_a",
        "weight_b",
    ]
    assert table["feasible"].all() and not table["dominated"].any()
    assert (np.diff(table["risk_limit"]) > 0).all()
    assert (np.diff(table["risk"]) >= -1e-9).all()
    assert (np.diff(table["objective"]) >= -1e-9).all()
    # every point respects its limit (within the tolerance)
    assert (table["risk"] <= table["risk_limit"] + 1e-6).all()

    lowest = optimize(model, seed=1, objective="std(portfolio)", goal="minimize")
    best = optimize(model, seed=1)
    assert table["risk"].iloc[0] == pytest.approx(lowest.objective, abs=1e-6)
    assert table["risk_limit"].iloc[0] == lowest.objective
    assert table["objective"].iloc[-1] == pytest.approx(best.objective, rel=1e-6)
    assert table["weight_a"].iloc[-1] == pytest.approx(best.decisions["weight_a"], abs=1e-4)
    assert table["weight_a"].iloc[0] == pytest.approx(lowest.decisions["weight_a"], abs=1e-4)
    # below the budget limit the frontier is the line through cash and the tangency portfolio
    samples = search_samples(model, 2000, "lhs", 3)
    x = np.column_stack([samples["return_a"], samples["return_b"]])
    mu, cov = x.mean(axis=0), np.cov(x.T)
    sharpe = np.sqrt(mu @ np.linalg.solve(cov, mu))
    assert table["objective"].iloc[1] == pytest.approx(sharpe * table["risk"].iloc[1], rel=1e-3)
    assert table.attrs["risk"] == "std(portfolio)" and table.attrs["goal"] == "maximize"
    assert all(r.stochastic and r.simulation_seed == 3 for r in results)


def test_frontier_marks_dominated_points_and_checks_its_arguments():
    model = Model.from_dict(ALLOCATION)
    table = pd.DataFrame(
        {
            "risk": [0.1, 0.2, 0.3, 0.25],
            "objective": [1.0, 2.0, 2.0, 0.5],
            "feasible": [True, True, True, False],
        }
    )
    from kerteriz.optimization import _dominated

    assert _dominated(table, "maximize").tolist() == [False, False, True, False]
    assert _dominated(table, "minimize").tolist() == [False, True, True, False]
    for kwargs, match in [
        ({"risk": "std(portfolio)", "points": 1}, "points"),
        ({"risk": "portfolio"}, "must use a statistic function"),
        ({"risk": 3}, "risk must be"),
        ({"risk": "std(portfolio)", "constraints": "weight_a <= 1"}, "list of formulas"),
        ({"risk": "std(portfolio)", "statistic": None, "objective": "portfolio"}, "uncertain"),
    ]:
        with pytest.raises(ValueError, match=match):
            frontier(model, **kwargs)


def test_common_random_numbers_and_identical_reruns():
    from kerteriz.optimization import _Objective, _Simulation, _StochasticProblem

    model = Model.from_yaml(ORDER)
    settings = _Simulation(500, "lhs", 7, 1000, 8, 1_000_000)
    target = _Objective("statistic", "mean(profit)", "profit", "mean")
    problem = _StochasticProblem(model, target, "maximize", [], 1e-6, settings)
    first = problem.compute(np.array([[400.0], [520.0], [900.0]]))[0]
    second = problem.compute(np.array([[520.0], [10.0]]))[0]
    assert first[1] == second[0]  # the same decisions, other candidates, the same objective
    samples = search_samples(model, 500, "lhs", 7)
    assert first[1] == pytest.approx(order_profit(samples, np.array([[520.0]]))[0].mean())

    a = optimize(model, seed=5, simulation_seed=9, n=300, max_evaluations=600)
    b = optimize(model, seed=5, simulation_seed=9, n=300, max_evaluations=600)
    assert a.decisions == b.decisions and a.objective == b.objective
    assert a.objective_out_of_sample == b.objective_out_of_sample
    pd.testing.assert_frame_equal(a.history, b.history)
    pd.testing.assert_frame_equal(a.constraints, b.constraints)
    other = optimize(model, seed=5, simulation_seed=10, n=300, max_evaluations=600)
    assert other.objective != a.objective
    # the simulation seed defaults to the file's, then to the optimizer's seed
    assert optimize(model, seed=5, n=100, max_evaluations=100).simulation_seed == 1
    no_seed = Model.from_dict(stoch(optimize__simulation=None))
    assert optimize(no_seed, seed=12, max_evaluations=100).simulation_seed == 12


def test_verification_on_a_fresh_sample(tmp_path):
    model = order_model()
    result = optimize(model, seed=1, constraints=["prob(demand > order_quantity) <= 0.4"])
    assert result.n == 1000 and result.sampling == "lhs"
    assert result.simulation_seed == 1 and result.verify_seed == 2 and result.verify_n == 10_000
    assert result.model_runs == result.evaluations * 1000
    sim = result.simulation
    assert sim.n == 10_000 and sim.seed == 2 and sim.method == "lhs"
    assert sim.info["decisions"] == result.decisions
    assert result.objective_out_of_sample == pytest.approx(sim.values("profit").mean())
    assert result.objective_out_of_sample != result.objective
    assert result.objective_out_of_sample == pytest.approx(result.objective, rel=0.01)
    columns = [
        "expression",
        "left",
        "right",
        "satisfied",
        "slack",
        "left_out_of_sample",
        "right_out_of_sample",
        "satisfied_out_of_sample",
        "slack_out_of_sample",
        "fails_out_of_sample",
    ]
    assert list(result.constraints.columns) == columns
    row = result.constraints.iloc[0]
    assert row["left_out_of_sample"] == pytest.approx(sim.probability("demand > quantity"))
    assert result.fails_out_of_sample is False or result.fails_out_of_sample is True
    custom = optimize(model, seed=1, verify_n=500, verify_seed=77, max_evaluations=200)
    assert custom.simulation.n == 500 and custom.simulation.seed == 77

    folder = result.save(tmp_path / "run")
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))["run"]
    assert info["stochastic"] is True
    assert (info["n"], info["sampling"], info["simulation_seed"]) == (1000, "lhs", 1)
    assert (info["verify_n"], info["verify_seed"]) == (10_000, 2)
    assert info["evaluations"] == result.evaluations
    assert info["model_runs"] == result.evaluations * 1000
    assert info["objective"]["statistic"] == "mean"
    assert info["objective"]["value_out_of_sample"] == pytest.approx(result.objective_out_of_sample)
    assert info["constraints"][0]["fails_out_of_sample"] == bool(row["fails_out_of_sample"])
    assert Model.from_yaml(folder / "model.yaml").decisions() == result.decisions


def test_a_tight_constraint_that_fails_out_of_sample_is_flagged():
    # the largest quantity below every one of 20 demands: no demand of the 20 is below it,
    # but a fresh sample has demands below it
    model = order_model()
    result = optimize(
        model,
        seed=1,
        objective="quantity",
        goal="maximize",
        constraints=["prob(demand < order_quantity) <= 0"],
        n=20,
    )
    assert result.feasible
    row = result.constraints.iloc[0]
    assert row["satisfied"] and not row["satisfied_out_of_sample"]
    assert row["left_out_of_sample"] > 0.005 and row["fails_out_of_sample"]
    assert result.fails_out_of_sample is True
    assert "fail out of sample" in result.message
    loose = optimize(
        model,
        seed=1,
        objective="quantity",
        goal="maximize",
        constraints=["prob(demand < order_quantity) <= 0.5", "order_quantity <= 300"],
        n=20,
        max_evaluations=300,
    )
    assert loose.fails_out_of_sample is False and "out of sample" not in loose.message


def test_chunked_evaluation_matches_unchunked():
    model = Model.from_dict(STOCH)
    sizes = []
    original = model.evaluate

    def counting(samples, decisions=None):
        sizes.append(len(next(iter(samples.values()))))
        return original(samples, decisions)

    model.evaluate = counting
    whole = optimize(model, seed=3, max_evaluations=400)
    biggest = max(sizes[:-2])  # the last two calls are the verification
    sizes.clear()
    chunked = optimize(model, seed=3, max_evaluations=400, chunk_size=1000)
    assert max(sizes[:-2]) <= 1000 < biggest
    assert chunked.decisions == whole.decisions and chunked.objective == whole.objective
    pd.testing.assert_frame_equal(chunked.history, whole.history)
    pd.testing.assert_frame_equal(chunked.constraints, whole.constraints)
    # a chunk smaller than one candidate's samples still evaluates one candidate at a time
    single = optimize(model, seed=3, max_evaluations=400, chunk_size=1)
    assert single.decisions == whole.decisions


def test_python_callable_output_under_uncertainty():
    d = Model.from_yaml(ORDER).to_dict()
    del d["outputs"]["profit"]
    d["optimize"]["objective"]["output"] = "sold"
    model = Model.from_dict(d)
    calls = []

    def profit(price, sold, salvage, left_over, unit_cost, order_quantity):
        calls.append(np.size(price))
        return price * sold + salvage * left_over - unit_cost * order_quantity

    model.add_output("profit", profit)
    result = optimize(model, seed=1, objective="profit", statistic="mean", n=400)
    assert set(calls[:-2]) == {400}  # one call per candidate, then the verification
    assert len(calls) == result.evaluations + 2
    reference = optimize(Model.from_yaml(ORDER), seed=1, n=400)
    assert result.decisions["order_quantity"] == pytest.approx(
        reference.decisions["order_quantity"], abs=1e-3
    )
    assert result.objective == pytest.approx(reference.objective, rel=1e-9)
