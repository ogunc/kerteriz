import copy
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from kerteriz import DecisionTree, DiagramError, InfluenceDiagram, InformationValue, Solution
from kerteriz.influence_diagram import MAX_COMBINATIONS, write_json_schema

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "drill_or_not" / "diagram.yaml"
EXAMPLE_TREE = ROOT / "examples" / "drill_or_not" / "tree.yaml"
SCHEMA = ROOT / "docs" / "diagram.schema.json"

GOOD = "Drill | Test=seismic_test, Result=good"
BAD = "Drill | Test=seismic_test, Result=bad"


@pytest.fixture
def example():
    return InfluenceDiagram.from_yaml(EXAMPLE)


def example_dict():
    return yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))


def gamble(objective="maximize", p=0.3):
    """One decision, one chance node: a gamble on a coin against a sure 10."""
    return {
        "name": "gamble",
        "objective": objective,
        "parameters": {"p": p},
        "nodes": {
            "Choose": {"type": "decision", "options": ["gamble", "safe"]},
            "Coin": {"type": "chance", "outcomes": {"heads": "p", "tails": "1 - p"}},
            "Payoff": {
                "type": "value",
                "given": ["Choose", "Coin"],
                "table": [
                    {"when": {"Choose": "gamble", "Coin": "heads"}, "value": 100},
                    {"when": {"Choose": "gamble", "Coin": "tails"}, "value": -20},
                    {"when": {"Choose": "safe"}, "value": 10},
                ],
            },
        },
    }


def chance_nodes(tree_dict):
    """Every chance node of a tree in file form, as (name, {branch: probability})."""
    found = []

    def visit(node):
        if node["type"] == "chance":
            found.append((node["name"], {b["name"]: b["probability"] for b in node["branches"]}))
        for branch in node["branches"]:
            if "node" in branch:
                visit(branch["node"])

    visit(tree_dict["tree"])
    return found


# -- example -----------------------------------------------------------------------------------


def test_example_matches_the_tree(example):
    solution, tree = example.solve()
    assert isinstance(solution, Solution) and isinstance(tree, DecisionTree)
    assert solution.value == pytest.approx(39.2)

    reference = DecisionTree.from_yaml(EXAMPLE_TREE).solve()
    assert reference.value == pytest.approx(solution.value)
    ours = solution.policy[["choice", "value", "probability"]]
    theirs = reference.policy[["choice", "value", "probability"]]
    assert ours["choice"].tolist() == theirs["choice"].tolist()
    assert ours["value"].tolist() == pytest.approx(theirs["value"].tolist())
    assert ours["probability"].tolist() == pytest.approx(theirs["probability"].tolist())
    assert solution.choices() == {
        "Test": "seismic_test",
        f"Test/seismic_test/Result | Test=seismic_test/good/{GOOD}": "drill",
        f"Test/seismic_test/Result | Test=seismic_test/bad/{BAD}": "walk_away",
        "Test/no_test/Drill | Test=no_test, Result=no_result": "drill",
    }
    pd.testing.assert_frame_equal(solution.risk_profile(), reference.risk_profile(), atol=1e-12)


def test_converted_tree_is_valid_and_round_trips(tmp_path, example):
    tree = example.to_tree()
    d = tree.to_dict()
    again = DecisionTree.from_dict(d)
    assert again.to_dict() == d
    tree.to_yaml(tmp_path / "tree.yaml")
    loaded = DecisionTree.from_yaml(tmp_path / "tree.yaml")
    assert loaded.to_dict() == d
    assert loaded.solve().value == pytest.approx(39.2)
    assert d["name"] == "drill_or_not" and d["objective"] == "maximize"
    assert "parameters" not in d  # values and probabilities are numbers
    names = [name for name, _ in chance_nodes(d)]
    assert len(names) == len(set(names))  # unique per context


def test_bayes_reversal(example):
    probs = dict(chance_nodes(example.to_tree().to_dict()))
    after_good = probs["Oil | Test=seismic_test, Result=good, Drill=drill"]
    after_bad = probs["Oil | Test=seismic_test, Result=bad, Drill=drill"]
    # P(oil | good) = 0.4 * 0.8 / (0.4 * 0.8 + 0.6 * 0.2) = 0.32 / 0.44
    assert after_good["oil"] == pytest.approx(0.32 / 0.44) == pytest.approx(0.727273, abs=1e-6)
    # P(oil | bad) = 0.4 * 0.2 / (0.4 * 0.2 + 0.6 * 0.8) = 0.08 / 0.56
    assert after_bad["oil"] == pytest.approx(0.08 / 0.56) == pytest.approx(0.142857, abs=1e-6)
    assert after_good["dry"] == pytest.approx(0.12 / 0.44)
    assert probs["Result | Test=seismic_test"] == pytest.approx({"good": 0.44, "bad": 0.56})
    assert probs["Oil | Test=no_test, Result=no_result, Drill=drill"] == pytest.approx(
        {"oil": 0.4, "dry": 0.6}
    )


def test_certain_outcome_is_folded_into_the_path(example):
    root = example.to_tree().to_dict()["tree"]
    no_test = next(b for b in root["branches"] if b["name"] == "no_test")
    # Result has the single outcome no_result after no_test: no chance node, but the state is
    # part of the context
    assert no_test["node"]["type"] == "decision"
    assert no_test["node"]["name"] == "Drill | Test=no_test, Result=no_result"
    seismic = next(b for b in root["branches"] if b["name"] == "seismic_test")
    assert seismic["value"] == -10  # TestCost on the earliest branch where Test is known
    assert {b["name"] for b in seismic["node"]["branches"]} == {"good", "bad"}  # no_result: p 0


def test_walk_away_ends_without_a_chance_node(example):
    root = example.to_tree().to_dict()["tree"]
    seismic = next(b for b in root["branches"] if b["name"] == "seismic_test")
    no_test = next(b for b in root["branches"] if b["name"] == "no_test")
    drills = [r["node"] for r in seismic["node"]["branches"]] + [no_test["node"]]
    for drill in drills:
        walk = next(b for b in drill["branches"] if b["name"] == "walk_away")
        assert "node" not in walk and walk["value"] == 0
        go = next(b for b in drill["branches"] if b["name"] == "drill")
        assert go["node"]["type"] == "chance"


def test_pruning_keeps_value_and_counts_amounts_of_pruned_parents():
    d = {
        "name": "prune",
        "nodes": {
            "D": {"type": "decision", "options": ["go", "stop"]},
            "A": {"type": "chance", "outcomes": {"a1": 0.5, "a2": 0.5}},
            "B": {
                "type": "chance",
                "given": ["A"],
                "table": [
                    {"when": {"A": "a1"}, "outcomes": {"b1": 0.9, "b2": 0.1}},
                    {"when": {"A": "a2"}, "outcomes": {"b1": 0.1, "b2": 0.9}},
                ],
            },
            "V": {
                "type": "value",
                "given": ["D", "A", "B"],
                "table": [
                    {"when": {"D": "go", "B": "b1"}, "value": 100},
                    {"when": {"D": "go", "B": "b2"}, "value": 0},
                    {"when": {"D": "stop"}, "value": 5},
                ],
            },
            "W": {
                "type": "value",
                "given": ["A"],
                "table": [{"when": {"A": "a1"}, "value": 1}, {"when": {"A": "a2"}, "value": 1}],
            },
        },
    }
    solution, tree = InfluenceDiagram.from_dict(d).solve()
    assert solution.value == pytest.approx(51)
    go, stop = tree.to_dict()["tree"]["branches"]
    assert go["node"]["name"] == "B | D=go"  # A is summed over: nothing depends on it directly
    assert go["node"]["branches"][0]["probability"] == pytest.approx(0.5)
    assert go["value"] + go["node"]["branches"][0]["value"] == pytest.approx(101)
    assert "node" not in stop and stop["value"] == pytest.approx(6)


# -- hand computed diagrams ---------------------------------------------------------------------


def test_one_decision_one_chance_maximize_and_minimize():
    solution, tree = InfluenceDiagram.from_dict(gamble()).solve()
    assert solution.value == pytest.approx(0.3 * 100 + 0.7 * -20)  # 16 > 10
    assert solution.choices() == {"Choose": "gamble"}
    gamble_branch, safe_branch = tree.to_dict()["tree"]["branches"]
    assert gamble_branch["node"]["name"] == "Coin | Choose=gamble"
    # no value on the safe path changes with the coin, so the path ends at once
    assert "node" not in safe_branch and safe_branch["value"] == 10

    solution, _ = InfluenceDiagram.from_dict(gamble("minimize")).solve()
    assert solution.value == pytest.approx(10)
    assert solution.choices() == {"Choose": "safe"}

    solution, _ = InfluenceDiagram.from_dict(gamble(p=0.1)).solve()
    assert solution.value == pytest.approx(10)  # 0.1 * 100 + 0.9 * -20 = -8 < 10


def test_value_nodes_add_up():
    d = gamble()
    d["nodes"]["Fee"] = {"type": "value", "value": -3}
    d["nodes"]["Bonus"] = {
        "type": "value",
        "given": ["Coin"],
        "table": [
            {"when": {"Coin": "heads"}, "value": 50},
            {"when": {"Coin": "tails"}, "value": 0},
        ],
    }
    solution, _ = InfluenceDiagram.from_dict(d).solve()
    # gamble: 16 + 0.3 * 50 - 3 = 28; safe: 10 + 15 - 3 = 22
    assert solution.value == pytest.approx(28)
    assert solution.choices() == {"Choose": "gamble"}


def test_chance_node_without_value_is_left_out():
    d = gamble()
    d["nodes"]["Weather"] = {"type": "chance", "outcomes": {"sun": 0.5, "rain": 0.5}}
    d["nodes"]["Forecast"] = {
        "type": "chance",
        "given": ["Weather"],
        "table": [
            {"when": {"Weather": "sun"}, "outcomes": {"fair": 0.9, "foul": 0.1}},
            {"when": {"Weather": "rain"}, "outcomes": {"fair": 0.2, "foul": 0.8}},
        ],
    }
    diagram = InfluenceDiagram.from_dict(d)
    solution, tree = diagram.solve()
    assert solution.value == pytest.approx(16)
    text = tree.to_yaml()
    assert "Weather" not in text and "Forecast" not in text
    assert tree.to_dict() == InfluenceDiagram.from_dict(gamble()).to_tree().to_dict()


def test_observed_node_and_unobserved_parent():
    """A decision informed by a forecast whose parent (the weather) it does not see."""
    d = {
        "name": "picnic",
        "nodes": {
            "Weather": {"type": "chance", "outcomes": {"sun": 0.7, "rain": 0.3}},
            "Forecast": {
                "type": "chance",
                "given": ["Weather"],
                "table": [
                    {"when": {"Weather": "sun"}, "outcomes": {"fair": 0.9, "foul": 0.1}},
                    {"when": {"Weather": "rain"}, "outcomes": {"fair": 0.2, "foul": 0.8}},
                ],
            },
            "Venue": {
                "type": "decision",
                "options": ["outdoors", "indoors"],
                "informed_by": ["Forecast"],
            },
            "Fun": {
                "type": "value",
                "given": ["Venue", "Weather"],
                "table": [
                    {"when": {"Venue": "outdoors", "Weather": "sun"}, "value": 100},
                    {"when": {"Venue": "outdoors", "Weather": "rain"}, "value": 0},
                    {"when": {"Venue": "indoors"}, "value": 60},
                ],
            },
        },
    }
    solution, tree = InfluenceDiagram.from_dict(d).solve()
    fair = 0.7 * 0.9 + 0.3 * 0.2  # 0.69
    sun_if_fair = 0.63 / fair
    sun_if_foul = 0.07 / (1 - fair)
    expected = fair * max(100 * sun_if_fair, 60) + (1 - fair) * max(100 * sun_if_foul, 60)
    assert solution.value == pytest.approx(expected)
    probs = dict(chance_nodes(tree.to_dict()))
    assert probs["Forecast"] == pytest.approx({"fair": fair, "foul": 1 - fair})
    assert probs["Weather | Forecast=fair, Venue=outdoors"]["sun"] == pytest.approx(sun_if_fair)


# -- value of information -------------------------------------------------------------------------


def test_value_of_information(example):
    info = example.value_of_information("Oil", "Drill")
    assert isinstance(info, InformationValue)
    # knowing oil before drilling: no test needed, drill only on oil: 0.4 * 180 = 72
    assert info.value_with == pytest.approx(72)
    assert info.value_without == pytest.approx(39.2)
    assert info.difference == pytest.approx(32.8)
    assert "difference=32.8" in repr(info)
    assert example.value_of_information("Oil").decision == "Test"  # default: first decision
    assert example.value_of_information("Oil").difference == pytest.approx(32.8)

    known = example.value_of_information("Result", "Drill")  # already observed
    assert known.difference == 0 and known.value_with == known.value_without
    assert example.to_dict() == example_dict()  # the diagram itself is unchanged


def test_value_of_information_minimize():
    d = gamble("minimize")
    info = InfluenceDiagram.from_dict(d).value_of_information("Coin")
    # knowing the coin: heads -> safe 10, tails -> gamble -20: 0.3 * 10 + 0.7 * -20 = -11
    assert info.value_with == pytest.approx(-11)
    assert info.value_without == pytest.approx(10)
    assert info.difference == pytest.approx(21)


def test_value_of_information_errors(example):
    with pytest.raises(DiagramError, match=r"^'Result' cannot inform 'Test': Test: informed_by"):
        example.value_of_information("Result", "Test")
    with pytest.raises(DiagramError, match=r"'Drill' is not a chance node"):
        example.value_of_information("Drill")
    with pytest.raises(DiagramError, match=r"'Oil' is not a decision node"):
        example.value_of_information("Oil", "Oil")


# -- parameters ---------------------------------------------------------------------------------


def test_parameter_override_and_distribution_mean(example):
    solution, _ = example.solve({"test_cost": 25})
    assert solution.value == pytest.approx(30)  # the test is no longer worth it
    assert solution.choices()["Test"] == "no_test"
    assert example.solve()[0].value == pytest.approx(39.2)  # only for the call
    with pytest.raises(DiagramError, match=r"unknown parameter 'cost'"):
        example.to_tree({"cost": 1})
    with pytest.raises(DiagramError, match=r"parameter 'p_oil' must be a finite number"):
        example.to_tree({"p_oil": "x"})
    with pytest.raises(DiagramError, match=r"^Oil: probability of 'oil' is 1.5, outside 0 to 1"):
        example.to_tree({"p_oil": 1.5})

    d = example_dict()
    d["parameters"]["p_oil"] = {"type": "beta", "a": 4, "b": 6}
    diagram = InfluenceDiagram.from_dict(d)
    assert diagram.parameters["p_oil"] == pytest.approx(0.4)
    assert set(diagram.distributions()) == {"p_oil"}
    assert diagram.solve()[0].value == pytest.approx(39.2)


def test_solve_options_pass_through(example):
    solution, _ = example.solve(utility="exponential", risk_tolerance=100)
    reference = DecisionTree.from_yaml(EXAMPLE_TREE).solve(
        utility="exponential", risk_tolerance=100
    )
    assert solution.value == pytest.approx(reference.value)
    assert solution.utility == "exponential"


# -- file format ----------------------------------------------------------------------------------


def test_yaml_round_trip(tmp_path, example):
    original = example_dict()
    assert example.to_dict() == original
    text = example.to_yaml(tmp_path / "diagram.yaml")
    assert yaml.safe_load(text) == original
    assert InfluenceDiagram.from_yaml(tmp_path / "diagram.yaml").to_dict() == original
    g = gamble()
    assert InfluenceDiagram.from_dict(g).to_dict() == g


def test_json_schema_file_is_up_to_date(tmp_path):
    fresh = tmp_path / "diagram.schema.json"
    write_json_schema(fresh)
    assert fresh.read_text(encoding="utf-8") == SCHEMA.read_text(encoding="utf-8"), (
        "docs/diagram.schema.json is out of date; regenerate it with "
        "kerteriz.influence_diagram.write_json_schema"
    )
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert set(schema["properties"]) == {"name", "objective", "parameters", "nodes"}
    assert schema["additionalProperties"] is False


def test_accessors_and_repr(example):
    assert example.nodes("decision") == ["Test", "Drill"]
    assert example.nodes() == ["Test", "Oil", "Result", "Drill", "TestCost", "Profit"]
    assert example.states("Result") == ["good", "bad", "no_result"]
    assert example.knowledge("Test") == [] and example.knowledge("Drill") == ["Result"]
    assert repr(example) == (
        "InfluenceDiagram(name='drill_or_not', objective='maximize', decisions=2, chance=2, "
        "values=2)"
    )


def test_to_dot(example):
    dot = example.to_dot()
    assert dot.startswith('digraph "drill_or_not" {')
    for name, shape in [
        ("Test", "box"),
        ("Drill", "box"),
        ("Oil", "ellipse"),
        ("Result", "ellipse"),
        ("TestCost", "diamond"),
        ("Profit", "diamond"),
    ]:
        assert f'"{name}" [shape={shape}];' in dot
    assert '  "Oil" -> "Result";' in dot  # dependence: solid
    assert '  "Drill" -> "Profit";' in dot
    assert '  "Result" -> "Drill" [style=dashed];' in dot  # information: dashed
    assert '  "Test" -> "Drill" [style=dashed];' in dot  # decision order: dashed
    assert dot.rstrip().endswith("}")


# -- validation ---------------------------------------------------------------------------------


def _nodes(d):
    return d["nodes"]


def _set_cycle(d):
    _nodes(d)["A"] = {"type": "chance", "given": ["B"], "table": [{"outcomes": {"a": 1}}]}
    _nodes(d)["B"] = {"type": "chance", "given": ["A"], "table": [{"outcomes": {"b": 1}}]}


def _later_decision(d):
    _nodes(d)["Late"] = {
        "type": "chance",
        "given": ["Drill"],
        "table": [{"outcomes": {"x": 1}}],
    }
    _nodes(d)["Test"]["informed_by"] = ["Late"]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (
            lambda d: _nodes(d)["Result"]["given"].append("Nope"),
            r"^Result: given names unknown node 'Nope'$",
        ),
        (
            lambda d: _nodes(d)["Result"]["table"][0]["when"].update(Oil="gas"),
            r"^Result: table\[0\]: 'Oil' has no state 'gas'; its states are: oil, dry$",
        ),
        (
            lambda d: _nodes(d)["Result"]["table"][0]["when"].update(Drill="drill"),
            r"^Result: table\[0\]: when names 'Drill', which is not in given$",
        ),
        (
            lambda d: _nodes(d)["Drill"]["informed_by"].append("Nope"),
            r"^Drill: informed_by names unknown node 'Nope'$",
        ),
        (
            lambda d: _nodes(d)["Drill"]["informed_by"].append("Test"),
            r"^Drill: informed_by names 'Test', a decision node; only chance nodes",
        ),
        (
            lambda d: _nodes(d)["Drill"]["informed_by"].append("Profit"),
            r"^Drill: informed_by names 'Profit', a value node",
        ),
        (_set_cycle, r"^cycle in the dependencies: A <- B <- A"),
        (
            lambda d: _nodes(d)["Result"]["table"].pop(),
            r"^Result: no table row matches Test=no_test, Oil=oil$",
        ),
        (
            lambda d: _nodes(d)["Result"]["table"][2]["when"].pop("Test"),
            r"^Result: table\[0\] and table\[2\] both match Test=seismic_test, Oil=oil; "
            r"exactly one must$",
        ),
        (
            lambda d: _nodes(d)["Oil"]["outcomes"].update(oil=1.2),
            r"^Oil: probability of 'oil' is 1.2, outside 0 to 1$",
        ),
        (
            lambda d: _nodes(d)["Oil"]["outcomes"].update(oil=0.5),
            r"^Oil: probabilities sum to 1.1, not 1$",
        ),
        (
            lambda d: _nodes(d)["Result"]["table"][0]["outcomes"].update(good=0.5),
            r"^Result: table\[0\]: probabilities sum to 0.7, not 1$",
        ),
        (
            lambda d: _nodes(d)["Result"]["given"].append("TestCost"),
            r"^Result: given names 'TestCost', a value node; value nodes cannot be parents$",
        ),
        (
            lambda d: _nodes(d)["Test"].update(informed_by=["Result"]),
            r"^Test: informed_by names 'Result', which depends on this decision, 'Test'",
        ),
        (
            _later_decision,
            r"^Test: informed_by names 'Late', which depends on a later decision, 'Drill'",
        ),
        (
            lambda d: [_nodes(d).pop(k) for k in ("TestCost", "Profit")],
            r"^an influence diagram needs at least one value node$",
        ),
        (
            lambda d: [_nodes(d).pop(k) for k in ("Test", "Drill")],
            r"^an influence diagram needs at least one decision node$",
        ),
        (
            lambda d: _nodes(d)["Oil"].update(given=["Test"]),
            r"^Oil: a node with given needs a table and no outcomes$",
        ),
        (
            lambda d: _nodes(d)["Profit"].pop("given"),
            r"^Profit: a node without given needs value and no table$",
        ),
        (
            lambda d: _nodes(d)["Drill"]["options"].append("drill"),
            r"^Drill: duplicate option 'drill'$",
        ),
        (
            lambda d: _nodes(d)["Drill"].update(options=["drill"]),
            r"nodes.Drill.decision.options: List should have at least 2 items",
        ),
        (
            lambda d: _nodes(d)["Oil"]["outcomes"].update({"a/b": 0}),
            r"^Oil: outcome 'a/b' must not contain '/'$",
        ),
        (lambda d: _nodes(d)["Test"].update(colour=1), r"Extra inputs are not permitted"),
        (lambda d: d.update(extra=1), r"extra: Extra inputs are not permitted"),
        (lambda d: _nodes(d)["Oil"].update(type="random"), r"nodes.Oil"),
        (
            lambda d: _nodes(d)["Oil"]["outcomes"].update(oil="p_gas"),
            r"^Oil: probability of 'oil' 'p_gas' uses unknown name\(s\) 'p_gas'",
        ),
        (lambda d: d["parameters"].update(p_oil="x"), r"^parameters.p_oil: got 'x'"),
    ],
)
def test_validation_errors(edit, match):
    d = example_dict()
    edit(d)
    with pytest.raises(DiagramError, match=match):
        InfluenceDiagram.from_dict(d)


def test_size_limit():
    d = copy.deepcopy(gamble())
    names = [f"S{i}" for i in range(6)]
    for name in names:  # 8 ** 6 * 2 (Coin) = 524288 joint combinations
        d["nodes"][name] = {
            "type": "chance",
            "outcomes": {f"s{j}": 0.125 for j in range(8)},
        }
    d["nodes"]["Choose"]["informed_by"] = names
    with pytest.raises(
        DiagramError,
        match=rf"^the joint enumeration of chance nodes .* has 524288 combinations, more than "
        rf"the limit of {MAX_COMBINATIONS}$",
    ):
        InfluenceDiagram.from_dict(d)
    d["nodes"]["Choose"]["informed_by"] = names[:5]  # 8 ** 5 * 2 = 65536 is allowed
    InfluenceDiagram.from_dict(d)


def test_load_errors(tmp_path):
    with pytest.raises(DiagramError, match="not found"):
        InfluenceDiagram.from_yaml(tmp_path / "missing.yaml")
    path = tmp_path / "dup.yaml"
    path.write_text("name: a\nname: b\n", encoding="utf-8")
    with pytest.raises(DiagramError, match="invalid YAML"):
        InfluenceDiagram.from_yaml(path)
    path.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(DiagramError, match="mapping at the top level"):
        InfluenceDiagram.from_yaml(path)
    with pytest.raises(DiagramError, match="must be a mapping"):
        InfluenceDiagram.from_dict([1])
