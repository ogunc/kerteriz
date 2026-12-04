import copy
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from kerteriz import DecisionTree, EventValue, Solution, TreeError
from kerteriz.decision_tree import write_json_schema

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "drill_or_not" / "tree.yaml"
SCHEMA = ROOT / "docs" / "tree.schema.json"

SMALL = {
    "name": "drill_or_not",
    "objective": "maximize",
    "parameters": {"drill_cost": 70, "p_oil": 0.4},
    "tree": {
        "type": "decision",
        "name": "Drill",
        "branches": [
            {
                "name": "drill",
                "value": "-drill_cost",
                "node": {
                    "type": "chance",
                    "name": "Outcome",
                    "branches": [
                        {"name": "oil", "probability": "p_oil", "value": 250},
                        {"name": "dry", "probability": "1 - p_oil", "value": 0},
                    ],
                },
            },
            {"name": "walk_away", "value": 0},
        ],
    },
}


def small(**changes):
    d = copy.deepcopy(SMALL)
    d.update(changes)
    return d


def gamble(objective="maximize", high=100, low=0):
    """Choose between a 50/50 gamble on high or low and a sure 0."""
    return DecisionTree.from_dict(
        {
            "name": "gamble",
            "objective": objective,
            "tree": {
                "type": "decision",
                "name": "Choose",
                "branches": [
                    {
                        "name": "gamble",
                        "node": {
                            "type": "chance",
                            "name": "Coin",
                            "branches": [
                                {"name": "heads", "probability": 0.5, "value": high},
                                {"name": "tails", "probability": 0.5, "value": low},
                            ],
                        },
                    },
                    {"name": "sure", "value": 0},
                ],
            },
        }
    )


@pytest.fixture(scope="module")
def example():
    return DecisionTree.from_yaml(EXAMPLE)


# -- validation ---------------------------------------------------------------------------------


def _set(d, path, value):
    """Set a nested key; path items are keys or list indices."""
    target = d
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return d


CHANCE = ("tree", "branches", 0, "node")


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda d: d.update(extra=1), r"extra: Extra inputs are not permitted"),
        (lambda d: _set(d, (*CHANCE, "colour"), "red"), r"Extra inputs are not permitted"),
        (lambda d: _set(d, ("tree", "type"), "random"), r"tree.type"),
        (lambda d: d.pop("tree"), r"tree: Field required"),
        (lambda d: _set(d, ("objective",), "maximise"), r"objective"),
        (lambda d: _set(d, ("parameters", "p_oil"), "0.4"), r"parameters.p_oil"),
        (
            lambda d: _set(d, ("tree", "branches"), d["tree"]["branches"][:1]),
            r"^Drill: a decision node needs at least 2 branches, got 1$",
        ),
        (
            lambda d: _set(
                d, (*CHANCE, "branches"), d["tree"]["branches"][0]["node"]["branches"][:1]
            ),
            r"^Drill/drill/Outcome: a chance node needs at least 2 branches, got 1$",
        ),
        (
            lambda d: _set(d, ("tree", "branches", 1, "name"), "drill"),
            r"^Drill: duplicate branch name 'drill'$",
        ),
        (
            lambda d: _set(d, ("tree", "branches", 1, "probability"), 0.5),
            r"^Drill/walk_away: probability is only allowed on chance branches$",
        ),
        (
            lambda d: _set(d, (*CHANCE, "branches", 0, "probability"), None),
            r"^Drill/drill/Outcome/oil: a chance branch needs a probability$",
        ),
        (
            lambda d: _set(d, (*CHANCE, "branches", 0, "probability"), 1.2),
            r"^Drill/drill/Outcome/oil: probability 1.2 is outside 0 to 1$",
        ),
        (
            lambda d: _set(d, (*CHANCE, "branches", 1, "probability"), 0.5),
            r"^Drill/drill/Outcome: probabilities sum to 0.9, not 1$",
        ),
        (
            lambda d: _set(d, ("tree", "branches", 0, "value"), "-drill_costs"),
            r"^Drill/drill: value '-drill_costs' uses unknown name\(s\) 'drill_costs'; "
            r"parameters are: drill_cost, p_oil$",
        ),
        (
            lambda d: _set(d, (*CHANCE, "branches", 0, "probability"), "q"),
            r"^Drill/drill/Outcome/oil: probability 'q' uses unknown name\(s\) 'q'",
        ),
        (
            lambda d: _set(d, ("tree", "branches", 0, "value"), "drill_cost.real"),
            r"^Drill/drill: value: attribute access is not allowed",
        ),
        (
            lambda d: _set(d, ("tree", "branches", 0, "value"), "1 / (p_oil - 0.4)"),
            r"^Drill/drill: value evaluates to inf, not a finite number$",
        ),
        (lambda d: _set(d, ("parameters", "exp"), 1), r"reserved for a function"),
    ],
)
def test_validation_errors(edit, match):
    d = small()
    edit(d)
    with pytest.raises(TreeError, match=match):
        DecisionTree.from_dict(d)


def test_tolerance_on_probability_sum():
    d = small()
    _set(d, (*CHANCE, "branches", 1, "probability"), 0.6 + 5e-10)
    DecisionTree.from_dict(d)  # within 1e-9
    _set(d, (*CHANCE, "branches", 1, "probability"), 0.6 + 5e-9)
    with pytest.raises(TreeError, match="probabilities sum to"):
        DecisionTree.from_dict(d)


def _shared_event_tree(second_branches):
    node = {
        "type": "chance",
        "name": "Weather",
        "branches": [
            {"name": "sun", "probability": 0.7, "value": 10},
            {"name": "rain", "probability": 0.3, "value": -5},
        ],
    }
    other = {"type": "chance", "name": "Weather", "branches": second_branches}
    return {
        "name": "picnic",
        "tree": {
            "type": "decision",
            "name": "Where",
            "branches": [
                {"name": "park", "node": node},
                {"name": "beach", "value": 2, "node": other},
            ],
        },
    }


def test_shared_chance_nodes_must_agree():
    same = [
        {"name": "sun", "probability": 0.7, "value": 20},
        {"name": "rain", "probability": 0.3, "value": -20},
    ]
    DecisionTree.from_dict(_shared_event_tree(same))  # same event, different values: fine

    other_names = [
        {"name": "sun", "probability": 0.7},
        {"name": "snow", "probability": 0.3},
    ]
    with pytest.raises(TreeError, match=r"named 'Weather'.*different branches"):
        DecisionTree.from_dict(_shared_event_tree(other_names))

    other_probs = [
        {"name": "sun", "probability": 0.6},
        {"name": "rain", "probability": 0.4},
    ]
    with pytest.raises(
        TreeError,
        match=r"branch 'sun' has probability 0.7 at Where/park/Weather and 0.6 at "
        r"Where/beach/Weather",
    ):
        DecisionTree.from_dict(_shared_event_tree(other_probs))


def test_shared_event_checked_after_parameter_override():
    d = small()
    d["parameters"]["q"] = 0.4
    d["tree"]["branches"][1] = {
        "name": "walk_away",
        "node": {
            "type": "chance",
            "name": "Outcome",
            "branches": [
                {"name": "oil", "probability": "q"},
                {"name": "dry", "probability": "1 - q"},
            ],
        },
    }
    tree = DecisionTree.from_dict(d)
    with pytest.raises(TreeError, match="same event"):
        tree.solve({"q": 0.5})


def test_yaml_errors(tmp_path):
    with pytest.raises(TreeError, match="not found"):
        DecisionTree.from_yaml(tmp_path / "missing.yaml")
    dup = tmp_path / "dup.yaml"
    dup.write_text("name: a\nname: b\n", encoding="utf-8")
    with pytest.raises(TreeError, match="duplicate key 'name'"):
        DecisionTree.from_yaml(dup)
    bad = tmp_path / "list.yaml"
    bad.write_text("- 1\n", encoding="utf-8")
    with pytest.raises(TreeError, match="mapping at the top level"):
        DecisionTree.from_yaml(bad)


def test_parameter_override_errors():
    tree = DecisionTree.from_dict(SMALL)
    with pytest.raises(TreeError, match="unknown parameter 'cost'"):
        tree.solve({"cost": 1})
    with pytest.raises(TreeError, match="finite number"):
        tree.solve({"drill_cost": math.nan})
    with pytest.raises(TreeError, match=r"Drill/drill/Outcome/oil: probability 1.5 is outside"):
        tree.solve({"p_oil": 1.5})


# -- round trip and schema ------------------------------------------------------------------------


def test_dict_and_yaml_round_trip(tmp_path, example):
    tree = DecisionTree.from_dict(SMALL)
    assert tree.to_dict() == SMALL
    text = tree.to_yaml(tmp_path / "tree.yaml")
    assert yaml.safe_load(text) == SMALL
    assert DecisionTree.from_yaml(tmp_path / "tree.yaml").to_dict() == SMALL

    original = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    assert example.to_dict() == original
    assert DecisionTree.from_dict(yaml.safe_load(example.to_yaml())).to_dict() == original


def test_json_schema_file_is_up_to_date(tmp_path):
    fresh = tmp_path / "tree.schema.json"
    write_json_schema(fresh)
    assert json.loads(SCHEMA.read_text(encoding="utf-8")) == json.loads(
        fresh.read_text(encoding="utf-8")
    ), "docs/tree.schema.json is out of date; regenerate it with kerteriz.decision_tree"


def test_json_schema_shape():
    schema = DecisionTree.json_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"name", "objective", "parameters", "tree"}
    assert schema["required"] == ["name", "tree"]
    assert schema["$defs"]["NodeSpec"]["properties"]["branches"]["minItems"] == 2


# -- rollback --------------------------------------------------------------------------------------


def test_small_tree_rollback():
    s = DecisionTree.from_dict(SMALL).solve()
    assert isinstance(s, Solution)
    assert s.value == pytest.approx(30)  # -70 + 0.4 * 250
    assert s.choices() == {"Drill": "drill"}
    row = s.policy.iloc[0]
    assert row["alternatives"] == pytest.approx({"drill": 30, "walk_away": 0})
    nodes = s.nodes.set_index("path")
    assert list(nodes["type"]) == ["decision", "chance", "end", "end", "end"]
    assert nodes.loc["Drill/drill/Outcome/oil", "value"] == pytest.approx(180)
    assert nodes.loc["Drill/drill/Outcome/dry", "value"] == pytest.approx(-70)
    assert nodes.loc["Drill/drill/Outcome/oil", "probability"] == pytest.approx(0.4)
    assert nodes.loc["Drill/walk_away", "probability"] == 0


def test_example_rollback_against_hand_values(example):
    s = example.solve()
    # P(good) = 0.4 * 0.8 + 0.6 * 0.2 = 0.44; P(oil | good) = 0.32 / 0.44
    good_drill = -10 - 70 + 0.32 / 0.44 * 250  # 101.818...
    bad_drill = -10 - 70 + 0.08 / 0.56 * 250  # -44.29, worse than walking away at -10
    test = 0.44 * good_drill + 0.56 * -10  # 39.2
    assert s.value == pytest.approx(39.2)
    assert test == pytest.approx(39.2)
    assert s.choices() == {
        "Test": "seismic_test",
        "Test/seismic_test/Test result/good/Drill after good result": "drill",
        "Test/seismic_test/Test result/bad/Drill after bad result": "walk_away",
        "Test/no_test/Drill": "drill",
    }
    policy = s.policy.set_index("node")
    assert policy.loc["Test", "alternatives"] == pytest.approx(
        {"seismic_test": 39.2, "no_test": 30}
    )
    assert policy.loc["Drill after good result", "value"] == pytest.approx(good_drill)
    assert policy.loc["Drill after bad result", "alternatives"]["drill"] == pytest.approx(bad_drill)
    assert policy.loc["Drill after good result", "probability"] == pytest.approx(0.44)
    assert policy.loc["Drill", "probability"] == 0  # off the chosen path
    assert len(s.nodes) == 17  # 8 nodes and 9 end points


def test_minimize_objective():
    costs = gamble("minimize", high=100, low=0)  # gamble costs 50 on average, sure costs 0
    s = costs.solve()
    assert s.value == 0 and s.choices() == {"Choose": "sure"}
    cheap = gamble("minimize", high=-10, low=-30)  # gamble saves 20 on average
    assert cheap.solve().value == pytest.approx(-20)
    assert cheap.solve().choices() == {"Choose": "gamble"}


def test_ties_go_to_the_first_branch():
    tie = gamble(high=10, low=-10)  # gamble 0 on average, sure 0
    assert tie.solve().choices() == {"Choose": "gamble"}
    d = tie.to_dict()
    d["tree"]["branches"].reverse()
    assert DecisionTree.from_dict(d).solve().choices() == {"Choose": "sure"}
    # equal up to rounding: 0.1 + 0.2 versus 0.3
    d = {
        "name": "round",
        "tree": {
            "type": "decision",
            "name": "D",
            "branches": [
                {"name": "a", "value": "0.1 + 0.2"},
                {"name": "b", "value": 0.3},
            ],
        },
    }
    assert DecisionTree.from_dict(d).solve().choices() == {"D": "a"}
    d["tree"]["branches"].reverse()
    assert DecisionTree.from_dict(d).solve().choices() == {"D": "b"}


def test_parameter_override_only_for_the_call():
    tree = DecisionTree.from_dict(SMALL)
    s = tree.solve({"drill_cost": 120})
    assert s.value == 0 and s.choices() == {"Drill": "walk_away"}
    assert s.parameters == {"drill_cost": 120.0, "p_oil": 0.4}
    assert tree.solve({"p_oil": 0.5}).value == pytest.approx(55)
    assert tree.parameters == {"drill_cost": 70, "p_oil": 0.4}
    assert tree.solve().value == pytest.approx(30)


# -- risk profile ----------------------------------------------------------------------------------


def test_risk_profile_small_and_example(example):
    rp = DecisionTree.from_dict(SMALL).solve().risk_profile()
    assert list(rp.columns) == ["value", "probability", "cumulative"]
    assert rp["value"].tolist() == pytest.approx([-70, 180])
    assert rp["probability"].tolist() == pytest.approx([0.6, 0.4])

    rp = example.solve().risk_profile()
    assert rp["value"].tolist() == pytest.approx([-80, -10, 170])
    assert rp["probability"].tolist() == pytest.approx([0.12, 0.56, 0.32])
    assert rp["cumulative"].tolist() == pytest.approx([0.12, 0.68, 1.0])
    assert rp["probability"].sum() == pytest.approx(1)
    assert (rp["value"] * rp["probability"]).sum() == pytest.approx(39.2)


def test_risk_profile_merges_equal_values():
    tree = DecisionTree.from_dict(
        {
            "name": "merge",
            "tree": {
                "type": "chance",
                "name": "Draw",
                "branches": [
                    {"name": "a", "probability": 0.2, "value": 20},
                    {"name": "b", "probability": 0.3, "value": 10},
                    {"name": "c", "probability": 0.1, "value": "5 + 5"},
                    {"name": "d", "probability": 0.4, "value": 0},
                ],
            },
        }
    )
    rp = tree.solve().risk_profile()
    assert rp["value"].tolist() == [0, 10, 20]
    assert rp["probability"].tolist() == pytest.approx([0.4, 0.4, 0.2])
    assert rp["cumulative"].iloc[-1] == pytest.approx(1)


# -- risk attitude ---------------------------------------------------------------------------------


def test_exponential_certainty_equivalent_closed_form():
    r = 100.0
    s = gamble(high=100, low=0).solve(utility="exponential", risk_tolerance=r)
    ce = -r * math.log(0.5 * math.exp(-100 / r) + 0.5)  # 37.99
    nodes = s.nodes.set_index("path")
    assert nodes.loc["Choose/gamble/Coin", "value"] == pytest.approx(ce, rel=1e-12)
    assert s.value == pytest.approx(ce) and s.choices() == {"Choose": "gamble"}
    assert s.utility == "exponential" and s.risk_tolerance == r
    # very risk averse: the sure 0 wins over a gamble on 100 or -60 (expected value 20)
    averse = gamble(high=100, low=-60).solve(utility="exponential", risk_tolerance=20)
    assert averse.choices() == {"Choose": "sure"} and averse.value == 0


def test_exponential_minimize_applies_utility_to_negated_value():
    r = 100.0
    s = gamble("minimize", high=100, low=0).solve(utility="exponential", risk_tolerance=r)
    ce = r * math.log(0.5 * math.exp(100 / r) + 0.5)  # 62.0: a cost above its mean of 50
    assert s.nodes.set_index("path").loc["Choose/gamble/Coin", "value"] == pytest.approx(ce)
    assert s.choices() == {"Choose": "sure"}


def test_exponential_converges_to_expected_value(example):
    for objective in ("maximize", "minimize"):
        tree = gamble(objective, high=100, low=-40)
        ev = tree.solve().nodes.set_index("path").loc["Choose/gamble/Coin", "value"]
        ce = tree.solve(utility="exponential", risk_tolerance=1e12)
        assert ce.nodes.set_index("path").loc["Choose/gamble/Coin", "value"] == pytest.approx(
            ev, abs=1e-6
        )
    assert example.solve(utility="exponential", risk_tolerance=1e12).value == pytest.approx(
        39.2, abs=1e-6
    )


def test_exponential_handles_large_exponents():
    s = gamble(high=1e6, low=-1e6).solve(utility="exponential", risk_tolerance=1)
    ce = s.nodes.set_index("path").loc["Choose/gamble/Coin", "value"]
    assert ce == pytest.approx(-1e6 + math.log(2))  # -R log(0.5 e^{1e6}) without overflow


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"utility": "log", "risk_tolerance": 1}, "unknown utility"),
        ({"utility": "exponential"}, "positive finite risk_tolerance"),
        ({"utility": "exponential", "risk_tolerance": -5}, "positive finite risk_tolerance"),
        ({"risk_tolerance": 5}, "needs utility='exponential'"),
    ],
)
def test_utility_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        DecisionTree.from_dict(SMALL).solve(**kwargs)


# -- sensitivity -----------------------------------------------------------------------------------


def test_sensitivity_table_and_switch_point():
    tree = DecisionTree.from_dict(SMALL)
    table = tree.sensitivity("drill_cost", [150, 50, 80, 120])
    assert list(table.columns) == ["drill_cost", "value", "choice", "drill", "walk_away"]
    assert table["drill_cost"].tolist() == [50, 80, 120, 150]
    assert table["choice"].tolist() == ["drill", "drill", "walk_away", "walk_away"]
    assert table["drill"].tolist() == pytest.approx([50, 20, -20, -50])  # 100 - drill_cost
    assert table["value"].tolist() == pytest.approx([50, 20, 0, 0])
    switches = table.attrs["switch_points"]
    assert len(switches) == 1
    assert switches.iloc[0]["drill_cost"] == pytest.approx(100, abs=1e-9)  # 0.4 * 250
    assert (switches.iloc[0]["from"], switches.iloc[0]["to"]) == ("drill", "walk_away")

    # break even probability: 250 p = 70
    p = tree.sensitivity("p_oil", [0.1, 0.5, 0.9]).attrs["switch_points"]
    assert p.iloc[0]["p_oil"] == pytest.approx(70 / 250, abs=1e-9)
    assert (p.iloc[0]["from"], p.iloc[0]["to"]) == ("walk_away", "drill")


def test_sensitivity_example_test_cost(example):
    table = example.sensitivity("test_cost", [0, 10, 30])
    assert table["choice"].tolist() == ["seismic_test", "seismic_test", "no_test"]
    assert table["seismic_test"].tolist() == pytest.approx([49.2, 39.2, 19.2])
    assert table["no_test"].tolist() == pytest.approx([30, 30, 30])
    switch = table.attrs["switch_points"].iloc[0]["test_cost"]
    assert switch == pytest.approx(19.2, abs=1e-9)  # 49.2 - test_cost = 30


def test_sensitivity_without_switch_and_errors():
    tree = DecisionTree.from_dict(SMALL)
    table = tree.sensitivity("drill_cost", [10, 20])
    assert table.attrs["switch_points"].empty
    with pytest.raises(TreeError, match="unknown parameter"):
        tree.sensitivity("cost", [1, 2])
    with pytest.raises(ValueError, match="finite numbers"):
        tree.sensitivity("drill_cost", [])
    chance_root = DecisionTree.from_dict(
        {
            "name": "c",
            "parameters": {"x": 1},
            "tree": {
                "type": "chance",
                "name": "C",
                "branches": [
                    {"name": "a", "probability": 0.5, "value": "x"},
                    {"name": "b", "probability": 0.5},
                ],
            },
        }
    )
    with pytest.raises(TreeError, match="decision node at the root"):
        chance_root.sensitivity("x", [1, 2])


# -- value of information and control -------------------------------------------------------------


def test_value_of_information_small_tree():
    v = DecisionTree.from_dict(SMALL).value_of_information("Outcome")
    assert isinstance(v, EventValue) and v.kind == "information"
    # oil known: drill for 180; dry known: walk away for 0
    assert v.value_with == pytest.approx(0.4 * 180 + 0.6 * 0)
    assert v.value_without == pytest.approx(30)
    assert v.difference == pytest.approx(42)
    assert v.outcomes["value"].tolist() == pytest.approx([180, 0])
    assert v.outcomes["probability"].tolist() == pytest.approx([0.4, 0.6])
    assert v.best_outcome is None


def test_value_of_control_small_tree():
    v = DecisionTree.from_dict(SMALL).value_of_control("Outcome")
    assert v.kind == "control" and v.best_outcome == "oil"
    assert v.value_with == pytest.approx(180)
    assert v.difference == pytest.approx(150)


def test_value_of_information_example(example):
    oil = example.value_of_information("Oil")
    # oil known: drill without testing, 180; dry known: test anyway, 39.2
    assert oil.value_with == pytest.approx(0.4 * 180 + 0.6 * 39.2)
    assert oil.difference == pytest.approx(56.32)

    result = example.value_of_information("Test result")
    good = -80 + 0.32 / 0.44 * 250  # 101.82, beats not testing (30)
    assert result.outcomes["value"].tolist() == pytest.approx([good, 30])
    assert result.value_with == pytest.approx(0.44 * good + 0.56 * 30)  # 61.6
    assert result.difference == pytest.approx(22.4)

    control = example.value_of_control("Test result")
    assert control.best_outcome == "good" and control.value_with == pytest.approx(good)


def test_value_of_information_minimize_and_shared_nodes():
    costs = gamble("minimize", high=100, low=0)
    v = costs.value_of_information("Coin")
    assert v.value_with == 0 and v.value_without == 0 and v.difference == 0
    cheap = gamble("minimize", high=-10, low=30)  # gamble costs 10 on average, sure 0
    v = cheap.value_of_information("Coin")
    assert v.value_with == pytest.approx(0.5 * -10 + 0.5 * 0)
    assert v.difference == pytest.approx(5)
    c = cheap.value_of_control("Coin")
    assert c.best_outcome == "heads" and c.difference == pytest.approx(10)

    same = [
        {"name": "sun", "probability": 0.7, "value": 20},
        {"name": "rain", "probability": 0.3, "value": -20},
    ]
    tree = DecisionTree.from_dict(_shared_event_tree(same))
    v = tree.value_of_information("Weather")
    # both nodes fixed together: sun -> beach 22, rain -> park -5
    assert v.outcomes["value"].tolist() == pytest.approx([22, -5])
    with pytest.raises(
        TreeError, match=r"no chance node named 'Wind'; chance nodes are: 'Weather'"
    ):
        tree.value_of_information("Wind")


# -- output ----------------------------------------------------------------------------------------


def _node_names(tree):
    names = []

    def visit(node):
        names.append(node["name"])
        for b in node["branches"]:
            if "node" in b:
                visit(b["node"])

    visit(tree.to_dict()["tree"])
    return names


def test_render(example):
    plain = example.render()
    assert "*" not in plain
    s = example.solve()
    text = example.render(s)
    for name in _node_names(example):
        assert name in plain and name in text
    lines = text.splitlines()
    assert lines[0] == "drill_or_not (maximize), value 39.2"
    assert lines[1] == "Test [decision] = 39.2"
    chosen = [line.strip() for line in lines if line.strip().startswith("*")]
    assert len(chosen) == len(s.policy)
    assert chosen[0].startswith("* seismic_test  value -10 -> Test result [chance] = 39.2")
    assert any(line.startswith("* walk_away  value 0 -> end = -10") for line in chosen)
    assert "- good  p=0.44  value 0 -> Drill after good result [decision] = 101.818" in text
    small = DecisionTree.from_dict(SMALL)
    assert small.render(small.solve()) == (
        "drill_or_not (maximize), value 30\n"
        "Drill [decision] = 30\n"
        "  * drill  value -70 -> Outcome [chance] = 30\n"
        "      - oil  p=0.4  value 250 -> end = 180\n"
        "      - dry  p=0.6  value 0 -> end = -70\n"
        "  - walk_away  value 0 -> end = 0\n"
    )
    ce = small.render(small.solve(utility="exponential", risk_tolerance=500))
    assert "certainty equivalent, exponential utility, risk tolerance 500" in ce


def test_to_dot(example):
    s = example.solve()
    dot = example.to_dot(s)
    assert dot.startswith('digraph "drill_or_not" {') and dot.rstrip().endswith("}")
    for name in _node_names(example):
        assert f'label="{name}\\n' in dot
    assert dot.count("shape=box") == 4
    assert dot.count("shape=circle") == 4
    assert dot.count("shape=triangle") == 9
    assert dot.count("style=bold") == len(s.policy)
    assert 'label="seismic_test\\n-10", style=bold' in dot
    assert 'label="no_test\\n0"];' in dot
    plain = example.to_dot()
    assert "style=bold" not in plain
    assert 'shape=box, label="Test"' in plain


def test_render_with_overridden_parameters():
    tree = DecisionTree.from_dict(SMALL)
    s = tree.solve({"drill_cost": 120})
    assert "* walk_away" in tree.render(s)
    assert "value -120" in tree.render(s)
    with pytest.raises(TypeError, match="must be a Solution"):
        tree.render("solution")


def test_reprs(example):
    assert repr(example) == "DecisionTree(name='drill_or_not', objective='maximize', nodes=8)"
    assert "Test=seismic_test" in repr(example.solve())
    assert "difference=42" in repr(DecisionTree.from_dict(SMALL).value_of_information("Outcome"))
    assert isinstance(example.solve().policy, pd.DataFrame)
