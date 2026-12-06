"""The distribution catalog: every type, its parameters from the constructors, its bounds."""

import math

import pytest

from kerteriz import commands, distribution_catalog, distribution_types, from_dict
from kerteriz.distributions import _REGISTRY, ContinuousDistribution

CATALOG = {entry["type"]: entry for entry in distribution_catalog()}


def test_every_type_is_in_the_catalog_in_order():
    assert [entry["type"] for entry in distribution_catalog()] == list(distribution_types())
    assert set(CATALOG) == set(_REGISTRY)


@pytest.mark.parametrize("name", distribution_types())
def test_entry_is_complete(name):
    entry = CATALOG[name]
    assert entry["name"] == _REGISTRY[name].__name__
    assert entry["description"].strip()
    assert "\n" not in entry["description"]
    assert entry["parameters"]
    for p in entry["parameters"]:
        assert p["description"].strip()
        assert p["kind"] in ("number", "integer", "list")
        assert isinstance(p["required"], bool)
    assert entry["truncation"] == issubclass(_REGISTRY[name], ContinuousDistribution)
    assert entry["discrete"] == _REGISTRY[name].discrete


@pytest.mark.parametrize("name", distribution_types())
def test_example_is_valid_and_uses_known_parameters(name):
    entry = CATALOG[name]
    names = {p["name"] for p in entry["parameters"]}
    example = entry["example"]
    assert example["type"] == name
    assert set(example) - {"type"} <= names
    required = {p["name"] for p in entry["parameters"] if p["required"]}
    assert required <= set(example)
    from_dict(example)


@pytest.mark.parametrize("name", distribution_types())
def test_defaults_are_those_the_constructor_uses(name):
    entry = CATALOG[name]
    example = {k: v for k, v in entry["example"].items()}
    built = from_dict(example).params
    for p in entry["parameters"]:
        if "default" in p:
            assert built[p["name"]] == p["default"]


def _bounded_cases():
    for name, entry in CATALOG.items():
        for p in entry["parameters"]:
            for key, value in p.get("bounds", {}).items():
                yield name, p, key, value


@pytest.mark.parametrize(("name", "parameter", "key", "value"), list(_bounded_cases()))
def test_bounds_are_enforced(name, parameter, key, value):
    """Each bound is the edge of what the constructor accepts."""
    example = dict(CATALOG[name]["example"])
    p = parameter["name"]
    current = example.get(p)

    def with_value(v):
        d = dict(example)
        if parameter["kind"] == "list":
            d[p] = [v] + list(current[1:])
        else:
            d[p] = v
        return d

    if key == "exclusive_minimum":
        bad = with_value(value)
    elif key == "minimum":
        bad = with_value(value - 1)
    elif key == "maximum":
        bad = with_value(value + 1)
    elif key == "min_items":
        bad = {**example, p: list(current)[: int(value) - 1]}
    elif key == "max_items":
        bad = {**example, p: list(current) + [1.0] * (int(value) + 1 - len(current))}
    else:
        pytest.fail(f"unknown bound {key}")
    with pytest.raises(ValueError):
        from_dict(bad)


def test_truncation_is_not_a_listed_parameter():
    assert [p["name"] for p in CATALOG["normal"]["parameters"]] == ["mean", "std"]
    assert [p["name"] for p in CATALOG["metalog"]["parameters"]] == [
        "coefficients",
        "lower",
        "upper",
    ]
    assert CATALOG["metalog"]["truncation"] is False


def test_pert_entry():
    shape = CATALOG["pert"]["parameters"][3]
    assert shape == {
        "name": "shape",
        "description": shape["description"],
        "kind": "number",
        "required": False,
        "default": 4.0,
        "bounds": {"exclusive_minimum": 0},
    }
    assert CATALOG["binomial"]["parameters"][0]["kind"] == "integer"
    assert CATALOG["discrete"]["parameters"][0]["kind"] == "list"
    assert math.isclose(from_dict(CATALOG["pert"]["example"]).mean(), (1 + 12 + 8) / 6)


def test_command():
    document = commands.execute("distribution_catalog")
    assert document["command"] == "distribution_catalog"
    assert [t["type"] for t in document["types"]] == list(distribution_types())
    assert commands.to_jsonable(document) == document
