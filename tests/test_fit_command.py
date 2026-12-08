"""The fit command as the web app's Data tab uses it: the ranking with each family's
parameters, a chart per fitted family, and the two ways a fit becomes a model input (fixed
parameters, or a fit input that names the file and column)."""

import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from kerteriz import commands, fitting
from kerteriz.commands import CommandError, to_jsonable


@pytest.fixture
def csv_path(tmp_path):
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {
            "cost": rng.lognormal(4, 0.3, 400),
            "count": rng.poisson(3, 400),
            "site": rng.choice(["a", "b"], 400),
        }
    )
    df.loc[::50, "cost"] = np.nan
    path = tmp_path / "history.csv"
    df.to_csv(path, index=False)
    return path


def test_charts_are_off_by_default(csv_path):
    doc = commands.fit(str(csv_path), column="cost")
    assert "charts" not in doc


def test_a_chart_for_each_fitted_family(csv_path):
    doc = to_jsonable(commands.fit(str(csv_path), column="cost", charts=True))
    fitted = [row["family"] for row in doc["table"] if row["skipped"] is None]
    skipped = [row["family"] for row in doc["table"] if row["skipped"] is not None]
    assert list(doc["charts"]) == fitted
    assert not set(skipped) & set(doc["charts"])
    for family, svg in doc["charts"].items():
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert f"{family} fitted to cost" in svg
    # every value that is not missing is in the histogram
    assert doc["n"] == 392 and doc["dropped"] == 8


def test_each_row_gives_a_fixed_input(csv_path):
    """A row's family and parameters are a distribution dict a model accepts."""
    doc = to_jsonable(commands.fit(str(csv_path), column="cost"))
    inputs = {
        row["family"]: {"type": row["family"], **row["parameters"]}
        for row in doc["table"]
        if row["skipped"] is None
    }
    assert {"type": doc["best_name"], **doc["table"][0]["parameters"]} == doc["best"]
    model = {"name": "m", "inputs": inputs, "outputs": {"t": " + ".join(inputs)}}
    checked = commands.validate(content=commands.dumps(model))
    assert checked["counts"]["inputs"] == len(inputs)


def test_whole_numbers_fit_count_families(csv_path):
    doc = to_jsonable(commands.fit(str(csv_path), column="count", charts=True))
    assert {row["family"] for row in doc["table"]} == {"poisson", "negative_binomial"}
    assert set(doc["charts"]) <= {"poisson", "negative_binomial"}


def test_a_linked_input_is_a_fit_input(csv_path):
    """The linked form: a fit input naming the file and the column, pinned to one family."""
    text = (
        "name: m\n"
        f"data:\n  history: {{path: {csv_path.name}}}\n"
        "inputs:\n  n: {type: fit, data: history, column: count, candidates: [poisson]}\n"
        "outputs:\n  t: n * 2\n"
    )
    checked = commands.validate(content=text, base_dir=str(csv_path.parent))
    assert checked["counts"]["inputs"] == 1
    ran = commands.simulate(content=text, base_dir=str(csv_path.parent), n=200, seed=1)
    assert ran["run"]["fits"]["n"]["family"] == "poisson"


def test_a_linked_column_with_missing_values_is_refused(csv_path):
    text = (
        "name: m\n"
        f"data:\n  history: {{path: {csv_path.name}}}\n"
        "inputs:\n  c: {type: fit, data: history, column: cost}\n"
        "outputs:\n  t: c\n"
    )
    with pytest.raises(Exception, match="8 non-finite value"):
        commands.validate(content=text, base_dir=str(csv_path.parent))


def test_a_missing_linked_file_names_its_path(tmp_path):
    text = (
        "name: m\n"
        "data:\n  history: {path: files/gone.csv}\n"
        "inputs:\n  c: {type: fit, data: history, column: cost}\n"
        "outputs:\n  t: c\n"
    )
    with pytest.raises(Exception) as caught:
        commands.validate(content=text, base_dir=str(tmp_path))
    _, _, message = commands.classify(caught.value)
    assert message.startswith("input 'c': data file not found: ")
    assert message.replace("\\", "/").endswith("files/gone.csv")


def test_charts_with_a_subsample(tmp_path, monkeypatch):
    """Above the rank limit the fit uses a subsample; the charts show every value."""
    import functools

    monkeypatch.setattr(fitting, "fit", functools.partial(fitting.fit, rank_rows=300))
    rng = np.random.default_rng(5)
    path = tmp_path / "big.csv"
    pd.DataFrame({"x": rng.normal(10, 2, 1000)}).to_csv(path, index=False)
    doc = to_jsonable(commands.fit(str(path), column="x", candidates=["normal"], charts=True))
    assert doc["subsample"]["size"] == 300
    assert "1,000 values" in doc["charts"]["normal"]


@pytest.mark.parametrize(
    ("column", "message"),
    [("site", "not numeric"), ("empty", "at least 5")],
)
def test_columns_that_cannot_be_fitted(tmp_path, column, message):
    path = tmp_path / "t.csv"
    pd.DataFrame({"site": list("abcdef"), "empty": [np.nan] * 6}).to_csv(path, index=False)
    with pytest.raises((CommandError, ValueError), match=message):
        commands.fit(str(path), column=column, charts=True)
