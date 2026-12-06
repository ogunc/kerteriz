import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from kerteriz import Model, SobolResult, simulate, sobol, spider, tornado

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "project_cost" / "model.yaml"


def normal(mean, std):
    return {"type": "normal", "mean": mean, "std": std}


def uniform(low, high):
    return {"type": "uniform", "low": low, "high": high}


# -- sensitivity from a result -------------------------------------------------------------------


@pytest.fixture(scope="module")
def linear():
    """y = 2a + b with std(a) = 1, std(b) = 3: var(y) = 4 + 9 = 13."""
    m = Model.from_dict(
        {
            "name": "linear",
            "inputs": {"a": normal(0, 1), "b": normal(5, 3), "k": 2},
            "outputs": {"y": "k * a + b", "positive": "y > 5"},
        }
    )
    return simulate(m, n=20_000, seed=3)


def test_linear_model_against_analytical_values(linear):
    t = linear.sensitivity("y")
    assert list(t.columns) == [
        "input",
        "spearman",
        "src",
        "srrc",
        "contribution",
        "signed_contribution",
        "note",
    ]
    assert list(t["input"]) == ["b", "a"]  # b explains 9/13 of the variance
    row = t.set_index("input")
    assert row.loc["a", "src"] == pytest.approx(2 / math.sqrt(13), abs=0.01)
    assert row.loc["b", "src"] == pytest.approx(3 / math.sqrt(13), abs=0.01)
    assert row.loc["a", "contribution"] == pytest.approx(4 / 13, abs=0.02)
    assert row.loc["b", "contribution"] == pytest.approx(9 / 13, abs=0.02)
    assert t["contribution"].sum() == pytest.approx(1.0)
    assert t.attrs["r_squared"] == pytest.approx(1.0, abs=1e-9)
    assert t.attrs["r_squared_rank"] > 0.95
    assert t.attrs["output"] == "y"
    assert t["note"].tolist() == [None, None]


def test_measures_match_direct_computation(linear):
    from scipy import stats

    t = linear.sensitivity("y").set_index("input")
    s = linear.samples
    for name in ("a", "b"):
        rho = stats.spearmanr(s[name], s["y"]).statistic
        assert t.loc[name, "spearman"] == pytest.approx(rho, abs=1e-12)
    z = lambda v: (v - v.mean()) / v.std()  # noqa: E731
    x = np.column_stack([z(s["a"]), z(s["b"])])
    coef = np.linalg.lstsq(x, z(s["y"]), rcond=None)[0]
    assert t.loc["a", "src"] == pytest.approx(coef[0])
    assert t.loc["b", "src"] == pytest.approx(coef[1])


def test_negative_effects_keep_their_sign():
    m = Model.from_dict(
        {
            "name": "signs",
            "inputs": {"a": normal(0, 1), "b": normal(0, 1)},
            "outputs": {"y": "b - 3 * a"},
        }
    )
    t = simulate(m, n=5000, seed=1).sensitivity("y").set_index("input")
    assert t.loc["a", "srrc"] < 0 and t.loc["a", "spearman"] < 0
    assert t.loc["a", "signed_contribution"] == pytest.approx(-t.loc["a", "contribution"])
    assert t.loc["b", "signed_contribution"] > 0


def test_monotonic_nonlinear_model_fits_better_on_ranks():
    m = Model.from_dict(
        {
            "name": "monotonic",
            "inputs": {"a": uniform(0, 1), "b": uniform(0, 1)},
            "outputs": {"y": "exp(8 * a) + b ** 3"},
        }
    )
    t = simulate(m, n=10_000, seed=2).sensitivity("y")
    assert t.attrs["r_squared_rank"] > t.attrs["r_squared"] + 0.1
    assert t.attrs["r_squared_rank"] > 0.9
    assert t["input"].iloc[0] == "a"


def test_zero_variance_input_is_listed_with_nan_and_a_note():
    m = Model.from_dict(
        {
            "name": "flat",
            "inputs": {
                "a": normal(0, 1),
                "z": {"type": "discrete", "values": [5], "probabilities": [1]},
            },
            "outputs": {"y": "2 * a + z"},
        }
    )
    r = simulate(m, n=2000, seed=4)
    t = r.sensitivity("y")
    assert list(t["input"]) == ["a", "z"]  # listed last
    z = t.iloc[1]
    assert np.isnan(z[["spearman", "src", "srrc", "contribution"]].astype(float)).all()
    assert z["note"] == "zero variance in the samples"
    assert t.iloc[0]["contribution"] == pytest.approx(1.0)
    tor = r.tornado("y")
    assert list(tor["input"]) == ["a", "z"]
    assert np.isnan(tor.iloc[1]["swing"]) and tor.iloc[1]["note"] == "zero variance in the samples"
    assert tor.iloc[0]["note"] is None


def test_boolean_output_is_treated_as_zero_one(linear):
    t = linear.sensitivity("positive")
    assert t["input"].iloc[0] == "b"
    tor = linear.tornado("positive")
    y = linear.values("positive").astype(float)
    assert tor["base"].iloc[0] == pytest.approx(y.mean())
    b = linear.values("b")
    row = tor.set_index("input").loc["b"]
    assert row["high_value"] == pytest.approx(y[b >= np.percentile(b, 90)].mean())
    assert 0 <= row["low_value"] <= row["high_value"] <= 1


def test_zero_variance_output_raises():
    m = Model.from_dict({"name": "c", "inputs": {"a": normal(0, 1)}, "outputs": {"y": "a * 0"}})
    with pytest.raises(ValueError, match="zero variance"):
        simulate(m, n=100, seed=1).sensitivity("y")


@pytest.mark.parametrize("statistic", ["mean", "p90", "p10", "std"])
def test_result_tornado_against_numpy(linear, statistic):
    t = linear.tornado("y", statistic=statistic, low=20, high=80)
    assert list(t.columns) == ["input", "low_value", "high_value", "base", "swing", "note"]
    y = linear.values("y")
    stat = {
        "mean": np.mean,
        "p90": lambda v: np.percentile(v, 90),
        "p10": lambda v: np.percentile(v, 10),
        "std": lambda v: np.std(v, ddof=1),
    }[statistic]
    for row in t.itertuples():
        x = linear.values(row.input)
        assert row.low_value == pytest.approx(stat(y[x <= np.percentile(x, 20)]))
        assert row.high_value == pytest.approx(stat(y[x >= np.percentile(x, 80)]))
        assert row.base == pytest.approx(stat(y))
        assert row.swing == pytest.approx(row.high_value - row.low_value)
    assert t["swing"].abs().is_monotonic_decreasing


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda r: r.sensitivity("nope"), KeyError, "no output 'nope'"),
        (lambda r: r.sensitivity("a"), KeyError, "no output 'a'"),
        (lambda r: r.tornado("y", low=90, high=10), ValueError, "low < high"),
        (lambda r: r.tornado("y", high=120), ValueError, "high <= 100"),
        (lambda r: r.tornado("y", statistic="median"), ValueError, "statistic must be"),
    ],
)
def test_result_errors(linear, call, error, match):
    with pytest.raises(error, match=match):
        call(linear)


# -- one at a time --------------------------------------------------------------------------------

SMALL = {
    "name": "small",
    "inputs": {
        "a": uniform(0, 10),
        "b": {"type": "discrete", "values": [1, 2, 3], "probabilities": [0.2, 0.5, 0.3]},
        "c": 2,
    },
    "outputs": {"y": "a * c + b"},
}


def small():
    return Model.from_dict(SMALL)


def test_oat_tornado_against_hand_computed_values():
    # base: a = 5, b = 2 (its median) -> y = 12; p10: a = 1, b = 1; p90: a = 9, b = 3
    t = tornado(small(), "y")
    assert list(t.columns) == [
        "input",
        "low_value",
        "high_value",
        "base",
        "swing",
        "note",
        "input_low",
        "input_base",
        "input_high",
    ]
    assert list(t["input"]) == ["a", "b"]
    a, b = t.iloc[0], t.iloc[1]
    assert (a["low_value"], a["high_value"], a["base"], a["swing"]) == pytest.approx(
        (4, 20, 12, 16)
    )
    assert (a["input_low"], a["input_base"], a["input_high"]) == pytest.approx((1, 5, 9))
    assert (b["low_value"], b["high_value"], b["swing"]) == pytest.approx((11, 13, 2))
    assert (b["input_low"], b["input_base"], b["input_high"]) == (1, 2, 3)


def test_oat_tornado_with_explicit_values():
    t = tornado(small(), "y", values={"a": (0, 10)}).set_index("input")
    assert (t.loc["a", "low_value"], t.loc["a", "high_value"]) == pytest.approx((2, 22))
    assert t.loc["b", "swing"] == pytest.approx(2)  # b still uses its percentiles
    t = tornado(small(), "y", values={"b": (0, 1, 5)}).set_index("input")
    assert t.loc["a", "base"] == pytest.approx(11)  # 5 * 2 + 1
    assert (t.loc["a", "low_value"], t.loc["a", "high_value"]) == pytest.approx((3, 19))
    assert (t.loc["b", "low_value"], t.loc["b", "high_value"]) == pytest.approx((10, 15))
    assert t.loc["b", "input_base"] == 1


def test_oat_tornado_with_other_percentiles():
    t = tornado(small(), "y", low=25, high=75, base=50).set_index("input")
    assert (t.loc["a", "input_low"], t.loc["a", "input_high"]) == pytest.approx((2.5, 7.5))
    assert (t.loc["a", "low_value"], t.loc["a", "high_value"]) == pytest.approx((7, 17))


def test_oat_with_a_callable_output():
    m = small().add_output("product", lambda a, b: a * b)
    t = tornado(m, "product").set_index("input")
    assert t.loc["a", "base"] == pytest.approx(10)  # 5 * 2
    assert (t.loc["a", "low_value"], t.loc["a", "high_value"]) == pytest.approx((2, 18))
    assert (t.loc["b", "low_value"], t.loc["b", "high_value"]) == pytest.approx((5, 15))
    s = spider(m, "product", percentiles=(10, 90))
    assert s["output_value"].tolist() == pytest.approx([2, 18, 5, 15])


def test_spider_against_hand_computed_values():
    s = spider(small(), "y", percentiles=(10, 50, 90))
    assert list(s.columns) == ["input", "percentile", "input_value", "output_value"]
    assert s["input"].tolist() == ["a", "a", "a", "b", "b", "b"]
    assert s["percentile"].tolist() == [10, 50, 90, 10, 50, 90]
    assert s["input_value"].tolist() == pytest.approx([1, 5, 9, 1, 2, 3])
    assert s["output_value"].tolist() == pytest.approx([4, 12, 20, 11, 12, 13])
    assert len(spider(small(), "y")) == 10  # default: 5 percentiles per input


def test_oat_boolean_output():
    m = small().add_output("big", lambda y: y > 15)
    t = tornado(m, "big").set_index("input")
    assert (t.loc["a", "low_value"], t.loc["a", "high_value"], t.loc["a", "base"]) == (0, 1, 0)
    assert t.loc["b", "swing"] == 0


@pytest.mark.parametrize(
    ("call", "error", "match"),
    [
        (lambda m: tornado(m, "nope"), KeyError, "no output 'nope'"),
        (lambda m: tornado(m, "y", low=0), ValueError, "low must be strictly between 0 and 100"),
        (lambda m: tornado(m, "y", low=60, high=40), ValueError, "low must be < high"),
        (lambda m: tornado(m, "y", values={"c": (1, 2)}), ValueError, "'c'.*a constant"),
        (lambda m: tornado(m, "y", values={"q": (1, 2)}), ValueError, "'q' is not an uncertain"),
        (lambda m: tornado(m, "y", values={"a": (1,)}), ValueError, r"\(low, high\)"),
        (lambda m: spider(m, "y", percentiles=(10, 10)), ValueError, "must not repeat"),
        (lambda m: spider(m, "y", percentiles=(0, 50)), ValueError, "strictly between"),
        (lambda m: tornado("model", "y"), ValueError, "kerteriz Model"),
    ],
)
def test_oat_errors(call, error, match):
    with pytest.raises(error, match=match):
        call(small())


# -- Sobol ----------------------------------------------------------------------------------------


def ishigami():
    m = Model.from_dict(
        {"name": "ishigami", "inputs": {x: uniform(-math.pi, math.pi) for x in ("x1", "x2", "x3")}}
    )

    def y(x1, x2, x3):
        return np.sin(x1) + 7 * np.sin(x2) ** 2 + 0.1 * x3**4 * np.sin(x1)

    return m.add_output("y", y)


@pytest.fixture(scope="module")
def ishigami_result():
    return sobol(ishigami(), "y", n=4096, seed=7, second_order=True)


def test_sobol_ishigami_against_analytical_indices(ishigami_result):
    r = ishigami_result
    assert isinstance(r, SobolResult)
    t = r.table.set_index("input")
    assert list(r.table.columns) == ["input", "first", "first_conf", "total", "total_conf"]
    assert list(r.table["input"]) == ["x1", "x2", "x3"]  # sorted by total
    for name, first, total in [("x1", 0.314, 0.558), ("x2", 0.442, 0.442), ("x3", 0.0, 0.244)]:
        assert t.loc[name, "first"] == pytest.approx(first, abs=0.04), name
        assert t.loc[name, "total"] == pytest.approx(total, abs=0.04), name
    assert (r.table[["first_conf", "total_conf"]] > 0).all().all()
    pairs = r.pairs.set_index(["input_1", "input_2"])
    assert pairs.loc[("x1", "x3"), "second"] == pytest.approx(0.244, abs=0.06)
    assert abs(pairs.loc[("x1", "x2"), "second"]) < 0.06


def test_sobol_records_n_evaluations_and_seed(ishigami_result):
    assert ishigami_result.n == 4096
    assert ishigami_result.evaluations == 4096 * (2 * 3 + 2)
    assert ishigami_result.seed == 7
    first_only = sobol(ishigami(), "y", n=256, seed=1)
    assert first_only.evaluations == 256 * (3 + 2)
    assert first_only.pairs is None
    assert "evaluations=1280" in repr(first_only)


def test_sobol_is_reproducible():
    a = sobol(ishigami(), "y", n=512, seed=11)
    b = sobol(ishigami(), "y", n=512, seed=11)
    pd.testing.assert_frame_equal(a.table, b.table)
    drawn = sobol(ishigami(), "y", n=512)
    assert isinstance(drawn.seed, int)
    again = sobol(ishigami(), "y", n=512, seed=drawn.seed)
    pd.testing.assert_frame_equal(drawn.table, again.table)


def test_sobol_with_expression_output_and_boolean_output():
    m = Model.from_dict(
        {
            "name": "additive",
            "inputs": {"a": normal(0, 1), "b": normal(0, 2)},
            "outputs": {"y": "a + b", "big": "y > 1"},
        }
    )
    t = sobol(m, "y", n=2048, seed=2).table.set_index("input")
    assert t.loc["b", "first"] == pytest.approx(0.8, abs=0.05)  # 4 / (1 + 4)
    assert t.loc["a", "total"] == pytest.approx(0.2, abs=0.05)
    big = sobol(m, "big", n=2048, seed=2).table
    assert big["input"].iloc[0] == "b"


def test_sobol_raises_on_correlated_model():
    m = Model.from_dict(
        {
            "name": "corr",
            "inputs": {"a": normal(0, 1), "b": normal(0, 1)},
            "correlations": {"pairs": [{"between": ["a", "b"], "value": 0.5}]},
            "outputs": {"y": "a + b"},
        }
    )
    with pytest.raises(ValueError, match="assume independent inputs.*result.sensitivity"):
        sobol(m, "y", n=256, seed=1)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"n": 1000}, "power of 2"),
        ({"n": 0}, "power of 2"),
        ({"seed": -1}, "seed must be"),
        ({"conf_level": 1.5}, "conf_level"),
    ],
)
def test_sobol_errors(kwargs, match):
    with pytest.raises(ValueError, match=match):
        sobol(ishigami(), "y", **kwargs)


def test_sobol_zero_variance_input_gets_zero_indices():
    m = Model.from_dict(
        {
            "name": "flat",
            "inputs": {
                "a": normal(0, 1),
                "z": {"type": "discrete", "values": [5], "probabilities": [1]},
            },
            "outputs": {"y": "a + z"},
        }
    )
    t = sobol(m, "y", n=512, seed=3).table.set_index("input")
    assert t.loc["z", "first"] == pytest.approx(0, abs=1e-12)
    assert t.loc["z", "total"] == pytest.approx(0, abs=1e-12)
    assert t.loc["a", "total"] == pytest.approx(1, abs=0.05)


def test_sobol_without_salib_names_the_extra(monkeypatch):
    for module in ("SALib", "SALib.analyze", "SALib.sample"):
        monkeypatch.setitem(sys.modules, module, None)  # None makes the import fail
    with pytest.raises(ImportError, match=re.escape("pip install kerteriz[sobol]")):
        sobol(ishigami(), "y", n=256, seed=1)


# -- the example model ----------------------------------------------------------------------------


def test_example_model_runs_through_all_four_analyses():
    model = Model.from_yaml(EXAMPLE)
    result = simulate(model, n=5000, seed=42)

    t = result.sensitivity("total")
    assert set(t["input"]) == {"labour", "material", "delay"}
    assert t["input"].iloc[0] == "delay"
    assert 0.9 < t.attrs["r_squared_rank"] <= 1

    rt = result.tornado("total", statistic="p90")
    assert rt["input"].iloc[0] == "delay" and (rt["swing"] > 0).all()

    oat = tornado(model, "total")
    assert oat["input"].iloc[0] == "delay"
    at_base = oat.set_index("input")["input_base"]
    expected = at_base["labour"] + at_base["material"] + at_base["delay"] * 12.5  # rate 12.5
    assert oat["base"].iloc[0] == pytest.approx(expected)
    assert len(spider(model, "total")) == 15

    with pytest.raises(ValueError, match="independent inputs"):
        sobol(model, "total", n=256, seed=1)
    spec = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    del spec["correlations"]
    independent = Model.from_dict(spec, base_dir=EXAMPLE.parent)
    s = sobol(independent, "total", n=1024, seed=5)
    assert s.table["input"].iloc[0] == "delay"
    assert s.table["total"].sum() == pytest.approx(1, abs=0.1)  # an additive model


def test_regression_with_non_finite_least_squares_raises(monkeypatch):
    # NumPy in Pyodide can return NaN where native NumPy raises LinAlgError
    from kerteriz.sensitivity import _standardized_regression

    def nan_lstsq(a, b, rcond=None):
        return np.full(np.shape(a)[1], np.nan), None, 0, None

    rng = np.random.default_rng(1)
    x = rng.normal(size=(50, 2))
    monkeypatch.setattr(np.linalg, "lstsq", nan_lstsq)
    with pytest.raises(np.linalg.LinAlgError):
        _standardized_regression(x, x.sum(axis=1))
