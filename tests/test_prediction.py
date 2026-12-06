import json
import sys

import numpy as np
import pandas as pd
import pytest

from kerteriz import Bernoulli, Empirical, Model, Predictor, StatisticsError, simulate, train

pytest.importorskip("sklearn")


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------


def nonlinear(n, seed):
    """A target driven by an interaction and a threshold, with two pure noise columns."""
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.uniform(-2, 2, (3, n))
    group = rng.choice(["a", "b", "c"], n)
    y = (
        4 * np.sin(2 * x1) * x2
        + 3 * (x3 > 0) * x1
        + np.where(group == "c", 2.0, 0.0)
        + rng.normal(0, 0.5, n)
    )
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "group": group,
            "noise1": rng.normal(size=n),
            "noise2": rng.normal(size=n),
            "y": y,
        }
    )


def linear_data(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 3))
    y = 10 + 2 * x[:, 0] - 1.5 * x[:, 1] + 0.5 * x[:, 2] + rng.normal(0, 1, n)
    return pd.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "y": y})


def classes_data(n, seed, k):
    """A class drawn from a softmax of linear scores of two numeric columns and a group."""
    rng = np.random.default_rng(seed)
    x1, x2 = rng.normal(size=(2, n))
    group = rng.choice(["u", "v"], n)
    g = (group == "v").astype(float)
    scores = np.column_stack([3 * x1, 3 * x2 + g, -3 * x1 - 3 * x2][:k])
    prob = np.exp(scores - scores.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    labels = np.array(["red", "green", "blue"][:k])
    y = labels[[rng.choice(k, p=p) for p in prob]]
    return pd.DataFrame({"x1": x1, "x2": x2, "group": group, "label": y})


@pytest.fixture(scope="module")
def nonlinear_fit():
    return train(nonlinear(300, 1), "y", seed=3)


@pytest.fixture(scope="module")
def linear_fit():
    return train(linear_data(300, 2), "y", seed=4)


@pytest.fixture(scope="module")
def two_classes():
    return train(classes_data(240, 5, 2), "label", seed=6)


@pytest.fixture(scope="module")
def three_classes():
    return train(classes_data(240, 7, 3), "label", seed=8)


@pytest.fixture(scope="module")
def noise_fit():
    rng = np.random.default_rng(9)
    df = pd.DataFrame(rng.normal(size=(150, 4)), columns=["a", "b", "c", "y"])
    return train(df, "y", seed=10)


@pytest.fixture(scope="module")
def messy():
    """Missing feature values, a constant column, an identifier and missing targets."""
    df = linear_data(160, 11)
    rng = np.random.default_rng(12)
    df["site"] = rng.choice(["north", "south", "east"], len(df))
    df.loc[df["site"] == "south", "y"] += 3
    df["constant"] = 1.0
    df["code"] = [f"R{i:04d}" for i in range(len(df))]
    df.loc[[3, 17, 40], "a"] = np.nan
    df.loc[[5, 50], "site"] = np.nan
    df.loc[[0, 20, 99], "y"] = np.nan
    return df


@pytest.fixture(scope="module")
def messy_fit(messy):
    return train(messy, "y", seed=13)


# ---------------------------------------------------------------------------
# Method selection
# ---------------------------------------------------------------------------


def test_nonlinear_signal_prefers_trees(nonlinear_fit):
    p = nonlinear_fit
    assert p.kind == "regression"
    assert p.chosen in ("forest", "boosting")
    cv = p.comparison["cv_mean"]
    best_tree = min(cv["forest"], cv["boosting"])
    assert best_tree < 0.8 * cv["linear"]
    assert best_tree < 0.6 * cv["baseline"]
    assert p.test["rmse"] < 0.8 * p.test["baseline_rmse"]


def test_noise_columns_rank_last_in_importance(nonlinear_fit):
    importance = nonlinear_fit.importance()
    assert list(importance.columns) == ["importance", "std"]
    assert set(importance.index[-2:]) == {"noise1", "noise2"}
    assert importance["importance"].is_monotonic_decreasing
    assert (importance["std"] >= 0).all()


def test_comparison_table(nonlinear_fit):
    c = nonlinear_fit.comparison
    assert set(c.index) == {"baseline", "linear", "forest", "boosting", "neural"}
    assert list(c.columns) == ["cv_mean", "cv_std", "fit_seconds", "chosen", "note"]
    assert c["cv_mean"].is_monotonic_increasing
    assert c["chosen"].sum() == 1 and c.index[c["chosen"]][0] == nonlinear_fit.chosen
    assert (c["fit_seconds"] > 0).all()
    assert nonlinear_fit.metric == "rmse"


def test_linear_data_linear_close_to_best(linear_fit):
    cv = linear_fit.comparison["cv_mean"]
    assert cv["linear"] <= 1.05 * cv.min()
    assert linear_fit.test["r_squared"] > 0.8
    assert linear_fit.test["baseline_r_squared"] < 0.05


@pytest.mark.parametrize("fixture, k", [("two_classes", 2), ("three_classes", 3)])
def test_classification(request, fixture, k):
    p = request.getfixturevalue(fixture)
    t = p.test
    assert p.kind == "classification" and p.metric == "log_loss"
    assert len(p.classes) == k
    assert t["accuracy"] > t["baseline_accuracy"] + 0.2
    assert t["log_loss"] < t["baseline_log_loss"]
    assert 0 <= t["balanced_accuracy"] <= 1
    assert ("auc" in t) == (k == 2)
    confusion = t["confusion"]
    assert confusion.shape == (k, k)
    assert int(confusion.to_numpy().sum()) == t["n"] == len(p.rows["test"])
    assert np.isclose(np.trace(confusion.to_numpy()) / t["n"], t["accuracy"])

    rows = classes_data(50, 99, k)
    pred = p.predict(rows)
    prob = pred[[f"probability_{c}" for c in p.classes]]
    assert np.allclose(prob.sum(axis=1), 1)
    assert set(pred["predicted"]) <= set(p.classes)
    assert (pred["predicted"] == prob.idxmax(axis=1).str.removeprefix("probability_")).all()


def test_two_classes_distribution_is_bernoulli(two_classes):
    row = {"x1": 1.0, "x2": -0.5, "group": "u"}
    d = two_classes.distribution(row)
    assert isinstance(d, Bernoulli)
    assert two_classes.positive == two_classes.classes[1]
    prob = two_classes.predict(row)[f"probability_{two_classes.positive}"].iloc[0]
    assert np.isclose(d.mean(), prob)


def test_three_classes_distribution_raises(three_classes):
    with pytest.raises(StatisticsError, match="two classes"):
        three_classes.distribution({"x1": 0.0, "x2": 0.0, "group": "u"})


def test_pure_noise_gives_caution(noise_fit):
    cv = noise_fit.comparison["cv_mean"]
    others = cv.drop("baseline")
    assert others.min() > 0.95 * cv["baseline"]
    assert "Caution" in noise_fit.text()


def test_text(nonlinear_fit, two_classes):
    text = nonlinear_fit.text()
    assert "Prediction of y (regression) from 6 column(s)" in text
    assert f"Method: {nonlinear_fit.chosen}" in text
    assert "baseline" in text and "Top drivers:" in text
    assert "Caution" not in text
    assert str(nonlinear_fit) == text
    assert "accuracy" in two_classes.text() and "area under the curve" in two_classes.text()


# ---------------------------------------------------------------------------
# Intervals and leakage
# ---------------------------------------------------------------------------


def test_conformal_coverage(linear_fit):
    """At level 0.9 the coverage on fresh rows lies between 0.82 and 0.97: the calibration
    set has 60 residuals, so the coverage of one fit varies by about 0.04 around 0.9."""
    fresh = linear_data(2000, 77)
    pred = linear_fit.predict(fresh, level=0.9)
    inside = (fresh["y"] >= pred["lower"]) & (fresh["y"] <= pred["upper"])
    assert len(linear_fit.rows["calibration"]) == 60
    assert 0.82 <= inside.mean() <= 0.97
    assert (pred["upper"] - pred["lower"] > 0).all()
    wide = linear_fit.predict(fresh.head(5), level=0.98)
    assert ((wide["upper"] - wide["lower"]) > (pred["upper"] - pred["lower"]).head(5)).all()


def test_interval_with_too_few_residuals_is_unbounded(linear_fit):
    with pytest.warns(UserWarning, match="too few"):
        pred = linear_fit.predict(linear_data(3, 1), level=0.999)
    assert np.isinf(pred["upper"]).all()
    with pytest.raises(StatisticsError, match="level"):
        linear_fit.predict(linear_data(3, 1), level=1.5)


def test_no_leakage(linear_fit):
    data = linear_data(300, 2)
    rows = linear_fit.rows
    training, test = set(rows["training"]), set(rows["test"])
    assert not training & test
    assert training | test == set(data.index)
    assert set(rows["calibration"]) <= training
    assert len(test) == 60
    model = linear_fit._model
    imputer = model.named_steps["prepare"].named_transformers_["numeric"].named_steps["impute"]
    expected = data.loc[rows["training"], ["a", "b", "c"]].median().to_numpy()
    assert np.allclose(imputer.statistics_, expected)
    assert model.named_steps["model"].n_features_in_ == 3
    # a fresh fit on the training rows alone reproduces the final model exactly
    from sklearn.base import clone

    training_rows = data.loc[rows["training"]]
    again = clone(model).fit(training_rows[["a", "b", "c"]], training_rows["y"])
    features = data[["a", "b", "c"]]
    assert np.allclose(again.predict(features), model.predict(features))


# ---------------------------------------------------------------------------
# Messy data
# ---------------------------------------------------------------------------


def test_dropped_columns_and_missing_target(messy_fit):
    p = messy_fit
    assert p.dropped == {"constant": "constant", "code": "identifier"}
    assert p.features == ("a", "b", "c", "site")
    assert p.categorical == ("site",)
    assert list(p.rows["missing_target"]) == [0, 20, 99]
    assert len(p.rows["training"]) + len(p.rows["test"]) == 157
    assert "Columns dropped: constant (constant), code (identifier)" in p.text()
    assert "3 with a missing target set aside" in p.text()


def test_missing_values_and_unseen_category(messy_fit):
    rows = pd.DataFrame(
        {
            "a": [np.nan, 0.5, 0.1],
            "b": [0.0, np.nan, 0.2],
            "c": [1.0, 0.0, 0.3],
            "site": ["north", "west", np.nan],
            "extra": [1, 2, 3],
        }
    )
    pred = messy_fit.predict(rows)
    assert list(pred.columns) == ["prediction", "lower", "upper"]
    assert np.isfinite(pred.to_numpy()).all()


def test_fill_missing(messy, messy_fit):
    filled = messy_fit.fill_missing(messy)
    assert list(filled.index) == [0, 20, 99]
    assert filled["y"].notna().all()
    assert (filled["lower"] <= filled["y"]).all() and (filled["y"] <= filled["upper"]).all()
    expected = messy_fit.predict(messy.loc[[0, 20, 99]])["prediction"]
    assert np.allclose(filled["y"], expected)
    assert len(messy_fit.fill_missing(messy.dropna(subset=["y"]))) == 0


def test_fill_missing_classification(two_classes):
    df = classes_data(20, 3, 2).astype({"label": object})
    df.loc[[2, 4], "label"] = np.nan
    filled = two_classes.fill_missing(df)
    assert list(filled.index) == [2, 4]
    assert set(filled["label"]) <= set(two_classes.classes)
    assert f"probability_{two_classes.positive}" in filled.columns


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------


def test_forced_kind_and_named_method():
    rng = np.random.default_rng(14)
    df = pd.DataFrame({"x": rng.normal(size=120)})
    df["y"] = np.clip(np.round(2 + df["x"] + rng.normal(0, 0.5, 120)), 0, 4).astype(int)
    assert train(df, "y", method="linear", seed=1).kind == "classification"
    p = train(df, "y", kind="regression", method="forest", seed=1)
    assert p.kind == "regression" and p.chosen == "forest"
    assert len(p.comparison) == 5 and bool(p.comparison.loc["forest", "chosen"])
    assert "Method: forest (named;" in p.text()


def test_reproducible_with_seed():
    df = linear_data(80, 15)
    first = train(df, "y", seed=21)
    second = train(df, "y", seed=21)
    pd.testing.assert_frame_equal(
        first.comparison.drop(columns="fit_seconds"), second.comparison.drop(columns="fit_seconds")
    )
    pd.testing.assert_frame_equal(first.predict(df), second.predict(df))
    assert first.test == second.test
    drawn = train(df, "y", method="linear")
    assert isinstance(drawn.seed, int)
    again = train(df, "y", method="linear", seed=drawn.seed)
    pd.testing.assert_frame_equal(drawn.predict(df), again.predict(df))


def test_table_from_path(tmp_path):
    path = tmp_path / "data.csv"
    linear_data(60, 16).to_csv(path, index=False)
    p = train(path, "y", method="linear", folds=3, seed=1)
    assert p.features == ("a", "b", "c") and p.folds == 3


# ---------------------------------------------------------------------------
# Model input
# ---------------------------------------------------------------------------


def test_distribution_feeds_a_model(linear_fit):
    row = {"a": 0.5, "b": -0.2, "c": 1.0}
    d = linear_fit.distribution(row)
    assert isinstance(d, Empirical)
    assert d.values.size == len(linear_fit.rows["calibration"])
    prediction = linear_fit.predict(row)["prediction"].iloc[0]
    assert np.isclose(np.median(d.values - prediction), np.median(linear_fit._residuals))
    spec = {
        "name": "use_prediction",
        "inputs": {"y": d.to_dict(), "price": 3.0},
        "outputs": {"revenue": "y * price"},
    }
    result = simulate(Model.from_dict(spec), n=2000, seed=1)
    mean = result.summary().loc["revenue", "mean"]
    assert mean == pytest.approx(3 * d.mean(), rel=0.05)
    with pytest.raises(StatisticsError, match="one row"):
        linear_fit.distribution(linear_data(2, 1))


# ---------------------------------------------------------------------------
# Saving
# ---------------------------------------------------------------------------


def test_save_and_load(tmp_path, three_classes):
    folder = three_classes.save(tmp_path / "saved")
    info = json.loads((folder / "info.json").read_text())
    assert info["target"] == "label" and info["seed"] == three_classes.seed
    assert info["features"] == list(three_classes.features)
    assert set(info) >= {"kerteriz", "scikit-learn", "cross_validation", "test"}
    loaded = Predictor.load(folder)
    rows = classes_data(30, 4, 3)
    pd.testing.assert_frame_equal(loaded.predict(rows), three_classes.predict(rows))


def test_load_warns_on_other_version(tmp_path, linear_fit):
    folder = linear_fit.save(tmp_path / "saved")
    info = json.loads((folder / "info.json").read_text())
    info["scikit-learn"] = "0.1"
    (folder / "info.json").write_text(json.dumps(info))
    with pytest.warns(UserWarning, match="scikit-learn 0.1"):
        loaded = Predictor.load(folder)
    rows = linear_data(5, 3)
    pd.testing.assert_frame_equal(loaded.predict(rows), linear_fit.predict(rows))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_too_few_rows():
    df = linear_data(60, 1)
    df.loc[:25, "y"] = np.nan
    with pytest.raises(StatisticsError, match="34 rows have a target value.*at least 40"):
        train(df, "y")


def test_class_with_too_few_rows():
    df = classes_data(80, 1, 2)
    df.loc[:3, "label"] = "rare"
    with pytest.raises(StatisticsError, match="at least folds = 5 rows.*'rare' \\(4 rows\\)"):
        train(df, "label")


def test_target_not_in_table():
    with pytest.raises(StatisticsError, match="target 'z' is not in the table"):
        train(linear_data(50, 1), "z")


def test_no_usable_feature():
    df = pd.DataFrame({"id": [f"r{i}" for i in range(50)], "flat": 1, "y": np.arange(50.0)})
    with pytest.raises(StatisticsError, match="no usable feature.*id \\(identifier\\)"):
        train(df, "y")


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"kind": "ranking"}, "unknown kind"),
        ({"method": "magic"}, "unknown method"),
        ({"test_share": 1.0}, "test_share"),
        ({"folds": 1}, "folds"),
        ({"seed": -1}, "seed"),
        ({"features": ["a", "a"]}, "more than once"),
        ({"features": ["y"]}, "both the target and a feature"),
        ({"features": ["nope"]}, "unknown column"),
    ],
)
def test_bad_arguments(kwargs, match):
    with pytest.raises(StatisticsError, match=match):
        train(linear_data(50, 1), "y", **kwargs)


def test_regression_needs_numeric_target():
    df = classes_data(60, 1, 2)
    with pytest.raises(StatisticsError, match="regression needs a numeric target"):
        train(df, "label", kind="regression")


def test_missing_sklearn_raises_with_install_hint(monkeypatch):
    monkeypatch.setitem(sys.modules, "sklearn", None)
    with pytest.raises(ImportError, match=r"pip install kerteriz\[predict\]"):
        train(linear_data(50, 1), "y")


# ---------------------------------------------------------------------------
# Safe defaults on wide and large tables
# ---------------------------------------------------------------------------


def with_text_columns(n, seed):
    """Linear data plus a date stored as text and a text column with 60 levels."""
    df = linear_data(n, seed)
    rng = np.random.default_rng(seed + 1)
    days = rng.integers(0, 400, n)
    df["day"] = (pd.Timestamp("2020-01-01") + pd.to_timedelta(days, "D")).strftime("%Y-%m-%d")
    df["site"] = [f"s{i:02d}" for i in rng.integers(0, 60, n)]
    return df


def encoded_width(p, column):
    names = p._model.named_steps["prepare"].get_feature_names_out()
    return sum(1 for name in names if name.startswith(f"categorical__{column}_"))


def test_default_selection_drops_dates_and_many_levels_with_reasons():
    from kerteriz.prediction import MAX_LEVELS

    assert MAX_LEVELS == 50
    p = train(with_text_columns(400, 1), "y", seed=2, folds=3)
    assert p.dropped == {"day": "date stored as text", "site": "60 levels, more than 50"}
    assert p.features == ("a", "b", "c")
    assert "day (date stored as text), site (60 levels, more than 50)" in p.text()


def test_explicit_features_are_used_with_rare_levels_grouped():
    from kerteriz.prediction import ENCODED_LEVELS

    assert ENCODED_LEVELS == 20
    p = train(with_text_columns(400, 1), "y", ["a", "day", "site"], seed=2, folds=3)
    assert p.features == ("a", "day", "site") and p.dropped == {}
    assert encoded_width(p, "day") == ENCODED_LEVELS
    assert encoded_width(p, "site") == ENCODED_LEVELS
    assert len(p.predict({"a": 0.1, "day": "2031-01-01", "site": "unseen"})) == 1


def test_few_levels_are_encoded_one_column_each():
    p = train(nonlinear(200, 3), "y", seed=4, folds=3)
    assert encoded_width(p, "group") == 3


@pytest.mark.parametrize(
    ("values", "date"),
    [
        (["2021-03-04", "2021-03-05", None], True),
        (["04/03/2021 10:00", "05/03/2021 11:30"], True),
        (["a1", "b2", "c3"], False),
        (["12", "13.5", "-4"], False),
        (["north", "south"], False),
    ],
)
def test_dates_stored_as_text_are_recognised(values, date):
    from kerteriz.prediction import _looks_like_dates

    assert _looks_like_dates(pd.Series(values, dtype=object).dropna()) is date


def test_large_tables_train_on_a_recorded_reproducible_sample(tmp_path):
    from kerteriz.prediction import TRAIN_ROWS

    assert TRAIN_ROWS == 200_000
    df = linear_data(300, 5)
    p = train(df, "y", seed=6, folds=3, max_rows=120)
    assert p.subsample == {"rows": 120, "of": 300, "seed": 6}
    used = p.rows["training"].union(p.rows["test"])
    assert len(used) == 120 and used.isin(df.index).all()
    assert "Sample: 120 of the 300 rows with a target" in p.text()
    again = train(df, "y", seed=6, folds=3, max_rows=120)
    assert list(again.rows["training"]) == list(p.rows["training"])
    pd.testing.assert_frame_equal(
        again.comparison.drop(columns="fit_seconds"), p.comparison.drop(columns="fit_seconds")
    )
    p.save(tmp_path / "saved")
    info = json.loads((tmp_path / "saved" / "info.json").read_text())
    assert info["subsample"] == {"rows": 120, "of": 300, "seed": 6}
    everything = train(df, "y", seed=6, folds=3, max_rows=None)
    assert everything.subsample is None and len(everything.rows["test"]) == 60


def test_classification_sample_is_stratified():
    df = classes_data(600, 7, 3)
    p = train(df, "label", seed=8, folds=3, max_rows=200)
    used = df.loc[p.rows["training"].union(p.rows["test"]), "label"].value_counts(normalize=True)
    share = df["label"].value_counts(normalize=True)
    np.testing.assert_allclose(used.sort_index(), share.sort_index(), atol=0.01)


def test_tables_within_the_limits_train_as_before():
    df = linear_data(150, 9)
    p, q = train(df, "y", seed=3, folds=3), train(df, "y", seed=3, folds=3, max_rows=None)
    assert p.subsample is None and p.dropped == {}
    pd.testing.assert_frame_equal(
        p.comparison.drop(columns="fit_seconds"), q.comparison.drop(columns="fit_seconds")
    )
    assert p.test == q.test


@pytest.mark.parametrize("bad", [10, 0, 2.5, True])
def test_max_rows_is_checked(bad):
    with pytest.raises(StatisticsError, match="max_rows"):
        train(linear_data(100, 1), "y", max_rows=bad)


def date_table(n, seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    days = rng.integers(0, 4400, n)
    when = (pd.Timestamp("2010-01-01") + pd.to_timedelta(days, "D")).strftime("%Y-%m-%d")
    return pd.DataFrame({"x": x, "date": when, "y": 2 * x + rng.normal(size=n)})


def test_a_table_with_a_date_column_trains_with_defaults():
    p = train(date_table(3000, 11), "y", seed=1)
    assert p.dropped == {"date": "date stored as text"} and p.features == ("x",)


@pytest.mark.slow
def test_a_large_table_with_a_date_column_trains_with_defaults():
    p = train(date_table(125_000, 11), "y", seed=1)
    assert p.dropped == {"date": "date stored as text"}
    assert p.subsample is None and len(p.rows["test"]) == 25_000
    assert p.test["r_squared"] > 0.7


# ---------------------------------------------------------------------------
# Bounded work on large tables
# ---------------------------------------------------------------------------


@pytest.fixture
def small_bounds(monkeypatch):
    """The large table bounds scaled down, so a table of 1000 rows takes the bounded route."""
    import kerteriz.prediction as prediction

    bounds = {
        "COMPARE_ROWS": 200,
        "NEURAL_MAX_ITER": 30,
        "CALIBRATION_ROWS": 90,
        "IMPORTANCE_ROWS": 70,
    }
    for name, value in bounds.items():
        monkeypatch.setattr(prediction, name, value)
    return bounds


def test_bounded_route_row_counts(small_bounds, tmp_path):
    p = train(nonlinear(1000, 3), "y", seed=4)
    assert p.row_counts == {
        "comparison": 200,
        "final": 800,
        "calibration": 90,
        "test": 200,
        "importance": 70,
    }
    assert len(p.rows["training"]) == 800 and len(p.rows["calibration"]) == 90
    assert (
        "Rows used: comparison 200, final fit 800, calibration 90, test 200, importance 70."
        in p.text()
    )
    p.save(tmp_path / "saved")
    info = json.loads((tmp_path / "saved" / "info.json").read_text())
    assert info["row_counts"] == p.row_counts


def test_bounded_route_bounds_the_neural_network(small_bounds):
    p = train(linear_data(1000, 2), "y", method="neural", seed=3)
    assert p._model.named_steps["model"].regressor.max_iter == 30


def test_bounded_route_is_reproducible(small_bounds):
    df = classes_data(1000, 5, 3)
    a, b = train(df, "label", seed=6, folds=3), train(df, "label", seed=6, folds=3)
    assert a.row_counts["comparison"] == 200
    pd.testing.assert_frame_equal(
        a.comparison.drop(columns="fit_seconds"), b.comparison.drop(columns="fit_seconds")
    )
    pd.testing.assert_frame_equal(a.predict(df.head(50)), b.predict(df.head(50)))
    pd.testing.assert_frame_equal(a.importance(), b.importance())


def test_bounded_false_lifts_the_bounds(small_bounds):
    p = train(nonlinear(1000, 3), "y", seed=4, folds=3, bounded=False)
    assert p.row_counts == {
        "comparison": 800,
        "final": 800,
        "calibration": 200,
        "test": 200,
        "importance": 200,
    }
    assert "Rows used" not in p.text()


def test_small_tables_take_the_unbounded_route():
    from kerteriz.prediction import (
        CALIBRATION_ROWS,
        COMPARE_ROWS,
        IMPORTANCE_ROWS,
        NEURAL_MAX_ITER,
    )

    assert (COMPARE_ROWS, NEURAL_MAX_ITER, CALIBRATION_ROWS, IMPORTANCE_ROWS) == (
        10_000,
        200,
        10_000,
        5_000,
    )
    df = nonlinear(150, 8)
    p, q = train(df, "y", seed=2, folds=3), train(df, "y", seed=2, folds=3, bounded=False)
    assert p.row_counts == {
        "comparison": 120,
        "final": 120,
        "calibration": 30,
        "test": 30,
        "importance": 30,
    }
    pd.testing.assert_frame_equal(
        p.comparison.drop(columns="fit_seconds"), q.comparison.drop(columns="fit_seconds")
    )
    assert p.test == q.test and "Rows used" not in p.text()
    np.testing.assert_array_equal(p._residuals, q._residuals)


@pytest.mark.parametrize("kind", ["regression", "classification"])
def test_single_thread_fallback_gives_the_same_predictor(monkeypatch, kind):
    import kerteriz.prediction as prediction

    df, target = (
        (nonlinear(150, 9), "y")
        if kind == "regression"
        else (
            classes_data(150, 9, 2),
            "label",
        )
    )
    threaded = train(df, target, method="forest", seed=1, folds=3)
    forest = threaded._model.named_steps["model"]
    assert forest.n_jobs == 1  # cores for fitting only; one for predicting
    monkeypatch.setattr(prediction, "BROWSER", True)
    assert prediction._threads() == 1
    calls = []
    original = prediction._threads
    monkeypatch.setattr(prediction, "_threads", lambda: calls.append(1) or original())
    single = train(df, target, method="forest", seed=1, folds=3)
    assert calls  # every forest fit asked, and got one thread
    pd.testing.assert_frame_equal(
        threaded.comparison.drop(columns="fit_seconds"),
        single.comparison.drop(columns="fit_seconds"),
    )
    pd.testing.assert_frame_equal(threaded.predict(df.head(40)), single.predict(df.head(40)))


@pytest.mark.slow
def test_large_table_uses_the_bounds():
    df = date_table(125_000, 11)
    p = train(df, "y", seed=1)
    assert p.row_counts == {
        "comparison": 10_000,
        "final": 100_000,
        "calibration": 10_000,
        "test": 25_000,
        "importance": 5_000,
    }
    assert p.test["r_squared"] > 0.7
    again = train(df, "y", seed=1)
    pd.testing.assert_frame_equal(
        p.comparison.drop(columns="fit_seconds"), again.comparison.drop(columns="fit_seconds")
    )
    assert p.test == again.test
