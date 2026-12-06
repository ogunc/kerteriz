import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats

from kerteriz import Normal, Regression, StatisticsError, regress
from platforms import needs_native

SITE = Path(__file__).parents[1] / "examples" / "site_productivity" / "data.csv"
X = ["crew_size", "experience_years", "temperature_c", "shift"]

# The coefficients the example data were generated from (examples/site_productivity/README.md).
TRUE_LINEAR = {
    "intercept": 20.0,
    "crew_size": 6.0,
    "experience_years": 1.5,
    "temperature_c": -0.4,
    "shift[evening]": -5.0,
    "shift[night]": -12.0,
}
TRUE_LOGISTIC = {
    "intercept": -9.0,
    "crew_size": 0.8,
    "experience_years": 0.2,
    "temperature_c": -0.05,
    "shift[evening]": -0.5,
    "shift[night]": -1.5,
}
NEW_ROWS = pd.DataFrame(
    {
        "crew_size": [6, 10, 8],
        "experience_years": [3.0, 15.0, 9.5],
        "temperature_c": [30.0, 5.0, 18.0],
        "shift": ["night", "day", "evening"],
    }
)


@pytest.fixture(scope="module")
def site():
    return pd.read_csv(SITE)


@pytest.fixture(scope="module")
def linear(site):
    return regress(site, "output_m2", X)


@pytest.fixture(scope="module")
def logistic(site):
    return regress(site, "on_target", X, kind="logistic")


def _reference_design(site):
    """The same design built by hand: complete rows, day as the reference shift."""
    data = site.dropna(subset=["output_m2", *X])
    design = pd.DataFrame(
        {
            "intercept": 1.0,
            "crew_size": data.crew_size.astype(float),
            "experience_years": data.experience_years,
            "temperature_c": data.temperature_c,
            "shift[evening]": (data["shift"] == "evening").astype(float),
            "shift[night]": (data["shift"] == "night").astype(float),
        }
    )
    return data, design


# -- linear -------------------------------------------------------------------------------


def test_linear_recovers_the_true_coefficients(linear):
    assert isinstance(linear, Regression)
    assert list(linear.coefficients.index) == list(TRUE_LINEAR)
    for term, true in TRUE_LINEAR.items():
        row = linear.coefficients.loc[term]
        assert row["ci_low"] <= true <= row["ci_high"], term
    assert linear.fit["r_squared"] > 0.8
    assert linear.fit["residual_std"] == pytest.approx(6, rel=0.25)


def test_linear_matches_statsmodels(site, linear):
    data, design = _reference_design(site)
    ref = sm.OLS(data.output_m2, design).fit()
    c = linear.coefficients
    np.testing.assert_allclose(c["estimate"], ref.params)
    np.testing.assert_allclose(c["std_error"], ref.bse)
    np.testing.assert_allclose(c["p_value"], ref.pvalues)
    np.testing.assert_allclose(c[["ci_low", "ci_high"]].to_numpy(), ref.conf_int().to_numpy())
    f = linear.fit
    assert f["n"] == 117
    assert f["r_squared"] == pytest.approx(ref.rsquared)
    assert f["adj_r_squared"] == pytest.approx(ref.rsquared_adj)
    assert f["residual_std"] == pytest.approx(np.sqrt(ref.scale))
    assert f["aic"] == pytest.approx(ref.aic) and f["bic"] == pytest.approx(ref.bic)
    np.testing.assert_allclose(linear.fitted, ref.fittedvalues)
    np.testing.assert_allclose(linear.residuals, ref.resid)
    assert list(linear.residuals.index) == list(data.index)


def test_dropped_rows_are_counted(site, linear):
    assert linear.dropped == 3 and linear.n == 117
    df = site.copy()
    df.loc[0, "output_m2"] = np.nan
    df.loc[1, "shift"] = None
    result = regress(df, "output_m2", X)
    assert result.dropped == 5 and result.n == 115
    assert "115 rows used, 5 dropped" in result.text()


def test_categorical_encoding_and_reference_level(site, linear):
    enc = linear.encoding
    assert list(enc.index) == ["shift"]
    assert enc.loc["shift", "reference"] == "day"
    assert enc.loc["shift", "levels"] == "day, evening, night"
    assert enc.loc["shift", "terms"] == "shift[evening], shift[night]"
    assert "shift[day]" not in linear.coefficients.index
    ordered = site.copy()
    ordered["shift"] = pd.Categorical(ordered["shift"], categories=["night", "evening", "day"])
    other = regress(ordered, "output_m2", X)
    assert other.encoding.loc["shift", "reference"] == "night"
    assert "shift[day]" in other.coefficients.index
    gap = other.coefficients.loc["shift[day]", "estimate"]
    assert gap == pytest.approx(-linear.coefficients.loc["shift[night]", "estimate"])


def test_prediction_intervals_match_statsmodels(site, linear):
    data, design = _reference_design(site)
    ref = sm.OLS(data.output_m2, design).fit()
    new = pd.DataFrame(
        {
            "intercept": 1.0,
            "crew_size": NEW_ROWS.crew_size.astype(float),
            "experience_years": NEW_ROWS.experience_years,
            "temperature_c": NEW_ROWS.temperature_c,
            "shift[evening]": (NEW_ROWS["shift"] == "evening").astype(float),
            "shift[night]": (NEW_ROWS["shift"] == "night").astype(float),
        }
    )
    frame = ref.get_prediction(new).summary_frame(alpha=0.1)
    pred = linear.predict(NEW_ROWS, level=0.9)
    np.testing.assert_allclose(pred["prediction"], frame["mean"])
    np.testing.assert_allclose(pred["lower"], frame["obs_ci_lower"])
    np.testing.assert_allclose(pred["upper"], frame["obs_ci_upper"])
    conf = linear.predict(NEW_ROWS, interval="confidence", level=0.9)
    np.testing.assert_allclose(conf["lower"], frame["mean_ci_lower"])
    assert (conf["upper"] - conf["lower"] < pred["upper"] - pred["lower"]).all()
    bare = linear.predict(NEW_ROWS.iloc[0].to_dict(), interval=None)
    assert list(bare.columns) == ["prediction"]
    assert bare["prediction"].iloc[0] == pytest.approx(frame["mean"].iloc[0])


def test_distribution_matches_the_prediction_interval(linear):
    row = NEW_ROWS.iloc[1].to_dict()
    dist = linear.distribution(row)
    assert isinstance(dist, Normal)
    pred = linear.predict(row, level=0.95).iloc[0]
    t = stats.t.ppf(0.975, linear.n - len(linear.coefficients))
    assert dist.params["mean"] == pytest.approx(pred["prediction"])
    assert dist.params["std"] == pytest.approx((pred["upper"] - pred["lower"]) / (2 * t))
    assert dist.params["std"] > linear.fit["residual_std"]


def test_prediction_errors(linear, logistic):
    with pytest.raises(StatisticsError, match="unknown column"):
        linear.predict({"crew_size": 5})
    bad = NEW_ROWS.assign(shift=["night", "day", "weekend"])
    with pytest.raises(StatisticsError, match="not seen in the fit"):
        linear.predict(bad)
    with pytest.raises(StatisticsError, match="unknown interval"):
        linear.predict(NEW_ROWS, interval="tolerance")
    with pytest.raises(StatisticsError, match="one row"):
        linear.distribution(NEW_ROWS)
    with pytest.raises(StatisticsError, match="linear"):
        logistic.distribution(NEW_ROWS.iloc[0].to_dict())
    with pytest.raises(StatisticsError, match="missing values"):
        linear.predict(NEW_ROWS.assign(crew_size=[1.0, np.nan, 2.0]))


def test_variance_inflation_on_collinear_columns():
    rng = np.random.default_rng(3)
    a = rng.normal(size=80)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.05, size=80), "c": rng.normal(size=80)})
    df["y"] = 1 + 2 * df.a + df.c + rng.normal(size=80)
    result = regress(df, "y", ["a", "b", "c"])
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    design = np.column_stack([np.ones(80), df[["a", "b", "c"]]])
    expected = [variance_inflation_factor(design, i) for i in (1, 2, 3)]
    np.testing.assert_allclose(result.vif, expected)
    assert result.vif["a"] > 100 and result.vif["b"] > 100
    assert result.vif["c"] < 2
    assert "Variance inflation above 10" in result.text()


def test_vif_of_independent_columns_is_near_one(linear):
    assert list(linear.vif.index) == list(TRUE_LINEAR)[1:]
    assert (linear.vif < 2).all()


def test_linear_diagnostics(site, linear):
    d = linear.diagnostics
    assert d.residual_normality.name == "Shapiro-Wilk test of normality"
    assert d.residual_normality.p_value == pytest.approx(stats.shapiro(linear.residuals).pvalue)
    from statsmodels.stats.diagnostic import het_breuschpagan

    _, design = _reference_design(site)
    lm, p, _, _ = het_breuschpagan(linear.residuals, design)
    assert d.heteroscedasticity.statistic == pytest.approx(lm)
    assert d.heteroscedasticity.p_value == pytest.approx(p)
    data, design = _reference_design(site)
    cooks = sm.OLS(data.output_m2, design).fit().get_influence().cooks_distance[0]
    np.testing.assert_allclose(d.cooks_distance, cooks)
    assert d.cooks_threshold == pytest.approx(4 / 117)
    assert set(d.influential.index) == set(data.index[cooks > 4 / 117])
    assert d.influential["cooks_distance"].is_monotonic_decreasing


def test_heteroscedasticity_is_detected():
    rng = np.random.default_rng(5)
    x = rng.uniform(1, 10, 200)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(scale=x, size=200)})
    result = regress(df, "y", ["x"])
    assert result.diagnostics.heteroscedasticity.significant
    assert "spread of the residuals changes" in result.text()


def test_linear_text(linear):
    text = linear.text()
    assert text.startswith(
        "Linear regression of output_m2 on crew_size, experience_years, temperature_c, shift"
    )
    assert "R squared" in text and "compared with reference level 'day'" in text
    assert "crew_size:" in text


# -- logistic -----------------------------------------------------------------------------


def test_logistic_matches_statsmodels(site, logistic):
    data, design = _reference_design(site)
    y = (data.on_target == "yes").astype(float)
    ref = sm.Logit(y, design).fit(disp=0)
    assert logistic.event == "yes"
    c = logistic.coefficients
    np.testing.assert_allclose(c["estimate"], ref.params, rtol=1e-6)
    np.testing.assert_allclose(c["std_error"], ref.bse, rtol=1e-6)
    np.testing.assert_allclose(c["odds_ratio"], np.exp(ref.params), rtol=1e-6)
    f = logistic.fit
    assert f["pseudo_r_squared"] == pytest.approx(ref.prsquared)
    assert f["aic"] == pytest.approx(ref.aic)
    prob = ref.predict(design)
    assert f["accuracy"] == pytest.approx(np.mean((prob >= 0.5) == (y == 1)))
    np.testing.assert_allclose(logistic.fitted, prob, rtol=1e-6)
    for term, true in TRUE_LOGISTIC.items():
        row = c.loc[term]
        assert row["ci_low"] <= true <= row["ci_high"], term


def test_logistic_probabilities(site, logistic):
    data, design = _reference_design(site)
    y = (data.on_target == "yes").astype(float)
    ref = sm.Logit(y, design).fit(disp=0)
    pred = logistic.predict(NEW_ROWS)
    assert list(pred.columns) == ["probability", "predicted"]
    eta = (
        ref.params["intercept"]
        + ref.params["crew_size"] * NEW_ROWS.crew_size
        + ref.params["experience_years"] * NEW_ROWS.experience_years
        + ref.params["temperature_c"] * NEW_ROWS.temperature_c
        + ref.params["shift[evening]"] * (NEW_ROWS["shift"] == "evening")
        + ref.params["shift[night]"] * (NEW_ROWS["shift"] == "night")
    )
    np.testing.assert_allclose(pred["probability"], 1 / (1 + np.exp(-eta)), rtol=1e-6)
    assert list(pred["predicted"]) == ["yes" if p >= 0.5 else "no" for p in pred.probability]
    conf = logistic.predict(NEW_ROWS, interval="confidence")
    assert (conf["lower"] <= conf["probability"]).all()
    assert (conf["probability"] <= conf["upper"]).all()
    assert ((conf["lower"] >= 0) & (conf["upper"] <= 1)).all()


def test_logistic_diagnostics_and_text(logistic):
    d = logistic.diagnostics
    assert d.residual_normality is None and d.heteroscedasticity is None
    assert len(d.cooks_distance) == logistic.n
    text = logistic.text()
    assert "probability that on_target is 'yes'" in text and "odds x" in text


def test_logistic_with_boolean_outcome(site):
    df = site.assign(hit=site.on_target == "yes")
    result = regress(df, "hit", ["crew_size"], kind="logistic")
    assert result.event == True  # noqa: E712
    assert result.vif["crew_size"] == pytest.approx(1.0)


# -- errors -------------------------------------------------------------------------------


def test_regression_errors(site):
    with pytest.raises(StatisticsError, match="unknown column.*'nope'"):
        regress(site, "output_m2", ["crew_size", "nope"])
    with pytest.raises(StatisticsError, match="'shift' is not numeric"):
        regress(site, "shift", ["crew_size"])
    with pytest.raises(StatisticsError, match="exactly 2 values"):
        regress(site, "shift", ["crew_size"], kind="logistic")
    with pytest.raises(StatisticsError, match="unknown kind"):
        regress(site, "output_m2", X, kind="poisson")
    with pytest.raises(StatisticsError, match="both y and in x"):
        regress(site, "output_m2", ["output_m2"])
    with pytest.raises(StatisticsError, match="more than once"):
        regress(site, "output_m2", ["crew_size", "crew_size"])
    with pytest.raises(StatisticsError, match="at least one column"):
        regress(site, "output_m2", [])
    with pytest.raises(StatisticsError, match="at least 2 levels"):
        regress(site.assign(k="same"), "output_m2", ["k"])


def test_fewer_rows_than_coefficients(site):
    small = site.dropna().head(6)
    with pytest.raises(StatisticsError, match="6 complete rows are too few for 6 coefficients"):
        regress(small, "output_m2", X)
    assert regress(site.dropna().head(7), "output_m2", X).n == 7


def test_regress_accepts_a_path(linear):
    from_path = regress(SITE, "output_m2", "crew_size")
    assert from_path.x == ("crew_size",)
    assert from_path.n == 120


# -- optional dependency ------------------------------------------------------------------


def test_missing_statsmodels_raises_with_install_hint(monkeypatch, site):
    monkeypatch.setitem(sys.modules, "statsmodels", None)
    monkeypatch.setitem(sys.modules, "statsmodels.api", None)
    with pytest.raises(ImportError, match=r"pip install kerteriz\[stats\]"):
        regress(site, "output_m2", X)
    from kerteriz import compare_means, correlations, describe, normality

    assert len(describe(site).numeric) == 4
    assert len(correlations(site).pairs) == 6
    assert compare_means(site, "output_m2", "shift").pairwise is not None
    assert normality(site, "output_m2").name.startswith("Shapiro-Wilk")


@needs_native
def test_package_imports_without_statsmodels():
    code = "\n".join(
        [
            "import sys",
            "sys.modules['statsmodels'] = None",
            "import kerteriz",
            f"table = kerteriz.load_table({str(SITE)!r})",
            "print(kerteriz.describe(table).numeric.shape)",
            "print(kerteriz.compare_means(table, 'output_m2', 'shift').name)",
            "try:",
            "    kerteriz.regress(table, 'output_m2', ['crew_size'])",
            "except ImportError as exc:",
            "    print(exc)",
            "assert not any(m.startswith('statsmodels.') for m in sys.modules)",
        ]
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout
    assert "(4, 13)" in out
    assert "one way analysis of variance" in out
    assert "pip install kerteriz[stats]" in out


def test_logistic_with_non_finite_coefficients_fails_cleanly(site, monkeypatch):
    # NumPy in Pyodide returns NaN from a singular solve instead of raising LinAlgError
    def nan_solve(a, b):
        return np.full(np.shape(b), np.nan)

    def nan_inv(a):
        return np.full(np.shape(a), np.nan)

    monkeypatch.setattr(np.linalg, "solve", nan_solve)
    monkeypatch.setattr(np.linalg, "inv", nan_inv)
    with pytest.raises(StatisticsError, match="logistic regression failed"):
        regress(site, "on_target", X, kind="logistic")


# -- least squares by QR -------------------------------------------------------------------

EXACT = 1e-8


def _same_as_statsmodels(result, y, design):
    ref = sm.OLS(y, design).fit()
    c = result.coefficients
    np.testing.assert_allclose(c["estimate"], ref.params, rtol=EXACT)
    np.testing.assert_allclose(c["std_error"], ref.bse, rtol=EXACT)
    ci = ref.conf_int(alpha=1 - result.level).to_numpy()
    np.testing.assert_allclose(c[["ci_low", "ci_high"]].to_numpy(), ci, rtol=EXACT)
    np.testing.assert_allclose(c["statistic"], ref.tvalues, rtol=EXACT)
    np.testing.assert_allclose(result.fitted, ref.fittedvalues, rtol=EXACT)
    assert result.fit["r_squared"] == pytest.approx(ref.rsquared, rel=EXACT)
    assert result.fit["f_statistic"] == pytest.approx(ref.fvalue, rel=EXACT)
    influence = ref.get_influence()
    np.testing.assert_allclose(
        result.diagnostics.cooks_distance, influence.cooks_distance[0], rtol=1e-7
    )


def test_qr_route_equals_the_statsmodels_default_on_the_site_data(site, linear):
    data, design = _reference_design(site)
    _same_as_statsmodels(linear, data.output_m2, design)
    from statsmodels.stats.diagnostic import het_breuschpagan

    lm, p, _, _ = het_breuschpagan(linear.residuals, design)
    assert linear.diagnostics.heteroscedasticity.statistic == pytest.approx(lm, rel=EXACT)


def test_qr_route_equals_the_statsmodels_default_on_collinear_columns():
    rng = np.random.default_rng(3)
    a = rng.normal(size=80)
    df = pd.DataFrame({"a": a, "b": a + rng.normal(scale=0.05, size=80), "c": rng.normal(size=80)})
    df["y"] = 1 + 2 * df.a + df.c + rng.normal(size=80)
    result = regress(df, "y", ["a", "b", "c"], level=0.9)
    design = pd.DataFrame({"intercept": 1.0, "a": df.a, "b": df.b, "c": df.c})
    _same_as_statsmodels(result, df.y, design)


def test_qr_route_equals_the_statsmodels_default_on_spread_residuals():
    rng = np.random.default_rng(5)
    x = rng.uniform(1, 10, 200)
    df = pd.DataFrame({"x": x, "y": 2 * x + rng.normal(scale=x, size=200)})
    result = regress(df, "y", ["x"])
    _same_as_statsmodels(result, df.y, pd.DataFrame({"intercept": 1.0, "x": df.x}))


def test_blocks_give_the_same_fit(monkeypatch):
    import kerteriz.regression as regression

    rng = np.random.default_rng(9)
    df = pd.DataFrame(rng.normal(size=(1000, 3)), columns=["a", "b", "c"])
    df["g"] = rng.choice(["p", "q", "r"], 1000)
    df["y"] = df.a - 2 * df.b + rng.normal(size=1000)
    one = regress(df, "y", ["a", "b", "c", "g"])
    monkeypatch.setattr(regression, "QR_BLOCK_ROWS", 70)
    blocks = regress(df, "y", ["a", "b", "c", "g"])
    pd.testing.assert_frame_equal(one.coefficients, blocks.coefficients, rtol=EXACT)
    pd.testing.assert_series_equal(one.vif, blocks.vif, rtol=1e-10)
    pd.testing.assert_series_equal(
        one.diagnostics.cooks_distance, blocks.diagnostics.cooks_distance, rtol=1e-10
    )


def test_rank_deficient_design_keeps_the_minimum_norm_fit():
    rng = np.random.default_rng(2)
    df = pd.DataFrame({"a": rng.normal(size=60)})
    df["twice"] = 2 * df.a
    df["y"] = 1 + df.a + rng.normal(size=60)
    result = regress(df, "y", ["a", "twice"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # statsmodels warns of the rank deficiency
        ref = sm.OLS(df.y, pd.DataFrame({"intercept": 1.0, "a": df.a, "twice": df.twice})).fit()
    np.testing.assert_allclose(result.coefficients["estimate"], ref.params)
    np.testing.assert_allclose(result.coefficients["std_error"], ref.bse)


def test_logistic_influence_matches_statsmodels(site, logistic):
    data, design = _reference_design(site)
    y = (data.on_target == "yes").astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sm.GLM(y, design, family=sm.families.Binomial()).fit()
    influence = glm.get_influence()
    np.testing.assert_allclose(
        logistic.diagnostics.cooks_distance, influence.cooks_distance[0], rtol=1e-6
    )
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    values = design.to_numpy()
    expected = [variance_inflation_factor(values, i) for i in range(1, values.shape[1])]
    np.testing.assert_allclose(logistic.vif, expected, rtol=1e-10)


# Memory limit of the large case: the table itself is 2e6 x 9 x 8 bytes = 137 MiB; the fit
# may allocate at most 768 MiB more (the pseudo inverse route took about 1.1 GiB).
LARGE_ROWS, LARGE_COLUMNS, LARGE_LIMIT = 2_000_000, 8, 768 * 2**20


@pytest.mark.slow
def test_large_regression_stays_within_its_memory_limit():
    import tracemalloc

    rng = np.random.default_rng(0)
    xs = [f"x{i}" for i in range(LARGE_COLUMNS)]
    df = pd.DataFrame(rng.normal(size=(LARGE_ROWS, LARGE_COLUMNS)), columns=xs)
    df["y"] = df.sum(axis=1) + rng.normal(size=LARGE_ROWS)
    tracemalloc.start()
    try:
        result = regress(df, "y", xs)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < LARGE_LIMIT, f"peak {peak / 2**20:.0f} MiB"
    assert result.n == LARGE_ROWS
    np.testing.assert_allclose(result.coefficients["estimate"], [0, *[1] * 8], atol=0.01)
