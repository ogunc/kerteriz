import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from kerteriz import (
    StatisticsError,
    association,
    compare_distributions,
    compare_means,
    correlations,
    describe,
    normality,
    outliers,
)
from kerteriz.datastats import SHAPIRO_LIMIT, adjust_p_values

SITE = Path(__file__).parents[1] / "examples" / "site_productivity" / "data.csv"


@pytest.fixture(scope="module")
def site():
    return pd.read_csv(SITE)


@pytest.fixture
def groups():
    rng = np.random.default_rng(7)
    return pd.DataFrame(
        {
            "value": np.r_[rng.normal(10, 2, 25), rng.normal(13, 2, 30), rng.normal(10.5, 3, 20)],
            "group": ["a"] * 25 + ["b"] * 30 + ["c"] * 20,
        }
    )


# -- describe -----------------------------------------------------------------------------


def test_describe_numeric_matches_pandas_numpy_and_scipy(site):
    d = describe(site)
    assert list(d.numeric.index) == [
        "crew_size", "experience_years", "temperature_c", "output_m2",
    ]  # fmt: skip
    for name in d.numeric.index:
        x = site[name].dropna().to_numpy(dtype=float)
        row = d.numeric.loc[name]
        assert row["count"] == x.size
        assert row["missing"] == site[name].isna().sum()
        assert row["mean"] == pytest.approx(np.mean(x))
        assert row["std"] == pytest.approx(np.std(x, ddof=1))
        assert row["min"] == np.min(x) and row["max"] == np.max(x)
        q1, med, q3 = np.percentile(x, [25, 50, 75])
        assert (row["q1"], row["median"], row["q3"]) == pytest.approx((q1, med, q3))
        assert row["skewness"] == pytest.approx(site[name].skew())
        assert row["kurtosis"] == pytest.approx(site[name].kurt())
        low, high = stats.t.interval(0.95, x.size - 1, np.mean(x), stats.sem(x))
        assert (row["mean_low"], row["mean_high"]) == pytest.approx((low, high))
    assert d.numeric.loc["temperature_c", "missing"] == 3


def test_describe_categorical_table(site):
    d = describe(site)
    assert list(d.categorical.index) == ["shift", "on_target"]
    row = d.categorical.loc["shift"]
    counts = site["shift"].value_counts()
    assert row["count"] == len(site) and row["missing"] == 0
    assert row["distinct"] == 3
    assert row["most_frequent"] == counts.idxmax()
    assert row["frequency"] == counts.max()


def test_describe_missing_values_bool_and_columns():
    df = pd.DataFrame(
        {"x": [1.0, np.nan, 3.0, np.nan], "flag": [True, False, True, None], "s": list("abba")}
    )
    d = describe(df, columns=["x", "flag"], level=0.9)
    assert list(d.numeric.index) == ["x"]
    assert d.numeric.loc["x", "count"] == 2 and d.numeric.loc["x", "missing"] == 2
    low, high = stats.t.interval(0.9, 1, 2.0, stats.sem([1.0, 3.0]))
    assert d.numeric.loc["x", "mean_low"] == pytest.approx(low)
    assert d.numeric.loc["x", "mean_high"] == pytest.approx(high)
    assert math.isnan(d.numeric.loc["x", "skewness"])
    assert list(d.categorical.index) == ["flag"]
    assert d.categorical.loc["flag", "missing"] == 1
    assert d.categorical.loc["flag", "most_frequent"] == True  # noqa: E712
    assert "Numeric columns" in d.text() and "Other columns" in d.text()


def test_describe_accepts_a_path(site):
    from_path = describe(SITE)
    pd.testing.assert_frame_equal(from_path.numeric, describe(site).numeric)


def test_describe_unknown_column_and_bad_input(site):
    with pytest.raises(StatisticsError, match="unknown column.*'nope'.*available columns"):
        describe(site, ["crew_size", "nope"])
    with pytest.raises(StatisticsError, match="DataFrame or a path"):
        describe(42)
    with pytest.raises(StatisticsError, match="level"):
        describe(site, level=1.5)


# -- correlations -------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pearson", "spearman"])
def test_correlations_match_scipy_with_pairwise_missing(site, kind):
    result = correlations(site, kind=kind)
    names = ["crew_size", "experience_years", "temperature_c", "output_m2"]
    assert list(result.matrix.index) == names
    assert len(result.pairs) == 6
    test = stats.pearsonr if kind == "pearson" else stats.spearmanr
    for row in result.pairs.itertuples():
        both = site[[row.a, row.b]].dropna()
        expected = test(both[row.a], both[row.b])
        assert row.coefficient == pytest.approx(expected.statistic)
        assert row.p_value == pytest.approx(expected.pvalue)
        assert row.n == len(both)
        assert row.dropped == len(site) - len(both)
        assert result.matrix.loc[row.a, row.b] == pytest.approx(expected.statistic)
        assert result.matrix.loc[row.b, row.a] == pytest.approx(expected.statistic)
    temp = result.pairs[(result.pairs.a == "temperature_c") | (result.pairs.b == "temperature_c")]
    assert set(temp["dropped"]) == {3}
    pandas = site[names].corr(method=kind)
    np.testing.assert_allclose(result.matrix.to_numpy(), pandas.to_numpy())


def test_correlations_columns_and_errors(site):
    result = correlations(SITE, ["crew_size", "output_m2"])
    assert len(result.pairs) == 1 and result.kind == "pearson"
    with pytest.raises(StatisticsError, match="not numeric"):
        correlations(site, ["crew_size", "shift"])
    with pytest.raises(StatisticsError, match="at least 2"):
        correlations(site, ["crew_size"])
    with pytest.raises(StatisticsError, match="unknown kind"):
        correlations(site, kind="kendall")


# -- outliers -----------------------------------------------------------------------------


def test_outliers_iqr_matches_numpy():
    df = pd.DataFrame({"v": [1.0, 2, 3, 4, 5, 6, 40, np.nan, -30], "id": range(9)})
    result = outliers(df, "v")
    x = df["v"].dropna().to_numpy()
    q1, q3 = np.percentile(x, [25, 75])
    assert result.lower == pytest.approx(q1 - 1.5 * (q3 - q1))
    assert result.upper == pytest.approx(q3 + 1.5 * (q3 - q1))
    assert list(result.rows["id"]) == [6, 8]
    assert result.count == 2 and result.missing == 1
    assert "2 outlier(s)" in result.text()


def test_outliers_zscore_and_factor(site):
    result = outliers(SITE, "output_m2", method="zscore", factor=2)
    x = site["output_m2"].to_numpy()
    mean, std = np.mean(x), np.std(x, ddof=1)
    assert (result.lower, result.upper) == pytest.approx((mean - 2 * std, mean + 2 * std))
    flagged = site[np.abs(x - mean) > 2 * std]
    pd.testing.assert_frame_equal(result.rows, flagged)


def test_outliers_errors(site):
    with pytest.raises(StatisticsError, match="unknown method"):
        outliers(site, "output_m2", method="mad")
    with pytest.raises(StatisticsError, match="not numeric"):
        outliers(site, "shift")
    with pytest.raises(StatisticsError, match="unknown column"):
        outliers(site, "nope")


# -- compare_means ------------------------------------------------------------------------


def test_one_sample_matches_scipy(site):
    result = compare_means(site, "output_m2", reference=60)
    x = site["output_m2"].to_numpy()
    expected = stats.ttest_1samp(x, 60)
    assert result.name == "one sample t test"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.df == len(x) - 1
    ci = expected.confidence_interval(0.95)
    assert result.ci == pytest.approx((ci.low, ci.high))
    assert result.estimate == pytest.approx(np.mean(x))
    assert result.effect_size == pytest.approx((np.mean(x) - 60) / np.std(x, ddof=1))
    assert result.n == {"output_m2": len(x)}
    assert list(result.assumptions["check"]) == ["normality of output_m2"]


def test_two_groups_welch_matches_scipy(groups):
    two = groups[groups.group != "c"]
    result = compare_means(two, "value", "group")
    a = two.value[two.group == "a"].to_numpy()
    b = two.value[two.group == "b"].to_numpy()
    expected = stats.ttest_ind(a, b, equal_var=False)
    assert result.name == "Welch two sample t test"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.df == pytest.approx(expected.df)
    ci = expected.confidence_interval(0.95)
    assert result.ci == pytest.approx((ci.low, ci.high))
    assert result.estimate == pytest.approx(a.mean() - b.mean())
    pooled = np.sqrt(((24 * a.var(ddof=1)) + 29 * b.var(ddof=1)) / 53)
    assert result.effect_size == pytest.approx((a.mean() - b.mean()) / pooled)
    assert result.n == {"a": 25, "b": 30}
    levene = stats.levene(a, b)
    row = result.assumptions.set_index("check").loc["equal variances"]
    assert row["p_value"] == pytest.approx(levene.pvalue)
    student = compare_means(two, "value", "group", equal_var=True)
    assert student.p_value == pytest.approx(stats.ttest_ind(a, b).pvalue)
    assert student.name == "Student two sample t test"


def test_paired_matches_scipy():
    rng = np.random.default_rng(1)
    before = rng.normal(50, 5, 20)
    df = pd.DataFrame({"before": before, "after": before + rng.normal(1.5, 2, 20)})
    df.loc[3, "after"] = np.nan
    result = compare_means(df, ["before", "after"], paired=True)
    full = df.dropna()
    expected = stats.ttest_rel(full.before, full.after)
    assert result.name == "paired t test"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    ci = expected.confidence_interval(0.95)
    assert result.ci == pytest.approx((ci.low, ci.high))
    assert result.dropped == 1 and result.n == {"before": 19, "after": 19}
    d = full.before - full.after
    assert result.effect_size == pytest.approx(d.mean() / d.std())


def test_anova_matches_scipy_with_adjusted_pairs(groups):
    result = compare_means(groups, "value", "group")
    samples = [groups.value[groups.group == g].to_numpy() for g in "abc"]
    expected = stats.f_oneway(*samples)
    assert result.name == "one way analysis of variance"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.df == (2.0, 72.0)
    grand = groups.value.mean()
    between = sum(len(s) * (s.mean() - grand) ** 2 for s in samples)
    assert result.effect_size == pytest.approx(between / ((groups.value - grand) ** 2).sum())
    pairs = result.pairwise
    assert list(zip(pairs.a, pairs.b, strict=True)) == [("a", "b"), ("a", "c"), ("b", "c")]
    raw = [
        stats.ttest_ind(samples[i], samples[j], equal_var=False).pvalue
        for i, j in [(0, 1), (0, 2), (1, 2)]
    ]
    np.testing.assert_allclose(pairs.p_value, raw)
    np.testing.assert_allclose(pairs.p_adjusted, multipletests(raw, method="holm")[1])
    assert list(pairs.significant) == list(multipletests(raw, method="holm")[0])
    bonf = compare_means(groups, "value", "group", adjust="bonferroni").pairwise
    np.testing.assert_allclose(bonf.p_adjusted, multipletests(raw, method="bonferroni")[1])
    assert "pairs differ after Holm adjustment" in result.conclusion


def test_adjust_p_values_matches_statsmodels():
    p = [0.01, 0.04, 0.03, 0.2, 0.001, 0.5]
    for method in ("holm", "bonferroni"):
        np.testing.assert_allclose(adjust_p_values(p, method), multipletests(p, method=method)[1])
    with pytest.raises(StatisticsError, match="unknown adjustment"):
        adjust_p_values(p, "fdr")


def test_compare_means_errors(groups, site):
    with pytest.raises(StatisticsError, match="group column, a reference value, or paired"):
        compare_means(groups, "value")
    with pytest.raises(StatisticsError, match="value=\\[a, b\\]"):
        compare_means(groups, "value", paired=True)
    with pytest.raises(StatisticsError, match="not numeric"):
        compare_means(site, "shift", reference=1)
    with pytest.raises(StatisticsError, match="unknown column"):
        compare_means(groups, "value", "nope")
    small = pd.DataFrame({"value": [1.0, 2.0, 3.0, 4.0], "group": ["a", "a", "a", "b"]})
    with pytest.raises(StatisticsError, match="group 'b' of 'group' has fewer than 2 values"):
        compare_means(small, "value", "group")
    one = pd.DataFrame({"value": [1.0, 2.0], "group": ["a", "a"]})
    with pytest.raises(StatisticsError, match="at least 2 groups"):
        compare_means(one, "value", "group")
    with pytest.raises(StatisticsError, match="alpha"):
        compare_means(groups, "value", "group", alpha=0)


def test_group_with_missing_values_is_dropped_and_counted(groups):
    df = groups.copy()
    df.loc[0, "value"] = np.nan
    df.loc[30, "group"] = None
    result = compare_means(df, "value", "group")
    assert result.dropped == 2
    assert result.n == {"a": 24, "b": 29, "c": 20}


# -- compare_distributions ----------------------------------------------------------------


def test_mann_whitney_matches_scipy(groups):
    two = groups[groups.group != "c"]
    result = compare_distributions(two, "value", "group")
    a = two.value[two.group == "a"].to_numpy()
    b = two.value[two.group == "b"].to_numpy()
    expected = stats.mannwhitneyu(a, b)
    assert result.name == "Mann-Whitney U test"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.effect_size == pytest.approx(2 * expected.statistic / (25 * 30) - 1)
    assert result.effect_size < 0  # group a tends to be smaller
    assert result.df is None


def test_kruskal_matches_scipy(groups):
    result = compare_distributions(SITE, "output_m2", "shift")
    site = pd.read_csv(SITE)
    samples = [site.output_m2[site["shift"] == s] for s in ("day", "evening", "night")]
    expected = stats.kruskal(*samples)
    assert result.name == "Kruskal-Wallis H test"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.df == 2
    assert result.effect_size == pytest.approx(expected.statistic / (len(site) - 1))
    raw = [stats.mannwhitneyu(samples[i], samples[j]).pvalue for i, j in [(0, 1), (0, 2), (1, 2)]]
    np.testing.assert_allclose(result.pairwise.p_adjusted, multipletests(raw, method="holm")[1])


# -- association --------------------------------------------------------------------------


def test_association_matches_scipy(site):
    result = association(site, "shift", "on_target")
    observed = pd.crosstab(site["shift"], site["on_target"])
    expected = stats.chi2_contingency(observed)
    assert result.name == "chi square test of independence"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.df == expected.dof
    pd.testing.assert_frame_equal(result.observed, observed)
    np.testing.assert_allclose(result.expected.to_numpy(), expected.expected_freq)
    n = observed.to_numpy().sum()
    assert result.effect_size == pytest.approx(np.sqrt(expected.statistic / (n * 1)))
    assert result.warnings == ()
    assert bool(result.assumptions["met"].iloc[0])


def test_association_warns_on_small_expected_counts():
    df = pd.DataFrame({"a": list("xxxxxyyy"), "b": list("ppppqqqp")})
    result = association(df, "a", "b")
    expected = stats.chi2_contingency(pd.crosstab(df.a, df.b))  # 2x2: Yates' correction
    assert result.p_value == pytest.approx(expected.pvalue)
    assert len(result.warnings) == 1
    assert "4 of 4 expected counts are below 5" in result.warnings[0]
    assert not result.assumptions["met"].iloc[0]
    assert "warning:" in result.text()


def test_association_errors(site):
    with pytest.raises(StatisticsError, match="at least 2 distinct"):
        association(pd.DataFrame({"a": ["x", "x"], "b": ["p", "q"]}), "a", "b")
    with pytest.raises(StatisticsError, match="unknown column"):
        association(site, "shift", "nope")


# -- normality ----------------------------------------------------------------------------


def test_normality_shapiro_matches_scipy(site):
    result = normality(site, "temperature_c")
    x = site["temperature_c"].dropna()
    expected = stats.shapiro(x)
    assert result.name == "Shapiro-Wilk test of normality"
    assert result.statistic == pytest.approx(expected.statistic)
    assert result.p_value == pytest.approx(expected.pvalue)
    assert result.dropped == 3 and result.n == {"temperature_c": 117}
    assert "Shapiro-Wilk" in result.conclusion


def test_normality_switches_to_anderson_above_5000():
    rng = np.random.default_rng(0)
    at_limit = pd.DataFrame({"x": rng.normal(size=SHAPIRO_LIMIT)})
    assert normality(at_limit, "x").name.startswith("Shapiro-Wilk")
    skewed = pd.DataFrame({"x": rng.exponential(size=SHAPIRO_LIMIT + 1)})
    result = normality(skewed, "x")
    assert result.name == "Anderson-Darling test of normality"
    assert result.statistic_name == "A2"
    assert "Anderson-Darling" in result.conclusion
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # newer SciPy asks for a p value method
        legacy = stats.anderson(skewed["x"].to_numpy(), dist="norm")
    assert result.statistic == pytest.approx(legacy.statistic)
    assert result.p_value < 0.01 and result.significant
    normal = normality(pd.DataFrame({"x": rng.normal(size=6000)}), "x")
    assert normal.p_value > 0.05 and not normal.significant
    assert normal.warnings  # a large sample note


def test_normality_errors():
    with pytest.raises(StatisticsError, match="at least 3"):
        normality(pd.DataFrame({"x": [1.0, 2.0]}), "x")
    with pytest.raises(StatisticsError, match="all values"):
        normality(pd.DataFrame({"x": [1.0, 1.0, 1.0]}), "x")


# -- conclusions --------------------------------------------------------------------------


OVERSTATED = ("prove", "proof", "certain", "definitely", "confirm", "establish")


def _check_sentence(sentence):
    lower = sentence.lower()
    assert not any(word in lower for word in OVERSTATED), sentence
    assert sentence.endswith(".") and sentence.count(". ") == 0


def test_significant_conclusion(groups):
    result = compare_means(groups[groups.group != "c"], "value", "group")
    assert result.significant
    assert result.conclusion.startswith(
        "At the 0.05 level the data indicate a difference in the mean of value between a and b"
    )
    assert "would be unlikely if the two means are equal" in result.conclusion
    _check_sentence(result.conclusion)


def test_non_significant_conclusion(groups):
    result = compare_means(groups[groups.group != "b"], "value", "group")
    assert not result.significant
    assert result.conclusion.startswith("At the 0.05 level the data do not show a difference")
    assert "this does not mean that the two means are equal" in result.conclusion
    _check_sentence(result.conclusion)


def test_conclusions_follow_alpha(groups):
    two = groups[groups.group != "c"]
    p = compare_means(two, "value", "group").p_value
    strict = compare_means(two, "value", "group", alpha=p / 2)
    assert not strict.significant and "do not show" in strict.conclusion
    assert f"At the {p / 2:g} level" in strict.conclusion


def test_every_test_gives_a_plain_sentence(groups, site):
    results = [
        compare_means(site, "output_m2", reference=60),
        compare_means(site, "output_m2", reference=site["output_m2"].mean()),
        compare_means(groups, "value", "group"),
        compare_distributions(groups, "value", "group"),
        association(site, "shift", "on_target"),
        normality(site, "output_m2"),
    ]
    for result in results:
        _check_sentence(result.conclusion)
        assert result.conclusion in result.text()
    assert results[0].significant and "indicate" in results[0].conclusion
    assert not results[1].significant and "do not show" in results[1].conclusion
