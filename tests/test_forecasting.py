import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from kerteriz import (
    Empirical,
    Forecast,
    Model,
    StatisticsError,
    forecast,
    prepare_series,
    simulate,
)
from kerteriz.forecasting import METHODS, accuracy_measures

DEMAND = Path(__file__).parents[1] / "examples" / "monthly_demand" / "data.csv"
Z95 = stats.norm.ppf(0.975)


@pytest.fixture(scope="module")
def demand():
    return forecast(DEMAND, "demand", time="month", seed=11)


@pytest.fixture(scope="module")
def walk():
    rng = np.random.default_rng(2)
    return pd.DataFrame({"v": 50 + np.cumsum(rng.normal(size=100))})


def monthly(values, start="2020-01-01"):
    return pd.DataFrame(
        {"month": pd.date_range(start, periods=len(values), freq="MS"), "v": values}
    )


# -- preparation --------------------------------------------------------------------------


def test_times_are_sorted_and_values_follow():
    df = monthly(np.arange(30.0)).sample(frac=1, random_state=1)
    series = prepare_series(df, "v", "month")
    np.testing.assert_array_equal(series.values, np.arange(30.0))
    assert series.times.is_monotonic_increasing
    assert series.label(0) == "2020-01-01"


@pytest.mark.parametrize(
    ("freq", "frequency", "season"),
    [
        ("MS", "monthly", 12),
        ("ME", "monthly", 12),
        ("QS-FEB", "quarterly", 4),
        ("W-WED", "weekly", 52),
        ("B", "business daily", 5),
        ("D", "daily", 7),
        ("h", "hourly", 24),
        ("YS", "yearly", None),
        ("min", "minutely", None),
    ],
)
def test_frequency_and_season_are_inferred(freq, frequency, season):
    times = pd.date_range("2021-03-03", periods=40, freq=freq)
    series = prepare_series(pd.DataFrame({"t": times.astype(str), "v": range(40)}), "v", "t")
    assert series.frequency == frequency
    assert series.season == season
    future = series.future_times(3)
    np.testing.assert_array_equal(future, pd.date_range(times[-1], periods=4, freq=freq)[1:])


def test_season_argument():
    df = monthly(np.arange(30.0))
    assert prepare_series(df, "v", "month", season=6).season == 6
    assert prepare_series(df, "v", "month", season=1).season is None
    assert prepare_series(df[["v"]], "v", season=4).season == 4
    with pytest.raises(StatisticsError, match="season must be a positive integer"):
        prepare_series(df, "v", "month", season=0)


def test_no_time_column_takes_rows_as_equal_steps(walk):
    series = prepare_series(walk, "v")
    assert series.times is None and series.frequency is None and series.season is None
    assert series.future_times(3) is None
    np.testing.assert_array_equal(series.values, walk["v"].to_numpy())
    result = forecast(walk, "v", method="naive", horizon=4, seed=1)
    assert list(result.table.columns) == ["step", "mean", "lower", "upper"]
    assert list(result.table["step"]) == [1, 2, 3, 4]


def test_preparation_errors():
    times = pd.date_range("2020-01-01", periods=30, freq="MS")
    dup = pd.DataFrame({"t": times.insert(5, times[5]), "v": range(31)})
    with pytest.raises(
        StatisticsError, match="time 2020-06-01 appears more than once in 't'; combine the rows"
    ):
        prepare_series(dup, "v", "t")
    gap = pd.DataFrame({"t": times.delete([7, 9]), "v": range(28)})
    with pytest.raises(
        StatisticsError,
        match="gap in the monthly series 't': 2020-08-01 is missing between 2020-07-01 and "
        "2020-09-01; add the missing rows",
    ):
        prepare_series(gap, "v", "t")
    missing = pd.DataFrame({"t": times, "v": [1.0] * 4 + [np.nan] * 2 + [1.0] * 24})
    with pytest.raises(
        StatisticsError, match="value 'v' is missing at 2020-05-01; fill it with a value you choose"
    ):
        prepare_series(missing, "v", "t")
    with pytest.raises(StatisticsError, match="missing at row 4"):
        prepare_series(missing[["v"]], "v")
    odd = pd.DataFrame({"t": list(times[:6]) + [times[6] + pd.Timedelta(days=3)], "v": range(7)})
    with pytest.raises(
        StatisticsError,
        match="not equally spaced: the times up to 2020-06-01 are monthly, but 2020-07-04 breaks",
    ):
        prepare_series(odd, "v", "t")
    with pytest.raises(StatisticsError, match="cannot be read as dates"):
        prepare_series(pd.DataFrame({"t": ["a", "b", "c", "d"], "v": range(4)}), "v", "t")
    empty_time = pd.DataFrame({"t": [times[0], None, times[2], times[3]], "v": range(4)})
    with pytest.raises(StatisticsError, match="time column 't' is empty at row 1"):
        prepare_series(empty_time, "v", "t")
    with pytest.raises(StatisticsError, match="unknown column"):
        prepare_series(missing, "w", "t")
    with pytest.raises(StatisticsError, match="not numeric"):
        prepare_series(pd.DataFrame({"v": list("abcd")}), "v")
    with pytest.raises(StatisticsError, match="at least 4 values"):
        prepare_series(pd.DataFrame({"v": [1.0, 2.0, 3.0]}), "v")


def test_path_input_and_forecast_errors(walk):
    series = prepare_series(DEMAND, "demand", "month")
    assert len(series) == 72 and series.frequency == "monthly" and series.season == 12
    with pytest.raises(StatisticsError, match="unknown method"):
        forecast(walk, "v", method="prophecy")
    with pytest.raises(StatisticsError, match="horizon must be a positive integer"):
        forecast(walk, "v", horizon=0)
    with pytest.raises(StatisticsError, match="leaves 2 values to fit"):
        forecast(walk.head(10), "v", holdout=8)
    with pytest.raises(StatisticsError, match="level"):
        forecast(walk, "v", level=95)


# -- naive family against hand values -----------------------------------------------------

Y = np.array([3.0, 5.0, 4.0, 8.0, 7.0, 9.0, 8.0, 12.0])


def test_naive_by_hand():
    f = forecast(pd.DataFrame({"y": Y}), "y", horizon=3, method="naive", holdout=2)
    sigma = np.std(np.diff(Y), ddof=1)
    h = np.arange(1, 4)
    np.testing.assert_allclose(f.table["mean"], [12.0] * 3)
    np.testing.assert_allclose(f.table["upper"], 12 + Z95 * sigma * np.sqrt(h))
    np.testing.assert_allclose(f.table["lower"], 12 - Z95 * sigma * np.sqrt(h))
    np.testing.assert_allclose(f.diagnostics.fitted.iloc[1:], Y[:-1])
    assert np.isnan(f.diagnostics.residuals.iloc[0])


def test_seasonal_naive_by_hand():
    f = forecast(
        pd.DataFrame({"y": Y}), "y", horizon=5, method="seasonal_naive", season=2, holdout=2
    )
    np.testing.assert_allclose(f.table["mean"], [8.0, 12.0, 8.0, 12.0, 8.0])
    sigma = np.std(Y[2:] - Y[:-2], ddof=1)
    k = np.array([1, 1, 2, 2, 3])
    np.testing.assert_allclose(f.table["upper"] - f.table["mean"], Z95 * sigma * np.sqrt(k))


def test_drift_by_hand():
    f = forecast(pd.DataFrame({"y": Y}), "y", horizon=4, method="drift", holdout=2)
    slope = (12.0 - 3.0) / 7
    h = np.arange(1, 5)
    np.testing.assert_allclose(f.table["mean"], 12 + slope * h)
    sigma = np.std(np.diff(Y) - slope, ddof=1)
    width = Z95 * sigma * np.sqrt(h * (1 + h / 7))
    np.testing.assert_allclose(f.table["upper"] - f.table["mean"], width)


def test_holdout_scores_are_by_hand():
    f = forecast(pd.DataFrame({"y": Y}), "y", horizon=2, method="naive", holdout=2)
    train, test = Y[:6], Y[6:]
    expected = accuracy_measures(test, [train[-1]] * 2, train, None)
    row = f.accuracy.loc["naive"]
    assert row["mae"] == pytest.approx(np.mean(np.abs(test - 9.0)))
    assert row["mase"] == pytest.approx(expected["mase"])
    assert list(f.accuracy.index) == ["naive", "seasonal_naive"]
    assert f.accuracy.loc["seasonal_naive", "skipped"].startswith("no season")


# -- accuracy measures --------------------------------------------------------------------


def test_accuracy_measures_by_hand():
    m = accuracy_measures([10, 20, 30], [12, 18, 33], train=[1, 2, 4, 7], season=None)
    assert m["mae"] == pytest.approx(7 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(17 / 3))
    assert m["mape"] == pytest.approx((0.2 + 0.1 + 0.1) / 3 * 100)
    assert m["mase"] == pytest.approx((7 / 3) / 2)  # naive one step errors 1, 2, 3
    assert m["note"] == ""
    seasonal = accuracy_measures([10, 20, 30], [12, 18, 33], train=[1, 2, 4, 7], season=2)
    assert seasonal["mase"] == pytest.approx((7 / 3) / 4)  # seasonal errors 3 and 5


def test_zero_values_give_no_percentage_error():
    m = accuracy_measures([0, 2], [1, 2], train=[1, 2, 3], season=None)
    assert np.isnan(m["mape"])
    assert m["note"] == "percentage error undefined: the holdout has zero values"
    y = np.r_[np.arange(1.0, 9.0), 0.0, 3.0]
    f = forecast(pd.DataFrame({"y": y}), "y", method="naive", holdout=2, horizon=2)
    assert np.isnan(f.accuracy.loc["naive", "mape"])
    assert "zero values" in f.accuracy.loc["naive", "note"]


# -- selection ----------------------------------------------------------------------------


def test_auto_on_a_seasonal_series(demand):
    acc = demand.accuracy
    assert isinstance(demand, Forecast) and demand.auto
    assert demand.chosen not in ("naive", "drift")
    assert acc.loc[demand.chosen, "mase"] < acc.loc["seasonal_naive", "mase"]
    assert acc.loc[demand.chosen, "chosen"] and acc["chosen"].sum() == 1
    assert set(acc.index) == set(METHODS)
    assert acc.loc[demand.chosen, "mase"] == acc["mase"].min()
    assert demand.holdout == 12
    assert list(acc.columns) == [
        "model", "mae", "rmse", "mape", "mase", "chosen", "near_tie", "skipped", "note",
    ]  # fmt: skip


def test_auto_on_a_random_walk(walk):
    f = forecast(walk, "v", horizon=10, seed=1)
    acc = f.accuracy
    assert acc.loc[f.chosen, "mase"] <= 1.25 * acc.loc["naive", "mase"]
    assert acc.loc["seasonal_naive", "skipped"] == "no season: the series has no season length"


def test_named_method_still_reports_holdout_accuracy():
    f = forecast(DEMAND, "demand", time="month", method="drift", seed=1)
    assert f.chosen == "drift" and not f.auto
    assert list(f.accuracy.index) == ["seasonal_naive", "drift", "naive"]
    assert np.isfinite(f.accuracy.loc["drift", "mase"])
    assert "named in the call" in f.text()


def test_short_series_skips_seasonal_methods():
    rng = np.random.default_rng(4)
    t = np.arange(20)
    f = forecast(monthly(100 + 10 * np.sin(t / 2) + rng.normal(size=20)), "v", "month", seed=1)
    acc = f.accuracy
    assert acc.loc["seasonal_naive", "skipped"] == "needs two full seasons (24 values), has 16"
    assert acc.loc["ets", "note"].startswith("season not used")
    assert acc.loc["arima", "note"].startswith("season not used")
    assert list(acc.index)[-1] == "seasonal_naive"
    assert "Skipped seasonal_naive: needs two full seasons" in f.text()


# -- intervals ----------------------------------------------------------------------------


def test_interval_ordering_and_growth(demand, walk):
    for f in (demand, forecast(walk, "v", horizon=10, seed=1)):
        t = f.table
        assert (t["lower"] < t["mean"]).all() and (t["mean"] < t["upper"]).all()
    f = forecast(walk, "v", horizon=10, method="naive", seed=1)
    width = (f.table["upper"] - f.table["lower"]).to_numpy()
    assert np.all(np.diff(width) > 0)
    narrow = forecast(walk, "v", horizon=10, method="naive", level=0.8, seed=1)
    assert ((narrow.table["upper"] - narrow.table["lower"]) < width).all()


# (replicates, lowest and highest coverage allowed)
COVERAGE_CASES = [(50, 0.85, 1.0), pytest.param(200, 0.90, 0.99, marks=pytest.mark.slow)]


@pytest.mark.parametrize(("replicates", "low", "high"), COVERAGE_CASES, ids=lambda x: str(x))
def test_interval_coverage_on_simulated_random_walks(replicates, low, high):
    # 200 random walks of 66 steps; the naive forecast from the first 60 should cover the
    # next values 95 % of the time. With 200 independent series the observed share has a
    # binomial standard deviation of sqrt(0.95 * 0.05 / 200) = 0.015; the band 0.90 to 0.99
    # is about three standard deviations on each side (the estimated sigma adds a little).
    # The quick version uses 50 series: a standard deviation of 0.031, so a band of 0.85 to 1.
    rng = np.random.default_rng(12345)
    hits = np.zeros(2)
    for _ in range(replicates):
        y = np.cumsum(rng.normal(size=66))
        f = forecast(pd.DataFrame({"y": y[:60]}), "y", horizon=6, method="naive", seed=1)
        t = f.table
        for i, step in enumerate((0, 5)):
            hits[i] += t["lower"].iloc[step] <= y[60 + step] <= t["upper"].iloc[step]
    coverage = hits / replicates
    assert ((coverage >= low) & (coverage <= high)).all(), coverage


# -- paths and distributions --------------------------------------------------------------


@pytest.mark.parametrize("method", ["auto", "naive", "seasonal_naive", "drift"])
def test_paths_match_the_forecast(demand, method):
    f = demand if method == "auto" else forecast(DEMAND, "demand", "month", method=method, seed=3)
    paths = f.paths(4000)
    assert paths.shape == (4000, 12)
    assert list(paths.columns) == list(range(1, 13))
    width = (f.table["upper"] - f.table["lower"]).to_numpy()
    sd = width / (2 * Z95)
    np.testing.assert_array_less(
        np.abs(paths.mean().to_numpy() - f.table["mean"].to_numpy()), 4 * sd / np.sqrt(4000)
    )
    low, high = paths.quantile(0.025).to_numpy(), paths.quantile(0.975).to_numpy()
    np.testing.assert_allclose(low, f.table["lower"], atol=0.1 * width.max())
    np.testing.assert_allclose(high, f.table["upper"], atol=0.1 * width.max())
    np.testing.assert_allclose(paths.std().to_numpy(), sd, rtol=0.1)


def test_paths_are_reproducible(demand, walk):
    pd.testing.assert_frame_equal(demand.paths(50), demand.paths(50))
    assert not demand.paths(50).equals(demand.paths(50, seed=99))
    pd.testing.assert_frame_equal(demand.paths(50, seed=99), demand.paths(50, seed=99))
    drawn = forecast(walk, "v", method="drift")
    assert isinstance(drawn.seed, int)
    again = forecast(walk, "v", method="drift", seed=drawn.seed)
    pd.testing.assert_frame_equal(drawn.paths(20), again.paths(20))
    with pytest.raises(StatisticsError, match="n must be a positive integer"):
        demand.paths(0)


def test_distribution_and_total(demand, walk):
    d = demand.distribution(3, n=5000)
    assert isinstance(d, Empirical)
    assert d.mean() == pytest.approx(demand.table["mean"].iloc[2], abs=2)
    total = demand.total(n=5000)
    assert total.mean() == pytest.approx(demand.table["mean"].sum(), rel=0.002)
    first = demand.total(3, n=5000)
    assert first.mean() == pytest.approx(demand.table["mean"].iloc[:3].sum(), rel=0.002)
    # a random walk's steps move together, so the total spreads more than independent steps
    f = forecast(walk, "v", horizon=8, method="naive", seed=5)
    paths = f.paths(5000)
    independent = np.sqrt(paths.var().sum())
    assert f.total(n=5000).std() > 1.5 * independent
    with pytest.raises(StatisticsError, match="between 1 and 12"):
        demand.distribution(13)
    with pytest.raises(StatisticsError, match="steps must be between"):
        demand.total(0)


def test_forecast_as_model_inputs(demand):
    spec = {
        "name": "plan",
        "inputs": {
            "march": demand.distribution(3, n=2000).to_dict(),
            "year": demand.total(n=2000).to_dict(),
            "price": 2.0,
        },
        "outputs": {"revenue": "year * price", "march_share": "march / year"},
    }
    result = simulate(Model.from_dict(spec), n=4000, seed=1)
    revenue = result.samples["revenue"]
    assert revenue.mean() == pytest.approx(2 * demand.table["mean"].sum(), rel=0.005)
    assert result.samples["march_share"].between(0.05, 0.12).all()


# -- diagnostics and text -----------------------------------------------------------------


def test_diagnostics(demand):
    d = demand.diagnostics
    series = prepare_series(DEMAND, "demand", "month")
    assert len(d.residuals) == 72 and (d.residuals.index == series.times).all()
    ok = d.residuals.notna()
    np.testing.assert_allclose((d.fitted + d.residuals)[ok], series.values[ok.to_numpy()])
    lb = d.ljung_box
    assert lb.name == "Ljung-Box test of residual autocorrelation"
    from statsmodels.stats.diagnostic import acorr_ljungbox

    lags = min(24, int(ok.sum()) // 5)
    expected = acorr_ljungbox(d.residuals[ok].to_numpy(), lags=[lags])
    assert lb.statistic == pytest.approx(expected["lb_stat"].iloc[0])
    assert lb.p_value == pytest.approx(expected["lb_pvalue"].iloc[0])


def test_text(demand):
    text = demand.text()
    assert text.startswith("Forecast of demand from 72 values: 12 monthly steps, 2025-01-01")
    assert f"Method: {demand.chosen}, {demand.model}" in text
    assert "seasonal naive" in text and "Step 1 (2025-01-01)" in text and "Step 12" in text


# -- optional dependency ------------------------------------------------------------------


def test_missing_statsmodels_raises_with_install_hint(monkeypatch, walk):
    monkeypatch.setitem(sys.modules, "statsmodels", None)
    monkeypatch.setitem(sys.modules, "statsmodels.api", None)
    with pytest.raises(ImportError, match=r"pip install kerteriz\[stats\]"):
        forecast(walk, "v")
    assert len(prepare_series(walk, "v")) == 100
