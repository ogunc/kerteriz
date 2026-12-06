# Forecasting

kerteriz forecasts a time series from a data table with one call: several methods compete on
the most recent values, the best is fitted again to the whole series, and the result gives
the forecast with intervals, an honest accuracy table and simulated future paths that can feed
a [model](model.md) as uncertain inputs. The examples use
[examples/monthly_demand](../examples/monthly_demand), 72 months of synthetic demand with a
trend, a yearly season and noise.

Forecasting needs statsmodels, an optional extra:

```text
pip install kerteriz[stats]
```

Without it, `forecast` raises an `ImportError` that names this command.

```python
from kerteriz import forecast

f = forecast("examples/monthly_demand/data.csv", "demand", time="month", seed=7)
print(f.text())
print(f.table.head(3))
```

## Preparing the data

`forecast(table, value, time=None, horizon=12, method="auto", season=None, holdout=None,
level=0.95, seed=None)` takes a DataFrame or a path to a CSV or Parquet file, the value column
and, optionally, a time column. `prepare_series` does the same preparation on its own:

```python
from kerteriz import prepare_series

series = prepare_series("examples/monthly_demand/data.csv", "demand", time="month")
print(series.frequency, series.season, len(series))
```

- **Without a time column** the rows are taken in table order as equally spaced steps, and
  the forecast table numbers the future steps 1, 2, and so on.
- **With a time column** the times are parsed as dates and sorted, and the frequency is
  inferred: yearly, quarterly, monthly, weekly, business daily, daily, hourly, by the minute
  or by the second. The forecast table then carries the future times.
- **Errors, never silent fixes.** A time that appears twice, a gap in the series, a missing
  value and times that are not equally spaced each raise `StatisticsError` naming the first
  offending time and what to do: combine duplicate rows, add the missing rows, fill a
  missing value with a value you choose, or aggregate to a regular frequency. Nothing is
  filled in for you.
- **Season length.** `season=` sets it in steps (`1` means no season). Otherwise it follows
  the frequency: monthly 12, quarterly 4, weekly 52, business daily 5, daily 7, hourly 24,
  and none for the others.

## Methods

- `naive`: every future value equals the last value.
- `seasonal_naive`: every future value equals the value one season earlier.
- `drift`: the last value plus the average change per step over the history.
- `ets`: exponential smoothing with additive errors; the trend (none, additive or damped)
  and the season (none or additive) are chosen by AIC among those six forms.
- `arima`: the number of seasonal differences (0 or 1) follows the seasonal strength of an
  STL decomposition (above 0.64), the number of ordinary differences (0 to 2) follows
  repeated KPSS tests at the 5 % level, and the orders are chosen by AIC from the grid
  `(p, q)` in (0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), each with a seasonal
  `(P, Q)` of (0, 1) or (1, 0) when a season is used: at most 12 fits. The model has a
  constant without differencing and a drift with one difference.

ets and arima use a season only up to 24 steps (longer seasons are too slow to fit) and only
with more than two full seasons of data; otherwise they run without it and the accuracy table
says so. A method the series cannot support is listed as skipped with its reason instead of
raising: `seasonal_naive` without a season or with fewer than two full seasons, `ets` with
fewer than 8 values, `arima` with fewer than 10, or any fit that fails. A model form whose
fit does not converge is left out of the AIC comparison (the note says so), and the method is
skipped when no form converges. On a monthly series of 120 values the whole call takes a few
seconds.

## How auto chooses, and why a holdout

A method that fits the past closely does not necessarily forecast well: flexible models can
follow noise. So `method="auto"` judges the methods the way they will be used. It holds out
the last `holdout` values (by default the horizon, at most 20 % of the series), fits every
method to the values before them, forecasts the held out stretch and scores each method on
it. The method with the lowest mean absolute scaled error wins. Its model form (for example
`ETS(A,Ad,A)` or `ARIMA(0,0,1)(0,1,1)[12] with drift`) is then fitted again to the whole
series, so the forecast uses all the data.

A named method (`method="ets"`) skips the competition but is still scored on the same
holdout, next to the naive and seasonal naive benchmarks, so its accuracy can be judged.

One holdout is a small sample: with 12 held out values the ranking of close methods can
change with the next year of data. Treat a small difference in scaled error as a tie; a
difference below 0.1 % is treated as one (see
[How stable is the choice](#how-stable-is-the-choice)).

## How stable is the choice

The same data and seed give the same choice on every machine. Machines do round the last
digits of floating point arithmetic differently (OpenBLAS, for one, picks code for the
processor), and a choice that rested on those digits would not be reproducible, so the
selection guards against them at each step:

- Each ETS form is fitted from three fixed starting points and the best fit that converged is
  kept, because exponential smoothing likelihoods can have more than one local optimum. ETS
  and ARIMA fits use tighter optimizer tolerances than the library defaults, and a fit that
  does not converge is tried again (with the default tolerance, and for ARIMA from a second
  starting point) before it is left out.
- Model forms whose AIC differ by less than 0.01 are a tie, settled by preferring fewer
  parameters. Fits of the same model on different machines differ by about 0.002 in AIC at
  most, while a difference that says anything about fit starts around 2.
- Methods whose holdout scaled error is within 0.1 % of the lowest are a near tie, settled by
  preferring the simpler method in the order naive, seasonal naive, drift, ets, arima. The
  other methods in the near tie get `near_tie` set in the accuracy table, and the summary
  says so in its method line ("near tie with ... settled by preferring the simpler method").
  The same model scores about 0.002 % differently on different machines, so 0.1 % is ample,
  and still far smaller than the noise of a holdout of a few values.

These rules make the method and the model form stable; the fitted parameters are not exact.
The optimizer stops within its tolerance of the optimum, and on different machines it stops
at slightly different points, so fitted parameters, forecasts and intervals can differ in late
digits (on examples/monthly_demand up to about 1e-5 relative across five kernels, and less
than that in most cases). Simulated paths and totals follow the fitted model, so their
percentiles can differ by about as much.

## Reading the accuracy table

```python
from kerteriz import forecast

f = forecast("examples/monthly_demand/data.csv", "demand", time="month", seed=7)
print(f.accuracy[["model", "mae", "rmse", "mape", "mase", "chosen"]])
```

One row per method, the scored ones first from best to worst, then the skipped ones:

| Column | Meaning |
|---|---|
| `model` | The fitted form of the method. |
| `mae` | Mean absolute error on the holdout, in the units of the series. |
| `rmse` | Root mean squared error; weighs large misses more than `mae`. |
| `mape` | Mean absolute percentage error, in percent; NaN with a note when a held out value is zero. |
| `mase` | Mean absolute scaled error, the error that decides. |
| `chosen` | True for the method used for the forecast (`f.chosen`). |
| `near_tie` | True for a method whose scaled error was within 0.1 % of the lowest: the choice was close (see above). |
| `skipped`, `note` | Why a method was not fitted; remarks such as a season left out. |

The scaled error divides the holdout `mae` by the average one step error of the seasonal
naive method (naive without a season) within the fitted part. It is free of units, so it can
be compared across series: 1 means the forecast misses by as much as simply repeating the
previous season (or value) did one step ahead in the past; 0.5 means half that. Forecasts many
steps ahead are harder than one step, so even a good method can score above 1 on a series
that is mostly noise. The comparison that matters is with the seasonal naive row: a method
that does not beat it adds complexity without accuracy.

## Intervals

`f.table` has one row per future step: `step`, `time` (with a time column), `mean`, and the
interval `lower` to `upper` in which the value falls with probability `level` (default 95 %)
if the chosen model is right. They come from the model: normal errors for ets and arima, and
for the naive methods a normal interval whose width grows as each method implies (with the
square root of the step for naive, of the number of seasons ahead for seasonal naive, and
with the slope uncertainty for drift). Intervals do not include the chance that the model
form is wrong, so real coverage is often a little below the stated level.
`f.diagnostics` holds the in sample `fitted` values, the `residuals` and a Ljung-Box test of
the residuals over two seasons (10 lags without a season, at most a fifth of the series);
residuals that are still autocorrelated mean the model missed some structure and the
intervals may be too narrow.

## Simulated paths

```python
from kerteriz import forecast

f = forecast("examples/monthly_demand/data.csv", "demand", time="month", seed=7)
paths = f.paths(1000)  # 1000 rows, one column per step
print(paths.iloc[:3, :4].round(1))
```

`paths(n=1000, seed=None)` simulates `n` possible futures step by step from the fitted model,
so a path that runs high early tends to stay high, as in reality. ets and arima paths come
from the model with normal errors; naive, seasonal naive and drift paths add residuals of the
fit drawn at random (centred on zero) and accumulate them as the method does, and drift also
draws its slope from its estimation uncertainty. Without a seed, `forecast` draws one and
records it in `f.seed`; `paths` uses it, so the same forecast always gives the same paths, and
`forecast(..., seed=f.seed)` repeats them later.

## Using a forecast inside a model

`distribution(step)` gives the value at one future step and `total(steps=None)` the sum over
the first steps (default all) as kerteriz `Empirical` distributions, built from 10 000
simulated paths. The total is summed path by path, so the dependence between steps is kept:
for demand that moves in runs, the yearly total is more uncertain than the sum of independent
months would suggest.

```python
from kerteriz import Model, forecast, simulate

f = forecast("examples/monthly_demand/data.csv", "demand", time="month", seed=7)
spec = {
    "name": "next_year",
    "inputs": {"demand": f.total().to_dict(), "margin": {"type": "uniform", "low": 3, "high": 5}},
    "outputs": {"profit": "demand * margin"},
}
result = simulate(Model.from_dict(spec), n=10_000, seed=1)
print(result.summary().loc["profit", ["mean", "p10", "p90"]].round(0))
```

Two distributions taken from the same forecast and used as separate inputs (say month 1 and
month 2) are sampled independently by the model; use `total` for sums, or `paths` directly,
when the link between steps matters.

## Limits

- **Regular spacing only.** The series must be equally spaced without gaps; irregular
  event data need to be aggregated to a regular frequency first.
- **No external drivers.** The forecast uses the history of the series alone. Prices,
  promotions or weather that drive the series are not taken into account; a regression
  ([statistics.md](statistics.md)) can model such drivers.
- **Short histories.** With fewer than two full seasons no seasonal method can learn the
  season, and with a few dozen values the holdout ranking rests on very few points. The
  methods then fall back to simpler forms, listed in the accuracy table, and the intervals
  are only as good as the short history allows.
- **One season, additive.** Only one season length is modelled, and its effect is added,
  not multiplied: a season whose swings grow with the level is better forecast on the
  logarithm of the series.
