# Fitting distributions

kerteriz turns observations or expert estimates into input distributions: it fits candidate
families to a data column and ranks them, solves for a distribution that matches stated
percentiles, and lets a model input point at a data column and get the best fit automatically.

## Fitting a column

```python
from kerteriz import fit, load_table

table = load_table("examples/project_cost/data/history.csv")
result = fit(table["overrun_pct"])
print(result.table)
result.best  # the top ranked kerteriz Distribution
```

`fit(values, candidates=None, criterion="aic")` fits each candidate family by maximum
likelihood (`scipy.stats`) and maps the result onto the kerteriz distribution of the same name.

- Default candidates are the continuous families `normal`, `lognormal`, `uniform`,
  `triangular`, `beta`, `gamma`, `exponential` and `weibull`. When every value is an integer
  the default is `poisson` instead (plus `bernoulli` for data that is all 0 or 1). Pass
  `candidates=[...]` to choose any of these ten families yourself.
- `lognormal`, `gamma`, `exponential` and `weibull` are fitted with their location fixed at 0,
  matching the kerteriz parameters. `uniform`, `triangular` and `beta` fit their bounds.
- The values need at least 5 finite numbers that are not all equal. Anything else, an unknown
  candidate name or an unknown criterion raises `ValueError`.

## Reading the table

`result.table` has one row per candidate family, best first:

```text
            rank  k  log_likelihood      aic      bic     ks  p_value  skipped
family
triangular     1  3         -74.133  154.267  158.471  0.273    0.018  None
uniform        2  2         -82.418  168.836  171.639  0.426    0.000  None
normal         3  2         -84.045  172.090  174.893  0.179    0.261  None
lognormal   <NA>  2             NaN      NaN      NaN    NaN      NaN  needs values > 0; smallest value is 0
beta        <NA>  4             NaN      NaN      NaN    NaN      NaN  fit failed: degenerate: a bound sits on ...
gamma       <NA>  2             NaN      NaN      NaN    NaN      NaN  needs values > 0; smallest value is 0
...
```

| Column | Meaning |
|---|---|
| `rank` | Position by the criterion; empty for skipped families. |
| `parameters` | The fitted parameters in dict form, as in [distributions.md](distributions.md). |
| `k` | Number of fitted parameters. |
| `log_likelihood` | Log likelihood of the data under the fit. |
| `aic`, `bic` | Information criteria, lower is better. |
| `ks` | Kolmogorov-Smirnov statistic: the largest gap between the data's cdf and the fitted cdf. |
| `test`, `statistic`, `p_value` | Goodness of fit test: Kolmogorov-Smirnov (`ks`) for continuous families, Pearson chi square (`chi2`, classes merged until each expects at least 5) for discrete ones. |
| `skipped` | Why a family was not fitted, else empty. Skipped families come last. |

A family the data cannot follow is skipped with its reason instead of failing the whole fit:
values that are not all positive for `lognormal`, `gamma`, `exponential` and `weibull`,
non-integers for `poisson`, values other than 0 and 1 for `bernoulli`. A fit that fails, or
that is degenerate (for example a beta whose bound sits on the data where its density is
infinite), is skipped too. Only when no family at all can be fitted does `fit` raise.

Other ways in:

```python
result.distribution("normal")  # the fitted distribution of one family
qq = result.qq("normal")  # (theoretical, sample) quantiles; default: the best family
```

`qq` returns the fitted quantiles at the plotting positions `(i - 0.5) / n` next to the sorted
data, both increasing. Points close to the line `theoretical == sample` mean a good fit; data
only, plotting is left to the caller.

## Criteria

- **`aic`** (default): `2k - 2 log L`; rewards likelihood with a mild penalty per parameter,
  so it leans towards the best predictive fit.
- **`bic`**: `k ln(n) - 2 log L`; a penalty that grows with the sample size, so it prefers the
  simpler family unless the data clearly need a more flexible one.
- **`ks`**: the Kolmogorov-Smirnov statistic; the closest match of the whole cdf, with no
  penalty for parameters.

The four parameter `beta` can imitate a normal or a uniform shape closely. With AIC or KS it
then sometimes edges out the simpler family that generated the data; BIC picks the simpler
family more reliably.

## Goodness of fit p values

The p values test the fitted distribution against the same data its parameters came from. The
fit has already been pulled towards the data, so the p values are optimistic: they are larger
than they would be for a distribution fixed in advance, and a "good" p value is weak evidence.
Use them to spot clearly bad fits, and compare families by the criterion and the QQ quantiles.

## Fitting from percentile estimates

Without data, an expert can often say "10 % chance below 85, median 100, 10 % chance above
130". `fit_percentiles` finds a distribution with those percentiles:

```python
from kerteriz import fit_percentiles

labour = fit_percentiles({10: 85, 50: 100, 90: 130}, "pert")
# PERT(low=81.43, mode=85.41, high=202.52, shape=4.0)
material = fit_percentiles({10: 80, 50: 100, 90: 125}, "lognormal")
share = fit_percentiles({10: 0.2, 90: 0.6}, "beta", low=0, high=1)
```

`fit_percentiles(points, type, low=None, high=None, tolerance=0.01)`:

- `type` is `normal`, `lognormal`, `triangular`, `pert` (shape 4), `gamma`, `weibull` or `beta`;
  `beta` needs its fixed `low` and `high`.
- `points` maps percentiles strictly between 0 and 100 to values that increase with the
  percentile. Give at least as many points as the family has free parameters: 2, or 3 for
  `triangular` and `pert`.
- The parameters are found by least squares on the quantiles. With more points than parameters
  the result is a compromise. If any point is missed by more than `tolerance` times the spread
  of the values, `ValueError` lists the wanted and the achieved percentiles, for example:

```text
lognormal cannot match the points within tolerance 0.01 of their spread; closest fit:
p10: wanted 80, got 75.867, p50: wanted 100, got 105.921, p90: wanted 150, got 147.88
```

Such a message usually means the estimates are more skewed than the family can be (a
triangular distribution cannot put its 90th percentile more than about 1.6 times as far above
the median as its 10th percentile is below it). Try a more skewed family, revisit the
estimates or raise `tolerance`.

## The fit input type

A model input can point at a data column and take the best fit when the model is loaded:

```yaml
inputs:
  delay: {type: fit, data: history, column: delay_days}
  cost:  {type: fit, data: history, column: cost, candidates: [normal, lognormal, gamma], criterion: bic}
```

| Key | Required | Content |
|---|---|---|
| `data` | yes | A data source of the model. |
| `column` | yes | A numeric column without missing values. |
| `candidates` | no | List of family names; default as for `fit`. |
| `criterion` | no | `aic` (default), `bic` or `ks`. |

- `Model.distributions()` returns the fitted distribution; `Model.fits()` returns the
  `FitResult` of every fit input, so the ranking table stays available.
- `to_yaml` writes the fit specification back, not the fitted parameters, so the model keeps
  following its data.
- A fitted input can be correlated like any other distribution input.
- The run information of `simulate` records, for every fit input, the chosen `family`, its
  `parameters`, the `criterion` and the number of values. A saved result copies the data files
  (see [simulation.md](simulation.md#data-paths)), so `rerun()` fits the same data again and
  gives identical samples.

In the example model `delay_days` holds whole days, so the fit chooses `poisson`.

## Correlations from data

```python
from kerteriz.correlation import from_data

estimate = from_data(table, ["delay_days", "overrun_pct"], decimals=2)
estimate.pairs  # [{"between": ["delay_days", "overrun_pct"], "value": ...}]
estimate.rows_dropped  # rows with a missing value in these columns
```

`from_data(table, columns, decimals=None)` returns the Spearman rank correlation of every pair
of columns in the form of a model file's `correlations.pairs`, the full matrix, and the number
of rows used and dropped. See [correlation.md](correlation.md) for the correlations section.
