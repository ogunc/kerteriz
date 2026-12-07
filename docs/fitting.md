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
  the default is `poisson` and `negative_binomial` instead (plus `bernoulli` for data that is
  all 0 or 1). Pass `candidates=[...]` to choose any of these eleven families yourself, or to
  add `metalog`, which is never fitted by default.
- `lognormal`, `gamma`, `exponential` and `weibull` are fitted with their location fixed at 0,
  matching the kerteriz parameters. `uniform`, `triangular` and `beta` fit their bounds.
- `negative_binomial` is fitted by maximum likelihood, starting from the method of moments
  (`dispersion = mean**2 / (variance - mean)`); its fitted mean is the sample mean. It needs a
  sample variance larger than the mean, otherwise it is skipped with that reason: such data are
  not overdispersed, and `poisson` describes them.
- `metalog` is a 4 term unbounded metalog fitted by linear least squares to the empirical
  quantiles (the sorted values at the plotting positions `(i - 0.5) / n`), not by maximum
  likelihood. Its table row has the same columns as the others, with `k = 4`. It follows
  smooth shapes closely in the body of the data but only approximately in the far tails, and
  data with gaps or several peaks can give infeasible coefficients; the family is then skipped.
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
non-integers for `poisson` and `negative_binomial`, a variance not larger than the mean for
`negative_binomial`, values other than 0 and 1 for `bernoulli`. A fit that fails, or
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

## Large columns

Fitting every family to millions of values takes minutes, mostly in the families without a
closed form fit (beta, triangular). Above `FIT_RANK_ROWS` values (200000) `fit` therefore
fits every candidate to a random subsample of that many values (seed `FIT_RANK_SEED`, 0) and
ranks them on it: the parameters, the likelihood, the criteria and the test come from the
subsample, and the table's `subsample` column marks them `True`. The goodness of fit
statistic of the best family is then evaluated on all values as well, with the subsample
parameters, and shown next to its subsample value in the columns `statistic_all` and
`p_value_all`. With millions of values that test detects the smallest departure, so its p
value is usually tiny even for a good fit; compare the statistics instead. `result.subsample`
records the size, the seed, the `refit` option and the statistic on all values.

`fit(values, refit="best")` fits the best family again to all values, so its parameters and
scores come from every value; `refit="all"` fits every family to all values, the same result
as `rank_rows=None` and as before the limit existed, and takes minutes on millions of values.
At or below the limit nothing changes.

On one machine, fitting one column (normal data, loading included) took 5.4 s at 1.25 million
values and 6.8 s at 6.2 million, against 47 s and 231 s for every family on every value. On
eight such columns of 1.25 million values the subsample parameters were within 3.1e-3
standard deviations (mean) and 2.4e-3 relative (standard deviation) of the fit to all values,
the sampling error of 200000 values; the best family was the same on seven, and on the
eighth the full fit preferred beta (with both shapes near 270, practically a normal) by 1.1
AIC points out of 3.5 million.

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

`fit_percentiles(points, type, low=None, high=None, tolerance=0.01, *, lower=None, upper=None)`:

- `type` is `normal`, `lognormal`, `triangular`, `pert` (shape 4), `gamma`, `weibull`, `beta`
  or `metalog`; `beta` needs its fixed `low` and `high`. `lower` and `upper` are the optional
  bounds of `metalog` and are not accepted for other types.
- `points` maps percentiles strictly between 0 and 100 to values that increase with the
  percentile. Give at least as many points as the family has free parameters: 2, or 3 for
  `triangular` and `pert`, and at least 2 for `metalog`.
- The parameters are found by least squares on the quantiles. With more points than parameters
  the result is a compromise. If any point is missed by more than `tolerance` times the spread
  of the values, `ValueError` lists the wanted and the achieved percentiles, for example:

```text
lognormal cannot match the points within tolerance 0.01 of their spread; closest fit:
p10: wanted 80, got 75.867, p50: wanted 100, got 105.921, p90: wanted 150, got 147.88. If
the points are more skewed than lognormal can be, try type 'metalog', which matches up to 5
percentiles exactly
```

Such a message usually means the estimates are more skewed than the family can be (a
triangular distribution cannot put its 90th percentile more than about 1.6 times as far above
the median as its 10th percentile is below it). Try `metalog` or a more skewed family, revisit
the estimates or raise `tolerance`.

## Estimates that no classic family matches

The estimate "10 % chance below 80, median 100, 10 % chance above 150" puts the 90th percentile
2.5 times as far above the median as the 10th percentile is below it. No two parameter family
above matches all three points. A metalog does:

```python
from kerteriz import fit_percentiles

labour = fit_percentiles({10: 80, 50: 100, 90: 150}, "metalog")
# Metalog(coefficients=[100.0, 15.93, 17.07]); mean 108.5, std 30.6
labour = fit_percentiles({10: 80, 50: 100, 90: 150}, "metalog", lower=0)
# Metalog(coefficients=[4.605, 0.143, 0.104], lower=0.0); mean 109.6, std 36.0
```

- The metalog gets one term per point, at most 5, so 2 to 5 points are matched exactly. The
  coefficients come from linear least squares on the quantile function (on `ln(x - lower)`,
  `-ln(upper - x)` or `ln((x - lower) / (upper - x))` for the bounded forms). With more than 5
  points the 5 term fit is a compromise, checked against `tolerance` like the other types.
- Give `lower` when the quantity cannot go below a value (a cost cannot be negative), and both
  `lower` and `upper` for a quantity with a hard range such as a share. Every value must lie
  strictly inside the bounds.
- Not every set of points has a valid metalog. If the fitted quantile function is not strictly
  increasing, `ValueError` says so and names a probability where it falls; this happens with
  very uneven points such as `{10: 80, 50: 100, 60: 140, 90: 150}`. Revisit the estimates or
  give fewer points.
- The tails beyond the outermost points follow from the formula, not from the estimate: ask for
  a 5th and 95th percentile too when the tails matter.

## Candidates from estimates

When it is not clear which family to use, `candidates_from_percentiles` tries all of them and
returns those that match:

```python
from kerteriz import candidates_from_percentiles

result = candidates_from_percentiles({10: 80, 50: 100, 90: 150}, lower=0)
[c.family for c in result.matches]  # ['metalog']
[c.family for c in result.close]  # ['pert'], missing by 1.7 % of the spread
result.best  # Metalog(coefficients=[4.605, 0.143, 0.104], lower=0.0)
for c in result.not_offered:
    print(c.family, c.kind, c.reason)
# normal limits normal is unbounded, so it cannot respect the limit (lower 0)
# lognormal no_match the closest lognormal misses by 8.5% of the spread, more than 5%: ...
```

`candidates_from_percentiles(points, lower=None, upper=None, tolerance=0.01)`:

- `points` maps percentiles to values, as for `fit_percentiles`, or is a sequence of
  `(percentile, value)` pairs. Give at least 2 points; `triangular` and `pert` need 3 and are
  not offered with fewer (kind `points`).
- `lower` and `upper` are optional hard limits and must lie outside the range of the values.
  Every family of `fit_percentiles` is tried that can respect them: `normal` only without
  limits; `lognormal`, `gamma` and `weibull` only when the values are positive, without
  `upper` and with no `lower` above 0; `beta` only with both limits, as its fixed range;
  `triangular` and `pert` when their fitted range lies within the limits; `metalog` always, in
  its bounded form with the limits. The others are not offered (kind `limits`).
- A family matches when its least squares fit misses no point by more than `tolerance` times
  the spread of the values. One that misses by more, but by at most `CLOSE_TOLERANCE` (5 % of
  the spread), is a close match: it is in `close`, with its `distribution`, the `achieved`
  values and `miss`, and must respect the limits as a match does. A family whose closest fit
  misses by more than that is not offered (kind `no_match`, with the closest fit's `achieved`
  values and `miss`); one that cannot go through the points at all, such as an infeasible
  metalog, has kind `infeasible`.
- The result is a `Candidates` object: `matches`, ordered with the classic families before
  `metalog`, fewer parameters first, then the smaller miss; `close`, in the same order;
  `not_offered`, each with its `reason`; `best`, the first match or `None` (never a close
  match); and the checked `percentiles`, `values`,
  `lower` and `upper`. Each `Candidate` has its `family`, `parameters` (the number of free
  parameters), `distribution`, `achieved` (its values at the requested percentiles) and `miss`
  (the largest miss as a fraction of the spread).
- Invalid estimates raise `ValueError`: fewer than 2 points, a percentile given twice or not
  strictly between 0 and 100, values that do not increase with the percentile, or a limit
  inside the range of the values.

For `{10: 80, 50: 100, 90: 150}` without limits only the metalog matches
(`coefficients=[100.0, 15.93, 17.07]`); PERT is a close match, missing by 1.7 % of the
spread. With `lower=0` the metalog is the log metalog shown above, and `normal` is not
offered because it is unbounded. The web app's estimate panel uses this function through the
`estimate_input` command (see [web.md](web.md#defining-an-input-from-estimates)).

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

In the example model `delay_days` holds whole days, so the fit compares `poisson` and
`negative_binomial`. The delays vary much more than a Poisson allows (sample variance 6.95,
mean 2.47), and `negative_binomial` wins clearly (AIC 128.7 against 147.5):

```text
                   rank                                          parameters  k     aic     bic
family
negative_binomial     1  {'mean': 2.4667, 'dispersion': 1.2296}             2  128.731  131.533
poisson               2  {'rate': 2.4667}                                   1  147.547  148.948
```

The fitted delay has a std of 2.72 days instead of the Poisson's 1.57, which widens the total
cost: with `n=10_000, seed=42` the std of `total` is 37.4 instead of 25.1, and
`P(total > 200)` is 0.276 instead of 0.273.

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
