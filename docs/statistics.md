# Statistics and regression

kerteriz answers the everyday statistical questions about a data table with one call each:
describe the data, compare groups, test a relationship, fit a regression and predict with it.
Every function takes a DataFrame or a path to a CSV or Parquet file and the names of the
columns to use. The examples use [examples/site_productivity](../examples/site_productivity),
120 synthetic days of site work with known true coefficients.

The description and the tests need only SciPy. Regression needs statsmodels, an optional
extra:

```text
pip install kerteriz[stats]
```

Without it, `regress` raises an `ImportError` that names this command; everything else works.
Missing values are dropped and the number dropped is always reported. A question the data
cannot answer (an unknown column, a text column where numbers are needed, a group with fewer
than 2 values) raises `StatisticsError`, a `ValueError`, with the reason.

## Describing data

### describe

```python
from kerteriz import describe

d = describe("examples/site_productivity/data.csv")
print(d.numeric[["count", "missing", "mean", "std", "median", "mean_low", "mean_high"]])
print(d.categorical)
```

`d.numeric` has one row per numeric column: `count` (values present), `missing`, `mean`,
`std`, `min`, `q1`, `median`, `q3`, `max`, `skewness`, `kurtosis` (excess, 0 for a normal) and
`mean_low` to `mean_high`, the 95 % confidence interval of the mean (`level=` changes it).
`d.categorical` has one row per other column, booleans included: `count`, `missing`,
`distinct`, `most_frequent` and its `frequency`. `columns=[...]` limits the columns;
`d.text()` prints both tables.

### correlations

```python
from kerteriz import correlations

c = correlations("examples/site_productivity/data.csv", kind="spearman")
print(c.pairs)
```

`c.matrix` is the square coefficient matrix and `c.pairs` has one row per pair with the
`coefficient`, the two sided `p_value` of a zero correlation, `n` and `dropped`. Missing values
are dropped pair by pair, so each pair uses every row where both values are present.
`kind="pearson"` (default) measures a straight line relationship, `"spearman"` any relationship
that only goes up or only goes down. A correlation says nothing about which column drives the
other, or whether a third one drives both.

### outliers

```python
from kerteriz import outliers

o = outliers("examples/site_productivity/data.csv", "output_m2")
print(o.text())
print(o.rows)
```

`o.rows` are the flagged rows of the table and `o.lower`, `o.upper` the limits. The default
`method="iqr"` flags values more than 1.5 interquartile ranges beyond the quartiles; with
`method="zscore"` it flags values more than 3 standard deviations from the mean. `factor=`
replaces the 1.5 or the 3. A flagged row is a row to look at, not a row to delete.

## Tests of hypotheses

Every test returns a `HypothesisTest` with the same fields:

| Field | Meaning |
|---|---|
| `name` | The test that was run. |
| `statistic_name`, `statistic`, `p_value` | Test statistic and its two sided p value. |
| `df` | Degrees of freedom: a number, a pair for an F test, or `None`. |
| `effect_name`, `effect_size` | How large the effect is, whatever the sample size. |
| `estimate_name`, `estimate`, `ci` | The quantity estimated and its interval at `1 - alpha`. |
| `n`, `dropped` | Values used per group, rows dropped for missing values. |
| `assumptions` | One row per assumption checked: `check`, `test`, `p_value`, `met`, `note`. |
| `conclusion` | One plain sentence on what was found at `alpha` (default 0.05). |
| `warnings` | Reasons to read the result with care. |
| `pairwise` | Three or more groups: every pair, with p values adjusted for multiple testing. |
| `observed`, `expected` | `association` only: the contingency table and the expected counts. |

`result.significant` is `p_value < alpha` and `result.text()` prints everything.

### compare_means

```python
from kerteriz import compare_means

r = compare_means("examples/site_productivity/data.csv", "output_m2", group="shift")
print(r.conclusion)
print(r.pairwise)
```

Four questions, one function:

- `reference=70`: is the mean of the column different from 70? One sample t test; Cohen's d.
- `group=` a column with two values: do the two groups have different means? Welch's t test,
  which does not assume equal variances (`equal_var=True` for Student's); the estimate is the
  difference first minus second group in sort order, with its confidence interval; Cohen's d.
- `value=["before", "after"], paired=True`: do two measurements on the same rows differ? Paired
  t test of `before - after`.
- `group=` a column with three or more values: one way analysis of variance; eta squared is
  the share of the variation explained by the groups. `pairwise` then compares every pair with
  Welch's t test, the p values adjusted by Holm's method (`adjust="bonferroni"` for the
  stricter one), so that testing many pairs does not create differences by chance.

The assumptions table holds a normality test per group and, for two or more groups, Levene's
test of equal variances. With 30 or more values per group the tests of means tolerate data
that are not normal; with fewer and clearly skewed data, use `compare_distributions`.

### compare_distributions

```python
from kerteriz import compare_distributions

r = compare_distributions("examples/site_productivity/data.csv", "output_m2", "shift")
print(r.text())
```

The rank based counterpart: it asks whether values tend to be larger in one group, without
assuming normal data. Two groups: Mann-Whitney U test, with the rank biserial correlation as
effect size (from -1 to 1, positive when the first group tends to be larger). Three or more:
Kruskal-Wallis H test with epsilon squared and Holm adjusted pairwise Mann-Whitney tests.

### association

```python
from kerteriz import association

r = association("examples/site_productivity/data.csv", "shift", "on_target")
print(r.observed, r.expected, r.conclusion, sep="\n")
```

Chi square test of independence of two categorical columns. `observed` is the contingency
table and `expected` the counts expected if the columns were unrelated; the test measures the
gap between the two. Cramer's V (0 to 1) is the strength of the association. A 2 by 2 table
gets Yates' continuity correction. When an expected count is below 5, `warnings` says the
approximation may be poor: merge sparse levels or collect more data.

### normality

```python
from kerteriz import normality

r = normality("examples/site_productivity/data.csv", "output_m2")
print(r.name, r.p_value)
```

Shapiro-Wilk for up to 5000 values, Anderson-Darling above that (its p value from the
D'Agostino and Stephens approximation); `name` says which. With thousands of values even a
harmless departure from normal is significant, and a warning says so.

## Which test for which question

| Question | Data | Call |
|---|---|---|
| Is the mean different from a target? | one numeric column | `compare_means(t, "x", reference=10)` |
| Do two groups differ in mean? | numeric value, group column with 2 values | `compare_means(t, "x", group="g")` |
| Did the same rows change? | two numeric columns on each row | `compare_means(t, ["a", "b"], paired=True)` |
| Do three or more groups differ in mean, and which ones? | numeric value, group column | `compare_means(t, "x", group="g")` |
| Do groups differ, data skewed or small? | numeric value, group column | `compare_distributions(t, "x", "g")` |
| Are two categories related? | two categorical columns | `association(t, "a", "b")` |
| Do two numbers move together? | two numeric columns | `correlations(t, ["a", "b"])` |
| Is a column normally distributed? | one numeric column | `normality(t, "x")` |
| How does an outcome depend on several columns? | numeric outcome | `regress(t, "y", ["a", "b"])` |
| What drives a yes or no outcome? | outcome with two values | `regress(t, "y", ["a", "b"], kind="logistic")` |

## What a p value says

A p value is the probability of seeing data at least as extreme as these if there were in
fact no difference or no relationship. A small p value means the data would be surprising
under that assumption, which is evidence against it; it is not the probability that the
assumption is true, and it says nothing about how large or how important the effect is: read
the effect size and the confidence interval for that. A large p value means the data are
consistent with no effect, not that there is none: a small sample may simply be unable to
detect it. The 0.05 cut off is a convention, not a law of nature, and testing many questions
at once produces some small p values by chance, which is why pairwise comparisons are
adjusted. The `conclusion` sentences are worded to keep these limits.

## Regression

### regress

```python
from kerteriz import regress

x = ["crew_size", "experience_years", "temperature_c", "shift"]
model = regress("examples/site_productivity/data.csv", "output_m2", x)
print(model.text())
```

`regress(table, y, x, kind="linear")` fits `y` on the columns in `x` by least squares.
Numeric columns enter as they are. Any other column is encoded with one 0/1 term per level,
named like `shift[night]`, against the first level in sort order (or the category order of a
pandas categorical column), the reference; `model.encoding` lists the reference and the
levels. Rows missing `y` or any `x` are dropped and counted in `model.dropped`. A regression
needs more complete rows than coefficients.

Reading the result:

- `model.coefficients`: one row per term with `estimate`, `std_error`, `ci_low`, `ci_high`
  (95 %, `level=` changes it), `statistic` and `p_value`. A numeric term's estimate is the
  change in `y` per unit of that column with the others held fixed; a level's estimate is the
  difference from the reference level.
- `model.fit`: `r_squared` (the share of the variation in `y` the columns account for),
  `adj_r_squared`, `residual_std` (the typical miss of a prediction), `aic`, `bic` (lower is
  better when comparing models of the same `y`), `f_statistic` and `f_p_value`.
- `model.fitted`, `model.residuals`: per row used, with the table's index.
- `model.vif`: variance inflation factor per term. Above about 10 the term is nearly a
  combination of the others; its coefficient is then unstable and should not be read alone.
- `model.diagnostics`: `residual_normality` and `heteroscedasticity` (Breusch-Pagan: does the
  spread of the residuals change with the predictors?) as test results, and `influential`, the
  rows whose Cook's distance exceeds `4 / n`, with their leverage. An influential row moves the
  coefficients noticeably; check it rather than delete it.

On large tables, a linear regression is fitted by a QR factorization taken `QR_BLOCK_ROWS`
(100000) rows at a time, and the variance inflation factors, leverages, Cook's distances and
the Breusch-Pagan test are computed from its triangular factor, so no pseudo inverse of the
design and no `n` by `n` matrix is formed; the numbers equal statsmodels' default fit to
about 1e-12. A design whose columns are linearly dependent falls back to statsmodels'
pseudo inverse, as before. On one machine, a regression on 7 columns of 6.2 million rows
took 5.6 s and 2.9 GB at most, against 51 s and 4.8 GB before. A path to a file reads only
the columns the function uses, here and in every function on this page that names its
columns.

### Logistic regression

```python
from kerteriz import regress

x = ["crew_size", "experience_years", "shift"]
model = regress("examples/site_productivity/data.csv", "on_target", x, kind="logistic")
print(model.coefficients[["estimate", "odds_ratio", "p_value"]])
```

`kind="logistic"` models the probability of the second value of a `y` with exactly two values
in sort order (`1`, `True`, `"yes"`), named in `model.event`. Estimates are changes in the log
odds; `odds_ratio` is their exponential: 1.5 means the odds grow by half per unit. The fit
measures are `pseudo_r_squared` (McFadden), `log_likelihood`, `aic`, `bic` and `accuracy`, the
share of rows classified right at probability 0.5. Diagnostics hold Cook's distance; residual
normality and the variance test do not apply.

### Predicting

```python
from kerteriz import regress

model = regress("examples/site_productivity/data.csv", "output_m2", ["crew_size", "shift"])
new = [{"crew_size": 6, "shift": "day"}, {"crew_size": 10, "shift": "night"}]
print(model.predict(new))
```

`predict(new_rows, interval="prediction", level=0.95)` takes a DataFrame, one dict or a list of
dicts. For a linear model it returns `prediction` and the range `lower` to `upper` in which a
single new observation falls with probability `level`; `interval="confidence"` gives the
narrower range for the average outcome of such rows instead, `None` neither. For a logistic
model it returns the `probability` of the event and the `predicted` value at 0.5, plus a
confidence interval of the probability with `interval="confidence"`.

### A prediction as a model input

```python
from kerteriz import Model, regress, simulate

fit = regress("examples/site_productivity/data.csv", "output_m2", ["crew_size", "shift"])
daily = fit.distribution({"crew_size": 8, "shift": "evening"})
spec = {
    "name": "month",
    "inputs": {"daily": daily.to_dict(), "days": 20},
    "outputs": {"area": "daily * days"},
}
print(simulate(Model.from_dict(spec), n=10_000, seed=1).summary().loc["area", ["p10", "p90"]])
```

`distribution(new_row)` returns a kerteriz `Normal` whose mean is the prediction for that row
and whose std combines the uncertainty of the fitted mean with the residual spread: the
spread of a single new observation. Like any other distribution it can be an input of a
[model](model.md) or a [schedule](schedule.md). The prediction interval itself uses a t
distribution; with a hundred rows or more the two agree closely. (Treating each day as an
independent draw, as above, ignores that the fitted mean is shared across days, so the monthly
spread is slightly understated.)
