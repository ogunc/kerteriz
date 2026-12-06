# Prediction

kerteriz learns to predict one column of a table from the others with one call: several
methods compete under cross validation, the best is checked on data it has never seen, and
the result predicts new rows with honest uncertainty that can feed a [model](model.md). It is
a thin layer over scikit-learn with safe defaults, not a machine learning framework. The
examples use [examples/site_productivity](../examples/site_productivity), 120 synthetic days
of site work.

Prediction needs scikit-learn, an optional extra:

```text
pip install kerteriz[predict]
```

Without it, `train` raises an `ImportError` that names this command.

```python
from kerteriz import train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
print(p.text())
```

## What train does

`train(table, target, features=None, kind="auto", method="auto", test_share=0.2, folds=5,
seed=None)` takes a DataFrame or a path to a CSV or Parquet file and the name of the column
to predict. Step by step:

1. **Rows.** Rows whose target is missing are set aside, never used for training, and
   counted (`p.rows["missing_target"]`); `fill_missing` predicts them later. At least 40
   rows with a target are needed.
2. **Kind.** A numeric target with more than 10 distinct values is a regression, anything
   else (text, yes or no, a handful of codes) a classification. `kind="regression"` or
   `kind="classification"` forces it.
3. **Features.** By default every other column. A column with a single value (constant) and a
   text column whose values are all different (an identifier, such as a row code) cannot help
   and are dropped; so are, by default, a text column whose values parse as dates or times
   and a text column with more than `MAX_LEVELS` (50) distinct values. `p.dropped` lists
   them with the reason. Features named with `features=` are kept even when they are dates
   or have many levels. If nothing is left, `train` raises.
4. **Test set.** A share `test_share` of the rows (20 % by default) is put aside at random as
   the test set, stratified by class for a classification so every class is represented.
5. **Comparison.** On the remaining rows, every method is scored by `folds` fold cross
   validation: the rows are cut into `folds` parts, each method is fitted on all parts but
   one and scored on the part left out, in turn. Regressions are scored by the root mean
   squared error, classifications by the log loss; lower is better for both.
6. **Choice.** `method="auto"` takes the method with the lowest mean score. A named method,
   such as `method="forest"`, is used as given, and the comparison is still made so it can be
   judged against the others.
7. **Final fit.** The chosen method is fitted again on all rows outside the test set.
8. **Test report.** The final model and the baseline predict the test set once, and
   `p.test` holds the scores.

Preparation is part of each method's pipeline and is fitted only on the rows the method is
fitted on, so nothing about the test rows or a left out fold leaks into a fit: numeric columns
have missing values filled with the median and are scaled to mean 0 and standard deviation 1;
other columns have missing values filled with the most frequent value and are one hot encoded
(one 0 or 1 column per category, at most `ENCODED_LEVELS` (20) per column: past that the
rarest categories share one "other" column). A category not seen in training is ignored when
predicting: that row is treated as belonging to none of the known categories.

On a large table, everything above runs on a random sample: with more than `TRAIN_ROWS`
(200000) rows that have a target, `train` draws that many of them with the seed (stratified
by class for a classification), records `{"rows", "of", "seed"}` in `p.subsample` and in
`info.json`, and says so in `p.text()`. `max_rows=None` uses every row.

With more than `COMPARE_ROWS` (10000) training rows, the work of every step is bounded as
well; each bound is a named constant whose comment gives the measured reason for its size:

- the methods are compared by cross validation on a random sample of `COMPARE_ROWS` training
  rows (stratified by class), and the chosen method is then fitted to every training row;
- the neural network stops after at most `NEURAL_MAX_ITER` (200) iterations of its solver,
  and the linear algebra library runs on one thread, which made it 4.7 times faster;
- at most `CALIBRATION_ROWS` (10000) training rows are held out for the intervals;
- the permutation importance shuffles at most `IMPORTANCE_ROWS` (5000) test rows.

`p.row_counts` (also in `info.json`) holds the rows each step used: `comparison`, `final`,
`calibration`, `test` and `importance`; `p.text()` lists them when a bound applied.
`train(..., bounded=False)` lifts these bounds. The forest builds its trees on every core
(on one where the runtime has no threads, as in a browser) and predicts on one, which gives
the same numbers as one core throughout. Below the bounds nothing else changes.

On one machine, with the default settings, a table of 125000 rows and 10 feature columns
trained in 12 s (455 s with the bounds lifted before this change, 284 s with them lifted
now), and tables of 1.25 and 6.2 million rows in 13 s and 19 s. The test error was the same
with and without the bounds on the 125000 row table, where the linear method won both
comparisons. Named methods on the 200000 row sample of the larger table took longer: 85 s for
the forest and 62 s for the neural network, plus 24 s for the forest's importance.

Without a seed, one is drawn and recorded in `p.seed`. The seed fixes the test split, the
folds and the estimators, so `train(..., seed=p.seed)` gives the same predictor again.
Scores of the neural method can still differ in the third or fourth digit between machines,
because its fit depends on how the processor rounds; the chosen method is what to compare.

## Methods

Each method has fixed, modest settings; there is no tuning of them in this version.

| Method | Regression | Classification |
|---|---|---|
| `baseline` | The mean of the training targets. | The class frequencies; predicts the most frequent class. |
| `linear` | Ridge regression, penalty `alpha=1`. | Logistic regression, `C=1`, up to 1000 iterations. |
| `forest` | Random forest of 100 trees, at least 3 rows per leaf. | Same, classification trees. |
| `boosting` | Histogram gradient boosting: 100 trees, learning rate 0.1, at most 15 leaves of at least 10 rows, L2 penalty 1, no early stopping. | Same, log loss. |
| `neural` | A multilayer perceptron with one hidden layer of 32 units, penalty `alpha=1`, fitted by L-BFGS for up to 2000 iterations, on a target scaled to mean 0 and standard deviation 1. | Same, softmax output. |

The forest, boosting and neural methods use the seed. Warnings raised while fitting, such as
a fit that stopped at its iteration limit, appear in the `note` column of the comparison.

## Why a baseline, and why a separate test set

The baseline ignores the features: it always predicts the average, or the class
frequencies. Any method worth using must beat it clearly; the gap between a method and the
baseline is how much the features actually tell about the target. When the chosen method
beats the baseline on the test set by less than 5 % (root mean squared error, or log loss),
or is the baseline itself, the summary says so with a caution.

The cross validation scores choose the method, and a choice made on scores is slightly
flattering to the winner: of five methods, the one that looks best was probably also a bit
lucky on those folds. The test set was set aside before any of this and is used once, at the
end, so its scores are an honest estimate of how the predictor does on new rows.

## Reading the comparison and the test report

```python
from kerteriz import train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
print(p.comparison.round(3))
print({k: round(v, 3) for k, v in p.test.items()})
```

`p.comparison` has one row per method, best first:

| Column | Meaning |
|---|---|
| `cv_mean` | Mean cross validation score: root mean squared error (`p.metric == "rmse"`) or log loss (`"log_loss"`). |
| `cv_std` | Its standard deviation over the folds. Methods whose means differ by less than this are close to a tie. |
| `fit_seconds` | Mean fit time per fold. |
| `chosen` | True for the method used, `p.chosen`. |
| `note` | Warnings raised while fitting. |

`p.test` is a dictionary. For a regression: `n` (test rows), `mae` (mean absolute error,
in the units of the target), `rmse` (root mean squared error; weighs large misses more),
`r_squared` (share of the variation in the test targets explained, 1 is perfect, 0 no better
than the training mean) and the same three for the baseline as `baseline_mae`,
`baseline_rmse` and `baseline_r_squared`.

For a classification: `n`, `accuracy` (share of test rows classified right),
`balanced_accuracy` (the mean of the accuracy within each class, which a predictor cannot
inflate by always naming the large class), `log_loss` (how much probability went to the
right class; it punishes confident mistakes), `auc` for two classes (area under the ROC
curve: the chance that a random row of the second class gets a higher probability than a
random row of the first; 0.5 is guessing), `confusion` (a DataFrame counting actual classes
as rows against predicted classes as columns), `baseline_accuracy` and `baseline_log_loss`.

`p.rows` holds the row labels of the table by role: `"training"`, `"test"`, `"calibration"`
(see below) and `"missing_target"`. `p.text()` prints a short summary.

## Importance

```python
from kerteriz import train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
print(p.importance().round(2))
```

`importance(repeats=10)` shuffles one feature at a time in the test set, so its link to the
target is broken, and measures how much the test score worsens. `importance` is the mean
increase in error over the repeats, in the units of the score (root mean squared error, or
log loss), and `std` its spread; the table is sorted largest first. A value near zero, or
below zero, means the predictor does not need that feature: either it carries no signal, or
another feature carries the same. Two strongly related features share their importance, so
each can look smaller than the information they hold together. Importance describes the
predictor, not cause and effect.

## Predictions and intervals

```python
import pandas as pd

from kerteriz import train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
rows = pd.DataFrame(
    {
        "crew_size": [6, 10],
        "experience_years": [5, 15],
        "temperature_c": [10, None],
        "shift": ["day", "night"],
    }
)
print(p.predict(rows, level=0.9).round(1))
```

`predict(rows, level=0.9)` takes a DataFrame, one dict or a list of dicts. Extra columns are
ignored, missing feature values are filled as in training and unseen categories are ignored.

A regression returns `prediction`, `lower` and `upper`. The interval is a split conformal
interval. When the method is chosen, a quarter of the training rows (`p.rows["calibration"]`)
is held out, the method is fitted on the other three quarters and predicts the held out
rows; their errors, the calibration residuals, measure how far off the method is on rows it
did not see. The half width of the interval is the `ceil((n + 1) * level)`-th smallest
absolute residual of the `n` calibration rows, and the same width is used around every
prediction of the final model, which is fitted on all training rows.

The level means this: over many new rows like the training rows, a share `level` of the true
values falls inside their intervals. It holds on average over rows, not for each row: the
interval has the same width everywhere, so it is too wide where the target varies little and
too narrow where it varies a lot. It makes no assumption about the shape of the errors. It
does assume new rows come from the same process as the training rows; rows unlike any seen in
training are not covered by the promise. With few calibration rows the coverage of one
predictor varies around the level (with 24 rows, by several percentage points), and when
there are too few residuals for the level asked (fewer than about `1 / (1 - level)`), the
interval is unbounded and a warning says so.

A classification returns `predicted`, the most probable class, and one column
`probability_<class>` per class; the probabilities sum to 1.

`fill_missing(table, level=0.9)` returns the rows of `table` whose target is missing, with
the target filled by the prediction and the other prediction columns added.

## Using a prediction inside a model

`distribution(row)` turns the prediction for one row into a kerteriz distribution. For a
regression it is an `Empirical` of the prediction plus each calibration residual, so its
spread is the error the method made on unseen rows. For a classification with two classes it
is a `Bernoulli` whose `p` is the predicted probability of the second class in sort order,
`p.positive` (for `no` and `yes`, the probability of `yes`).

```python
from kerteriz import Model, simulate, train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
day = {"crew_size": 9, "experience_years": 12, "temperature_c": 18, "shift": "evening"}
spec = {
    "name": "evening_shift",
    "inputs": {
        "output": p.distribution(day).to_dict(),
        "rate": {"type": "uniform", "low": 40, "high": 50},
    },
    "outputs": {"revenue": "output * rate"},
}
result = simulate(Model.from_dict(spec), n=10_000, seed=1)
print(result.summary().loc["revenue", ["mean", "p10", "p90"]].round(0))
```

Two distributions from the same predictor used as separate inputs are sampled independently
by the model, although their errors come from the same residuals.

## Saving and loading

```python
import tempfile

from kerteriz import Predictor, train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
folder = p.save(tempfile.mkdtemp())
same = Predictor.load(folder)
print(same.chosen, same.seed)
```

`save(folder)` writes `predictor.joblib` (the whole predictor) and `info.json` (the kerteriz
and scikit-learn versions, target, kind, features, chosen method, seed, cross validation and
test scores) into `folder`, creating it if needed. `Predictor.load(folder)` reads it back and
warns when the installed scikit-learn version differs from the one that saved it; predictions
may then differ or fail, so train again with the installed version.

**Warning: loading a saved predictor can execute code.** The file is a Python pickle, and
loading a pickle runs whatever instructions it contains. Only load predictors you saved
yourself or that come from a source you trust, exactly as you would only run a script you
trust. `info.json` can be read safely without loading anything.

## Limits

- **No tuning.** Each method runs with the fixed settings above. A tuned method can do
  better, but tuning on small data overfits the choice easily; that is left out on purpose.
- **Plain table columns only.** Numbers and categories. Free text, images, dates and times
  are not handled as such: a date stored as text is dropped by default (and treated as
  categories when named), and long text is dropped as an identifier or as having too many
  levels. Turn them into numbers first (for example the month, or the day of the week).
- **Small to medium data.** Every method is fitted once per fold and the chosen one twice
  more, which takes seconds for a few thousand rows; there is no early stopping. Beyond
  `COMPARE_ROWS` training rows the steps are bounded and beyond `TRAIN_ROWS` rows the table is
  sampled, see above.
- **One target, rows independent.** Rows are split at random, so data ordered in time,
  where the future must be predicted from the past, need [forecasting](forecasting.md)
  instead; random splits there give scores that are too optimistic. Rows that come in
  groups (several rows per site, say) have the same issue when new groups are to be predicted.
- **Equal width intervals.** The regression interval has the same width for every row.
