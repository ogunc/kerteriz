# Simulation and results

`simulate` runs a model in one call: it samples the uncertain inputs, evaluates every output and
returns a `Result` that can summarize itself, answer probability questions, report convergence,
and be saved and reloaded.

## Running a model

```python
from kerteriz import Model, simulate

model = Model.from_yaml("examples/project_cost/model.yaml")
result = simulate(model, n=10_000, method="lhs", seed=42)
```

| Argument | Default | Meaning |
|---|---|---|
| `n` | `10000` | Number of samples. |
| `method` | `"lhs"` | `"lhs"` (Latin hypercube) or `"mc"` (plain Monte Carlo), see [distributions.md](distributions.md#sampling). |
| `seed` | `None` | Non-negative integer. `None` draws a random seed. |

The seed actually used is always recorded in `result.info["seed"]` (also `result.seed`), so a
run without a seed can still be repeated. The same model, `n`, `method` and `seed` give
identical samples.

`result.samples` is a pandas DataFrame with one row per sample and one column per sampled input
and per output, inputs first, in model order. Constants are not columns; they are listed in
`result.info["constants"]`. Comparison outputs such as `over_budget: total > 200` are boolean
columns.

`result.info` holds the run information as plain JSON friendly values:

| Key | Content |
|---|---|
| `model` | Model name. |
| `n`, `method`, `seed` | The run settings. |
| `kerteriz_version` | Version of kerteriz that made the run. |
| `timestamp` | UTC time of the run, ISO 8601. |
| `inputs`, `outputs` | Names of the sampled inputs and of the outputs. |
| `constants` | The constant inputs and their values. |
| `decisions` | The decision values used, only for a model with decisions (see [optimization.md](optimization.md)). |
| `fits` | For every fit input: the chosen `family`, its `parameters`, the `criterion` and the number of values (`n_values`). |
| `correlation` | `None`, or the dependence method, `df`, the correlated names, the `requested` and the `used` matrix and whether it was `adjusted`; see [correlation.md](correlation.md). |

`result.values(name)` returns one column as a NumPy array.

## The summary table

```python
print(result.summary())
```

`summary(percentiles=(5, 10, 25, 50, 75, 90, 95))` returns a DataFrame with one row per variable
and these columns:

| Column | Meaning |
|---|---|
| `mean` | Mean. |
| `std` | Sample standard deviation (`ddof=1`). |
| `min`, `max` | Smallest and largest sample. |
| `skewness` | Bias corrected sample skewness. |
| `kurtosis` | Bias corrected excess kurtosis (0 for a normal distribution). |
| `sem` | Standard error of the mean, `std / sqrt(n)`. |
| `p5`, `p10`, ... | The requested percentiles; `2.5` becomes `p2.5`. |

Boolean outputs count as 0 and 1, so the mean of `over_budget` is the probability of going over
budget. Skewness and kurtosis are `NaN` for a column with a single value.

One variable at a time:

```python
result.percentile("total", 90)  # P90, q from 0 to 100; a list of q gives an array
result.value_at("total", 0.9)  # the same value, from a probability (0 to 1)
result.confidence_interval("total")  # (low, high) of the mean at 95 %, t distribution
result.histogram("total", bins=50)  # (edges, counts): 51 edges, 50 counts
result.cdf("total")  # (values, probabilities): sorted values, i / n
```

`value_at(name, p)` is the value `x` with `P(X <= x) = p`. Percentiles use NumPy's default
linear interpolation. `histogram` and `cdf` return data only; plotting is left to the caller.

## Probability questions

```python
result.probability("total > 200")
result.probability("total > 200 and delay > 5")
result.probability("40 < material < 60 or not over_budget")
```

`probability(condition)` returns the fraction of samples for which the condition is true. The
condition uses the same safe expression language as model outputs (see
[model.md](model.md#output-formulas)): it is parsed with Python's `ast` module and never passed
to `eval`. Inputs, outputs and constants can be named. A condition that does not give true/false
values (such as `"total"`), an unknown name or any syntax outside the whitelist raises
`ValueError`.

## Convergence

```python
result.convergence("total")  # running mean
result.convergence("total", statistic="p90")  # running P90
result.is_converged("total", tolerance=0.01)
```

`convergence(name, statistic="mean", steps=20)` computes the statistic over the first `k`
samples for `steps` evenly spaced values of `k` up to `n`, and returns a DataFrame with columns
`n` and `value`. `statistic` is `"mean"`, `"std"` or a percentile such as `"p90"` or `"p2.5"`.

`is_converged(name, statistic="mean", tolerance=0.01)` is true when, over the last quarter of
the run, the running statistic stays within `tolerance` of its final value, relative to that
final value (absolute when the final value is 0). If it is false, run more samples.

Samples are in random order for both methods, so the first `k` samples are a fair smaller run.

## Saving, loading and rerunning

```python
from kerteriz import Result

result.save("runs/project_cost")
loaded = Result.load("runs/project_cost")
loaded.summary()  # every statistic works on a loaded result
again = loaded.rerun()  # same model, n, method and seed: identical samples
```

`save(folder)` creates the folder if needed and writes:

| File | Content |
|---|---|
| `samples.parquet` | `result.samples`. |
| `run.json` | `run` (the run info), `summary` (the summary table, `NaN` written as `null`), `model_file`, `model_note` and `data_files`. |
| `model.yaml` | The model. |
| `data/<source>.<ext>` | A copy of each data file the model reads. |

### Data paths

Data paths in a model file are relative to that file, so a model written to a new folder would
no longer find its data. `save` therefore copies every data file into the result folder as
`data/<source name><extension>` (for example `data/history.csv`) and writes `model.yaml` with
the paths rewritten to those copies. The saved folder is self contained: it can be moved or
shared, and it reruns even if the original data files change or disappear. `run.json` records
for each data source the original path, the saved path and a SHA-256 hash of the copy;
`rerun()` checks the hashes first and refuses to run if a copied file was changed.

### Python callable outputs

A model with Python callable outputs (see [model.md](model.md#python-callable-outputs)) cannot be
written as YAML. `save` then skips `model.yaml` and the data copies, sets `model_file` to `null`
and explains why in `model_note`. Such a result loads with `model = None`: all statistics work,
but `rerun()` raises `ValueError`. The in-memory result before saving can still be rerun.

## Python API

- `simulate(model, n=10000, method="lhs", seed=None) -> Result`
- `Result.samples`, `Result.info`, `Result.model`, and the shortcuts `n`, `method`, `seed`,
  `input_names`, `output_names`, `names`
- `Result.correlation(kind="spearman", names=None)`: achieved correlation matrix
- `Result.values(name)`, `summary(percentiles)`, `percentile(name, q)`,
  `value_at(name, probability)`, `probability(condition)`,
  `confidence_interval(name, level=0.95)`, `histogram(name, bins=50)`, `cdf(name)`,
  `convergence(name, statistic="mean", steps=20)`,
  `is_converged(name, statistic="mean", tolerance=0.01)`
- `Result.sensitivity(output)`, `Result.tornado(output, statistic="mean", low=10, high=90)`:
  which inputs drive an output, see [sensitivity.md](sensitivity.md)
- `Result.save(folder)`, `Result.load(folder)`, `Result.rerun()`

The same statistics work on plain arrays through `kerteriz.statistics`.
