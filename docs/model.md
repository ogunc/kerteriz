# Model files

A model is a plain text file that a person or an AI agent can read, diff and write. It names
its data sources, its inputs (constants or distributions) and its outputs (formulas). The
machine readable JSON Schema of the format is in [model.schema.json](model.schema.json).

```yaml
name: project_cost
description: Total cost of a small project
data:
  history:
    path: data/history.csv        # relative to the model file; csv or parquet
inputs:
  labour:   {type: pert, low: 80, mode: 100, high: 150}
  material: {type: normal, mean: 50, std: 5}
  delay:    {type: fit, data: history, column: delay_days}   # best fitting family
  rate:     12.5                   # a plain number is a constant
correlations:                      # Spearman rank correlations; pairs not listed are 0
  method: iman_conover
  pairs:
    - {between: [labour, material], value: 0.5}
outputs:
  total: labour + material + delay * rate
  over_budget: total > 200
```

This model ships in [examples/project_cost](../examples/project_cost).

## Sections

| Key | Required | Content |
|---|---|---|
| `name` | yes | Model name. |
| `description` | no | Free text. |
| `data` | no | Named data sources, each `{path: ...}`. |
| `inputs` | no | Name to a plain number (constant) or a distribution dict. |
| `correlations` | no | Rank correlations between distribution inputs, see [correlation.md](correlation.md). |
| `decisions` | no | Decision variables an optimizer may set, used in formulas like inputs, see [optimization.md](optimization.md). |
| `outputs` | no | Name to a formula over inputs, decisions and other outputs. |
| `optimize` | no | The objective, constraints and, under uncertainty, simulation settings of an optimization, see [optimization.md](optimization.md). |

Unknown keys are rejected at every level, so a typo fails loudly instead of being ignored.

## Inputs

- A plain number is a constant.
- A dict is a distribution in the dict form described in [distributions.md](distributions.md),
  for example `{type: triangular, low: 1, mode: 3, high: 8}`. Continuous distributions also
  accept `lower` and `upper` truncation bounds.
- `{type: empirical, data: <source>, column: <column>}` uses the observed values of a data
  column. Each value is equally likely and samples are always observed values. Inline data works
  too: `{type: empirical, values: [1, 2, 2, 5]}`.
- `{type: fit, data: <source>, column: <column>}` fits candidate distribution families to a data
  column when the model is loaded and uses the best one. Optional `candidates: [normal, gamma]`
  limits the families and `criterion: aic | bic | ks` picks the ranking (default `aic`). The
  model file keeps the fit specification, not the fitted parameters. See
  [fitting.md](fitting.md).

## Data sources

```yaml
data:
  history:
    path: data/history.csv
  costs:
    path: data/costs.parquet
```

The reader is chosen by file extension: `.csv`, or `.parquet` / `.pq`. Relative paths resolve
against the folder of the model file (or `base_dir` for `Model.from_dict`). A missing file, an
unknown extension, a missing column, a non numeric column or a missing value in a used column
raises an error naming the path and column. Each file is read once, and only the columns that
the inputs use. `kerteriz.load_table(path)` reads a file into a pandas DataFrame directly;
`load_table(path, ["a", "b"])` reads only those columns, a fraction of the time and memory of
the whole table when it is wide.

## Correlations

```yaml
correlations:
  method: iman_conover          # or gaussian_copula, t_copula
  df: 5                         # t_copula only
  adjust: false                 # true: replace an invalid matrix by the nearest valid one
  pairs:
    - {between: [labour, material], value: 0.6}
    - {between: [labour, delay], value: 0.3}
```

Values are Spearman rank correlations in [-1, 1]; pairs not listed are 0. Only distribution
inputs can be correlated, not constants. Each pair appears once and never pairs an input with
itself. A set of pairs that contradict each other is rejected unless `adjust` is true. The
methods and options are described in [correlation.md](correlation.md).

## Output formulas

Formulas are parsed with Python's `ast` module and evaluated over NumPy arrays, one value per
sample. Nothing is passed to `eval` or `exec`. Outputs may use inputs and other outputs, in any
order; they are evaluated in dependency order.

| Kind | Allowed |
|---|---|
| Values | numbers, input and output names |
| Arithmetic | `+ - * / ** %`, unary minus |
| Comparison | `< <= > >= == !=`, chains such as `0 < x < 1` |
| Logic (elementwise) | `and`, `or`, `not` |
| Grouping | parentheses |
| Functions | `abs`, `min`, `max`, `sqrt`, `exp`, `log`, `log10`, `floor`, `ceil`, `round(x, digits=0)`, `where(cond, a, b)`, `clip(x, low, high)` |

`min` and `max` take two or more arguments and work elementwise across them, so `max(cost, 0)`
floors every sample at zero. Comparisons give true/false arrays; in arithmetic they count as 1
and 0, so `where(late, penalty, 0)` and `late * penalty` agree. Division by zero gives `inf` or
`nan` rather than an error.

Anything else is rejected with a message naming the offending part: attribute access
(`x.real`), subscripts (`x[0]`), lambdas, strings, `if`/`else` (use `where`), `//`, bitwise
operators, keyword arguments and unknown functions.

`kerteriz.names_in("total * rate")` returns the names a formula depends on.

## Validation

Loading a model checks, with a message naming the culprit:

- names are valid Python identifiers, not keywords and not function names
- names are unique across inputs, decisions and outputs (duplicate YAML keys are rejected too)
- every name used in a formula exists
- outputs do not refer to each other in a circle
- empirical and fit inputs refer to a defined data source and an existing numeric column
- fit inputs name known candidate families and a known criterion, and at least one family fits
- every distribution dict is accepted by `kerteriz.from_dict`
- correlation pairs name distribution inputs, are not repeated and form a valid matrix
- decisions and the `optimize` section are valid, as listed in
  [optimization.md](optimization.md#validation)

All errors are raised as `kerteriz.ModelError`, a subclass of `ValueError`.

## Python API

```python
from kerteriz import Model, sample

model = Model.from_yaml("examples/project_cost/model.yaml")
draws = sample(model.distributions(), 10_000, method="lhs", seed=1)
results = model.evaluate(draws)  # dict of output name to array
```

- `Model.from_yaml(path)`, `Model.from_dict(d, base_dir=None)` load and validate.
- `Model.to_dict()`, `Model.to_yaml(path=None)` write the model back; the content round trips.
  Comments and inline layout of a hand written file are not kept, and data paths are written
  unchanged, so write the file to the same folder or adjust the paths.
- `Model.distributions()` returns the uncertain inputs, ready for `sample`.
- `Model.constants()` returns the constant inputs.
- `Model.fits()` returns the `kerteriz.FitResult` of every fit input, by name.
- `Model.correlation()` returns the `kerteriz.Correlation` for `sample(..., correlation=...)`,
  or `None`.
- `Model.evaluate(samples, decisions=None)` takes one array per distribution input, adds the
  constants and the current decision values and returns every output. `decisions` overrides
  decision values for one call.
- `Model.decisions()`, `Model.with_decisions(values)` and `Model.constraints()` give and set
  the decision values, see [optimization.md](optimization.md).
- `Model.json_schema()` returns the JSON Schema of the file format.

### Python callable outputs

For black box calculations, add an output computed by a Python function:

```python
def margin(total, rate):
    return 400 - total - rate


model.add_output("margin", margin)
```

The function's parameter names say which inputs and outputs it receives, as keyword arrays; a
function with `**kwargs` also receives every input. It must return one value per sample (or a
scalar). Callable outputs live only in Python: `to_yaml` raises `ModelError` for a model that
has them, and `to_dict` leaves them out.
