# Sensitivity analysis

Sensitivity analysis answers "which inputs drive this output". kerteriz offers two families of
methods:

- **From a simulation result**, at no extra cost: `result.sensitivity(output)` and
  `result.tornado(output)` read the samples `simulate` already drew. They work with correlated
  inputs.
- **On designed points**, by evaluating the model again: `tornado(model, output)` and
  `spider(model, output)` move one input at a time; `sobol(model, output)` estimates variance
  based indices from a Saltelli design and needs independent inputs.

All of them accept expression outputs and Python callable outputs, and treat boolean outputs
such as `over_budget` as 0 and 1.

## Rank correlation and regression

```python
from kerteriz import Model, simulate

result = simulate(Model.from_yaml("examples/project_cost/model.yaml"), n=10_000, seed=42)
drivers = result.sensitivity("total")
print(drivers)
print(drivers.attrs["r_squared"], drivers.attrs["r_squared_rank"])
```

```text
      input  spearman    src   srrc  contribution  signed_contribution  note
0     delay     0.832  0.911  0.839         0.790                0.790  None
1    labour     0.473  0.339  0.404         0.183                0.183  None
2  material     0.345  0.134  0.156         0.027                0.027  None
```

One row per sampled input, most important first:

| Column | Meaning |
|---|---|
| `spearman` | Spearman rank correlation of the input with the output. |
| `src` | Standardized regression coefficient: the coefficient of the input in a multiple linear regression of the standardized output on all standardized inputs. |
| `srrc` | Standardized rank regression coefficient: the same regression on ranks. |
| `contribution` | `srrc**2` normalized to sum to 1: the input's share of the explained rank variance. Rows are sorted by it. |
| `signed_contribution` | `contribution` with the sign of `srrc`: negative for inputs that lower the output. |
| `note` | Why a row is empty, else `None`. |

`drivers.attrs["r_squared"]` and `drivers.attrs["r_squared_rank"]` are the R squared of the
two regressions. They say how much of the output the regressions explain, and so how far to
trust the coefficients:

- `r_squared` near 1: the output is close to linear in the inputs (the example total is exactly
  linear, `r_squared = 1.0`), and `src` measures each input's effect well.
- `r_squared_rank` well above `r_squared`: the output is monotonic but not linear in its inputs
  (for example `exp(a)`); read `srrc` and `contribution`.
- Both low: the output depends on the inputs in a non monotonic way or through interactions.
  The coefficients then miss part of the story; use `sobol` if the inputs are independent.

Spearman correlations count each input on its own, so with correlated inputs an input can
show a high `spearman` only because it moves with a driver. The regression coefficients are
partial effects that hold the other inputs fixed, which separates the two: in the example,
`material` has a rank correlation of 0.35 with `total` mostly through its 0.5 correlation with
`labour`, and its `srrc` is only 0.16.

An input with zero variance in the samples (a discrete input with a single value, say) is
listed last with `NaN` and the note `zero variance in the samples`. An output with zero
variance raises `ValueError`.

## Tornado from a result

```python
result.tornado("total")  # mean of total
result.tornado("total", statistic="p90", low=10, high=90)
```

For each input, `low_value` is the output `statistic` over the samples where that input is at
or below its `low` percentile, and `high_value` the same over the samples where it is at or
above its `high` percentile. `base` is the statistic over all samples and
`swing = high_value - low_value`. Rows are sorted by the absolute swing; the columns are
`input`, `low_value`, `high_value`, `base`, `swing` and `note`. `statistic` is `"mean"`,
`"std"` or a percentile such as `"p90"`. "At or below" keeps the selection non empty for
discrete inputs whose low percentile is their smallest value.

**What the swing means here:** how much the output changes, on average, between runs where the
input happened to be low and runs where it happened to be high, with every other input doing
whatever it did in those runs. Correlated inputs move along, so the swing includes their
effect: in the example, material's swing (40) is much larger than in the one at a time tornado
(13), because high material samples also carry high labour.

## One at a time tornado and spider

```python
from kerteriz import Model, spider, tornado

model = Model.from_yaml("examples/project_cost/model.yaml")
tornado(model, "total")  # p10 and p90, others at p50
tornado(model, "total", low=5, high=95, base=50)
tornado(model, "total", values={"delay": (0, 5)})  # explicit low and high for one input
spider(model, "total", percentiles=(5, 25, 50, 75, 95))
```

`tornado(model, output, low=10, high=90, base=50, values=None)` sets every uncertain input to
its `base` percentile, then moves one input at a time to its `low` and its `high` percentile
and evaluates the model. It returns the columns of `result.tornado` plus the input values used:
`input_low`, `input_base` and `input_high`. `values` gives explicit values for some inputs
instead of percentiles, as `(low, high)` or `(low, base, high)`. Discrete inputs use their own
percentiles; constants keep their values. The model is evaluated `1 + 2k` times for `k` inputs.

`spider(model, output, percentiles=(5, 25, 50, 75, 95), base=50)` runs each input alone through
the percentiles with the others at base, and returns a long DataFrame with columns `input`,
`percentile`, `input_value` and `output_value`, ready to plot as one line per input.

**What the swing means here:** how much the output changes when this input alone goes from its
low to its high value while everything else stays at its base value. It is a deterministic
what-if. It ignores correlations and interactions, since the other inputs never move, and it
says nothing about how likely the change is beyond the chosen percentiles.

## Sobol indices

```python
from kerteriz import Model, sobol

spec = model.to_dict()
del spec["correlations"]  # Sobol indices need independent inputs, see below
independent = Model.from_dict(spec, base_dir="examples/project_cost")
s = sobol(independent, "total", n=1024, seed=1)
print(s.table)
s.n, s.evaluations, s.seed  # 1024, 5120, 1
```

```text
      input  first  first_conf  total  total_conf
0     delay  0.864       0.113  0.861       0.056
1    labour  0.122       0.031  0.120       0.017
2  material  0.019       0.010  0.019       0.003
```

SALib is an optional dependency. Install it with `pip install kerteriz[sobol]`; without it,
`sobol` raises `ImportError` naming that command. Everything else in this page works without it.

`sobol(model, output, n=1024, seed=None, second_order=False, conf_level=0.95,
num_resamples=100)` builds a Saltelli design with SALib in the unit hypercube, maps each column
through the input's `ppf`, evaluates the model at every point and estimates the indices with
SALib:

- `first`: first order index, the share of the output variance explained by the input alone.
- `total`: total index, the share of the output variance in which the input plays any part,
  alone or through interactions. `total - first` measures the interactions; an input with a
  total index near 0 can be fixed at any value without changing the output variance.
- The example total is additive, so `first` and `total` agree up to noise and the totals sum
  to about 1. With interactions the totals sum to more than 1.
- `first_conf`, `total_conf`: half widths of the bootstrap confidence intervals at
  `conf_level`. Small negative estimates of indices near 0 are sampling noise.
- With `second_order=True`, `s.pairs` lists the second order index of every pair of inputs.

`n` is the base sample size and must be a power of 2. The model is evaluated `n * (k + 2)`
times for `k` inputs, `n * (2k + 2)` times with `second_order`. `seed` fixes the scrambled
design and the bootstrap; without a seed one is drawn, and `s.seed` records it. If the
confidence intervals are wide compared with the indices, double `n`.

### Independence assumption

Sobol indices split the output variance into parts that belong to single inputs and their
interactions. That split only exists when the inputs are independent: with correlated inputs,
part of the variance belongs to two inputs at once. `sobol` therefore raises `ValueError` for a
model with a `correlations` section, and points to `result.sensitivity`, which works with
correlated samples. To see the variance split of a correlated model under independence, remove
its correlations first and read the result as a what-if.

## Which method to use

| Question | Method |
|---|---|
| Which inputs matter, in a model just simulated? | `result.sensitivity`: free, works with correlations; check the R squared. |
| How much does the output move with each input, in the units of the output? | `result.tornado` for the realistic, correlated picture; `tornado(model, ...)` for a clean what-if. |
| How does the output respond along each input's range? | `spider`. |
| How much of the variance does each input explain, interactions included? | `sobol`, for independent inputs. |
| A non monotonic model, or interactions? | `sobol`; the regression measures miss them. |

The two tornado variants answer different questions. The result tornado shows what happens
together with an input in the simulated world, correlations included; the one at a time tornado
shows what the input does by itself. When they disagree a lot, a correlation or an interaction
is at work.
