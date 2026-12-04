# Optimization

A model can contain decision variables: quantities you control, such as how many units to make
or which supplier to buy from. `optimize` searches for the decision values that give the best
objective while meeting the constraints.

There are two modes, chosen by the model:

- **Deterministic**: the objective is an output and no constraint uses a statistic. The
  uncertain inputs are held at their means, so every candidate is evaluated once.
- **Under uncertainty**: the objective is a statistic of an output (its mean, standard
  deviation or a percentile) or a probability, or a constraint limits a statistic or a
  probability. Every candidate is then simulated, see
  [Optimization under uncertainty](#optimization-under-uncertainty).

## The model file

Two sections are added to the [model format](model.md):

```yaml
decisions:
  units_a:  {type: integer, low: 0, high: 200, value: 50}
  units_b:  {type: continuous, low: 0, high: 150}
  supplier: {type: choice, options: [1, 2, 3]}
optimize:
  objective: {output: profit, goal: maximize}
  constraints:
    - machine_hours <= 400
    - units_a + units_b >= 60
```

Decision names are used in output formulas exactly like inputs, for example
`cost: units_a * unit_cost + where(supplier == 2, 300, 0)`. The full example is
[examples/production_mix/model.yaml](../examples/production_mix/model.yaml): three products
with integer quantities, a supplier choice that changes the unit cost, uncertain prices and
demand, and limits on machine and labour hours.

### Decision types

| Type | Keys | Values |
|---|---|---|
| `integer` | `low`, `high`, `value` (optional) | Whole numbers from `low` to `high`, both included. |
| `continuous` | `low`, `high`, `value` (optional) | Any number from `low` to `high`. |
| `choice` | `options`, `value` (optional) | One of the listed numbers, such as a supplier code or a machine size. |

`value` is the current setting. When it is missing, a decision takes the midpoint of its range
(rounded to the nearest whole number for `integer`) or its first option. Whenever the model is
evaluated or simulated, every decision acts as a constant with its current value, so a model
with decisions works everywhere a model without them does.

### Objective and constraints

`objective` names an output and a `goal`, `maximize` or `minimize`. To optimize under
uncertainty it also takes a `statistic`, or a `probability` in place of the output; see
[Statistics in objectives and constraints](#statistics-in-objectives-and-constraints).

Each constraint is one comparison with `<=`, `>=` or `==` between two formulas in the
[formula language](model.md#output-formulas), over inputs, decisions and outputs:
`machine_hours <= 400`, `units_a + units_b >= 60`, `2 * units_a == units_b`. Strict
comparisons (`<`, `>`), `!=` and chains such as `0 <= x <= 5` are rejected; write a chain as
two constraints, and bounds on a single decision belong in its `low` and `high`.

### Validation

Loading a model also checks, with a message naming the culprit:

- names are unique across inputs, decisions and outputs
- `low < high`; for `integer` decisions `low`, `high` and `value` are whole numbers
- `value` lies within the range or is one of the options
- `options` is not empty, holds only numbers and repeats none
- the objective output exists and the goal is `maximize` or `minimize`
- each constraint is a single `<=`, `>=` or `==` comparison over known names
- a model with an `optimize` section has at least one decision
- the objective has an output or a probability, not both, and a probability has no
  statistic; the statistic is `mean`, `std` or a percentile from `p0` to `p100`
- a probability is a condition (a comparison, `and`, `or`, `not`, a name or `where`)
- statistic functions are used only in constraints, take one argument, are not nested and
  stand at the top of a constraint side or are combined with numbers and decisions by
  arithmetic; `prob` takes a condition
- under uncertainty, an uncertain input, or an output that depends on one, is used only
  inside a statistic (the message says to wrap it)
- a `simulation` section is given only when a statistic is used

## Running the optimizer

```python
from kerteriz import Model, optimize

model = Model.from_yaml("examples/production_mix/model.yaml")
result = optimize(model, seed=42)
print(result.decisions)
print(result.objective, result.feasible)
print(result.constraints)
```

```text
{'units_a': 120, 'units_b': 71, 'units_c': 26, 'supplier': 3}
6398.933333333332 True
             expression   left  right  satisfied  slack
0  machine_hours <= 400  400.0  400.0       True    0.0
1   labour_hours <= 300  278.5  300.0       True   21.5
```

`optimize(model, method="evolution", seed=None, max_evaluations=20000, tolerance=1e-6)` takes
the decisions, objective and constraints from the model. Keyword arguments override the model's
settings for one run:

```python
optimize(model, objective="machine_hours", goal="minimize", constraints=["profit >= 5000"])
```

`constraints=[]` drops the model's constraints. A model without an `optimize` section needs
`objective` and `goal`.

| Argument | Default | Meaning |
|---|---|---|
| `method` | `"evolution"` | `"evolution"` or `"local"`, see below. |
| `seed` | `None` | Non-negative integer. `None` draws one; it is recorded in `result.seed`. The same model, arguments and seed give identical results. |
| `max_evaluations` | `20000` | Budget of model evaluations (distinct candidate points). |
| `tolerance` | `1e-6` | Convergence tolerance, and how far a constraint may be missed and still count as met: `tolerance * max(1, abs(left), abs(right))`. |
| `statistic` | the model's | Statistic of the objective output: `"mean"`, `"std"` or a percentile such as `"p10"`. |
| `probability` | `None` | A condition such as `"profit > 5000"` whose probability is the objective. |
| `n`, `sampling`, `simulation_seed` | the model's `simulation`, else `1000`, `"lhs"`, `seed` | Samples per candidate under uncertainty, see [below](#optimization-under-uncertainty). |
| `verify_n`, `verify_seed` | `10000`, simulation seed + 1 | The fresh sample the best decisions are verified on. |
| `chunk_size` | `1000000` | Most rows (candidates times samples) evaluated in one array call, see [Memory](#memory). |

`objective` also accepts a statistic expression such as `"std(profit)"`. Giving `objective`
replaces the model's objective together with its statistic or probability.

### Methods

**`evolution`** (default) uses differential evolution from SciPy. It works with every decision
type: integer decisions are searched as integers, a choice is searched as the integer index of
its option, and the constraints are handled as nonlinear constraints. It does not need a good
starting point and does not get stuck in the first local optimum, so it fits most models,
in particular those with integer or choice decisions, `min`, `max`, `where` or other kinks.
Each generation of candidates is evaluated in one array call when all outputs are formulas;
Python callable outputs are called once per candidate. When the model also has continuous
decisions, the best point found is then refined by the local method over the continuous
decisions, with the others fixed, which makes equality constraints hold within the tolerance.
The population holds 15 candidates per decision, and evaluations are counted per generation,
so the budget can be exceeded by at most one population.

**`local`** uses SciPy's SLSQP, a gradient based method with gradients from finite
differences. It starts from the current decision values and needs only a few evaluations, but
finds the optimum nearest to the start, so it fits smooth models whose decisions are all
continuous, or the fine tuning of a known good point. It raises `ValueError` when a decision is
integer or choice. Its budget is a hard limit. Under uncertainty a percentile or probability
objective is not smooth, see [Methods under uncertainty](#methods-under-uncertainty).

### Infeasible problems

When no candidate meets every constraint, `optimize` does not raise. It returns the point with
the least total constraint violation, `result.feasible` is `False` and `result.message` starts
with `no feasible point found`. The constraints table shows which constraints fail and by how
much.

## Reading the result

`optimize` returns an `OptimizationResult`:

| Attribute | Content |
|---|---|
| `decisions` | Best decision values by name: `int` for integer decisions, the option for choice decisions. |
| `objective` | Value of the objective there (in sample under uncertainty). `objective_label` (such as `profit` or `mean(profit)`), `objective_output`, `statistic`, `probability` and `goal` describe it. |
| `constraints` | DataFrame with one row per constraint: `expression`, `left` and `right` (the values of both sides), `satisfied` and `slack`. |
| `feasible` | Whether every constraint is met within the tolerance. |
| `evaluations` | Number of distinct candidate points evaluated. |
| `model_runs` | Model rows evaluated by the search: `evaluations` times `n` under uncertainty, `evaluations` otherwise. |
| `method`, `seed`, `message` | The method, the seed used and what happened. |
| `history` | DataFrame of the progress: `iteration`, `stage` (`evolution`, `refine` or `local`), `evaluations` so far, best feasible `objective` so far (`NaN` before the first feasible point), `feasible` and the `violation` of the best point. |
| `model` | The input model with the best decisions applied. |
| `inputs`, `note` | The mean each uncertain input was held at (empty under uncertainty), and a note on how the inputs were treated. |
| `stochastic` | Whether the problem was optimized under uncertainty; the attributes in [Reading the verification](#reading-the-verification) are `None` otherwise. |
| `runtime` | Seconds the run took. |
| `info` | All of the above as plain JSON friendly values. |

`slack` is the room left before a constraint is violated: `right - left` for `<=`,
`left - right` for `>=` and `-abs(left - right)` for `==`. It is negative for a violated
constraint and 0 for a binding one. In the example the machines are the bottleneck: the
machine hours are used up while 21.5 labour hours remain.

`result.save(folder)` writes `model.yaml` (the optimized model; its data files are copied to
`data/` as for a [simulation run](simulation.md#data-paths)) and `run.json` (`result.info`). A
model with Python callable outputs cannot be written as YAML; `model.yaml` is then skipped and
`run.json` says why.

## Simulating the optimized model

The optimum is the best plan for average prices and demand. To see how that plan performs when
they vary, simulate the optimized model: its decisions are the optimized values.

```python
from kerteriz import simulate

sim = simulate(result.model, n=10_000, seed=42)
print(sim.summary().loc[["profit", "machine_hours"], ["mean", "p5", "p95"]])
print(sim.probability("profit < 5000"))
```

```text
                      mean           p5          p95
variable
profit         5664.140567  3945.141432  7117.805982
machine_hours   400.000000   400.000000   400.000000
0.236
```

The simulated mean profit is lower than the deterministic 6398.93: units made beyond the
demand of a sample are not sold, so the plan loses more when demand is low than it gains when
demand is high. To optimize such statistics directly, see
[Optimization under uncertainty](#optimization-under-uncertainty).

Decisions can also be set by hand, for example to compare plans:

```python
plan = model.with_decisions({"units_a": 100, "supplier": 2})
print(plan.decisions())
```

`model.with_decisions(values)` returns a new model with those values, checked like the file;
`model.decisions()` returns the current values and `model.constraints()` the parsed
constraints. `model.evaluate(samples, decisions={...})` evaluates the outputs for other
decision values without building a new model, with a number or one value per row for each
decision.

## Optimization under uncertainty

The deterministic optimum is the best plan for average conditions, which is often not the best
plan on average, and says nothing about risk. Under uncertainty `optimize` judges each
candidate by simulating it: the objective is a statistic of a simulated output, and
constraints can limit statistics and probabilities.

### Statistics in objectives and constraints

```yaml
optimize:
  objective: {output: profit, goal: maximize, statistic: mean}
  constraints:
    - prob(profit < 0) <= 0.05
    - p95(machine_hours) <= 400
    - units_a + units_b >= 60
  simulation: {n: 1000, method: lhs, seed: 1}
```

The objective takes a `statistic`: `mean`, `std` (sample standard deviation) or a percentile
such as `p10` or `p2.5`. In place of an output it can be a probability, which is then
maximized or minimized:

```yaml
  objective: {probability: "profit > 5000", goal: maximize}
```

In constraints, the functions `mean(...)`, `std(...)`, `pNN(...)` (a whole number from `p0`
to `p100`) and `prob(...)` take a formula over inputs, decisions and outputs and reduce it over
the samples; `prob` takes a condition and gives the fraction of samples where it holds. A
statistic stands at the top of a constraint side or is combined with numbers and decisions by
arithmetic, as in `mean(profit) - 10 * units_a >= 0` or `p95(cost) <= 1.2 * mean(cost)`. It
cannot be nested in another statistic or used inside another function, a comparison or
`and`/`or`/`not`. A constraint over decisions and constants only, such as
`units_a + units_b >= 60`, needs no function and holds exactly, as in the deterministic mode.

The problem is under uncertainty as soon as the objective has a statistic or a probability or
one constraint uses a statistic function. Then every uncertain quantity (an input with a
distribution, or an output that depends on one) must be inside a statistic: a constraint
`profit >= 0` or an objective `profit` without a statistic is an error that says to wrap it,
for example in `mean(profit)` or `prob(profit < 0)`. A model without any statistic is
optimized exactly as before, with the inputs at their means.

`simulation` sets the samples: `n` (default 1000), `method` (`lhs`, the default, or `mc`) and
`seed` (default: the optimizer's `seed`). The arguments `n`, `sampling` and
`simulation_seed` of `optimize` override them for one run. The samples are
`sample(model.distributions(), n, method, seed, correlation=model.correlation())`, also given
by `kerteriz.optimization.search_samples(model, n, sampling, seed)`, so any value in the
result can be recomputed by hand.

### An example: how much to order

[examples/order_quantity/model.yaml](../examples/order_quantity/model.yaml) orders a quantity
before the season. Demand is normal with mean 500 and standard deviation 100; the price (mean
12), the unit cost (mean 5) and the salvage value of left over units (mean 2) are uncertain
too. The objective is the mean profit.

```python
from kerteriz import Model, optimize

model = Model.from_yaml("examples/order_quantity/model.yaml")
result = optimize(model, seed=1)
print(result.decisions)
print(result.objective_label, round(result.objective, 2), round(result.objective_out_of_sample, 2))
print(result.evaluations, result.model_runs)
```

```text
{'order_quantity': 552.4896216675015}
mean(profit) 3152.68 3151.57
322 322000
```

Holding demand at its mean would order 500 units. The best quantity is higher, near the
textbook answer: the demand percentile at the critical ratio
`(price - cost) / (price - salvage) = 0.7`, that is 552.4. A unit short loses a margin of 7
and a unit too many loses only 3, so it pays to order more than the mean demand.

### A stochastic variant of the production mix

The [production mix](../examples/production_mix/model.yaml) maximizes profit with prices and
demand at their means. The same model can maximize the mean profit and allow at most a 5 %
chance of a profit below 4000:

```python
from kerteriz import Model, optimize

model = Model.from_yaml("examples/production_mix/model.yaml")
spec = model.to_dict()
spec["optimize"] = {
    "objective": {"output": "profit", "goal": "maximize", "statistic": "mean"},
    "constraints": [
        "machine_hours <= 400",
        "labour_hours <= 300",
        "prob(profit < 4000) <= 0.05",
    ],
    "simulation": {"n": 1000, "method": "lhs", "seed": 1},
}
stochastic = Model.from_dict(spec, base_dir="examples/production_mix")
result = optimize(stochastic, seed=42)
print(result.decisions)
print(round(result.objective, 2), round(result.objective_out_of_sample, 2))
columns = ["expression", "left", "left_out_of_sample", "fails_out_of_sample"]
print(result.constraints[columns].to_string())
```

```text
{'units_a': 112, 'units_b': 68, 'units_c': 32, 'supplier': 3}
5753.81 5754.29
                    expression     left  left_out_of_sample  fails_out_of_sample
0         machine_hours <= 400  400.000            400.0000                False
1          labour_hours <= 300  278.000            278.0000                False
2  prob(profit < 4000) <= 0.05    0.033              0.0367                False
```

Machine and labour hours depend on the decisions only, so they stay deterministic
constraints. Compared with the deterministic optimum (`units_a` 120, `units_b` 71, `units_c`
26), the plan makes fewer units of products a and b, whose demand is the most uncertain, and
more of c. The deterministic plan, simulated as in
[Simulating the optimized model](#simulating-the-optimized-model), has a mean profit of
5664.14 and a 5.47 % chance of a profit below 4000, which breaks the limit; this plan has a
higher mean profit and a chance of about 3.5 %, so the limit is not even binding.

### Common random numbers

The input samples are drawn once, with the model's correlations, and every candidate is
evaluated on those same samples, so two candidates differ only because their decisions differ
and the same decisions always give the same objective. This removes the sampling noise from
the comparison of candidates and lets the search converge as in the deterministic mode.

### Verification

Because the search sees one set of samples, the best decisions are fitted to them: a
constraint can hold on those samples and fail on others, and the in sample objective is
slightly optimistic. After the search, `optimize` therefore simulates the best decisions on a
fresh, larger sample: `verify_n` samples (default 10000) with `verify_seed` (default the
simulation seed plus 1; it must differ from the simulation seed).

#### Reading the verification

| Attribute | Content |
|---|---|
| `objective`, `objective_out_of_sample` | The objective on the search samples and on the verification sample. |
| `constraints` | Besides `left`, `right`, `satisfied` and `slack` (in sample) also `left_out_of_sample`, `right_out_of_sample`, `satisfied_out_of_sample`, `slack_out_of_sample` and `fails_out_of_sample`. |
| `fails_out_of_sample` | True when a constraint holds in sample but fails on the verification sample; the message names it. |
| `simulation` | The verification run, a [`Result`](simulation.md) of the optimized model with every statistic and `probability`. |
| `n`, `sampling`, `simulation_seed` | The search samples. |
| `verify_n`, `verify_seed` | The verification sample. |
| `model_runs` | `evaluations` times `n`: model rows the search evaluated. |

All of them are also in `result.info` and in the `run.json` that `result.save(folder)` writes.

Read the two objectives side by side: a gap that is small next to the objective means the
samples were enough. A flagged constraint is usually a binding one: it holds exactly at its
limit in sample, so on other samples it is about equally likely to be slightly over or
slightly under. A tiny excess, such as 0.0503 for a limit of 0.05, is sampling noise; to be
safe, tighten the limit a little or raise `n`. A large excess means the decisions exploit the
particular samples: raise `n`.

### Choosing n

Every candidate costs `n` model rows, so the run time grows in proportion to `n`. The
statistic of a single candidate has a sampling error: about `std / sqrt(n)` for a mean, and
more for a far percentile or a small probability, which rest on few samples (a limit of 0.05
on `prob(...)` with `n = 1000` rests on about 50 samples). Common random numbers make the
comparison between candidates far more precise than that error, but the optimum itself is
still fitted to the samples.

Start with the default 1000 (Latin hypercube sampling makes it go further than plain Monte
Carlo), and compare the in sample and out of sample values. When they differ by more than you
can accept, or a tail constraint is flagged, double `n` and repeat. Probabilities of rare
events and far percentiles (`p1`, `p99`) need more samples than means.

### Methods under uncertainty

Both methods are available. `evolution` is the safe choice. `local` estimates gradients by
finite differences, which works for a mean or standard deviation of smooth outputs; a
percentile or probability objective (or constraint) is not smooth in the decisions, since it
changes in steps as samples cross a threshold, so the local method can stop early at a point
that is not optimal. Prefer `evolution` for them.

### Memory

Under uncertainty a population of candidates is evaluated against all samples in array form,
in chunks of at most `chunk_size` rows (candidates times samples; default 1,000,000, so 1000
candidates of 1000 samples). Each input, decision and output takes 8 bytes per row, so a chunk
needs about 8 MB per variable of the model at the default, plus the temporaries of the
formulas. A single candidate is never split, so the bound is `max(chunk_size, n)` rows. Models
with Python callable outputs are evaluated one candidate at a time, `n` rows per call.

### Efficient frontier

A frontier shows what each level of risk buys:

```python
from kerteriz import Model, frontier

model = Model.from_yaml("examples/order_quantity/model.yaml")
table, results = frontier(model, "std(profit)", points=5, seed=1)
print(table.round(2))
```

```text
   risk_limit    risk  objective  feasible  dominated  order_quantity
0        0.00    0.00       0.00      True      False            0.00
1      219.05  219.05    1743.88      True      False          249.44
2      438.10  438.10    2719.68      True      False          400.43
3      657.15  657.15    3050.65      True      False          478.94
4      876.20  876.20    3152.68      True      False          552.49
```

`frontier(model, risk, points=10, **optimize_options)` first finds the risk minimizing
solution and the objective optimizing solution; the risk measure at the two gives its range.
It then solves the main problem with the extra constraint `risk <= limit` at `points` evenly
spaced limits over that range. Each point starts from the previous point's decisions, so every
point starts from a feasible solution; all runs use the same seed and therefore the same
samples.

`risk` is a statistic expression that is lower when safer, such as `"std(profit)"`,
`"prob(profit < 0)"` or `"p95(cost)"`; for a measure where higher is safer, negate it, as in
`"-p5(profit)"`. `optimize_options` are passed to every `optimize` run.

The table has one row per point: `risk_limit`, the achieved `risk` and the `objective` (both
in sample), `feasible`, `dominated` and one column per decision. A feasible point is
`dominated` when another feasible point has no more risk and no worse objective and is better
in one of them; it is not worth choosing. `results` holds the full `OptimizationResult` of
each point, verification included.

Here the order quantity trades mean profit for a smaller spread: ordering nothing has no risk
and no profit, and the mean profit grows with the quantity up to the optimum of 552 units.

## Python API

- `optimize(model, method="evolution", seed=None, max_evaluations=20000, tolerance=1e-6, *,
  objective=None, goal=None, constraints=None, statistic=None, probability=None, n=None,
  sampling=None, simulation_seed=None, verify_n=10000, verify_seed=None,
  chunk_size=1000000) -> OptimizationResult`
- `frontier(model, risk, points=10, **optimize_options) -> Frontier`, a named tuple of
  `table` and `results`
- `OptimizationResult.decisions`, `objective`, `objective_label`, `objective_output`,
  `statistic`, `probability`, `goal`, `constraints`, `feasible`, `evaluations`, `model_runs`,
  `method`, `seed`, `message`, `history`, `model`, `inputs`, `note`, `runtime`, `stochastic`,
  `n`, `sampling`, `simulation_seed`, `objective_out_of_sample`, `fails_out_of_sample`,
  `simulation`, `verify_n`, `verify_seed`, `info`, `save(folder)`
- `Model.decision_names`, `Model.decisions()`, `Model.constraints()`,
  `Model.with_decisions(values)`, `Model.evaluate(samples, decisions=None)`
- `kerteriz.model.parse_constraint(text)` parses a constraint into a `Constraint` with
  `left`, `op`, `right`, `names`, `statistical`, `slack(left, right)` and
  `violation(left, right)`.
- `kerteriz.optimization.search_samples(model, n, sampling, seed)` returns the samples a run
  under uncertainty evaluates every candidate on.
