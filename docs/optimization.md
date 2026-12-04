# Optimization

A model can contain decision variables: quantities you control, such as how many units to make
or which supplier to buy from. `optimize` searches for the decision values that give the best
objective while meeting the constraints.

**In this version the uncertain inputs are held at their means**, so every candidate is
evaluated once and the problem is deterministic. Optimizing a statistic of a simulated output
(for example the mean or a percentile of profit) is planned for a later version; the model
format below is designed to grow into it without change.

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

`objective` names an output and a `goal`, `maximize` or `minimize`. A later version will add
an optional statistic (such as `mean` or `p90`) to the objective to optimize under
uncertainty; files written now stay valid.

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
integer or choice. Its budget is a hard limit.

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
| `objective` | Value of the objective output there. `objective_output` and `goal` name it. |
| `constraints` | DataFrame with one row per constraint: `expression`, `left` and `right` (the values of both sides), `satisfied` and `slack`. |
| `feasible` | Whether every constraint is met within the tolerance. |
| `evaluations` | Number of distinct candidate points evaluated. |
| `method`, `seed`, `message` | The method, the seed used and what happened. |
| `history` | DataFrame of the progress: `iteration`, `stage` (`evolution`, `refine` or `local`), `evaluations` so far, best feasible `objective` so far (`NaN` before the first feasible point), `feasible` and the `violation` of the best point. |
| `model` | The input model with the best decisions applied. |
| `inputs`, `note` | The mean each uncertain input was held at, and a note saying so. |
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
demand is high. Optimizing such statistics directly is the subject of a later version.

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

## Python API

- `optimize(model, method="evolution", seed=None, max_evaluations=20000, tolerance=1e-6, *,
  objective=None, goal=None, constraints=None) -> OptimizationResult`
- `OptimizationResult.decisions`, `objective`, `objective_output`, `goal`, `constraints`,
  `feasible`, `evaluations`, `method`, `seed`, `message`, `history`, `model`, `inputs`,
  `note`, `runtime`, `info`, `save(folder)`
- `Model.decision_names`, `Model.decisions()`, `Model.constraints()`,
  `Model.with_decisions(values)`, `Model.evaluate(samples, decisions=None)`
- `kerteriz.model.parse_constraint(text)` parses a constraint into a `Constraint` with
  `left`, `op`, `right`, `names`, `slack(left, right)` and `violation(left, right)`.
