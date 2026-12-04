# Decision trees

A decision tree lays out decisions, the chance events that follow them and the values at stake.
kerteriz reads a tree from a plain text file, checks it, rolls it back to find the best policy,
and reports the risk profile of that policy, how the choice depends on a parameter and what
information on an uncertain event is worth. Parameters can be uncertain, and the tree can then
be simulated. The machine readable JSON Schema of the format is in
[tree.schema.json](tree.schema.json).

## File format

```yaml
name: drill_or_not
objective: maximize            # or minimize
parameters:
  drill_cost: 70
  p_oil: 0.4
tree:
  type: decision
  name: Drill
  branches:
    - name: drill
      value: -drill_cost
      node:
        type: chance
        name: Outcome
        branches:
          - {name: oil, probability: p_oil, value: 250}
          - {name: dry, probability: 1 - p_oil, value: 0}
    - name: walk_away
      value: 0
```

| Key | Required | Content |
|---|---|---|
| `name` | yes | Tree name. |
| `objective` | no | `maximize` (default) or `minimize`: what the decisions aim for. |
| `parameters` | no | Name to number, or to a distribution for an uncertain parameter (see [Uncertain parameters and simulation](#uncertain-parameters-and-simulation)). Values and probabilities may use them. |
| `tree` | yes | The root node. |

A node has a `type` (`decision` or `chance`), a `name` and at least two `branches`. A branch
has a `name`, an optional `value` (default 0), a `probability` (chance branches only, required
there) and an optional `node` it leads to. A branch without a node is an end point.

- **Values add up along a path.** The value of an end point is the sum of the branch values from
  the root to it. In the example, drilling and finding oil is worth `-70 + 250 = 180`.
- **Numbers or expressions.** A value or probability is a number or an expression over the
  parameters, such as `1 - p_oil` or `p_oil * reliability / p_good`. Expressions use the safe
  evaluator of model formulas, so the same operators and functions are allowed (see
  [model.md](model.md#output-formulas)); nothing is passed to `eval`.
- **Shared events.** Chance nodes with the same name describe the same event: the weather on the
  day, whichever venue was chosen. They must have the same branch names, in the same order, and
  the same probabilities. Give a node a different name when its probabilities differ, such as
  the chance of oil after a good test result.
- **Paths.** Nodes and end points are named by their path, the node and branch names from the
  root joined by `/`: `Drill/drill/Outcome/oil`.

Unknown keys are rejected at every level. Loading a tree checks, with a message that names the
node path:

- branch names are unique within a node, and every node has at least two branches
- `probability` appears on chance branches only, and on every one of them
- every name used in an expression is a parameter; parameter names are valid identifiers and not
  function names
- every value and probability evaluates to a finite number
- chance probabilities are each within 0 to 1 and sum to 1 within 1e-9
- chance nodes that share a name agree on branches and probabilities

Errors are raised as `kerteriz.TreeError`, a subclass of `ValueError`. Probabilities and shared
events are checked again whenever parameters are overridden.

The example [examples/drill_or_not/tree.yaml](../examples/drill_or_not/tree.yaml) extends the
tree above with a seismic test that can be bought before deciding to drill. The chance of oil
after each test result follows from Bayes' rule, written as expressions over `p_oil` and the
test `reliability`. In the example `p_oil` and `oil_value` are uncertain; their means, 0.4 and
250, are the values used in the sections up to the simulation.

## Solving

```python
from kerteriz import DecisionTree

tree = DecisionTree.from_yaml("examples/drill_or_not/tree.yaml")
solution = tree.solve()
solution.value  # 39.2
solution.choices()  # decision node path -> chosen branch
tree.solve({"test_cost": 25})  # parameter overrides for this call only
```

`solve` rolls the tree back from the end points:

- an end point is worth the sum of the branch values on its path
- a chance node is worth the probability weighted mean of its branches
- a decision node is worth its best branch, the largest value for `maximize` and the smallest
  for `minimize`; on a tie the first branch wins

Values are therefore totals along the whole path, not increments from the node onward: the
value of a node is the expected total given that the node is reached.

## Reading the policy

`solution.policy` has one row per decision node, including those the policy never reaches:

```text
                      node        choice       value  probability
0                     Test  seismic_test   39.200000         1.00
1  Drill after good result         drill  101.818182         0.44
2   Drill after bad result     walk_away  -10.000000         0.56
3                    Drill         drill   30.000000         0.00
```

| Column | Meaning |
|---|---|
| `path` | Path of the decision node. |
| `node` | Node name. |
| `choice` | The chosen branch. |
| `value` | Value of the node, which is the value of the chosen branch. |
| `alternatives` | Branch name to value, for every branch of the node. |
| `probability` | Probability of reaching the node under the policy. |

Here the policy is: buy the test, drill after a good result and walk away after a bad one. The
`Drill` node is only reached without a test, so its probability is 0; its row still says what
to do there.

`solution.nodes` lists every node and end point in tree order with its `path`, `name`, `type`
(`decision`, `chance` or `end`), `probability` of being reached under the policy and `value`.

## Risk profile

```python
solution.risk_profile()
```

```text
   value  probability  cumulative
0  -80.0         0.12        0.12
1  -10.0         0.56        0.68
2  170.0         0.32        1.00
```

The risk profile is the distribution of the end values the policy can lead to: every end point
with a positive probability of being reached, sorted by value, with equal values merged.
`cumulative` is the probability of a value at or below the row's. The expected value of the
profile is the root value, 39.2 here, and the profile shows what that average hides: a 12%
chance of losing 80.

## Risk tolerance

`tree.solve(utility="exponential", risk_tolerance=R)` rolls back expected utility with
`u(x) = 1 - exp(-x / R)` instead of expected value, and reports every node value as a certainty
equivalent: the sure amount worth as much as the uncertain one. `R` is in the units of the values;
roughly, it is the largest amount for which a 50/50 chance to win `R` or lose `R / 2` is still
acceptable. Smaller values of `R` mean more risk aversion, and certainty equivalents approach the
expected values as `R` grows. For a `minimize` tree the utility is applied to the negated value,
so a certainty equivalent of a cost lies above its mean. With `R = 100` the example still buys
the test (certainty equivalent 5.7) but would no longer drill without one.

## Sensitivity

```python
table = tree.sensitivity("test_cost", [0, 10, 20, 30])
table.attrs["switch_points"]
```

```text
   test_cost  value        choice  seismic_test  no_test
0        0.0   49.2  seismic_test          49.2     30.0
1       10.0   39.2  seismic_test          39.2     30.0
2       20.0   30.0       no_test          29.2     30.0
3       30.0   30.0       no_test          19.2     30.0

   test_cost          from       to
0       19.2  seismic_test  no_test
```

`tree.sensitivity(parameter, values)` solves the tree once per value, with the other parameters
at their file values, and returns the values in increasing order with the root value, the
chosen branch at the root decision and the value of each root alternative. Where neighbouring
values lead to different choices, bisection finds the parameter value where the choice changes,
listed in `table.attrs["switch_points"]`. The test is worth buying up to a cost of 19.2. If the
choice changes more than once between two neighbouring values, only one switch is found; use a
finer grid. The root of the tree must be a decision node.

## Value of information and control

```python
tree.value_of_information("Oil")
tree.value_of_control("Test result")
```

`tree.value_of_information(chance_name)` asks what it would be worth to know the outcome of an
event before deciding. The tree is solved once per outcome, with every chance node of that name
fixed to the outcome, so each decision can act on it; the values are weighted by the outcome
probabilities. The result is a `kerteriz.EventValue`:

| Attribute | Meaning |
|---|---|
| `value_with` | Expected value with perfect information. |
| `value_without` | Value of the tree as it is. |
| `difference` | How much better `value_with` is, in the direction of the objective. Never negative. |
| `outcomes` | One row per outcome: `outcome`, `probability` and the root `value` with the event fixed to it. |
| `best_outcome` | For control, the outcome to choose; `None` for information. |

In the example, knowing whether there is oil (`"Oil"`) raises the value from 39.2 to 95.52: no
further information on oil, from a better test or any other source, is worth more than
56.32.
`tree.value_of_control(chance_name)` instead picks the best outcome, as if the event could be
decided: making the test read `good` would be worth 62.6. Both take optional parameter overrides.

## Rendering

```python
print(tree.render(solution))
```

```text
drill_or_not (maximize), value 39.2
Test [decision] = 39.2
  * seismic_test  value -10 -> Test result [chance] = 39.2
      - good  p=0.44  value 0 -> Drill after good result [decision] = 101.818
          * drill  value -70 -> Oil after good result [chance] = 101.818
              - oil  p=0.727273  value 250 -> end = 170
              - dry  p=0.272727  value 0 -> end = -80
          - walk_away  value 0 -> end = -10
      - bad  p=0.56  value 0 -> Drill after bad result [decision] = -10
          - drill  value -70 -> Oil after bad result [chance] = -44.2857
              - oil  p=0.142857  value 250 -> end = 170
              - dry  p=0.857143  value 0 -> end = -80
          * walk_away  value 0 -> end = -10
  - no_test  value 0 -> Drill [decision] = 30
      * drill  value -70 -> Oil [chance] = 30
          - oil  p=0.4  value 250 -> end = 180
          - dry  p=0.6  value 0 -> end = -70
      - walk_away  value 0 -> end = 0
```

`tree.render(solution=None)` returns an indented plain text tree. Each branch line shows the
branch name, its probability for chance branches and its own value, then the node it leads to or
`end` with the total value of the path. With a solution, nodes show their value and chosen
branches are marked `*`. Without one, the tree is shown as written, with the file's parameters.

`tree.to_dot(solution=None)` returns the same tree as Graphviz DOT text: boxes for decisions,
circles for chance nodes, triangles for end points labelled with their total value, and edges
labelled with the branch name, probability and value. With a solution, chosen branches are bold.
kerteriz does not depend on Graphviz; render the text with any DOT tool, for example
`dot -Tsvg tree.dot -o tree.svg`.

## Uncertain parameters and simulation

A parameter is either a number or a distribution, written exactly like a model input (see
[distributions.md](distributions.md) for every type and its parameters):

```yaml
parameters:
  drill_cost: 70
  p_oil: {type: beta, a: 4, b: 6}
  oil_value: {type: normal, mean: 250, std: 40, lower: 0}
```

The **base value** of an uncertain parameter is its mean. `solve`, `sensitivity`,
`value_of_information`, `value_of_control`, `render` and `to_dot` use base values unless
overridden, so they work as before and a tree with only numbers behaves exactly as it did.
`tree.parameters` returns the base values and `tree.distributions()` the distributions of the
uncertain parameters. The data backed forms of a model input (`fit`, and `empirical` with a
data source) are not available in a tree; `empirical` with `values` is.

`tree.simulate(n=10000, method="lhs", seed=None, mode="policy", outcomes=False)` samples the
uncertain parameters and rolls the tree back for every sample. The samples are evaluated
together, with every value and probability expression computed as an array over the samples.
It returns a `kerteriz.TreeSimulation`.

```python
from kerteriz import DecisionTree

tree = DecisionTree.from_yaml("examples/drill_or_not/tree.yaml")
policy = tree.simulate(n=10_000, seed=42, mode="policy")
reoptimize = tree.simulate(n=10_000, seed=42, mode="reoptimize", outcomes=True)
print(policy.result.summary()[["mean", "p10", "p50", "p90"]])
print(reoptimize.policy_frequency[["node", "branch", "share", "reached"]])
```

### The two modes

| Mode | What is decided | Column `value` | Question it answers |
|---|---|---|---|
| `policy` (default) | The policy found with the base values, kept fixed in every sample. | Expected value of that policy with the sampled parameters. | How much does the value of the plan we chose depend on parameters we are unsure of? |
| `reoptimize` | The best branch of every decision node, chosen separately in every sample. | Expected value of the best policy for the sampled parameters. | How often would a different choice be better, and what would deciding with the true parameters be worth? |

For the example, with `n=10_000` and `seed=42`:

| Mode | Mean | P10 | P50 | P90 |
|---|---|---|---|---|
| `policy` | 39.10 | 6.84 | 36.71 | 75.26 |
| `reoptimize` | 41.68 | 6.84 | 36.77 | 84.62 |

The mean of the policy mode equals the base value 39.2 up to sampling noise: along a fixed
policy the value here is linear in each parameter, and the parameters are independent. That
does not hold in general, for example when a parameter appears in a denominator. Its spread is the uncertainty about the value of the
plan, not about the outcome of drilling: each sample is still an expected value over the chance
nodes. Reoptimizing can only help, so its values are never below those of the policy mode on
the same samples; here it gains in the upper tail, where a high chance of oil makes it better
to drill without paying for the test.

### Payoff

With `outcomes=True` each sample also follows one path through the tree: decisions follow the
mode's choices for that sample and every chance node draws a branch with the sample's
probabilities. The end value of the path is the column `payoff`, the outcome that would
actually be realized, so its distribution combines parameter uncertainty and chance events;
`result.probability("payoff < 0")` is the chance of losing money. Its mean approaches the mean
of `value` for large `n`. The paths come from a separate random stream derived from the seed,
so the parameter samples and `value` are identical with and without `outcomes`. Chance nodes
that share a name share one draw per sample, so the same event has the same outcome wherever it
appears.

### Policy frequency

In `reoptimize` mode `sim.policy_frequency` lists every decision node and branch (the `path`
column is left out here):

```text
                      node        branch     share  reached
0                     Test  seismic_test  0.697900   1.0000
1                     Test       no_test  0.302100   1.0000
2  Drill after good result         drill  1.000000   0.6979
3  Drill after good result     walk_away  0.000000   0.6979
4   Drill after bad result         drill  0.000000   0.6979
5   Drill after bad result     walk_away  1.000000   0.6979
6                    Drill         drill  0.839126   0.3021
7                    Drill     walk_away  0.160874   0.3021
```

| Column | Meaning |
|---|---|
| `path`, `node`, `branch` | The decision node and one of its branches. |
| `share` | Of the samples in which the node is reached, the share that choose the branch. |
| `reached` | Share of all samples in which the node is reached with a positive probability under the per sample choices. |

The test is the best first step in 70% of the samples. In the other 30% the chance of oil is
so high or so low that the test cannot change the decision: drill at once (84% of those) or
walk away. `sim.choices` holds the chosen branch of every decision node (columns, by path) in
every sample (rows). In `policy` mode both are `None`.

### Value of parameter information

```python
tree.value_of_parameter_information(n=10_000, seed=42)
```

runs both modes on the same samples and returns a `kerteriz.ParameterInformation` with
`value_policy` (39.10), `value_reoptimize` (41.68) and `difference` (2.58), the expected value
of learning all uncertain parameters before deciding, in the direction of the objective. It is
never negative. Compare it with `value_of_information`, which values knowing the outcome of a
chance event.

### The result

`sim.result` is a `kerteriz.Result`, the same class a model simulation returns (see
[simulation.md](simulation.md)). Its samples hold one column per uncertain parameter, then
`value` and, with outcomes, `payoff`; the parameters are its inputs and `value` and `payoff`
its outputs. So `summary`, `percentile`, `probability`, `sensitivity`, `tornado` and
`convergence` all work:

```python
reoptimize.result.sensitivity("value")  # p_oil drives the value, then oil_value
```

`sim.base` is the base `Solution` and `sim.mode` the mode. `result.info` records `n`, `method`,
`seed` (drawn and recorded when not given), `mode`, `outcomes`, `base_value` and the fixed
parameters as `constants`. The same seed gives identical output. `sim.save(folder)` (or
`sim.result.save(folder)`) writes `samples.parquet`, `run.json` and `tree.yaml` in place of
`model.yaml`; `Result.load(folder).rerun()` repeats the run with the same mode and gives
identical samples.

### Checks

In every sample the probabilities of each chance node must lie within 0 to 1 and sum to 1, and
every value must be finite. Otherwise `simulate` raises `TreeError` naming the node path and the
number of offending samples. With `p_oil: {type: normal, mean: 0.4, std: 0.3}` in the example,
`simulate(n=1000, seed=7)` raises
`Test/seismic_test/Test result/good/Drill after good result/drill/Oil after good result: a
probability is outside 0 to 1 in 114 of 1000 samples`. A probability parameter with unbounded
support, such as a normal, will usually fail this; use `beta`, `uniform`, `pert` or a
truncated distribution.

### Limits of this version

- Uncertain parameters are sampled independently; correlations between them are not
  supported yet.
- Values are expected values. Utilities (`risk_tolerance`) are not applied in a simulation.

## Python API

- `DecisionTree.from_yaml(path)`, `DecisionTree.from_dict(d)` load and validate.
- `DecisionTree.to_dict()`, `DecisionTree.to_yaml(path=None)` write the tree back; the content
  round trips. Comments and inline layout are not kept.
- `DecisionTree.json_schema()` returns the JSON Schema of the file format.
- `tree.parameters` (base values), `tree.distributions()`, `tree.objective`, `tree.name`.
- `tree.solve(parameters=None, utility=None, risk_tolerance=None)` returns a
  `kerteriz.Solution` with `value`, `policy`, `nodes`, `choices()` and `risk_profile()`.
- `tree.sensitivity(parameter, values)`, `tree.value_of_information(chance_name,
  parameters=None)`, `tree.value_of_control(chance_name, parameters=None)`.
- `tree.render(solution=None)`, `tree.to_dot(solution=None)`.
- `tree.simulate(n=10000, method="lhs", seed=None, mode="policy", outcomes=False)` returns a
  `kerteriz.TreeSimulation` with `result`, `base`, `mode`, `policy_frequency`, `choices` and
  `save(folder)`.
- `tree.value_of_parameter_information(n=10000, method="lhs", seed=None)` returns a
  `kerteriz.ParameterInformation`.
