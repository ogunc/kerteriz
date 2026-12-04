# Decision trees

A decision tree lays out decisions, the chance events that follow them and the values at stake.
kerteriz reads a tree from a plain text file, checks it, rolls it back to find the best policy,
and reports the risk profile of that policy, how the choice depends on a parameter and what
information on an uncertain event is worth. The machine readable JSON Schema of the format is in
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
| `parameters` | no | Name to number. Values and probabilities may use them. |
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
test `reliability`.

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

## Python API

- `DecisionTree.from_yaml(path)`, `DecisionTree.from_dict(d)` load and validate.
- `DecisionTree.to_dict()`, `DecisionTree.to_yaml(path=None)` write the tree back; the content
  round trips. Comments and inline layout are not kept.
- `DecisionTree.json_schema()` returns the JSON Schema of the file format.
- `tree.parameters`, `tree.objective`, `tree.name`.
- `tree.solve(parameters=None, utility=None, risk_tolerance=None)` returns a
  `kerteriz.Solution` with `value`, `policy`, `nodes`, `choices()` and `risk_profile()`.
- `tree.sensitivity(parameter, values)`, `tree.value_of_information(chance_name,
  parameters=None)`, `tree.value_of_control(chance_name, parameters=None)`.
- `tree.render(solution=None)`, `tree.to_dot(solution=None)`.
