# Influence diagrams

An influence diagram states a decision problem compactly: the decisions, the uncertain events,
what each event and value depends on, and what is known when each decision is made. kerteriz
reads a diagram from a plain text file, validates it, converts it to a decision tree and solves
that tree with the decision tree code (see [decision-trees.md](decision-trees.md)). The machine
readable JSON Schema of the format is in [diagram.schema.json](diagram.schema.json).

## File format

The example [examples/drill_or_not/diagram.yaml](../examples/drill_or_not/diagram.yaml) states
the same problem as the tree in [examples/drill_or_not/tree.yaml](../examples/drill_or_not/tree.yaml):
whether to buy a seismic test, and then whether to drill for oil.

```yaml
name: drill_or_not
objective: maximize
parameters:
  p_oil: 0.4
  reliability: 0.8
  test_cost: 10
  drill_cost: 70
  oil_value: 250
nodes:
  Test:
    type: decision
    options: [seismic_test, no_test]
  Oil:
    type: chance
    outcomes: {oil: p_oil, dry: 1 - p_oil}
  Result:
    type: chance
    given: [Test, Oil]
    table:
      - {when: {Test: seismic_test, Oil: oil}, outcomes: {good: reliability, bad: 1 - reliability}}
      - {when: {Test: seismic_test, Oil: dry}, outcomes: {good: 1 - reliability, bad: reliability}}
      - {when: {Test: no_test}, outcomes: {no_result: 1}}
  Drill:
    type: decision
    options: [drill, walk_away]
    informed_by: [Result]
  TestCost:
    type: value
    given: [Test]
    table:
      - {when: {Test: seismic_test}, value: -test_cost}
      - {when: {Test: no_test}, value: 0}
  Profit:
    type: value
    given: [Drill, Oil]
    table:
      - {when: {Drill: drill, Oil: oil}, value: oil_value - drill_cost}
      - {when: {Drill: drill, Oil: dry}, value: -drill_cost}
      - {when: {Drill: walk_away}, value: 0}
```

| Key | Required | Content |
|---|---|---|
| `name` | yes | Diagram name. |
| `objective` | no | `maximize` (default) or `minimize`. |
| `parameters` | no | Name to number or distribution, as in a decision tree. |
| `nodes` | yes | Node name to node, in the order decisions are made. |

There are three node types:

| Type | Keys | Meaning |
|---|---|---|
| `decision` | `options` (at least two), `informed_by` (optional) | A choice among the options. |
| `chance` | `outcomes` without parents; `given` and `table` with parents | An uncertain event. |
| `value` | `value` without parents; `given` and `table` with parents | An amount that adds to the total value. |

A table row has a `when` (parent name to state) and either `outcomes` (outcome name to
probability, chance nodes) or `value` (value nodes).

Rules:

- **Decision order.** Decisions are made in file order. A decision knows every earlier
  decision and everything those decisions knew (nothing is forgotten), plus the chance nodes in
  its own `informed_by`.
- **Tables.** A chance node without `given` has unconditional `outcomes`. With `given`, each
  table row applies to the parent states matching its `when`; a parent left out of `when`
  matches any state. Every combination of parent states must match exactly one row. The same
  holds for value nodes with `value` in place of `outcomes`.
- **Outcomes.** Outcomes missing from a row have probability 0. A chance node's outcomes are
  the union over its rows, in order of first appearance. In the example, `Result` has the
  outcomes `good`, `bad` and `no_result`.
- **Total value.** The value of a path is the sum of all value nodes.
- **Numbers or expressions.** Probabilities and values are numbers or expressions over the
  parameters, with the same safe evaluator as trees and model formulas.
- **Parameters.** A parameter is a number or a distribution, written like a model input. In this
  version a distribution contributes its mean; simulating uncertain parameters is available on
  decision trees only (see [decision-trees.md](decision-trees.md#uncertain-parameters-and-simulation)).
- **Names.** Node names, options and outcomes must be non-empty, without leading or trailing
  spaces, and must not contain `/`, `|`, `=` or `,`, which build the names of the tree nodes.

Loading a diagram rejects unknown keys at every level and checks, with a message that names the
node:

- every node named in `given`, `when` or `informed_by` exists, and every state named in `when`
  is a state of that parent; `when` only names nodes in `given`
- value nodes are never parents, and `informed_by` names only chance nodes
- the dependencies (`given`) have no cycle
- a decision is not informed by a chance node that depends, directly or indirectly, on that
  decision or a later one
- each table matches every combination of parent states exactly once
- every probability evaluates to a number within 0 to 1 and each row sums to 1 within 1e-9;
  every value is a finite number
- there is at least one decision node and one value node
- the joint enumeration used to build the tree (below) stays within 200000 combinations

Errors are raised as `kerteriz.DiagramError`, a subclass of `ValueError`.

## How the tree is derived

`diagram.to_tree(parameters=None)` returns a `kerteriz.DecisionTree` with numbers for every
value and probability, so it passes all tree checks and can be rendered, saved as YAML and
analysed like any other tree.

- **Order.** For each decision in file order: first the chance nodes it observes that are not
  yet placed, then the decision. After the last decision come the remaining chance nodes that a
  value node depends on, directly or through other chance nodes. Chance nodes that no value
  depends on are left out (summed over), and so do not change the result.
- **Probabilities.** Every chance branch carries the probability of its outcome given
  everything earlier on its path. kerteriz enumerates the joint distribution of the chance
  nodes involved (for every combination of the decisions they depend on), then marginalizes and
  conditions it. When an observed event depends on an unobserved one, this is Bayes' rule: in
  the example `Result` is observed before `Oil`, and the tree gives `P(oil | good) = 0.32 / 0.44
  = 0.727273` and `P(oil | bad) = 0.08 / 0.56 = 0.142857`, the same numbers as the hand written
  tree.
- **Impossible outcomes.** Branches with probability 0 are dropped. The tree code needs at
  least two branches per node, so a chance node with a single remaining outcome is folded into
  the path: no node is created, but its state still counts as known. In the example `Result` is
  certainly `no_result` after `no_test`, so that branch leads straight to the drilling decision.
- **Values.** Each value node's amount is placed on the earliest branch where all its parents
  are known. `TestCost` sits on the `Test` branches, `Profit` on the `Oil` branches. A value
  node without parents is placed on the first branches of the tree.
- **Node names.** A tree node is named after the diagram node and the states known on its
  path, such as `Oil | Test=seismic_test, Result=good, Drill=drill`. The names are unique, so
  the tree rule that same named chance nodes describe the same event is never violated.
- **Size.** The joint enumeration covers the chance nodes placed in the tree and the chance
  nodes they depend on, for every combination of the decisions those depend on. Diagrams with
  more than 200000 such combinations are refused when loaded. The tree itself can still grow
  large: its size is the product of the options and outcomes along each path.
- **Pruning.** A chance node after the last decision is left out of a path when no value
  amount still open on that path changes with its outcome. In the example `walk_away` ends at
  once with its value instead of leading to an `Oil` node whose branches are worth the same.
  Pruning changes no value, policy or risk profile; it only keeps the tree small.

## Solving

```python
from kerteriz import InfluenceDiagram

diagram = InfluenceDiagram.from_yaml("examples/drill_or_not/diagram.yaml")
solution, tree = diagram.solve()
print(solution.value)  # 39.2
print(solution.policy[["node", "choice", "value", "probability"]])
print(tree.render(solution))
```

```text
                                     node        choice       value  probability
0                                    Test  seismic_test   39.200000         1.00
1  Drill | Test=seismic_test, Result=good         drill  101.818182         0.44
2   Drill | Test=seismic_test, Result=bad     walk_away  -10.000000         0.56
3  Drill | Test=no_test, Result=no_result         drill   30.000000         0.00
```

`diagram.solve(parameters=None, **options)` converts the diagram and solves the tree. It returns
the tree's `Solution` and the tree. `parameters` override the base values for this call;
`options` go to `DecisionTree.solve`, so `diagram.solve(utility="exponential",
risk_tolerance=100)` solves with risk aversion. The policy, risk profile, sensitivity and value
of information on chance events of the tree all work as described in
[decision-trees.md](decision-trees.md).

## Value of information

```python
diagram.value_of_information("Oil", "Drill")
```

```text
InformationValue(chance='Oil', decision='Drill', value_with=72, value_without=39.2, difference=32.8)
```

`diagram.value_of_information(chance, decision=None, parameters=None)` asks what the diagram
would be worth if `chance` were known when `decision` is made (default: the first decision). It
adds the chance node to that decision's `informed_by`, solves the changed diagram and compares.
Knowing whether there is oil before drilling makes the test useless and drilling safe: the
value rises from 39.2 to `0.4 * 180 = 72`. The result is a `kerteriz.InformationValue` with
`chance`, `decision`, `value_with`, `value_without` and `difference`, which is how much better
`value_with` is in the direction of the objective and never negative. A node the decision
already knows is worth 0. A change that would make the diagram invalid raises `DiagramError`:
`Result` cannot inform `Test`, because the result depends on the test.

## Drawing

`diagram.to_dot()` returns Graphviz DOT text: rectangles for decisions, ovals for chance nodes,
diamonds for value nodes, solid arcs for dependence (`given`) and dashed arcs for information
(`informed_by`, and each decision to the next, since later decisions know earlier ones).
kerteriz does not depend on Graphviz; render the text with any DOT tool.

## Diagram or tree

Write a **diagram** when the problem has many events and decisions with a clear structure of
dependence: it grows with the number of nodes, not the number of paths; tables state each
conditional probability once in the direction it is known (the test reads right with chance
`reliability`), and the Bayes reversal is computed for you. Adding information to a decision
is a one word change.

Write a **tree** when the problem is asymmetric (different paths lead to different later
events and decisions), when the probabilities are known directly in the order of the tree, or
when you want full control over the layout. A tree is also what kerteriz solves, simulates and
analyses, and every diagram can be turned into one with `to_tree()`.

## Python API

- `InfluenceDiagram.from_yaml(path)`, `InfluenceDiagram.from_dict(d)` load and validate.
- `InfluenceDiagram.to_dict()`, `InfluenceDiagram.to_yaml(path=None)` write the diagram back; the
  content round trips. `InfluenceDiagram.json_schema()` returns the JSON Schema.
- `diagram.name`, `diagram.objective`, `diagram.parameters` (base values),
  `diagram.distributions()`, `diagram.nodes(type=None)`, `diagram.states(node)`,
  `diagram.knowledge(decision)` (the chance nodes known when the decision is made).
- `diagram.to_tree(parameters=None)` returns a `DecisionTree`.
- `diagram.solve(parameters=None, **options)` returns `(Solution, DecisionTree)`.
- `diagram.value_of_information(chance, decision=None, parameters=None)` returns an
  `InformationValue`.
- `diagram.to_dot()`.
