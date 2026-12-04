<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/kerteriz-banner-dark.svg">
    <img alt="kerteriz" src="assets/brand/kerteriz-banner.svg" width="720">
  </picture>
</p>

kerteriz is a headless, scriptable toolkit for risk and decision analysis under uncertainty,
aimed at a general audience. It reads data straight from files such as CSV and Parquet, describes
models as plain declarative text, and runs them from Python, so analyses can be read, diffed,
audited, reproduced and built by people and AI agents alike.

## Principles

- **No spreadsheet dependency.** Data comes straight from CSV, Parquet and similar sources.
  Spreadsheet files are only one optional import format, added late.
- **Declarative models.** Models are text (YAML or Python), so they can be read, diffed, audited
  and built by AI agents.
- **Library first.** The core is a Python library. CLI, MCP server and web UI are thin layers on
  top, added in later slices.
- **Built on open source.** Uses existing libraries (NumPy, SciPy, SALib, pymoo, statsmodels,
  scikit-learn, networkx) instead of rewriting algorithms.
- **Reproducible.** Seed, model file and results are stored together.
- **Vendor neutral.** No commercial product names or their function names anywhere in the repo.

## Install

```text
pip install kerteriz          # core
pip install kerteriz[sobol]   # adds SALib for Sobol sensitivity indices
```

## Quick example

```python
from kerteriz import Model, simulate

result = simulate(Model.from_yaml("examples/project_cost/model.yaml"), n=10_000, seed=42)
print(result.summary())
print(f"P(total > 200) = {result.probability('total > 200'):.3f}")
drivers = result.sensitivity("total")  # which inputs drive the total
print(drivers[["input", "spearman", "contribution"]])
```

The model is a plain YAML file ([examples/project_cost/model.yaml](examples/project_cost/model.yaml))
with inputs, a CSV data source and output formulas. See [docs/model.md](docs/model.md) for the
model format, [docs/distributions.md](docs/distributions.md) for all distributions and
sampling options, [docs/fitting.md](docs/fitting.md) for fitting distributions to data,
[docs/correlation.md](docs/correlation.md) for correlated inputs,
[docs/simulation.md](docs/simulation.md) for results, convergence and saving runs, and
[docs/sensitivity.md](docs/sensitivity.md) for finding the inputs that drive an output.

## Decision trees

```python
from kerteriz import DecisionTree

tree = DecisionTree.from_yaml("examples/drill_or_not/tree.yaml")
solution = tree.solve()
print(f"value = {solution.value:.2f}")
print(tree.render(solution))
sim = tree.simulate(n=10_000, seed=42, mode="reoptimize")  # p_oil and oil_value are uncertain
freq = sim.policy_frequency
print(freq[freq["node"] == "Test"][["branch", "share"]])
```

The tree is a YAML file of decisions, chance events and values
([examples/drill_or_not/tree.yaml](examples/drill_or_not/tree.yaml)). `*` marks the chosen
branches. The simulation samples the uncertain parameters and decides anew in every sample;
the last line shows how often each first step is best. See
[docs/decision-trees.md](docs/decision-trees.md) for the format, risk profiles, risk
tolerance, sensitivity, the value of information and simulation.

## Influence diagrams

```python
from kerteriz import InfluenceDiagram

diagram = InfluenceDiagram.from_yaml("examples/drill_or_not/diagram.yaml")
solution, tree = diagram.solve()
print(f"value = {solution.value:.2f}")
print(tree.render(solution))
```

The same decision stated as an influence diagram
([examples/drill_or_not/diagram.yaml](examples/drill_or_not/diagram.yaml)): decisions, chance
events and values, what each depends on and what is known when deciding. kerteriz converts it
to a decision tree, computing the probabilities after the test result by Bayes' rule, and
solves that tree. See [docs/influence-diagrams.md](docs/influence-diagrams.md).

## Optimization

```python
from kerteriz import Model, optimize

model = Model.from_yaml("examples/production_mix/model.yaml")
result = optimize(model, seed=42)
print(result.decisions)
print(f"profit = {result.objective:.2f}, feasible = {result.feasible}")
print(result.constraints)
```

```text
{'units_a': 120, 'units_b': 71, 'units_c': 26, 'supplier': 3}
profit = 6398.93, feasible = True
             expression   left  right  satisfied  slack
0  machine_hours <= 400  400.0  400.0       True    0.0
1   labour_hours <= 300  278.5  300.0       True   21.5
```

The model ([examples/production_mix/model.yaml](examples/production_mix/model.yaml)) has
decision variables (integer quantities of three products and a supplier choice), an objective
and constraints on machine and labour hours. `optimize` searches the decisions with
differential evolution, holding the uncertain prices and demand at their means; `result.model`
carries the best decisions and can be simulated.

Under uncertainty the objective is a statistic of a simulated output, and constraints can
limit statistics and probabilities such as `prob(profit < 0) <= 0.05`. The order quantity
example ([examples/order_quantity/model.yaml](examples/order_quantity/model.yaml)) maximizes
the mean profit of a seasonal order with uncertain demand, price, cost and salvage value:

```python
from scipy import stats

from kerteriz import Model, optimize

model = Model.from_yaml("examples/order_quantity/model.yaml")
result = optimize(model, seed=1)
closed_form = stats.norm.ppf((12 - 5) / (12 - 2), loc=500, scale=100)
print(f"best order quantity = {result.decisions['order_quantity']:.1f}")
print(f"closed form quantity = {closed_form:.1f}")
print(f"mean profit = {result.objective:.2f} in sample")
print(f"mean profit = {result.objective_out_of_sample:.2f} out of sample")
print(f"{result.evaluations} evaluations, {result.model_runs} model runs")
```

```text
best order quantity = 552.5
closed form quantity = 552.4
mean profit = 3152.68 in sample
mean profit = 3151.57 out of sample
322 evaluations, 322000 model runs
```

Every candidate is evaluated on the same 1000 samples (common random numbers); the best
quantity is then checked on 10000 fresh samples. It matches the critical ratio quantity of
the textbook solution. `frontier` traces the best mean profit for each level of a risk measure
such as `std(profit)`. See [docs/optimization.md](docs/optimization.md).

## Schedule risk

```python
from kerteriz import Schedule

schedule = Schedule.from_yaml("examples/small_build/schedule.yaml")
sim = schedule.simulate(n=10_000, seed=1)
print(f"baseline duration: {sim.baseline.duration:.1f} working days")
print(f"P50 finish: {sim.finish_date(50)}, P80 finish: {sim.finish_date(80)}")
print(f"probability of meeting the baseline: {sim.baseline_probability:.1%}")
print(sim.tasks[["mean_duration", "criticality", "correlation", "cruciality"]].head(5).round(3))
```

```text
baseline duration: 104.5 working days
P50 finish: 2027-07-30, P80 finish: 2027-08-09
probability of meeting the baseline: 27.0%
            mean_duration  criticality  correlation  cruciality
task                                                           
foundation         18.538        0.783        0.671       0.525
roofing             8.204        0.779        0.511       0.398
framing            18.833        0.783        0.411       0.322
finishes           13.333        1.000        0.253       0.253
design             10.500        1.000        0.194       0.194
```

The schedule ([examples/small_build/schedule.yaml](examples/small_build/schedule.yaml)) is a
house build: 14 tasks with uncertain durations, all four link types, a working day calendar,
rain and supplier risks, and costs. `critical_path` gives the baseline; `simulate` runs the
critical path on every sample and returns the finish and cost distributions, the finish dates
and a task table ranked by how much each task drives the finish. Two parallel paths merge, so
the baseline, built from mean durations, is met in only about a quarter of the runs. See
[docs/schedule.md](docs/schedule.md).

A plan from a scheduling tool, in the project XML exchange format (MSPDI) or XER, goes to a
simulation in three lines:

```python
from kerteriz import read_mspdi

plan = read_mspdi("tests/data/plan.xml")
sim = plan.schedule.with_uncertainty().simulate(n=10_000, seed=1)
print(sim.finish_dates())
```

```text
p10    2027-05-10
p50    2027-05-12
p80    2027-05-13
p90    2027-05-14
Name: finish_date, dtype: object
```

`with_uncertainty` turns every fixed duration into a three point estimate from 0.9 to 1.3 times
the plan, and `plan.report` lists what the file holds that the schedule does not carry over,
such as date constraints and resources. The readers were tested on hand written files only;
check results on real exports against the source tool's own dates. See
[Importing a plan](docs/schedule.md#importing-a-plan).

**Status: early development**

See [ROADMAP.md](ROADMAP.md) for planned work and progress.

## License

Apache-2.0. See [LICENSE](LICENSE).
