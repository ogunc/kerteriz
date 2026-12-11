<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/kerteriz-banner-dark.svg">
    <img alt="kerteriz" src="assets/brand/kerteriz-banner.svg" width="720">
  </picture>
</p>

<p align="center">
  <a href="https://ogunc.github.io/kerteriz/">Open the web app</a>
  &nbsp;
  <a href="https://github.com/ogunc/kerteriz/actions/workflows/ci.yml"><img alt="CI status" src="https://github.com/ogunc/kerteriz/actions/workflows/ci.yml/badge.svg?branch=main"></a>
</p>

<p align="center">
  <img alt="Histogram of a simulated project cost with the share above a target" src="docs/images/histogram.svg" width="32%">
  <img alt="Tornado of the inputs that drive the project cost" src="docs/images/tornado.svg" width="32%">
  <img alt="Baseline and P80 bars of a project schedule" src="docs/images/schedule_bars.svg" width="32%">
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
pip install kerteriz[stats]   # adds statsmodels for regression and forecasting
pip install kerteriz[predict] # adds scikit-learn for tabular prediction
pip install kerteriz[mcp]     # adds the MCP SDK for the server for AI agents
```

The wheel also carries the built web app, so `kerteriz ui` works after `pip install kerteriz`
with no checkout and nothing more to install. Install from the wheel for it: a build from the
source distribution has no web app (see [docs/ui.md](docs/ui.md#where-the-web-app-comes-from)).

The engine also runs in a web browser through Pyodide; see [docs/browser.md](docs/browser.md).
The web app in `web/` runs it in a static page with no server; see [docs/web.md](docs/web.md).

## Command line

Every analysis also runs from a terminal with the `kerteriz` command; add `--json` for one
JSON document that a program or an AI agent can parse.

```console
$ kerteriz validate examples/project_cost/model.yaml
valid model file: examples/project_cost/model.yaml
name: project_cost
inputs: 4
outputs: 2
decisions: 0
constraints: 0
$ kerteriz simulate examples/project_cost/model.yaml --seed 1 --probability "total > 250"
model: project_cost
samples: 10000 (lhs), seed 1

               mean      std     min      p5     p10     p25     p50     p75     p90     p95     max
variable                                                                                            
labour          105  12.6779 80.2437 86.3059 89.0461 95.1265 103.824 113.746 122.727 127.732 146.481
material    50.0001  4.99961 31.3375 41.7778 43.5943 46.6283 50.0002 53.3724 56.4072 58.2237 69.0724
delay        2.4665  2.72294       0       0       0       0       2       4       6       8      26
total       185.831  37.4231 113.442 139.768 146.615 159.791 178.666 203.257 233.449 257.933 485.699
over_budget   0.275 0.446537       0       0       0       0       0       1       1       1       1

P(total > 250) = 0.0631
$ kerteriz solve examples/drill_or_not/tree.yaml
tree: drill_or_not (maximize)
value: 39.2 (expected value)

policy:
                   node       choice   value  probability                  alternatives
                   Test seismic_test    39.2            1 seismic_test 39.2, no_test 30
Drill after good result        drill 101.818         0.44  drill 101.818, walk_away -10
 Drill after bad result    walk_away     -10         0.56 drill -44.2857, walk_away -10
                  Drill        drill      30            0         drill 30, walk_away 0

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

See [docs/cli.md](docs/cli.md) for every command, the exit codes and the JSON output.

## Use with AI agents

kerteriz runs as a Model Context Protocol (MCP) server, so an AI agent can read the file
formats, write a model, validate it, run it and read the results without shell access. Every
tool returns the same JSON document as the command line; nothing is read or written outside
the folder given as the root.

```text
pip install kerteriz[mcp]
kerteriz mcp --root /path/to/project
```

Configure the client to start the server as a command:

```json
{
  "mcpServers": {
    "kerteriz": {
      "command": "kerteriz",
      "args": ["mcp", "--root", "/path/to/project"]
    }
  }
}
```

See [docs/mcp.md](docs/mcp.md) for the tools, resources, prompts and limits.

`kerteriz ui --root /path/to/project` opens the same web app with the local engine: the analyses run in your installed Python, and the Data tab
reads the files of that folder where they are. See [docs/ui.md](docs/ui.md).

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

## Statistics

```python
from kerteriz import compare_means, describe, load_table, regress

table = load_table("examples/site_productivity/data.csv")
print(describe(table).numeric[["count", "missing", "mean", "std", "min", "max"]].round(2))
print(compare_means(table, "output_m2", group="shift").conclusion)
model = regress(table, "output_m2", ["crew_size", "experience_years", "temperature_c", "shift"])
print(model.text())
```

```text
                  count  missing   mean    std   min    max
column                                                     
crew_size           120        0   8.23   2.50   4.0   12.0
experience_years    120        0  11.56   5.60   1.2   19.9
temperature_c       117        3  13.88  11.22  -4.6   34.4
output_m2           120        0  75.85  18.04  33.9  116.1
At the 0.05 level the data indicate a difference in the mean of output_m2 among the 3 groups of shift (p = 0.007, 1 of 3 pairs differ after Holm adjustment); a result this extreme would be unlikely if all group means are equal.
Linear regression of output_m2 on crew_size, experience_years, temperature_c, shift (117 rows used, 3 dropped for missing values)
R squared 0.900 (adjusted 0.896): the columns account for 90% of the variation in output_m2; residual std 5.87
shift: compared with reference level 'day'
Coefficients (95% intervals):
  intercept: 21.83 (16.75 to 26.9, p < 0.001)
  crew_size: 5.707 (5.272 to 6.142, p < 0.001)
  experience_years: 1.58 (1.381 to 1.779, p < 0.001)
  temperature_c: -0.4359 (-0.5327 to -0.3392, p < 0.001)
  shift[evening]: -6.07 (-8.683 to -3.457, p < 0.001)
  shift[night]: -11.16 (-13.81 to -8.515, p < 0.001)
6 influential row(s) by Cook's distance.
```

`describe` summarizes every column, `compare_means` picks the test for the question (here a
one way analysis of variance over the three shifts, with Holm adjusted pairwise comparisons)
and states the finding in one sentence that does not overstate it, and `regress` fits a linear
or logistic regression with categorical columns encoded against a reference level. The data
([examples/site_productivity](examples/site_productivity)) are synthetic, generated from known
coefficients, all of which fall inside the intervals above. A fitted regression also predicts
new rows with intervals and turns a prediction into a distribution for a model input. See
[docs/statistics.md](docs/statistics.md).

## Forecasting

```python
from kerteriz import forecast

f = forecast("examples/monthly_demand/data.csv", "demand", time="month", seed=7)
print(f.text())
print(f.table.head(3).round({"mean": 1, "lower": 1, "upper": 1}))
total = f.total()
print({f"P{p}": round(float(total.ppf(p / 100)), 1) for p in (10, 50, 90)})
```

```text
Forecast of demand from 72 values: 12 monthly steps, 2025-01-01 to 2025-12-01.
Method: arima, ARIMA(0,0,1)(0,1,1)[12] with drift (lowest scaled error on the holdout).
Holdout of the last 12 values: scaled error 0.353, seasonal naive 1.03 (1 is the typical one step error of the seasonal naive method on the fitted part).
Step 1 (2025-01-01): 790.9, 95% interval 751 to 830.8.
Step 12 (2025-12-01): 816.1, 95% interval 775.9 to 856.3.
   step       time   mean  lower  upper
0     1 2025-01-01  790.9  751.0  830.8
1     2 2025-02-01  826.0  785.8  866.2
2     3 2025-03-01  857.9  817.7  898.1
{'P10': 9698.7, 'P50': 9799.4, 'P90': 9899.9}
```

`forecast` holds out the last year, lets five methods (naive, seasonal naive, drift,
exponential smoothing and ARIMA) forecast it, keeps the one with the lowest scaled error and
fits it again to all 72 months; `f.accuracy` shows every method's holdout error. The yearly
total is summed over simulated paths, so a demand that runs high in one month and stays high
widens it as it should, and `f.total()` can be the input of a model like any other
distribution. The data ([examples/monthly_demand](examples/monthly_demand)) are synthetic.
See [docs/forecasting.md](docs/forecasting.md).

## Prediction

```python
import pandas as pd

from kerteriz import train

p = train(
    "examples/site_productivity/data.csv",
    "output_m2",
    features=["crew_size", "experience_years", "temperature_c", "shift"],
    seed=7,
)
print(p.text())
rows = pd.read_csv("examples/site_productivity/data.csv").head(3)
print(p.predict(rows, level=0.9).round(1))
```

```text
Prediction of output_m2 (regression) from 4 column(s): crew_size, experience_years, temperature_c, shift.
Rows: 96 for training (24 of them also held out for the intervals), 24 for the test, 0 with a missing target set aside.
Method: linear (lowest cross validated root mean squared error over 5 folds; seed 7).
Test: root mean squared error 6.991 (baseline 18.78), mean absolute error 5.72 (baseline 14.92), R squared 0.855.
Top drivers: crew_size, experience_years, temperature_c.
   prediction  lower  upper
0        79.2   71.2   87.2
1        83.2   75.2   91.2
2        83.0   75.0   91.0
```

`train` holds out a fifth of the rows as a test set, scores a baseline, a linear model, a
random forest, gradient boosting and a small neural network by five fold cross validation on
the rest, fits the best again and reports it on the test set next to the baseline. The data
are linear by construction, so the linear model wins here. The intervals are split conformal:
their width comes from the errors on training rows held out from a fit, so about 90 % of new
values fall inside. `p.distribution(row)` turns a prediction into a model input. Needs
`pip install kerteriz[predict]`. See [docs/prediction.md](docs/prediction.md).

**Status: early development**

See [ROADMAP.md](ROADMAP.md) for planned work and progress.

## Reports

Every analysis draws its own charts as SVG, with no plotting library, and one command turns a
result into a single HTML file: what was run, the key numbers, the charts, the full tables and
the model file. The file has no script and no external address, so it opens offline, on a
phone or on paper.

```text
kerteriz report examples/project_cost/model.yaml --seed 1 -o project_cost.html
kerteriz chart examples/project_cost/model.yaml --kind tornado --seed 1 -o tornado.svg
```

```python
from pathlib import Path

from kerteriz import Model, simulate
from kerteriz.report import build_report

result = simulate(Model.from_yaml("examples/project_cost/model.yaml"), seed=1)
result.chart("total", kind="tornado").save("tornado.svg")
Path("project_cost.html").write_text(build_report(result), encoding="utf-8")
```

See [docs/reports.md](docs/reports.md) for every chart, the report contents and a gallery.

## License

Apache-2.0. See [LICENSE](LICENSE).
