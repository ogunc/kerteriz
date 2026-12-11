# Command line

Everything kerteriz does on a file can be done from a terminal with one command. The output
is plain text for a person or, with `--json`, one JSON document for a program or an AI agent.
The command line is a thin layer over the Python library: it reads the files, calls the same
functions described in the other documents and prints what they return, so a command and the
Python call with the same seed give the same numbers.

The `kerteriz` command comes with the package (`python -m kerteriz` works too). The examples
below run from the root of the repository on the files in [examples](../examples).

```console
$ kerteriz --help
usage: kerteriz [-h] [--json] [--quiet] [--debug] [--version] COMMAND ...

Risk and decision analysis under uncertainty, from the command line.

options:
  -h, --help         show this help message and exit

output:
  --json             print one JSON document to stdout and nothing else
  --quiet            print no report; errors and requested text (schema, DOT,
                     YAML) still print
  --debug            show a traceback on errors
  --version          print the version

commands:
  COMMAND
    validate         Check a model, tree, diagram or schedule file
    schema           Print the JSON Schema of a file kind
    simulate         Simulate a model, schedule or tree file
    show             Summarize a saved result folder
    sensitivity      Which inputs drive an output
    optimize         Find the best decisions of a model
    solve            Solve a decision tree or influence diagram
    schedule         Critical path and schedule risk
    import-schedule  Convert a project plan (XML exchange format or XER) to a
                     schedule YAML file
    fit              Fit distributions to a column of a data file
    describe         Describe the columns of a data file
    forecast         Forecast a time series (needs kerteriz[stats])
    predict          Learn to predict a column from the others (needs
                     kerteriz[predict])
    report           Write a self contained HTML report of a result
    chart            Draw one chart of a result as SVG
    mcp              Serve kerteriz to AI agents over the Model Context
                     Protocol (stdio; needs kerteriz[mcp])
    ui               Open the web app with the local engine: this computer's
                     Python runs the analyses

Exit codes: 0 success, 1 failure while running, 2 invalid input. Run 'kerteriz
COMMAND --help' for the options of a command.
```

## Conventions

**Options on every command.** `--json` prints one JSON document on stdout and nothing else.
`--quiet` prints no report: a command that only checks or saves something prints nothing when
it succeeds, while text you asked for (a schema, DOT text, YAML on stdout) still prints.
`--debug` adds the Python traceback to an error. `--version` prints the version. The options
can go before or after the command name.

**Files.** A YAML file is recognized by its top level keys: `tree` makes it a decision tree,
`nodes` an influence diagram, `tasks` a schedule, `inputs` or `outputs` a model. A file that
matches none or more than one of them is refused with the keys it has. Data files are CSV or
Parquet. Lists of names or numbers are written with commas: `--columns a,b`,
`--percentiles 10,50,90`.

**Seeds.** Every command that samples takes `--seed`. Without it a seed is drawn and printed,
so any run can be repeated exactly.

**Optional extras.** `sensitivity --kind sobol` needs `pip install kerteriz[sobol]`,
`forecast` needs `kerteriz[stats]` and `predict` needs `kerteriz[predict]`. Without them the
command fails with exit code 1 and names the install command.

## Exit codes

| Code | Meaning |
|---|---|
| 0 | Success. |
| 1 | A failure while running: the input was valid but the analysis could not finish (for example a sampled duration below zero, Sobol indices on correlated inputs, too few rows to train on), or an optional extra is missing. |
| 2 | Invalid input: a file that does not exist, is not valid YAML or does not validate, a file of the wrong kind, an unknown column, output or parameter, or a bad option. |

An error is one line on stderr starting with `error:`, and nothing is written to stdout:

```console
$ kerteriz validate examples/missing.yaml; echo "exit $?"
error: file not found: examples/missing.yaml
exit 2
```

## The --json contract

With `--json`, stdout holds exactly one JSON document, on success and on failure, and stderr
stays empty unless `--debug` adds a traceback there. On success the document is an object
with `command` (the command name), the fields of that command listed in its section below,
and `warnings` (a list of the warning messages the run raised, often empty). On failure it is
`{"error": {"type": ..., "message": ...}}` with the same exit code as in text mode: `type`
names the kind of error (`FileNotFoundError`, `UsageError`, `ImportError`, `ModelError`, ...)
and `message` is the one line text.

Tables are lists of records, one object per row; a table indexed by name (variables, tasks,
methods) has the index as the first field of each record (`variable`, `task`, `method`). NaN
and infinities are written as `null`, dates and times as ISO 8601 text, and NumPy numbers as
plain numbers.

```console
$ kerteriz --json validate examples/drill_or_not/tree.yaml
{
  "command": "validate",
  "file": "examples/drill_or_not/tree.yaml",
  "kind": "tree",
  "name": "drill_or_not",
  "counts": {
    "parameters": 5,
    "decision_nodes": 4,
    "chance_nodes": 4,
    "end_points": 9
  },
  "warnings": []
}
$ kerteriz --json validate examples/missing.yaml; echo "exit $?"
{
  "error": {
    "type": "FileNotFoundError",
    "message": "file not found: examples/missing.yaml"
  }
}
exit 2
```

## For scripts and agents

- Always pass `--json` and read the exit code first: 0 means the document holds the result,
  1 and 2 mean it holds `error`. Never parse the text output; its layout may change.
- Pass `--seed` so a result can be repeated and checked; the seed used is in the document
  either way (`run.seed`, `seed`).
- Run `kerteriz validate FILE --json` before anything else on a file you wrote, and
  `kerteriz schema KIND` to get the JSON Schema to write it against.
- Commands only read their input files. They write only where told to: `--save DIR`,
  `import-schedule -o FILE`.
- `show` reads a saved predictor's `info.json` only; it never loads the saved model, which
  can run code.

## validate

`kerteriz validate FILE` loads a model, tree, diagram or schedule file, checks it and prints
its kind, name and counts. JSON fields: `file`, `kind`, `name`, `counts`.

```console
$ kerteriz validate examples/production_mix/model.yaml
valid model file: examples/production_mix/model.yaml
name: production_mix
inputs: 7
outputs: 10
decisions: 4
constraints: 2
$ kerteriz validate examples/drill_or_not/diagram.yaml
valid diagram file: examples/drill_or_not/diagram.yaml
name: drill_or_not
parameters: 5
decision nodes: 2
chance nodes: 2
value nodes: 2
$ kerteriz validate examples/small_build/schedule.yaml
valid schedule file: examples/small_build/schedule.yaml
name: small_build
parameters: 2
tasks: 14
risks: 2
```

## schema

`kerteriz schema KIND` prints the JSON Schema of `model`, `tree`, `diagram` or `schedule`
files, the same as the files in [docs](.). JSON fields: `kind`, `schema`.

```console
$ kerteriz schema tree | head -6
{
  "$defs": {
    "BranchSpec": {
      "additionalProperties": false,
      "description": "A branch of a decision or chance node. Without ``node`` it is an end point.",
      "properties": {
```

## simulate

`kerteriz simulate FILE [-n N] [--method lhs|mc] [--seed S] [--probability EXPR]...
[--percentiles 10,50,90] [--save DIR]` simulates a model, a schedule or a decision tree
(`--mode policy|reoptimize` for trees, see [decision-trees.md](decision-trees.md)). It prints
the run information with the seed, the summary of every input and output and the probability
of each `--probability` condition. `-n` defaults to 10 000 samples and `--method` to Latin
hypercube sampling. `--save DIR` writes the result folder described in
[simulation.md](simulation.md). JSON fields: `file`, `kind`, `run` (the run information),
`summary` (one record per variable with every statistic), `probabilities` (condition to
probability) and `saved`.

```console
$ kerteriz simulate examples/project_cost/model.yaml --seed 1 --probability "total > 250" --save out/cost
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

saved: out/cost
```

## show

`kerteriz show DIR` summarizes a folder written by `--save`: a simulation (from `simulate`,
`schedule --simulate`), an optimization (from `optimize`) or a predictor (from `predict`).
JSON fields: `folder`, `type` (`simulation`, `optimization` or `predictor`) and, for a
simulation, `run` and `summary`; for an optimization, `run`; for a predictor, `info`.

```console
$ kerteriz show out/cost
saved simulation: out/cost
model: project_cost
samples: 10000 (lhs), seed 1

               mean      std     min      p5     p10     p25     p50     p75     p90     p95     max
variable                                                                                            
labour          105  12.6779 80.2437 86.3059 89.0461 95.1265 103.824 113.746 122.727 127.732 146.481
material    50.0001  4.99961 31.3375 41.7778 43.5943 46.6283 50.0002 53.3724 56.4072 58.2237 69.0724
delay        2.4665  2.72294       0       0       0       0       2       4       6       8      26
total       185.831  37.4231 113.442 139.768 146.615 159.791 178.666 203.257 233.449 257.933 485.699
over_budget   0.275 0.446537       0       0       0       0       0       1       1       1       1
```

## sensitivity

`kerteriz sensitivity FILE --output NAME [--kind result|tornado|sobol] [-n N] [--seed S]`
shows which inputs drive an output ([sensitivity.md](sensitivity.md)). `result` (default)
simulates the file (model, schedule or tree) and ranks the inputs by rank regression on the
samples; `tornado` moves each input of a model alone from its 10th to its 90th percentile;
`sobol` computes variance based indices for a model with independent inputs (`-n` is then the
base sample size, default 1024). `FILE` may also be a folder saved by `simulate --save`:
`result` then ranks the inputs on its samples without simulating again (no `-n` or `--seed`),
and `tornado` and `sobol` use its `model.yaml`. JSON fields: `file`, `output`, `method`,
`table` and, as they apply, `n`, `seed`, `evaluations`, `r_squared` and `r_squared_rank`.

```console
$ kerteriz sensitivity examples/project_cost/model.yaml --output total --seed 1
sensitivity of total from 10000 samples, seed 1
R squared: 1 (values), 0.943863 (ranks)

   input  spearman      src     srrc  contribution  signed_contribution note
   delay  0.831187 0.909514 0.837689      0.787686             0.787686     
  labour  0.473012 0.338774 0.404653      0.183803             0.183803     
material  0.352518 0.133597 0.159371     0.0285107            0.0285107     
$ kerteriz sensitivity examples/project_cost/model.yaml --output total --kind tornado
tornado of total: each input alone from its P10 to its P90

   input  low_value  high_value    base   swing note  input_low  input_base  input_high
   delay    153.826     228.826 178.826      75               0           2           6
  labour    164.044     197.727 178.826 33.6835         89.0435     103.826     122.727
material    172.418     185.234 178.826 12.8155         43.5922          50     56.4078
$ kerteriz sensitivity examples/order_quantity/model.yaml --output profit --kind sobol -n 256 --seed 1
Sobol indices of profit: n 256, 1536 evaluations, seed 1

    input      first  first_conf       total  total_conf
   demand   0.686104    0.161408    0.694382    0.108332
    price   0.286221   0.0999237    0.289137   0.0559529
unit_cost  0.0372899   0.0356706   0.0418247  0.00755885
  salvage 0.00202902  0.00506169 0.000720863 0.000239624
```

## optimize

`kerteriz optimize FILE [--method evolution|local] [--seed S] [--save DIR]` searches the
decisions of a model for the best objective within its constraints, as set in the model's
`optimize` section ([optimization.md](optimization.md)). `--frontier RISK [--points K]`
traces the efficient frontier against a risk measure such as `std(profit)` instead. JSON
fields: `file`, `result` (decisions, objective, constraints, feasible, method, seed and the
rest of the run information) and `saved`; with `--frontier`, `risk` and `frontier`.

```console
$ kerteriz optimize examples/production_mix/model.yaml --seed 1
model: production_mix
method: evolution, seed 1, 2993 evaluations
objective: profit (maximize) = 6398.93
feasible: True
decisions:
  units_a = 120
  units_b = 71
  units_c = 26
  supplier = 3
constraints:
          expression  left  right  satisfied  slack
machine_hours <= 400   400    400       True      0
 labour_hours <= 300 278.5    300       True   21.5
message: found a feasible solution; differential evolution: Optimization terminated successfully.
$ kerteriz optimize examples/order_quantity/model.yaml --seed 1 --frontier "std(profit)" --points 4
efficient frontier of order_quantity: risk std(profit), 4 points

 risk_limit        risk  objective  feasible  dominated  order_quantity
          0 9.95661e-07 8.0687e-06      True      False     1.15265e-06
    292.066     292.067    2204.78      True      False         316.849
    584.133     584.133    2972.14      True      False         455.041
    876.199     876.199    3152.68      True      False          552.49
```

## solve

`kerteriz solve FILE` rolls back a decision tree or influence diagram
([decision-trees.md](decision-trees.md), [influence-diagrams.md](influence-diagrams.md)) and
prints the value, the policy and the rendered tree. `--set NAME=VALUE` overrides a parameter
for this run (repeatable), `--risk-tolerance R` solves with an exponential utility and reports
certainty equivalents, `--information EVENT` adds the value of perfect information on a chance
node, `--control EVENT` (trees only) the value of choosing its outcome, and `--dot` prints only
the DOT text of the solved tree (of the diagram for a diagram file). JSON fields: `file`,
`kind`, `name`, `objective`, `value`, `utility`, `risk_tolerance`, `parameters`, `policy`,
`nodes`, `information` (`event`, `value_with`, `value_without`, `difference`, `outcomes`) and
`control` (the same, with `best_outcome`); with `--dot`, `dot`. With `--control "Test result"`
the example adds `value of control of Test result: 62.6182 (choosing good: value 101.818,
without 39.2)`.

```console
$ kerteriz solve examples/drill_or_not/tree.yaml --information Oil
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

value of information on Oil: 56.32 (value with it 95.52, without 39.2)
$ kerteriz solve examples/drill_or_not/diagram.yaml --set p_oil=0.5 --risk-tolerance 200
diagram: drill_or_not (maximize)
value: 33.4983 (certainty equivalent)
parameters set: p_oil = 0.5

policy:
                                  node       choice   value  probability                          alternatives
                                  Test seismic_test 33.4983            1 seismic_test 33.4983, no_test 18.2436
Drill | Test=seismic_test, Result=good        drill 89.1647          0.5          drill 89.1647, walk_away -10
 Drill | Test=seismic_test, Result=bad    walk_away     -10          0.5         drill -49.2068, walk_away -10
Drill | Test=no_test, Result=no_result        drill 18.2436            0            drill 18.2436, walk_away 0

drill_or_not (maximize), value 33.4983 (certainty equivalent, exponential utility, risk tolerance 200)
Test [decision] = 33.4983
  * seismic_test  value -10 -> Result | Test=seismic_test [chance] = 33.4983
      - good  p=0.5  value 0 -> Drill | Test=seismic_test, Result=good [decision] = 89.1647
          * drill  value 0 -> Oil | Test=seismic_test, Result=good, Drill=drill [chance] = 89.1647
              - oil  p=0.8  value 180 -> end = 170
              - dry  p=0.2  value -70 -> end = -80
          - walk_away  value 0 -> end = -10
      - bad  p=0.5  value 0 -> Drill | Test=seismic_test, Result=bad [decision] = -10
          - drill  value 0 -> Oil | Test=seismic_test, Result=bad, Drill=drill [chance] = -49.2068
              - oil  p=0.2  value 180 -> end = 170
              - dry  p=0.8  value -70 -> end = -80
          * walk_away  value 0 -> end = -10
  - no_test  value 0 -> Drill | Test=no_test, Result=no_result [decision] = 18.2436
      * drill  value 0 -> Oil | Test=no_test, Result=no_result, Drill=drill [chance] = 18.2436
          - oil  p=0.5  value 180 -> end = 180
          - dry  p=0.5  value -70 -> end = -70
      - walk_away  value 0 -> end = 0
$ kerteriz solve examples/drill_or_not/diagram.yaml --dot
digraph "drill_or_not" {
  rankdir=LR;
  "Test" [shape=box];
  "Oil" [shape=ellipse];
  "Result" [shape=ellipse];
  "Drill" [shape=box];
  "TestCost" [shape=diamond];
  "Profit" [shape=diamond];
  "Test" -> "Result";
  "Oil" -> "Result";
  "Test" -> "TestCost";
  "Drill" -> "Profit";
  "Oil" -> "Profit";
  "Test" -> "Drill" [style=dashed];
  "Result" -> "Drill" [style=dashed];
}
```

## schedule

`kerteriz schedule FILE` prints the baseline critical path of a schedule
([schedule.md](schedule.md)): project duration, finish date, cost, critical tasks and the
table of early and late dates. `--simulate [-n N] [--seed S] [--save DIR]` also simulates it
and prints the duration and finish date percentiles, the probability of finishing within the
baseline and the task table sorted by cruciality. JSON fields: `file`, `name`, `baseline` and,
with `--simulate`, `simulation` (`run`, `duration`, `finish_dates`, `baseline_probability`,
`tasks` with every column, `saved`).

```console
$ kerteriz schedule examples/small_build/schedule.yaml --simulate --seed 1
schedule: small_build
baseline duration: 104.5 working days, finish 2027-07-26
baseline cost: 213400
critical path: design -> permits -> site_prep -> foundation -> framing -> roofing -> drywall -> finishes -> handover

               duration  early_start  early_finish  late_start  late_finish  total_float  critical
task                                                                                              
design               10            0            10           0           10            0      True
permits              20           10            30          10           30            0      True
site_prep       5.66667           30       35.6667          30      35.6667            0      True
foundation      17.3333      37.6667            55     37.6667           55            0      True
framing         18.8333           55       73.8333          55      73.8333            0      True
roofing               7      73.8333       80.8333     73.8333      80.8333            0      True
order_windows   58.2571           10       68.2571     18.2429         76.5      8.24294     False
windows         4.33333      73.8333       78.1667        76.5      80.8333      2.66667     False
plumbing        8.33333           65       73.3333        71.5      79.8333          6.5     False
electrical      7.33333           67       74.3333        73.5      80.8333          6.5     False
drywall         10.3333      80.8333       91.1667     80.8333      91.1667            0      True
finishes        13.3333      91.1667         104.5     91.1667        104.5            0      True
cleanup               3      96.1667       99.1667       101.5        104.5      5.33333     False
handover              0        104.5         104.5       104.5        104.5            0      True

simulation: 10000 samples, seed 1
duration: p10 100.87, p50 108.322, p80 114.287, p90 117.494
finish: p10 2027-07-20, p50 2027-07-30, p80 2027-08-09, p90 2027-08-12
probability of finishing within the baseline: 0.27

               mean_duration  criticality   cruciality  finish_p50  finish_p80
task                                                                          
foundation           18.5377       0.7827     0.525424     56.4787     59.9361
roofing              8.20433       0.7786      0.39806     83.2091     88.8626
framing              18.8333       0.7827      0.32182     75.2187     79.7386
finishes             13.3333            1     0.252901     108.322     114.287
design                  10.5            1     0.194264     10.3825     11.6256
drywall              10.3333            1     0.174106     94.9995      100.75
site_prep            5.66666       0.7827    0.0846762     36.0756     37.4796
order_windows        60.5861       0.2173    0.0808536     70.5604     78.5927
windows              4.33333       0.2207   0.00389818       81.58     86.6408
electrical           7.33333       0.0007  4.60151e-06     76.4374     79.9644
plumbing             8.33334       0.0007 -2.55361e-06     74.7745     78.3915
permits                   20       0.7827          n/a     30.3825     31.6256
cleanup                    3            0          n/a         103      108.75
handover                   0            1          n/a     108.322     114.287
```

## import-schedule

`kerteriz import-schedule FILE [-o OUT.yaml] [--project ID] [--uncertainty LOW,MODE,HIGH]`
reads a project plan in the XML exchange format (`.xml`) or XER (`.xer`) and writes a schedule
YAML file ([Importing a plan](schedule.md#importing-a-plan)). It prints the import report,
what was read and what was not carried over. Without `-o` the YAML goes to stdout and the
report to stderr, so the YAML can be redirected. `--project` picks one project of an XER file
that holds several; `--uncertainty 0.9,1,1.3` gives every fixed duration a PERT estimate at
those factors. JSON fields: `file`, `report`, `schedule` (the schedule as a mapping) and
`output`.

```console
$ kerteriz import-schedule tests/data/plan.xer --uncertainty 0.9,1,1.3 -o out/plan.yaml
project: House extension
format: XER
read: 10 tasks (1 milestone), 11 links
skipped tasks: 1 WBS summary, 1 level of effort
skipped links: 1 to a skipped task, 1 from a skipped task
not carried over: 6
  - activity A-1050 ('Framing'): the constraint start on or after 2027-05-03 is not carried over
  - activity A-1070 ('Electrical'): its own calendar 'Six day week' is not carried over; the project's default calendar is used
  - 1 resource(s) and 1 assignment(s) are not carried over
  - resource costs (1 assignment cost(s)) are not carried over; only expenses are
  - the FS link from the skipped task 'Structure' (2004) to 'Site security' (A_1090) is dropped
  - the SS link from 'Design' (A_1000) to the skipped task 'Site supervision' (2012) is dropped

written: out/plan.yaml
$ kerteriz schedule out/plan.yaml --simulate --seed 1 --quiet; echo "exit $?"
exit 0
```

## fit

`kerteriz fit DATA --column C [--candidates a,b] [--criterion aic|bic|ks] [--refit best|all]`
fits candidate distributions to a column ([fitting.md](fitting.md)), prints the ranking and
the best fit as a line to paste into the `inputs` of a model file. Missing values are dropped
and counted. Above 200000 values the families are fitted to a random subsample; `--refit best`
fits the best one again to all values, `--refit all` every family. JSON fields: `data`,
`column`, `n`, `dropped`, `criterion`, `table`, `best_name`, `best` (the distribution as a
mapping) and, for a column fitted on a subsample, `subsample` (size, seed, refit, the
families refitted, and the best family's test statistic and p value on all values).

```console
$ kerteriz fit examples/project_cost/data/history.csv --column delay_days
fit of delay_days: 30 values, ranked by aic

                  rank  k  log_likelihood     aic     bic        ks  test   p_value skipped
family                                                                                     
negative_binomial    1  2        -62.3654 128.731 131.533 0.0213894  chi2  0.845177        
poisson              2  1        -72.7733 147.547 148.948  0.181799  chi2 0.0519998        

best: negative_binomial; as a model input:
delay_days: {type: negative_binomial, mean: 2.466666666666667, dispersion: 1.2296195696723424}
```

## describe

`kerteriz describe DATA [--columns a,b]` summarizes the columns of a data file
([statistics.md](statistics.md)). JSON fields: `data`, `numeric`, `categorical`.

```console
$ kerteriz describe examples/site_productivity/data.csv --columns output_m2,crew_size,shift
Numeric columns (mean interval at 95%):
           count  missing  mean   std  min    q1  median    q3   max  skewness  kurtosis  mean_low  mean_high
column                                                                                                       
output_m2    120        0 75.85 18.04 33.9 63.72   76.55 88.33 116.1  -0.04309   -0.5012     72.59      79.11
crew_size    120        0 8.233 2.496    4     6       8 10.25    12   -0.1322    -1.179     7.782      8.685

Other columns:
        count  missing  distinct most_frequent  frequency
column                                                   
shift     120        0         3           day         49
```

## forecast

`kerteriz forecast DATA --value C [--time T] [--horizon H] [--method M] [--seed S]` forecasts
a time series ([forecasting.md](forecasting.md)) and prints the summary, the forecast table
and the holdout accuracy of every method. Needs `kerteriz[stats]`. JSON fields: `data`,
`value`, `chosen`, `seed`, `text`, `table`, `accuracy`.

```console
$ kerteriz forecast examples/monthly_demand/data.csv --value demand --time month --horizon 6 --seed 7
Forecast of demand from 72 values: 6 monthly steps, 2025-01-01 to 2025-06-01.
Method: ets, ETS(A,A,A) (lowest scaled error on the holdout).
Holdout of the last 6 values: scaled error 0.339, seasonal naive 1.32 (1 is the typical one step error of the seasonal naive method on the fitted part).
Step 1 (2025-01-01): 790.9, 95% interval 756.8 to 824.9.
Step 6 (2025-06-01): 850.1, 95% interval 816 to 884.1.
The residuals keep some autocorrelation (Ljung-Box p = 0.033); the intervals may be too narrow.

forecast:
 step       time    mean   lower   upper
    1 2025-01-01 790.864 756.809 824.919
    2 2025-02-01 826.012 791.957 860.067
    3 2025-03-01 857.862 823.807 891.917
    4 2025-04-01 858.964 824.909 893.019
    5 2025-05-01  852.53 818.475 886.584
    6 2025-06-01 850.063 816.008 884.117

accuracy on the holdout:
                                               model     mae    rmse    mape     mase  chosen  near_tie skipped note
method                                                                                                              
ets                                       ETS(A,A,A) 16.2866 24.3149 2.27661 0.339055    True     False             
arima             ARIMA(1,0,0)(0,1,1)[12] with drift 17.2103 25.1009 2.39317 0.358285   False     False             
naive                                     last value   44.85 56.8488 6.30323 0.933691   False     False             
drift           last value plus average change 4.343 58.6031 70.6606 8.19107     1.22   False     False             
seasonal_naive            value one season (12) back 63.6167 69.8358 8.38084  1.32438   False     False             
```

## predict

`kerteriz predict DATA --target C [--features a,b] [--seed S] [--save DIR]` trains a predictor
of one column from the others ([prediction.md](prediction.md)) and prints the summary, the
cross validation comparison and the test metrics. Needs `kerteriz[predict]`. The text leaves
out the fit times, which vary from run to run; the JSON document keeps them. JSON fields:
`data`, `target`, `kind`, `features`, `dropped`, `chosen`, `metric`, `seed`, `text`,
`comparison`, `test` and `saved`.

```console
$ kerteriz predict examples/site_productivity/data.csv --target output_m2 --features crew_size,experience_years,temperature_c,shift --seed 7
Prediction of output_m2 (regression) from 4 column(s): crew_size, experience_years, temperature_c, shift.
Rows: 96 for training (24 of them also held out for the intervals), 24 for the test, 0 with a missing target set aside.
Method: linear (lowest cross validated root mean squared error over 5 folds; seed 7).
Test: root mean squared error 6.991 (baseline 18.78), mean absolute error 5.72 (baseline 14.92), R squared 0.855.
Top drivers: crew_size, experience_years, temperature_c.

cross validation (rmse, lower is better):
          cv_mean   cv_std  chosen note
method                                 
linear    5.86021  1.04073    True     
neural     6.4099   1.1002   False     
boosting  7.94557 0.719216   False     
forest    8.35264  1.35566   False     
baseline  18.1619  1.96204   False     

test:
  n: 24
  mae: 5.71984
  rmse: 6.99056
  r_squared: 0.854644
  baseline_mae: 14.9153
  baseline_rmse: 18.7821
  baseline_r_squared: -0.0492919
```

## report

`kerteriz report SOURCE [-o OUT.html] [--title T] [-n N] [--seed S] [--method lhs|mc]` writes
one self contained HTML file: what was run, the key numbers, the charts, the full tables and the
file text, with inline CSS and SVG, no script and no external address
([reports.md](reports.md)). `SOURCE` is a model, tree, diagram or schedule file, or a folder
saved by `simulate`, `optimize` or `predict`. A model or schedule is simulated first (`-n`,
default 10000); `-n` and `--seed` are refused for a tree, a diagram or a saved folder. Without
`-o` the HTML goes to stdout (in the JSON document, to `html`). JSON fields: `source`, `kind`,
`title`, `charts` (how many), `bytes`, `output` and, without `-o`, `html`.

```text
$ kerteriz report examples/small_build/schedule.yaml --seed 1 -o build.html
report: Schedule risk of small_build (schedule, 4 charts, 46,443 bytes)
written: build.html
```

This example is not checked by the docs test: the byte count changes with the time and the
version recorded in the report.

## chart

`kerteriz chart SOURCE --kind K [--name N] [-o OUT.svg] [--title T] [-n N] [--seed S]` draws one
chart as SVG. The kinds are those of the source: `histogram`, `cumulative`, `overlay`,
`convergence`, `tornado`, `contribution`, `spider` and `scatter` for a model or saved
simulation; `tree` and `risk_profile` for a tree; `diagram`, `tree` and `risk_profile` for a
diagram; `plan`, `bars`, `criticality` and `finish` for a schedule, which also takes the
simulation kinds (`plan` is the baseline without simulating, so it takes no `-n` or `--seed`);
`history` for a saved optimization and `comparison` for a saved predictor. `--name` picks the
variable (default: the first output); `scatter` takes `X,Y` and `overlay` takes
`A,B,...`. Without `-o` the SVG goes to stdout. JSON fields: `source`, `kind`, `title`,
`bytes`, `data` (the numbers drawn, as records), `output` and, without `-o`, `svg`.

```console
$ kerteriz chart examples/project_cost/model.yaml --kind tornado --name total --seed 1 -o tornado.svg
chart: Tornado of total (tornado, 4,108 bytes)
written: tornado.svg
$ kerteriz chart examples/drill_or_not/tree.yaml --kind histogram; echo "exit $?"
error: a tree has the chart kinds tree, risk_profile; got 'histogram'
exit 2
```

## mcp

`kerteriz mcp --root DIR [--max-samples N] [--max-evaluations N]` serves every command above
to AI agents over the Model Context Protocol (stdio), with the same JSON documents, and reads
and writes only inside `DIR`. It needs `pip install kerteriz[mcp]`; see [mcp.md](mcp.md).

## ui

`kerteriz ui [--root DIR] [--no-browser]` opens the [web app](web.md) with the local engine:
it serves the page on 127.0.0.1, on a free port, prints the address (with a secret the page
needs) and opens it in the default browser unless `--no-browser` is given. The analyses run in
this Python and read and write only inside `DIR` (default: the current folder). Ctrl+C stops it.
In this version it serves the site built in a source checkout (`web/dist`); without one it
says so and exits with code 2. See [ui.md](ui.md).
