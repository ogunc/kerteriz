# Schedule and cost risk

A project schedule is a text file of tasks with uncertain durations, the links between them,
risk events and costs. kerteriz computes the critical path, simulates the schedule and answers
three questions: when will the project finish, what will it cost, and which tasks drive it.

## The schedule file

```yaml
name: small_build
start: 2027-01-04                 # optional
calendar:                          # optional, default Monday to Friday, no holidays
  working_days: [mon, tue, wed, thu, fri]
  holidays: [2027-01-01]
parameters:
  day_rate: 1200
tasks:
  design:
    duration: {type: pert, low: 8, mode: 10, high: 15}
    planned: 10
    cost: {fixed: 5000, per_day: day_rate}
  permits:
    duration: 20
    after: [design]
  foundation:
    duration: {type: triangular, low: 12, mode: 15, high: 25}
    after: [{task: permits, type: FS, lag: 2}]
  handover:
    duration: 0                    # milestone
    after: [foundation]
risks:
  - name: heavy_rain
    probability: 0.3
    delay: {type: uniform, low: 2, high: 6}
    cost: 4000
    affects: [foundation]
correlations:
  pairs:
    - {between: [design, foundation], value: 0.4}
```

| Key | Required | Content |
|---|---|---|
| `name` | yes | Schedule name. |
| `description` | no | Free text. |
| `start` | no | Start date, `YYYY-MM-DD`. Without it everything works in working day offsets and the date functions raise an error. |
| `calendar` | no | `working_days` (`mon` to `sun`, default Monday to Friday) and `holidays` (dates). |
| `parameters` | no | Names for numbers or distributions, used in duration and cost formulas. |
| `tasks` | yes | Tasks by name, see below. |
| `risks` | no | Risk events, see [Risks](#risks). |
| `correlations` | no | Rank correlations between task durations, the same section as in a [model file](correlation.md). |

Each task has:

| Key | Content |
|---|---|
| `duration` | Working days: a number (0 for a milestone), a distribution dict as for a [model input](distributions.md), or a formula over the parameters such as `2 * base_days`. |
| `planned` | Baseline duration. Default: the mean of the duration (a formula is evaluated with every uncertain parameter at its mean). |
| `after` | Predecessors. A name means finish to start with no lag; a dict `{task, type, lag}` gives the link type and a lag in working days, which may be negative. |
| `cost` | `{fixed, per_day}`, each a number, a distribution or a formula over the parameters; both default to 0. |
| `description` | Free text. |

The four link types say which ends of the two tasks are tied, with the lag added:

| Type | Meaning |
|---|---|
| `FS` | The task starts after the predecessor finishes. |
| `SS` | The task starts after the predecessor starts. |
| `FF` | The task finishes after the predecessor finishes. |
| `SF` | The task finishes after the predecessor starts. |

Task, risk and parameter names are identifiers, unique across the three kinds, and not
`duration` or `cost`, which name the project columns of a simulation. Loading checks the file
and names the culprit for an unknown predecessor, a task linked to itself, a cycle (listing
its tasks), an unknown task in a risk or in a correlation pair, a correlation on a task
without a duration distribution, a probability outside 0 to 1, an unknown link type, an
invalid day name or date, a negative duration and any unknown key. The JSON Schema of the
format is [schedule.schema.json](schedule.schema.json).

`Schedule.from_yaml(path)` and `Schedule.from_dict(d)` load a schedule; `to_dict()` and
`to_yaml(path)` write it back unchanged. The full example is
[examples/small_build/schedule.yaml](../examples/small_build/schedule.yaml): a house build of
14 tasks where the permits, site work and structure run in parallel with the long lead time of
the windows, with all four link types, rain and supplier risks, costs and a correlation
between the foundation and the framing, which the same crew builds.

## Baseline and critical path

```python
from kerteriz import Schedule

schedule = Schedule.from_yaml("examples/small_build/schedule.yaml")
baseline = schedule.critical_path()
print(baseline.table.round(2).to_string())
print(round(baseline.duration, 2), baseline.finish_date, baseline.cost)
print(baseline.critical_tasks)
```

```text
               duration  early_start  early_finish  late_start  late_finish  total_float  critical
task                                                                                              
design            10.00         0.00         10.00        0.00        10.00         0.00      True
permits           20.00        10.00         30.00       10.00        30.00         0.00      True
site_prep          5.67        30.00         35.67       30.00        35.67         0.00      True
foundation        17.33        37.67         55.00       37.67        55.00         0.00      True
framing           18.83        55.00         73.83       55.00        73.83         0.00      True
roofing            7.00        73.83         80.83       73.83        80.83         0.00      True
order_windows     58.26        10.00         68.26       18.24        76.50         8.24     False
windows            4.33        73.83         78.17       76.50        80.83         2.67     False
plumbing           8.33        65.00         73.33       71.50        79.83         6.50     False
electrical         7.33        67.00         74.33       73.50        80.83         6.50     False
drywall           10.33        80.83         91.17       80.83        91.17         0.00      True
finishes          13.33        91.17        104.50       91.17       104.50         0.00      True
cleanup            3.00        96.17         99.17      101.50       104.50         5.33     False
handover           0.00       104.50        104.50      104.50       104.50         0.00      True
104.5 2027-07-26 213400.0
['design', 'permits', 'site_prep', 'foundation', 'framing', 'roofing', 'drywall', 'finishes', 'handover']
```

`critical_path(durations=None)` runs a forward pass and a backward pass over the tasks in link
order with the baseline durations, or with `durations` (task name to working days) for the
tasks it names. Times are working day offsets from the start. Tasks without predecessors start
at 0, no task starts before 0, and the project duration is the latest finish. The table has,
per task, `duration`, `early_start`, `early_finish`, `late_start`, `late_finish`,
`total_float` (how far the task can slip without delaying the project) and `critical` (zero
total float). `critical_tasks` lists the critical tasks by start; `cost` is the baseline cost
without risks; `finish_date` is the calendar date of the finish.

Here the windows are ordered right after the design and need 58 days on average. With the
baseline durations they arrive 8 days before they are needed, so they are not critical.

## Simulation

```python
sim = schedule.simulate(n=10_000, seed=1)
summary = sim.result.summary(percentiles=(10, 50, 80, 90))
print(summary.loc[["duration", "cost"], ["mean", "p10", "p50", "p80", "p90"]].round(1))
print(f"probability of finishing within the baseline: {sim.baseline_probability:.3f}")
print(sim.finish_dates())
```

```text
              mean       p10       p50       p80       p90
variable                                                  
duration     108.9     100.9     108.3     114.3     117.5
cost      218390.4  206291.9  217427.8  226931.6  232070.3
probability of finishing within the baseline: 0.270
p10    2027-07-20
p50    2027-07-30
p80    2027-08-09
p90    2027-08-12
Name: finish_date, dtype: object
```

`simulate(n=10000, method="lhs", seed=None)` samples every uncertain quantity in one Latin
hypercube (or Monte Carlo) sample: parameters, durations, costs, risk occurrences, delays and
risk costs, with the correlations between durations. It adds the risk delays to the affected
durations and runs the critical path on all samples at once. A negative duration in any sample
raises an error naming the task: use a distribution bounded at 0, for example a normal with
`lower: 0`. The seed is recorded in `sim.result.info["seed"]`, and the same seed gives
identical samples.

`sim.result` is a [Result](simulation.md): its samples hold the uncertain parameters, one
column per task with its simulated duration (risk delays included), one 0/1 column per risk,
and the outputs `duration` (project, working days) and `cost` (project total). Summaries,
probabilities, convergence, sensitivity, tornado tables, `save`, `load` and `rerun` work as for
a model; the saved folder holds `schedule.yaml`.

`sim.baseline` is the baseline critical path and `sim.baseline_probability` the probability of
finishing within its duration: here barely more than one in four.

### The task table

```python
columns = ["mean_duration", "criticality", "correlation", "cruciality", "finish_p80"]
print(sim.tasks[columns].round(3).to_string())
```

```text
               mean_duration  criticality  correlation  cruciality  finish_p80
task                                                                          
foundation            18.538        0.783        0.671       0.525      59.936
roofing                8.204        0.779        0.511       0.398      88.863
framing               18.833        0.783        0.411       0.322      79.739
finishes              13.333        1.000        0.253       0.253     114.287
design                10.500        1.000        0.194       0.194      11.626
drywall               10.333        1.000        0.174       0.174     100.750
site_prep              5.667        0.783        0.108       0.085      37.480
order_windows         60.586        0.217        0.372       0.081      78.593
windows                4.333        0.221        0.018       0.004      86.641
electrical             7.333        0.001        0.007       0.000      79.964
plumbing               8.333        0.001       -0.004      -0.000      78.391
permits               20.000        0.783          NaN         NaN      31.626
cleanup                3.000        0.000          NaN         NaN     108.750
handover               0.000        1.000          NaN         NaN     114.287
```

`sim.tasks` has one row per task, sorted by `cruciality`:

| Column | Meaning |
|---|---|
| `mean_duration` | Mean simulated duration, risk delays included. |
| `criticality` | Share of samples in which the task is critical (zero total float). |
| `correlation` | Correlation of the task's duration with the project duration; `NaN` when the duration does not vary. |
| `cruciality` | `criticality * correlation`: how much the task's uncertainty moves the finish. |
| `start_mean`, `start_p10`, `start_p50`, `start_p80`, `start_p90` | Mean and percentiles of the early start. |
| `finish_mean`, `finish_p10`, ... | The same for the early finish. |

Read the three measures together. A task with criticality 1 and a fixed duration, such as the
permits, is always on the critical path but its duration varies in no sample, so it cannot
explain why one run finishes later than another: shortening it still moves the finish, but
there is no risk in it to manage. A task with a wide duration but low criticality hardly
matters, since slack absorbs it. A high cruciality marks the tasks whose uncertainty drives the
finish: here the foundation, then the roofing and framing that rain and the shared crew tie to
it. The windows are critical in about one sample in five, mostly when the supplier is late.

`sim.result.sensitivity("duration")` ranks the same drivers by rank regression, with the risks
and parameters as inputs too:

```python
table = sim.result.sensitivity("duration")
print(table[["input", "spearman", "contribution"]].head(6).round(3).to_string())
```

```text
           input  spearman  contribution
0     foundation     0.674         0.379
1  order_windows     0.307         0.126
2       finishes     0.246         0.119
3        framing     0.404         0.098
4        roofing     0.484         0.096
5         design     0.189         0.073
```

### Why the simulated mean exceeds the baseline

The baseline takes each duration at its mean, so it finishes at 104.5 working days, yet the
simulated mean is about 109. Part of the gap is the risks, which the baseline leaves out. The
rest comes from paths that merge: a task waits for the latest of its predecessors, and the
mean of a maximum is larger than the maximum of the means. When two paths of similar length
meet, each is late in some samples, and the later one always sets the pace. The effect needs no
skew and no risk:

```python
two_paths = Schedule.from_dict(
    {
        "name": "two_paths",
        "tasks": {
            "a": {"duration": {"type": "normal", "mean": 10, "std": 2}},
            "b": {"duration": {"type": "normal", "mean": 10, "std": 2}},
            "end": {"duration": 0, "after": ["a", "b"]},
        },
    }
)
merge = two_paths.simulate(n=10_000, seed=1)
print(merge.baseline.duration, round(merge.result.values("duration").mean(), 2))
print(merge.baseline_probability)
```

```text
10.0 11.14
0.248
```

Each path alone finishes within 10 days half the time; both must, which happens only a quarter
of the time, and the mean finish moves out by `2 / sqrt(pi) = 1.13` days. The more paths merge,
the larger the shift, which is why plans built from average durations are late more often than
not.

## Risks

A risk is a discrete event:

```yaml
risks:
  - name: heavy_rain
    probability: 0.3
    delay: {type: uniform, low: 2, high: 6}
    cost: 4000
    affects: [foundation, roofing]
```

In every sample the risk occurs with its `probability` (from 0 to 1). When it occurs, one
sampled `delay` (a number or a distribution, in working days; default 0) is added to the
duration of every task in `affects`, and one sampled `cost` (default 0) to the project cost.
Its 0/1 column in `sim.result.samples` shows where it occurred: its mean is the probability, and
`sim.result.probability("heavy_rain == 1 and duration > 110")` and the like answer joint
questions. A delay lengthens the task, so a `per_day` cost of the task grows with it.

## Costs

A task costs `fixed + per_day * duration`, with the simulated duration including risk delays.
`fixed` and `per_day` are numbers, distributions or formulas over the parameters, such as
`per_day: 1.5 * day_rate` or `fixed: 18 * steel_price` with an uncertain `steel_price`. The
project cost of a sample is the sum over the tasks plus the cost of every risk that occurred in
it. Time and cost are simulated together, so slow samples are expensive samples.

## Joint questions on time and cost

```python
result = sim.result
print(result.probability("duration <= 110 and cost <= 225000"))
print(result.probability("duration <= 110"), result.probability("cost <= 225000"))
print(result.correlation(names=["duration", "cost"]).round(3))
```

```text
0.5839
0.5968 0.7512
          duration   cost
duration     1.000  0.792
cost         0.792  1.000
```

The joint probability is not the product of the two: time and cost move together, so meeting
one makes meeting the other more likely. Conditions combine any columns: tasks, risks,
uncertain parameters, `duration` and `cost`.

## Dates and the calendar

Durations, lags and offsets count working days. Working day 0 is the first working day on or
after `start`; weekends (the days not in `working_days`) and `holidays` are skipped.

```python
print(schedule.date_at(0), schedule.date_at(20), schedule.date_at(20, finish=True))
print(schedule.date_at(19.5))
print(sim.finish_date(80))
gantt = sim.gantt(80)
print(gantt[["baseline_start_date", "baseline_finish_date", "p80_finish_date"]].to_string())
```

```text
2027-03-01 2027-03-30 2027-03-26
2027-03-30
2027-08-09
              baseline_start_date baseline_finish_date p80_finish_date
task                                                                  
design                 2027-03-01           2027-03-12      2027-03-16
permits                2027-03-15           2027-04-12      2027-04-14
site_prep              2027-04-13           2027-04-20      2027-04-22
foundation             2027-04-23           2027-05-17      2027-05-24
framing                2027-05-18           2027-06-11      2027-06-21
roofing                2027-06-14           2027-06-22      2027-07-02
order_windows          2027-03-15           2027-06-04      2027-06-18
windows                2027-06-14           2027-06-18      2027-06-30
plumbing               2027-06-01           2027-06-11      2027-06-18
electrical             2027-06-03           2027-06-14      2027-06-21
drywall                2027-06-23           2027-07-07      2027-07-20
finishes               2027-07-08           2027-07-26      2027-08-09
cleanup                2027-07-15           2027-07-19      2027-07-30
handover               2027-07-26           2027-07-26      2027-08-09
```

`date_at(offset)` gives the day on which a start at that offset falls: working day
`ceil(offset)`, so a fractional offset rounds up to the next working day. `date_at(offset,
finish=True)` gives the last day worked for a finish at that offset, working day
`ceil(offset) - 1`: a task of 20 days that starts on day 0 starts on the first day and ends on
the twentieth. In the example, 20 working days after Monday 1 March 2027 is 30 March, not 29
March, because 29 March is a holiday. `dates_at(offsets, finish=False)` maps several offsets.

`sim.finish_date(percentile)` is the finish date that the project meets with that probability,
`sim.finish_dates(percentiles=(10, 50, 80, 90))` a Series of them. `sim.gantt(percentile=80)`
gives, per task, the baseline start and finish and that percentile of the simulated start and
finish, as offsets and, with a start date, as dates (a milestone's dates are the day it
completes). Each percentile is taken per task, so the percentile columns are not one
consistent schedule; they show how far each task's dates can move. The tables are data only;
plotting is left to the caller. Without a start date the date functions raise an error that
says to add one.

## Python API

- `Schedule.from_yaml(path)`, `Schedule.from_dict(d)`, `to_dict()`, `to_yaml(path=None)`,
  `Schedule.json_schema()`
- `Schedule.name`, `start`, `task_names`, `risk_names`, `baseline_durations()`,
  `correlation()`
- `Schedule.critical_path(durations=None) -> CriticalPath` with `table`, `duration`,
  `critical_tasks`, `cost` and `finish_date`
- `Schedule.date_at(offset, finish=False)`, `Schedule.dates_at(offsets, finish=False)`
- `Schedule.simulate(n=10000, method="lhs", seed=None) -> ScheduleSimulation` with `result`,
  `tasks`, `baseline`, `baseline_probability`, `finish_date(percentile=80)`,
  `finish_dates(percentiles=(10, 50, 80, 90))` and `gantt(percentile=80)`
- `kerteriz.schedule.write_json_schema(path)`; errors are `ScheduleError`, a `ValueError`.
