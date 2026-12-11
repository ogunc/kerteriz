# Charts and reports

Every result can be seen. Each analysis draws its own charts, and one command turns a result
into a single HTML file that opens offline in any browser, on a phone or on paper.

- **Charts are SVG text** written by kerteriz itself, with no plotting library. They are
  small, sharp at any size, readable in a diff and the same bytes for the same result and
  seed on every supported Python version.
- **Reports are one HTML file** with the CSS and the charts inline. A report has no script, no
  link to another address and no web font: it loads nothing from a network and runs nothing,
  so it can be mailed, archived or opened on a machine without internet access.

## From the command line

```text
kerteriz report SOURCE [-o OUT.html] [--title T] [-n N] [--seed S] [--method lhs|mc]
kerteriz chart SOURCE --kind K [--name N] [-o OUT.svg] [--title T] [-n N] [--seed S]
```

`SOURCE` is a model, tree, diagram or schedule YAML file, or a folder saved by
`simulate --save`, `optimize --save` or `predict --save`. A model or schedule file is
simulated first (`-n`, default 10000, and `--seed`); a tree or diagram is solved with the values
in its file. Without `-o` the HTML or SVG goes to stdout.

```text
$ kerteriz report examples/small_build/schedule.yaml --seed 1 -o build.html
report: Schedule risk of small_build (schedule, 4 charts, 46,443 bytes)
written: build.html
$ kerteriz chart examples/project_cost/model.yaml --kind tornado --name total --seed 1 -o tornado.svg
chart: Tornado of total (tornado, 4,108 bytes)
written: tornado.svg
```

The chart kinds of a source:

| source | `--kind` |
| --- | --- |
| model file or saved simulation | `histogram`, `cumulative`, `overlay`, `convergence`, `tornado`, `contribution`, `spider`, `scatter` |
| tree file | `tree`, `risk_profile` |
| diagram file | `diagram`, `tree`, `risk_profile` |
| schedule file | `plan` (the baseline, not simulated), `bars`, `criticality`, `finish`, and the simulation kinds on the finish dates |
| saved optimization | `history` |
| saved predictor | `comparison` |

`--name` picks the variable (default: the first output); `scatter` takes two names, `X,Y`, and
`overlay` takes several, `A,B,...`. See [cli.md](cli.md#report) for the JSON documents. The MCP
server offers the same as the `report` and `chart` tools, writing `.html` and `.svg` files
inside its root only ([mcp.md](mcp.md)).

## From Python

```python
from pathlib import Path

import kerteriz as kz
from kerteriz.report import build_report

model = kz.Model.from_yaml("examples/project_cost/model.yaml")
result = kz.simulate(model, 10_000, seed=1)

Path("project_cost.html").write_text(build_report(result), encoding="utf-8")

result.save("runs/project_cost")  # a saved folder works too
Path("saved.html").write_text(build_report("runs/project_cost"), encoding="utf-8")
```

`build_report(source, title=None)` takes a saved folder or an analysis object: a `Result` or
`TreeSimulation`, an `OptimizationResult` or `Frontier`, a `DecisionTree` or
`InfluenceDiagram`, a `ScheduleSimulation`, a `Forecast`, a `FitResult`, a `Regression` or a
`Predictor`. It returns the HTML text.

### Single charts

Every result object has a `chart` method that returns a `Chart`:

```python
chart = result.chart("total", target=250)  # histogram with the share above 250
chart = result.chart("total", kind="tornado")
chart.save("tornado.svg")
chart.svg  # the SVG text
chart.data  # the numbers drawn, as a pandas DataFrame
```

| object | `chart(...)` |
| --- | --- |
| `Result` | `chart(name=None, kind="histogram", **options)`; kinds `histogram`, `cumulative`, `overlay`, `convergence`, `tornado`, `contribution`, `spider`, `scatter`; options `bins`, `percentiles`, `target`, `compare`, `style`, `statistic`, `steps`, `method`, `low`, `high`, `y`, `title` |
| `SobolResult` | `chart(title=None)`: first and total order indices |
| `FitResult` | `chart(kind="density", family=None, families=3, name=None, bins=None, title=None)`; kinds `density`, `quantile` |
| `OptimizationResult` | `chart(title=None)`: best objective by evaluation |
| `Frontier` | `chart(title=None)`: objective against risk |
| `DecisionTree` | `chart(kind="tree", solution=None, title=None)`; kinds `tree`, `risk_profile` |
| `Solution` | `chart(title=None)`: risk profile of the policy |
| `InfluenceDiagram` | `chart(kind="diagram", parameters=None, title=None)`; kinds `diagram`, `tree`, `risk_profile` |
| `Schedule` | `chart(title=None)`: the baseline plan, a bar per task with the critical tasks, the float and the milestones marked, without simulating |
| `ScheduleSimulation` | `chart(kind="bars", percentile=80, title=None)`; kinds `bars`, `criticality`, `finish` |
| `Forecast` | `chart(kind="forecast", title=None)`; kinds `forecast`, `holdout` |
| `Regression` | `chart(intercept=False, title=None)`: coefficients with confidence intervals |
| `Predictor` | `chart(kind="importance", title=None)`; kinds `importance`, `comparison` |

`chart.data` holds what the chart shows, never the raw samples: bin edges and counts, quantile
points, bar values. A histogram of a million samples is no larger than one of a thousand.

### Notebooks

A `Chart` shows itself in a notebook (it has `_repr_svg_`), so the last line of a cell can be
`result.chart("total")`. A report can be shown in a notebook with
`IPython.display.HTML(build_report(result))`.

## What a report holds

1. A header with the kerteriz mark, the kind of analysis and the title.
2. **What was run**: the file, the model, the method, the sample count and the seed, the
   kerteriz version and the time, so the run can be repeated.
3. **Key numbers**: the main results, such as the mean and percentiles of each output, the
   chance of a target, the expected value of the best decision or the chosen method.
4. **Charts**, each with a one-sentence caption that says what is drawn, not what it means.
5. **Tables**: the full summaries, such as every percentile, the sensitivity ranking or the
   schedule's task table.
6. **File**: the text of the model, tree, diagram or schedule file, in a collapsed block.

| report of | charts |
| --- | --- |
| simulation | a histogram of each numeric output (up to 4); for the first output the cumulative distribution, convergence, tornado and contribution; a scatter of the correlated input pair with the strongest requested correlation, when the model has correlations |
| optimization | search history |
| frontier | frontier |
| tree | tree, risk profile |
| diagram | diagram, decision tree, risk profile |
| schedule | bars, criticality, finish dates, and a histogram of the cost when tasks have costs |
| forecast | forecast, holdout |
| fit | density, quantile plot |
| regression | coefficients |
| predictor | comparison, importance (a saved predictor: comparison only) |

The page follows the reader's light or dark setting, fits a phone screen (wide tables scroll
sideways) and prints with each section on its own page.

## The offline guarantee

- No `<script>`, no event handler attribute, no `javascript:` address.
- No `http` and no `//` anywhere, except the SVG namespace that marks inline SVG.
- No external stylesheet, image or font: the CSS is inline and text uses the reader's system
  fonts.
- Every name and value from a file is escaped, so a model named `<script>` shows that text and
  runs nothing.

tests/test_report.py checks all of this for a report of every kind built from the examples.

## Colours and accessibility

Charts use CSS variables with a light and a dark palette chosen by `prefers-color-scheme`,
built on the kerteriz navy `#0E2A47` and amber `#F5A524` and a colour-blind-safe set for further
series. Colour never carries meaning alone: series also differ by dash pattern, hatching or
marker shape, and every chart has a title, axis titles and a legend when it has more than one
series. The SVG has a `<title>` and a `<desc>` for screen readers.

## Gallery

These charts are made from the [examples](../examples) with fixed seeds by
`scripts/make_gallery.py`; tests/test_gallery.py fails when they are out of date. Run
`uv run python scripts/make_gallery.py` after changing the charts or the examples.

### Simulation

![Histogram of total cost with the share above a target](images/histogram.svg)
![Cumulative distribution of total cost](images/cumulative.svg)
![Two simulation runs of total cost overlaid](images/overlay.svg)
![Running mean of total cost against the sample count](images/convergence.svg)
![Density of labour against total cost](images/scatter.svg)

### Sensitivity

![Tornado of total cost](images/tornado.svg)
![Contribution to variance of total cost](images/contribution.svg)
![Spider of total cost](images/spider.svg)
![First and total order Sobol indices of profit](images/sobol.svg)

### Fitting

![Histogram of delay days with fitted densities](images/fit_density.svg)
![Quantile plot of delay days against the best fit](images/fit_quantile.svg)

### Optimization

![Best profit by evaluation of the search](images/optimization_history.svg)
![Efficient frontier of profit against its standard deviation](images/frontier.svg)

### Decision trees and influence diagrams

![Decision tree of drill_or_not with the chosen branches](images/tree.svg)
![Risk profile of drill_or_not](images/risk_profile.svg)
![Influence diagram of drill_or_not](images/diagram.svg)

### Schedule risk

![Plan of small_build without uncertainty](images/schedule_plan.svg)
![Baseline and P80 bars of small_build](images/schedule_bars.svg)
![Criticality of the tasks of small_build](images/schedule_criticality.svg)
![Distribution of the finish date of small_build](images/schedule_finish.svg)

### Forecasting, regression and prediction

![Monthly demand forecast with intervals](images/forecast.svg)
![Holdout forecast against the actual demand](images/forecast_holdout.svg)
![Regression coefficients of output_m2](images/regression.svg)
![Feature importance of the output_m2 predictor](images/importance.svg)
![Cross validated error of each method](images/model_comparison.svg)
