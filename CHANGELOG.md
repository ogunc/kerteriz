# Changelog

## Unreleased

### Local engine

- `kerteriz ui --root DIR` opens the web app with the local engine: a server on 127.0.0.1, on a
  free port, runs the commands in this computer's Python, so the results are exactly the
  command line's. It prints the address and opens the default browser (`--no-browser` to
  skip); Ctrl+C stops it and removes its work folder. Every request carries a secret made at
  start, requests from another origin or host are refused, every path obeys the MCP server's
  root rule, and only the commands of the shared command layer run.
- The wheel carries the built web app (the page and its assets, without the browser engine's
  files; about 120 KB more), so `kerteriz ui` works after `pip install kerteriz` with no
  checkout. `KERTERIZ_UI_SITE` still names another build, and a checkout serves `web/dist`.
  The release workflow builds the web app before the wheel, and CI installs the wheel outside
  the checkout and checks that `kerteriz ui` serves the page and answers a command.
- `kerteriz ui` removes, when it starts, the work folders that a crashed session left under
  `ROOT/.kerteriz-ui`; a running session's folder is left (each session holds a lock on a file
  in its folder).
- A file attached by path is remembered across a reload of the page and attached again; it is
  listed as missing only when it is no longer there.
- A 1.5 GB CSV, which the browser engine refuses, was inspected, summarized, fitted and used by
  a linked input with the local engine; the times and memory are in docs/ui.md.
- The web app chooses its engine: the local one when `kerteriz ui` serves it, the browser one
  otherwise, through the same engine interface. The header shows which engine is in use.
- With the local engine the Data tab lists the CSV and Parquet files under the root and
  attaches one by its path, read where it is, with no size limit; picked and dropped files are
  sent to the local engine. Stop ends the engine process.

### Web app

- The Data tab fits distributions to a numeric column, lists the ranked candidates with their
  parameters and criterion, the best marked, and draws the chosen one over the data. **Use as
  input** adds it to the model as a fixed distribution or as a fit input linked to the file,
  as one undo step of the Form view. A linked input whose file is not attached after a reload
  says so at the input and points to **Attach again**.
- The `fit` command takes `charts`, which adds for each fitted family the SVG of the data
  with that family's density.
- Decision trees open in the web app, from the examples menu (`drill_or_not`) or from a file.
  The page tells a tree from a model by its top level keys and shows the **Tree** and
  **Solution** tabs in place of Model, Results and Data, and back again for a model, without a
  reload. The tree is edited as text and checked as typing pauses; an invalid text shows the
  engine's message and keeps the last solution on screen. The Solution tab gives the expected
  value of the best strategy, the choice at each decision, the engine's drawing of the solved
  tree (scrolling in its own area), the risk profile, the value of information and of control
  of a chosen event, and downloads of the tree, the drawing as SVG and the HTML report.
- `solve` takes `control` (`--control EVENT` on the command line, `control` on the MCP
  server): the value of choosing the outcome of a chance node of a tree, with the best
  outcome.
- Schedules open in the web app, from the examples menu (`small_build`, under **Schedules**)
  or from a file, in **Schedule**, **Plan** and **Risk** tabs, switching to and from models
  and trees without a reload. The schedule is edited as text and checked as typing pauses; an
  invalid text shows the engine's message and keeps the last plan on screen. The Plan tab
  gives the duration, the finish date, the critical path, the task table with start, finish
  and float, and the engine's bar chart of the plan. The Risk tab simulates in the worker,
  with Stop, and gives the finish percentiles with their dates, the chance of finishing within
  a target duration, how often each task is critical and the cost distribution, or why there
  is none. Downloads: the schedule, the bar chart as SVG and, after a simulation, the HTML
  report, the summary and the samples.
- `Schedule.chart()` and the chart kind `plan` (`kerteriz chart schedule.yaml --kind plan`, and
  on the MCP server) draw the baseline plan without simulating: a bar per task, the critical
  tasks marked, the float of the others and the milestones.

## 0.1.0

The first release.

### Simulation

- Models are declarative YAML files of inputs, data sources (CSV, Parquet), outputs with
  formulas, decisions and constraints, with a JSON Schema for each file kind.
- Distributions: normal, lognormal, uniform, triangular, PERT, beta, gamma, exponential,
  Weibull, metalog, discrete, empirical, Bernoulli, binomial, Poisson and negative binomial,
  with optional truncation.
- Latin hypercube and Monte Carlo sampling with a seed; the same seed, method and inputs give
  the same samples.
- Correlated inputs by rank correlation (Iman-Conover), the Gaussian copula or the t copula,
  with the nearest valid matrix for one that is not.
- Results give the summary table, percentiles, probability questions such as `total > 250`
  and convergence of the mean and a percentile.
- A run is saved to a folder with its seed and model, and can be loaded and run again.

### Fitting

- Fits distribution families to a data column and ranks them by AIC, BIC or the
  Kolmogorov-Smirnov statistic, with goodness of fit p values.
- Columns above 200 000 values are ranked on a random subsample.
- An input can be defined by a few percentile estimates; the families that match them are
  listed with the values they achieve, and the close matches with their differences.
- The `fit` input type fits a column when the model loads; correlations can be estimated from
  data.

### Sensitivity

- Rank correlation and rank regression on the samples, with each input's share of the
  variance.
- Tornado charts from the samples and one at a time, and spider charts.
- Variance based (Sobol) indices with the `sobol` extra.

### Decisions

- Decision trees in YAML, solved by rolling back, with risk profiles, risk tolerance,
  sensitivity and the value of information.
- Simulated decision trees with uncertain parameters, deciding anew in every sample, and the
  share of samples in which each policy is best.
- Influence diagrams, converted to decision trees with the probabilities after an observation
  computed by Bayes' rule.

### Optimization

- Deterministic optimization of decision variables (continuous, integer and choices) by
  differential evolution, with constraints.
- Optimization under uncertainty: the objective and the constraints are statistics or
  probabilities of simulated outputs, every candidate is evaluated on the same samples, and the
  best one is checked on fresh samples.
- Efficient frontiers of an objective against a risk measure.

### Schedule

- Schedules in YAML with uncertain task durations, all four link types, lags, a working day
  calendar, risk events and costs.
- The critical path of the baseline, and a simulation that gives finish and cost
  distributions, finish dates, and each task's criticality, correlation and cruciality.
- Import of plans in the project XML exchange format (MSPDI) and in XER, with a report of what
  is not carried over.

### Statistics

- Descriptions of every column of a table.
- Comparisons of means that pick the test for the question, with Holm adjusted pairwise
  comparisons, stated in one sentence.
- Linear and logistic regression with categorical columns, predictions with intervals, and a
  prediction as a distribution for a model input. Needs the `stats` extra.

### Forecasting

- Forecasts of a time series by naive, seasonal naive, drift, exponential smoothing and ARIMA,
  choosing the method with the lowest scaled error on a holdout.
- Intervals and simulated paths; the total over the horizon is a distribution that can be a
  model input. Needs the `stats` extra.

### Prediction

- Training of a baseline, linear, random forest, gradient boosting and neural network method
  on a table, compared by cross validation and scored on a separate test set.
- Importance of the columns, predictions with intervals, saving and loading, and a prediction
  as a distribution for a model input. Needs the `predict` extra.

### Command line

- The `kerteriz` command with `validate`, `schema`, `simulate`, `show`, `sensitivity`,
  `optimize`, `solve`, `schedule`, `import-schedule`, `fit`, `describe`, `forecast`,
  `predict`, `report`, `chart` and `mcp`.
- `--json` prints one JSON document for programs and AI agents; errors are JSON documents too,
  with documented exit codes.

### MCP server

- `kerteriz mcp --root FOLDER` serves every command as a tool, plus tools to write, read and
  list files, with the `mcp` extra.
- The schemas, the docs and the examples are resources; two prompts guide building and
  reviewing a model.
- Nothing is read or written outside the root folder, and the number of samples and
  evaluations is limited.

### Reports

- Self contained HTML reports of models, saved runs, trees, diagrams, schedules, fits,
  optimizations, forecasts, regressions and predictions, that request nothing from another
  origin.
- Single charts as SVG, with colours that work in light and dark themes and for colour vision
  deficiencies.

### Web app

- A static web page that runs the engine in the browser with Pyodide and requests nothing from
  any other origin; models and results stay on the device.
- A model editor as a form or as text, with validation as you type, a preview of each
  distribution, inputs from estimates and a correlation grid.
- A simulation screen with a summary, distributions, drivers, the relationship of two
  variables, stability, and downloads of the report, the tables, the samples and the charts.
