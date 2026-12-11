# Web app

The web app in [web/](../web) is a static page that runs the kerteriz engine in the browser.
There is no server: the page, Python ([Pyodide](https://pyodide.org)), the packages kerteriz
needs and the kerteriz wheel are plain files served from one place, and the page requests
nothing from any other origin. Models, results and data files never leave the browser.

The same page also runs against the local engine: `kerteriz ui` serves it on this computer,
and the analyses run in the installed Python (see [ui.md](ui.md)). The header says which
engine is in use.

The screen has a model editor, as a form or as text, and a simulation with its results: build,
write or open a model, see at once whether it is valid, run it and read the results: which
inputs drive an output, whether the numbers have settled, and the report, tables, samples and
charts as files. The Data tab looks at your own CSV and Parquet files and fits a distribution
to a column, which becomes an input of the model. A decision tree opens in screens of its own:
the tree as text, checked as you type, and its solution. So does a schedule: its text, its
plan and its risk.

## Using the app

For a model the page has three tabs, **Model**, **Results** and **Data**; for a decision tree it
has **Tree** and **Solution** (see [Decision trees](#decision-trees)); for a schedule it has
**Schedule**, **Plan** and **Risk** (see [Schedules](#schedules)). Arrow keys move between them
when a tab has the focus.

**Model** holds the model text, in the YAML format of [model.md](model.md). The **View**
switch above it shows the model as a **Form** or as **Text**. A first visit opens the Form;
after that the page remembers the choice.
Both show the same model: the text is the one stored form, and the form is a view of it (see
[The Form view](#the-form-view)).

- The editor starts with your last draft, or with the `project_cost` example on a first
  visit. Tab inserts two spaces; press Escape, then Tab, to move the focus on from the
  editor.
- **Example** and **Start from example** replace the text with one of the repository's
  examples: the menu lists the models and, under **Decision trees**, the trees (`drill_or_not`)
  and, under **Schedules**, the schedules (`small_build`).
  **Open file…** replaces it with a `.yaml` file from your device.
  **Download** saves the text as a file named after the model. Before replacing text that
  has changed since it was last started, opened or downloaded, the page asks.
- When typing pauses (400 ms), the engine checks the text. The line under the editor says
  either that the model is valid, with its numbers of inputs, outputs and decisions, or gives
  the engine's error message; when the message names a line, that line is marked in the
  editor. Screen readers announce the line.
- Relative data paths resolve against the folder `/home/pyodide/models` in the engine, which
  holds the data files of the example models, so `data/history.csv` of `project_cost` works.
  A file attached in the Data tab is also there as `files/<file name>`, the path a linked
  input names (see [Fitting a column](#fitting-a-column)); a model that names another file
  shows the engine's message.
- **Run** sets the number of samples, the sampling method (Latin hypercube or Monte Carlo)
  and the seed. An empty seed means a new seed each run; the seed used is shown with the
  results, and **Use seed … again** puts it back in the Seed field to repeat the run.
  **Add a question** adds a probability question such as `total > 200`; the results give the
  share of samples where it holds. Run is disabled while the model is not valid, while it is
  being checked and while a run is in progress.

### The Form view

The form builds a model without writing YAML:

- **Model**: the model's name (required) and description.
- **Inputs**: one row per input, with its name, its kind and the fields of that kind. The kind
  is **Fixed number** or one of the distribution types, each listed with a one line
  description (normal, lognormal, uniform, triangular, PERT, beta, gamma, exponential,
  Weibull, metalog, discrete, empirical, Bernoulli, binomial, Poisson, negative binomial).
  Each parameter field is labelled with its name, marks a required one with `*`, shows the
  default as its placeholder and explains the parameter and its bounds below; lists (such as
  the values of a discrete distribution) take numbers separated by commas. Continuous types
  also take optional `lower` and `upper` truncation bounds. Changing the kind keeps the
  parameters of the same name and fills the others from an example. A new input starts as a
  PERT.
- **Preview**: next to the fields of each distribution input are a small chart of its shape
  (the density curve, or a bar per value for a discrete type, with markers at P5, P50 and
  P95) and one line of numbers: mean, std, P5, P50 and P95. It is drawn by the engine
  (`preview_distribution`) a quarter of a second after typing pauses, and only the answer to
  the latest parameters is shown, so a slow answer never overwrites a newer one. While
  parameters are missing or break a rule of the type (such as `mode must be at most high`),
  the preview says so instead, or gives the engine's message, and the field it names is
  described by it. For screen readers the chart is an image whose text alternative gives the
  range and the numbers. Fixed numbers have no preview.
- **From estimates**: an input row's **From estimates** button opens a panel in the row (see
  [Defining an input from estimates](#defining-an-input-from-estimates)).
- **Correlations**: rank correlations between uncertain inputs (see
  [correlation.md](correlation.md)), after Inputs. A grid has the uncertain inputs as rows and
  columns: the cells above the diagonal take a value from -1 to 1, the lower half mirrors them
  and the diagonal is 1; an empty cell means 0. It is a table with row and column headers, and
  Tab moves through its cells. With more than 8 uncertain inputs (or a pair naming an input
  that is not an uncertain one) the section is a list of pairs, each with two inputs and a
  value. **Method** chooses Iman-Conover, the Gaussian copula or the t copula, each with a
  one line description; the t copula adds **Degrees of freedom**. **Adjust** runs an
  impossible matrix with the nearest valid one. The section writes the model's
  `correlations` with the non zero pairs only, and no section without pairs. Whether the
  matrix is valid is the engine's call: its message is shown at the section, with a pointer to
  Adjust when the pairs contradict each other. Fixed numbers are not in the grid; making a
  correlated input a fixed number, or removing it, asks before removing its pairs, and
  renaming an input renames it in its pairs.
- **Outputs**: one row per output, with its name and its formula. Under the formula are the
  names it can use (inputs, decisions and the other outputs), the functions and the operators
  of [model.md](model.md#output-formulas).
- Each row has buttons to move it up or down, duplicate and remove it; Alt+Up and Alt+Down
  move the row that has the focus. **Undo** and **Redo** (Ctrl+Z, Ctrl+Y or Ctrl+Shift+Z)
  step through the form's changes; the keystrokes in one field make one step.
- A name is taken when the field is left or Enter is pressed, and only when it is a valid
  name not used by another row of the same section; Escape puts the old name back. Renaming an
  input or output that formulas use asks whether to rename it in those formulas too, as a whole
  word (`a` in `a + ab` becomes `x + ab`).

### Defining an input from estimates

When you do not know which distribution an input follows, but can say what is likely, open
**From estimates** in its row. The panel opens inside the row, takes the focus to its first
value and closes with **Close** or Escape.

- Three rows ask for a **low**, a **middle** and a **high** value, with the percentiles 10, 50
  and 90 already filled in. Each value is labelled in plain words: low, only 1 in 10 cases is
  below this; middle, half the cases are below this; high, only 1 in 10 cases is above this.
  Change a percentile to say how sure you are (5 for 1 in 20), remove a row or add rows, up
  to five. The percentiles must increase down the rows and the values with them.
- **Cannot be below** and **Cannot be above** are optional hard limits, such as 0 for a cost
  or 1 for a share. They must lie outside the values.
- As the fields are filled, the engine (`estimate_input`, see
  [Candidates from estimates](fitting.md#candidates-from-estimates)) tries every family that
  can match and lists the matches as cards, the best first: the family's name and one line
  description, its compact chart, its mean and, next to each value you gave, the value it
  achieves. After them come the close matches, labelled **close match**: families that miss
  a value by more than 1 % but at most 5 % of the spread from low to high, with the
  difference next to each value. A message about a field is shown under it and tied to it for
  screen readers.
- **Not offered** lists, collapsed, the families that do not match, each with its reason (such
  as how far its closest fit misses, or that it cannot respect a limit). When nothing matches,
  the panel says so: widen the limits, or check that the values increase from low to high.
- Choosing a card sets the input's kind and parameters and closes the panel. It is one
  **Undo** step. The estimates themselves are not stored in the model.

What stays in the Text view:

- Inputs fitted to a data column (`type: fit`), empirical inputs that read a data column and
  inputs with keys the form does not know are shown read only, with a note; they keep their
  place among the rows. A fit input is made without YAML from the Data tab (see
  [Fitting a column](#fitting-a-column)).
- The `data`, `decisions` and `optimize` sections, and any other key, are kept exactly as they
  are and listed under **Edited in the Text view**; so is a `correlations` section in a form
  the grid does not cover (such as pairs written as lists).

How the two views stay in step:

- Opening the Form view sends the text to the engine (`model_to_document`), which returns
  its dict form. Text that the form cannot read (YAML that does not parse, a duplicate key, a
  file of another kind) shows the engine's message and a button back to the Text view; the
  text is not changed.
- Each change in the form makes a new document, which the engine writes back as text
  (`model_from_document`) and validates. The changes go to the engine one at a time, in order,
  and only the answer to the newest change is used, so a slow answer never overwrites a newer
  edit. The status line then shows the validation; a message that names an input or output
  (such as an unknown name in a formula, or a parameter out of its bounds) is also shown at its
  row, and the field it names is marked invalid and described by it for screen readers.
- The engine writes the text in one layout: block style, keys in their order. **Comments are
  removed** and a hand written layout changes. The first time you change something in the form
  while the text has comments, the page asks first; Cancel leaves the text as it was.

**Results** opens when a run starts. While it runs it shows the time so far and a **Stop**
button. Then it shows the run line (model, samples, method, seed, time), the **Download**
menu, the answer to each probability question and five sections. Each section is a headed
region with a button that opens and closes it; an open section loads what it shows from the
saved folder of the run, without simulating again. Summary and Distribution are open after a
run; the others load when opened. A section that does not apply to the run (no uncertain
input, a single variable) says why instead of showing an empty chart. Every chart has a
caption that says what it shows and how to read it, a text alternative or its numbers in a
table next to it, and an **SVG** button that saves it.

- **Summary**: the table of the inputs and outputs (mean, std, min, the percentiles, max).
  **Percentiles shown** picks the percentile columns.
- **Distribution**: a histogram or cumulative curve of one variable, drawn by the engine. An
  optional **Target value** draws a line at that value and gives the probability at or below
  it and above it.
- **Drivers**: for the chosen output, **From the samples** ranks the inputs by their rank
  correlation with the output and their share of its variance (rank regression on the
  samples, [sensitivity.md](sensitivity.md)), with the tornado of the samples: the mean of
  the output where each input is in its lowest and its highest tenth. **One at a time** shows
  the tornado and the spider chart of the model, each input moved alone with the others at
  their medians, which leaves out how the inputs vary together. Variance based (Sobol) indices
  are not offered: they need the SALib package, which the browser engine does not load; the
  command line offers them.
- **Relationship**: two variables chosen across and up, as a density of the samples (a scatter
  in binned cells), with their rank correlation.
- **Stability**: for the chosen output, the running mean as a chart, and one plain sentence
  each for the mean and the 90th percentile: settled when it moved by at most the
  **Tolerance** (1 % by default) over the last quarter of the run, or not settled, with a
  suggestion of more samples.

**Download** opens a menu (Enter, Space or Arrow Down; the arrow keys move, Escape closes)
with **Report (HTML)**, the self contained report of the run, the same as `kerteriz report`
gives ([reports.md](reports.md)); **Summary (CSV)**; **Samples (CSV)**, every sample of every
input and output (when the file would be above about 10 MB, the page first gives the row
count and offers to download only the first rows); and **Model (YAML)**, the text that ran.
The files are made in the page and saved through the browser; nothing is sent anywhere. Their
names carry the model name and the seed, such as `project_cost-seed1-report.html`.

**Stop** cannot interrupt the engine in the middle of a computation, so it ends the engine and
loads a new one: the page shows the loading progress again, and nothing of the stopped run is
kept. The editor stays usable meanwhile. The second load is faster when the browser has kept
the engine files.

### The Data tab

**Data files are read on your computer, by the engine in the browser: they are not uploaded
anywhere.** With the local engine the tab also lists the files under the root folder and
attaches one by its path, and a picked or dropped file goes to the local engine on this
computer (see [ui.md](ui.md#what-it-does)).

- **Add file…** opens the browser's file picker (several files at once); files can also be
  dropped anywhere on the page, which opens the Data tab. The button is the keyboard way to do
  the same. CSV (`.csv`) and Parquet (`.parquet`, `.pq`) files are accepted; a file of another
  kind is refused with a message.
- A file is not copied into the engine: the worker mounts the browser's `File` object with the
  worker file system (WORKERFS), and the engine reads it where it is
  ([browser.md](browser.md#mount-user-files-without-copying-them)). Each file is under
  `/home/pyodide/data/<n>/<file name>` in the engine.
- The list holds the data files of the examples, marked **example**, and the files you added,
  with their name, kind, size and, once a file has been looked at, its numbers of rows and
  columns. **Remove** takes a file off the list and unmounts it; examples stay.
- Choosing a file in the list (attaching one chooses it) shows its line (rows, columns, the
  time the engine took), its **Columns** (name, type, number of missing values), its **First
  rows** (20, in a table that scrolls sideways and down in its own area) and, for the
  **Column** chosen, its **Summary numbers** and its **Chart**. The engine's `inspect_table`
  gives the columns and first rows, `describe` the numbers of the one column it reads, and
  `column_chart` the chart: a histogram for a number, the bars of the most frequent values
  otherwise. The types are number, whole number, text, date and true or false; a CSV file's
  are taken from its values, a Parquet file's from its schema (so text holding dates is text,
  and decimals that happen to be whole are numbers).
- A section that has nothing to show says why: a column missing in every row has no summary
  and no chart, and a text, date or true or false column has no mean, spread or percentiles,
  so its counts and most frequent value are shown instead.
- Work that takes more than 0.3 s says that it is running, with the time so far and **Stop**.
  Stop ends the engine and loads a new one, as in the Results tab: the files stay attached
  (the page mounts them again in the new engine), and nothing starts again until **Read
  again**.
- Messages (a file attached, refused, removed, the notice of a large file) are announced to
  screen readers.

#### Fitting a column

Under the chart of the column chosen, **Fit a distribution** fits the candidate families to
the column's values with the engine's `fit` command (see [fitting.md](fitting.md)), in the
worker, so the page stays responsive. Work that takes more than 0.3 s shows the time so far and
**Stop**, as above.

- Only a column of numbers can be fitted. A text, date or true or false column, a column
  missing in every row and one with fewer than 5 values says why instead of offering **Fit**.
  A message of the engine (such as values that are all equal) is shown as it is.
- **Fit** lists the fitted families, best first, as a table: the family, its fitted
  parameters, the criterion the engine ranked them by (AIC, lower is better) and the goodness
  of fit p value with its test (Kolmogorov-Smirnov, or chi square for a count). The best is
  marked **best**. The line above says how many values were fitted and how many missing ones
  were left out. Families that could not be fitted are listed, collapsed, with the reason.
  The engine has no rule for calling two fits of data close (the close matches of
  [From estimates](#defining-an-input-from-estimates) are a rule for estimates), so no
  candidate is labelled close.
- Above 200 000 values the engine fits and ranks every family on a random sample of 200 000
  (see [Large columns](fitting.md#large-columns)); the panel then says so, with the size and
  the seed. The chart shows every value.
- The chart is the histogram of the values as a density with the chosen candidate's density
  drawn over it, made by the engine. Choosing another candidate shows its chart.
- **Use as input** asks for the input's name, with a suggestion made from the column name (a
  valid name not used by the model), and how the input keeps the fit:
  - **Fixed**: the chosen family with its fitted parameters, a plain distribution input such
    as `{type: triangular, low: 0, mode: 0, high: 16.46}`.
  - **Linked**: the model's fit input (see [The fit input type](fitting.md#the-fit-input-type)),
    `{type: fit, data: <source>, column: <column>, candidates: [<family>]}`, with a data source
    for the file; the model fits that family to the column again each time it is checked or
    run. A file of yours is named `files/<file name>`, an example's data file by its place in
    the examples (`../examples/project_cost/data/history.csv`); a data source that already
    reads the file is used again. A fit input needs a column without missing values, so a
    column with missing values offers Fixed only, and says why.
- A name the model already has (an input, output or decision) is refused with a message, and
  so is one that is not a valid name. **Add to the model** opens the Model tab in the Form
  view with the new input as the last input, and says what was added. It is one change of the
  form, so **Undo** takes it out (and its new data source) and **Redo** puts it back; when the
  text has comments, the form asks first, as for any form change. The input is not used by a
  formula yet: add it to one in Outputs.
- A linked input reads its file in this visit only. After a reload, until the file is
  attached again (with the local engine a file of the root folder is attached again by itself), the model is not valid and the input and the status line say: its data file
  is not attached in this visit, attach it again in the Data tab with **Attach again…**. The
  model is checked again whenever a file is attached or removed.

The size rule, from the limits measured in the browser ([browser.md](browser.md#limits-on-large-data):
a whole table of about 1 GB of CSV was read, 1.5 GB was not, with WebAssembly memory capped at
4 GiB):

| File size | What happens |
|---|---|
| up to 250 MB | attached |
| above 250 MB, up to 1 GB | attached, with a notice that some analyses may run out of memory |
| above 1 GB | refused: the browser engine cannot hold it; the command line can read it, and so can the local engine |

The two numbers are `NOTICE_BYTES` and `LIMIT_BYTES` in
[src/data/rules.ts](../web/src/data/rules.ts) (1 MB is 1 000 000 bytes). A file is attached
for the visit only.

### Decision trees

The page reads the kind of the file from its top level keys, as the engine does (`tree` for a
decision tree, `tasks` for a schedule, `inputs` or `outputs` for a model; see [cli.md](cli.md)).
A tree, opened from the examples menu, from **Open file…** or typed, shows the **Tree** and
**Solution** tabs in place of Model, Results and Data; a schedule shows its own (see
[Schedules](#schedules)); a model, opened the same way, brings the model screens back. None
needs a reload, in any order. While the kind cannot be told, such as while a key is half typed,
the screens stay as they are. An influence diagram opens in the model screens, which say that
they run models.

**Tree** holds the tree as text, in the format of [decision-trees.md](decision-trees.md), with
the same **Example**, **Open file…** and **Download** as the Model tab. There is no form for a
tree; the text is the only view.

- When typing pauses (400 ms), the engine solves the text in the worker (`solve`, then the
  drawing and the risk profile from `chart`), so the page stays responsive. The line under
  the editor says that the tree is valid, with its numbers of decision nodes, chance nodes and
  end points, or gives the engine's message, which names the node path (such as
  `Test/no_test/Drill/drill/Oil: probabilities sum to 0.5, not 1`); a message that names a line
  marks it in the editor. Only the answer to the latest text is used.
- While the text is not valid, the last solution stays on screen, and the Solution tab says it
  is that of the last valid text.
- Under the status line, one line gives the expected value of the best strategy and the choice
  at the root, with a link to the Solution tab.

**Solution** shows the last tree that solved:

- The **expected value** of the best strategy, the **best choice** at the root decision and the
  objective; then **the choice at each decision**, one row per decision node with its value and
  the chance of reaching it under the best strategy (0 for a node the strategy never reaches,
  whose row still says what to choose there). The numbers are the command line's, rounded the
  same way: `kerteriz solve examples/drill_or_not/tree.yaml` gives 39.2 and `seismic_test`, and
  so does the page.
- **The solved tree**, the engine's drawing (`chart` of kind `tree`): decisions as squares,
  chance events as circles and end points as triangles, the value at each node and each end
  point, the chosen branches thick and the others dashed. A large tree scrolls inside its own
  area, which the keyboard can reach; the page does not get wider.
- The **risk profile** of the best strategy (`chart` of kind `risk_profile`): the chance of
  ending at or below each value.
- **Value of information and control**: for the **Event** chosen (each chance node name once,
  in tree order), what it would be worth to know its outcome before deciding and what it would
  be worth to choose it, from `solve` with `information` and `control`, with the outcome to
  choose and a table of the value with the event fixed to each outcome. A tree without a chance
  node has no event to value, and the section says so; a tree without a decision node notes that
  information is then worth 0.
- **Download**: **Tree (YAML)**, the solved text; **Drawing (SVG)**; and **Report (HTML)**, the
  engine's self contained report of the tree, the same as `kerteriz report` gives
  ([reports.md](reports.md)). Each chart also has its own **SVG** button. The files are made in
  the page; nothing is sent anywhere.

The tree is solved with the values in the file: uncertain parameters at their means, no risk
tolerance. Simulating a tree, the sensitivity to a parameter and parameter overrides are on the
command line and in the library (see [ROADMAP.md](../ROADMAP.md)).

### Schedules

A schedule (the format of [schedule.md](schedule.md)), opened from the examples menu under
**Schedules**, from **Open file…** or typed, shows three tabs.

**Schedule** holds the schedule as text, with the same **Example**, **Open file…** and
**Download** as the Model tab. There is no form for a schedule; the text is the only view.

- When typing pauses (400 ms), the engine checks the text in the worker (`schedule`, the
  critical path without simulating, then the plan chart from `chart` of kind `plan`). The line
  under the editor says that the schedule is valid, with its numbers of tasks and critical
  tasks, or gives the engine's message, such as `task 'permits': unknown predecessor 'desing'`;
  a message that names a line marks it in the editor. Only the answer to the latest text is
  used.
- While the text is not valid, the last plan stays on screen, and the Plan tab says it is that
  of the last valid text.
- Under the status line, one line gives the duration, the finish date and the critical path,
  with links to the Plan and Risk tabs.

**Plan** shows the plan without uncertainty, every duration at its planned value (the mean of
its distribution when no `planned` is given) and the risks left out:

- the **project duration** in working days, the **finish date** (when the schedule has a
  `start`) and the planned cost; the numbers are the command line's: `kerteriz schedule
  examples/small_build/schedule.yaml` gives 104.5 working days and the critical path design,
  permits, site_prep, foundation, framing, roofing, drywall, finishes, handover, and so does the
  page;
- the **critical path**, in order;
- the **tasks** table: duration, earliest start and finish in working days, their dates, the
  total float and whether the task is critical;
- the **bar chart of the plan**, drawn by the engine (`Schedule.chart`, see
  [reports.md](reports.md#single-charts)): a bar per task, the critical tasks hatched and
  marked, the float of the others as a dotted line, milestones as diamonds and the finish as a
  dashed line. A long schedule scrolls inside its own area, which the keyboard can reach;
- **Download**: **Schedule (YAML)**, the planned text, and **Bar chart (SVG)**.

**Risk** simulates the schedule: **Samples** and **Seed** (empty for a new seed each run), then
**Run**, which is disabled while the schedule is not valid or is being checked. The simulation
is the command line's `kerteriz schedule --simulate` (`schedule` with `simulate`, Latin
hypercube), run in the worker and saved in `/home/pyodide/runs/schedule`, apart from a model's
run. While it runs, the tab shows the time so far and **Stop**, which ends the engine and loads
a new one, as in the Results tab. Then it shows:

- the run line and the **Download** menu of the Results tab: **Report (HTML)**, the engine's
  schedule report (the same as `kerteriz report` gives), **Summary (CSV)**, **Samples (CSV)**
  and **Schedule (YAML)**, the text that ran;
- **Finish**: the chance of finishing within the plan's duration and the P10, P50, P80 and P90
  of the duration with their finish dates. With the same samples and seed they are the command
  line's: 10 000 samples with seed 1 give a P50 of 108.322 and a P80 of 114.287 working days
  in both;
- **Distribution of the duration and a target**: the Distribution section of the Results tab
  on the duration; a target, in working days, gives the chance of finishing within it and
  later;
- **How often each task is critical**: per task its criticality (the share of samples in which
  it is critical), its cruciality, its mean duration and the P80 of its finish, most often
  critical first, with the engine's criticality chart (`chart` of kind `criticality` on the same
  text, samples and seed, which give the same samples);
- **Cost**: the Distribution section on the cost, with a target as a budget. A schedule without
  costs says so instead, and so does one whose cost is the same in every sample.

A note says when the text has changed since the simulation. A target finish date (in place of
a duration), the sensitivity of the finish to tasks and risks and the import of plans from other
tools are on the command line and in the library (see [ROADMAP.md](../ROADMAP.md)).

### What is stored in the browser

The draft text of the editor (a model, a tree or a schedule), in the browser's local storage under the
key `kerteriz.draft`, saved as you type, the view chosen (Form or Text) under `kerteriz.view`, and the names of the
data files you added under `kerteriz.files` (with the local engine, a file attached from the
root folder also by its path relative to the root). Nothing about a data file's content is
stored: not its size, columns or rows. After a reload the Data tab lists the names of picked
and dropped files as **missing**, with **Attach again…**, which takes the file you pick in its
place; adding a file of the same name restores it too, and **Remove** forgets the name. A file
attached from the root folder is attached again by its path, and is listed as missing only
when it is no longer there (see [ui.md](ui.md#what-it-does)). Nothing is uploaded anywhere: models,
results, data files and downloads stay on your device. Run settings and results are not kept
between visits.

To clear the draft and the file names, remove the site's data in the browser (in Chrome and Edge: the icon left
of the address, **Site settings**, **Delete data**; in Firefox: the padlock icon, **Clear
cookies and site data**). An empty editor is not stored as a draft: the next visit starts with
the example. When the browser blocks storage (for example in some private modes), the page
works the same but keeps no draft.

## Build and run locally

You need Node 22.12 or later and [uv](https://docs.astral.sh/uv/) (to build the kerteriz
wheel).

```sh
cd web
npm ci              # the JavaScript dependencies
npm run engine      # Pyodide, its packages and the kerteriz wheel into public/engine
npm run dev         # a development server with reload, at http://localhost:5173
npm run build       # the production build in dist/
npm run preview     # serves dist/ at http://localhost:4173
```

`npm run engine` runs two scripts:

- `engine:fetch` ([scripts/fetch-engine.mjs](../web/scripts/fetch-engine.mjs)) downloads the
  Pyodide release pinned as `PYODIDE_VERSION` in
  [.github/workflows/ci.yml](../.github/workflows/ci.yml) (the version the `test (pyodide)` job
  tests kerteriz in) and the core packages with their dependencies: micropip, NumPy, SciPy,
  pandas, PyArrow, pydantic and PyYAML. Each package is checked against the sha256 in the
  release's lock file. Downloads are kept in `web/.engine-cache`, so a second run is offline.
- `engine:wheel` ([scripts/build-wheel.mjs](../web/scripts/build-wheel.mjs)) builds the kerteriz
  wheel from this repository with `uv build --wheel`. Run it again after changing the Python
  code.

Neither the engine files nor the build are committed. The build uses relative paths, so
`dist/` works from any folder of any static host, under a sub path too. Serve `.wasm` files
as `application/wasm` (all common hosts do).

The `stats`, `predict` and `sobol` extras are not loaded in this version.

### Checks

```sh
npm run lint        # ESLint and Prettier
npm run typecheck   # TypeScript, strict
npm test            # unit tests (Vitest)
npm run e2e         # end to end tests of dist/ in headless Chromium, in parallel
npm run format      # rewrite the files in Prettier's style
```

`npm run e2e` ([e2e/all.mjs](../web/e2e/all.mjs)) runs seven end to end tests at once, each
with its own server and browser; they share [e2e/helpers.mjs](../web/e2e/helpers.mjs).
The first ([e2e/run.mjs](../web/e2e/run.mjs)) serves `dist/` under `/kerteriz/`
from a server it starts and stops itself and checks the screen in headless Chromium: a first
visit opens the Form view; the draft survives a reload; a broken model shows the engine's error, marks its line and disables Run,
and fixing it enables Run; a run of `project_cost` with seed 1 and the question
`total > 250` shows the same probability and mean of `total` as the repository's Python for
the same run; the cumulative curve replaces the histogram; Download gives exactly the editor
text; and Stop during a long run reloads the engine and leaves the page usable. In the Form
view it builds a model from an empty one (a PERT and a normal input, an output that sums
them), checks a run with seed 1 against Python's mean, checks that the text it wrote loads in
Python as the same model, that a parameter edited in the text shows in the form, that a broken
formula shows its error at its row, that the comment warning comes once and Cancel leaves the
text unchanged, and that a form edit of `project_cost` keeps its `data` and `correlations`
sections, and shows its pair in the correlation grid. Then a PERT input shows the preview
numbers Python gives, changing `high` changes them, and an invalid `mode` shows the reason; one
correlation set in the grid and run with seed 1 gives, in Python on the downloaded model, an
achieved rank correlation within 0.02 of the target; an impossible three input matrix shows the
engine's message and Adjust makes it run; and renaming a correlated input keeps its pair.
From estimates, 80, 100 and 150 offer a metalog card and a PERT card labelled close match,
whose achieved values equal Python's;
the percentiles of a normal distribution offer normal first; choosing that card fills the row
with a preview of the same numbers, undo restores the input, and limits that exclude the
values show the message at their field. After each form edit the test waits until the form is
in step (the form's `data-in-step` attribute: the engine has answered the newest change)
before it reads the text or the status. It
fails if
the page requests anything from another origin. It
needs Chromium for Playwright (`npx playwright install chromium`) and `uv sync` in the
repository root.

The second ([e2e/results.mjs](../web/e2e/results.mjs)) runs `project_cost` with seed 1 and
checks the Results tab against the Python library on the same run: the top driver and its
rank correlation, a swing of `material` one at a time that differs from the one from the
samples, the probability below a target value, the rank correlation of two variables, the
Stability sentence (settled at 10 000 samples, not settled at 50 with a tolerance of 0.1 %),
and the downloads, through the menu used by keyboard: a report in one file with no reference
to another origin, the samples CSV with every row and column, and an SVG that parses as XML.

The third ([e2e/data.mjs](../web/e2e/data.mjs)) writes small data files with the Python library
in a temporary folder and checks the Data tab: a CSV and a Parquet file attached by the picker
show the row count, column types and mean of one column that the library gives; a 30 MB CSV
attaches and is inspected while a 10 ms timer runs in the page, whose longest gap shows the
page stayed responsive (it fails above 250 ms), and fitting one of its columns runs with the same
timer, says it used a sample, and keeps the gap within the same limit; a `.txt` file is refused
with the message; after
a reload the files are listed as missing and attaching one again restores it; every request
went to the page's own origin as a GET with no body, and no file content is in local storage.

The fourth ([e2e/fit.mjs](../web/e2e/fit.mjs)) fits columns of the example data file and
checks them against the library: the candidates and the best family with its parameters; another
candidate redraws the chart; a taken name is refused; a fixed input is added (after the
comment question), shows in the Form and the Text view, undo takes it out and redo puts it
back, and used in a formula it runs and the Drivers view lists it. A linked input of
`delay_days` writes the fit input and its data source, and runs with the Drivers view listing
it. A linked input of a file attached from disk, after a reload, makes the model not valid
with the message at the input and in the status line, and attaching the file again makes it
valid. Every form edit goes through the in-step helper.

The fifth ([e2e/tree.mjs](../web/e2e/tree.mjs)) opens the `drill_or_not` tree from the examples
menu after the model example and checks the tree screens against the command line for the same
file: the expected value (39.2) and the best choice at the root (`seismic_test`), and the value
of information (56.32) and of control (140.8) of the event `Oil`. The drawing scrolls in its own
area while the page keeps its width. Probabilities that do not sum to one show the engine's
message, and the Solution tab keeps the same drawing, marked as that of the last valid text;
repairing the text makes it valid. **Drawing (SVG)** downloads an SVG that parses as XML, and
**Report (HTML)** a report with no reference to another origin. Then the model example opens
after the tree, and the tree file opened from disk after the model, with no reload. Each text
edit goes through the same in-step helper, here waiting until the engine has answered the
edited text (the tree screen's `data-answers` count).

The sixth ([e2e/schedule.mjs](../web/e2e/schedule.mjs)) opens the `small_build` schedule from the
examples menu, under Schedules, after the model example and checks the schedule screens against
the command line for the same file: the duration (104.5 working days) and the critical path in
the Plan tab; then a simulation of 10 000 samples with seed 1, run while a 10 ms timer runs in
the page (it fails above a gap of 250 ms), whose P50 and P80 equal those of `kerteriz schedule
--simulate -n 10000 --seed 1`, and the chance of finishing within 110 working days. A dependency
on a task that does not exist shows the engine's message and the Plan tab keeps the same chart,
marked as that of the last valid text; repairing the text makes it valid. **Bar chart (SVG)**
downloads the engine's plan chart, which parses as XML. Then a tree opens after the schedule, the
schedule file from disk after the tree and the model example after the schedule, with no
reload. Each text edit goes through the in-step helper (the schedule screen's `data-answers`
count).

The seventh ([e2e/local.mjs](../web/e2e/local.mjs)) starts `kerteriz ui --no-browser` itself on
a new root folder with one data file, opens the address it prints and checks the local
engine: the header says the engine is local; a run of `project_cost` with seed 1 gives exactly
the mean and P90 of `total` that `kerteriz simulate --json` gives; `drill_or_not` solves to
39.2 and `small_build` plans to 104.5 working days, both opened from the examples menu; the
Data tab lists the root folder's file, attaches it by its path and shows the library's row
count and mean; Stop during a long run ends the engine and a new run works. Then it runs the
same model in the browser engine, on the build served as a static site, whose header says the
engine is in this browser: the same P90 and a mean within 1e-12 relative (Pyodide's NumPy may
sum in another order). Last, a quit request stops the server, whose port is then free and work
folder gone. It prints the time from starting `kerteriz ui` to the first result. The CI job
`web` runs all of these.

### Size and speed

One machine's results, Pyodide 314.0.8 in headless Chromium, files served locally:

| What | Measured |
|---|---|
| The page itself (HTML, JavaScript, CSS) | 0.34 MB, 0.10 MB compressed |
| The engine files | 48.0 MB, 40.2 MB compressed |
| From opening the page to ready (download, start, install, imports) | about 12 to 21 s |
| First simulation of `project_cost`, 10 000 samples, with its chart | about 1 s |
| From a pause in typing to the validation answer (400 ms of it the pause) | about 0.5 to 0.8 s |
| From a change in the Form view to the validation status (a model without data) | about 40 ms |
| From a parameter edit to the updated preview (250 ms of it the pause) | about 0.3 s |
| Opening a Results section of `project_cost`, 10 000 samples, to its charts | about 0.05 to 0.4 s |
| Attaching and inspecting a 30 MB CSV (600 000 rows, 11 columns) | about 1.3 to 1.4 s, of it about 1 s in the engine; longest timer gap 11 to 24 ms |
| Fitting one column of that CSV (eight families on a sample of 200 000 values, with the charts), the four end to end tests running at once | about 20 s; longest timer gap 42 ms |

The browser caches the engine files, so a second visit skips the download.

## The engine interface

The screens reach the engine only through one TypeScript interface,
[src/engine/engine.ts](../web/src/engine/engine.ts):

```ts
interface Engine {
  ready: Promise<EngineInfo>; // versions, the example files, seconds to load
  onProgress(listener: (progress: Progress) => void): Unsubscribe;
  execute(command: string, args?: Record<string, unknown>): Promise<CommandDocument>;
  writeFile(path: string, data: string | Uint8Array): Promise<void>;
  readFile(path: string): Promise<Uint8Array>;
  readFile(path: string, encoding: "utf8"): Promise<string>;
  attachFile(file: File): Promise<AttachedFile>; // name, size, format, path, notice
  detachFile(path: string): Promise<void>;
  attached(): AttachedFile[];
  dispose(): void;
}
```

- `execute(command, args)` runs `kerteriz.commands.execute(command, **args)` and returns the
  same JSON document the command line prints with `--json` and the MCP server returns:
  `command`, the command's fields and `warnings`. Arguments are the keyword arguments of the
  command's function in [commands.py](../src/kerteriz/commands.py), for example
  `execute("simulate", { file, n: 10000, seed: 1, save: "/home/pyodide/runs/latest" })`.
- A failure rejects with an `EngineError` whose `type` and `message` are those of the engine's
  JSON error document `{"error": {"type", "message"}}`, as `kerteriz.commands.classify`
  gives them (for example `InvalidInput`, `FileNotFoundError`).
- `writeFile` and `readFile` reach the engine's in-memory file system. The repository's
  examples are in `/home/pyodide/examples`; the working folder is `/home/pyodide`. The
  screens validate and run the editor's text with `content` and `base_dir:
  "/home/pyodide/models"` (`MODEL_FOLDER` in [protocol.ts](../web/src/engine/protocol.ts)),
  a folder the worker fills with the data files of the example models.
- Five commands serve the Form view and are not on the command line or the MCP server:
  `model_to_document` (`content`, `base_dir`: the dict form as `document`, `has_comments`
  and `validation`), `model_from_document` (`document`, `base_dir`: the text as `content`,
  written as `Model.to_yaml` writes it, and `validation`), `distribution_catalog` (the
  `types` of `kerteriz.distribution_catalog()`, see [distributions.md](distributions.md)) and
  `preview_distribution` (`distribution`, a distribution dict: its `mean`, `std`, `p5`, `p50`,
  `p95`, its `support` as `lower` and `upper`, `null` where unbounded, `infinite` naming a mean
  or std that is infinite, which is then `null`, and `svg`, the compact chart of
  `Distribution.chart`; parameters that make no distribution are an error) and
  `estimate_input` (`points` as `[percentile, value]` pairs, optional `lower` and `upper`: the
  `matches`, each with its `distribution`, `achieved` values, `miss` and `preview`, the
  `close` matches with the same fields, and the families `not_offered` with their `reason`;
  see
  [fitting.md](fitting.md#candidates-from-estimates)).
  `validation` is what `validate` gives for that text: `valid` with `kind`, `name` and
  `counts`, or not `valid` with the `error` of its JSON error document. A document that is not
  a valid model still gets its text, so the form can keep editing it.
- Two more serve the Results tab, on the folder a run is saved in (`save`), and are not on the
  command line or the MCP server either: `export_samples` (`folder`, optional `columns` and
  `limit`: the samples as CSV text in `csv`, with `rows` written, `total` rows in the result,
  `columns` and `bytes`) and `convergence` (`folder`, `name`, `percentile` (90), `tolerance`
  (0.01), `steps` (20): for the `mean` and the percentile, the running `table` of `n` and
  `value`, the `final` value, `change`, the largest relative change over the last quarter of
  the run, and `converged`, whether it is at most `tolerance`). `sensitivity`, `chart` and
  `report` take the same folder and use its samples without simulating again; `chart` also
  takes `target` (a histogram or cumulative curve marks the value and gives `target` with the
  probability `below` and `above` it), `statistic` (of a convergence chart, such as `p90`) and
  `one_at_a_time` (the tornado of the model in place of the one from the samples); a
  `scatter` chart gives the achieved rank `correlation` of its two variables.
- `attachFile(file)` applies the size rule, then mounts the `File` in the worker with WORKERFS,
  without copying it, under `/home/pyodide/data/<n>/` (`DATA_FOLDER` in
  [protocol.ts](../web/src/engine/protocol.ts)), and resolves with the path to give a command
  as `data`. The worker also links it as `/home/pyodide/models/files/<file name>`
  (`LINK_FOLDER`), the path a linked input names, which stays the same in every engine and
  visit; the newest file of a name takes the link, and `detachFile` removes its link. A file that is not CSV or Parquet, or above 1 GB, rejects with an `EngineError`
  of type `UnsupportedFile` or `FileTooLarge` and nothing is sent to the worker. `detachFile`
  unmounts it, and `attached()` lists the files mounted now. A new engine (after Stop) has
  none: the page mounts its files again. `ready` also gives `dataFiles`, the examples' data
  files with their path and size.
- The Data tab's **Fit** runs `fit` (`data`, `column`, with `charts: true`), the command of
  the command line and the MCP server: the ranking `table` (each family with its
  `parameters`, criteria, test and `skipped` reason), `best_name`, `best`, `n`, `dropped`,
  `subsample` above the row limit, and with `charts` the `charts`, for each fitted family the
  SVG of `kerteriz.charts.fit_chart` over every value.
- Two commands serve the Data tab and are not on the command line or the MCP server:
  `inspect_table` (`data`, `limit` (20): the `columns`, each with its `name`, its `type`
  (number, whole number, text, date or true or false) and its `missing` count, the `rows`, the
  first rows as `head` with `columns` and `rows`, the `format`, the `bytes`, the `seconds` it
  took and `source`, `metadata` when a Parquet file's own statistics gave the counts, `data`
  when the rows were read; see `kerteriz.data.inspect_table`) and `column_chart` (`data`,
  `column`, `bins` (40), `top` (15): reads that one column and draws a histogram of a numeric
  column or the bars of the most frequent values of another, as `svg` with the numbers drawn
  in `table`). A CSV file is read in chunks of 100 000 rows, so memory stays bounded, and a
  row with more or fewer fields than the header is an error that names its line. `describe`
  with `columns` reads only those columns.
- The schedule screens use the commands of the command line and the MCP server: `schedule`
  (`content`; with `simulate`, `n`, `seed` and `save`, the simulation), `show` (the summary of
  the saved run), `chart` (`content`, `kind` `plan` without simulating, or `criticality` with
  `n` and `seed`; on the saved folder, `histogram` or `cumulative` of `duration` or `cost`) and
  `report` (the saved folder). The chart kind `plan` was added for this screen; no other
  command changed.
- The tree screens use the commands of the command line and the MCP server: `solve`
  (`content`: `value`, `policy`, `nodes`; with `information` and `control`, a chance node's
  name, the value of information and of control), `chart` (`content`, `kind` `tree` or
  `risk_profile`) and `report` (`content`).
- `onProgress` reports the load: a stage name (Loading Python, Loading packages, Installing
  kerteriz, Copying examples, Starting kerteriz), the fraction done, and the bytes downloaded
  of the total. If loading fails, `ready` rejects with an `EngineError`.

`WorkerEngine` implements the interface with a module web worker
([src/engine/worker.ts](../web/src/engine/worker.ts)), so an analysis never blocks the page
(see [browser.md](browser.md) for why it must be a module worker). The worker loads Pyodide
from the `engine/` folder next to the page, loads the core packages, installs the kerteriz
wheel with micropip and its normal dependency checks, copies the examples and imports
kerteriz and the modules a simulation uses. The messages between page and worker are typed in
[src/engine/protocol.ts](../web/src/engine/protocol.ts). Requests run one at a time, in order.

`LocalEngine` ([src/engine/local.ts](../web/src/engine/local.ts)) implements the same interface
over HTTP against the server of `kerteriz ui`, so the screens do not change; see
[ui.md](ui.md). `startEngine` ([src/engine/select.ts](../web/src/engine/select.ts)) chooses:
the local engine when the page carries the marks that server adds (the meta elements
`kerteriz-engine` with `local` and `kerteriz-key` with the secret), the browser engine
otherwise. Each engine has a `kind` (`browser` or `local`), which the header shows. The local
engine has two more methods, which the Data tab uses when they are there:
`listRootFiles()` (the CSV and Parquet files under the root, by their path relative to it)
and `attachPath(path)` (attaches one by that path, with no size rule). `ready` also gives
`root`, the root folder, and `pyodide` is empty.

## Publish to GitHub Pages

The workflow [Publish web app](../.github/workflows/pages.yml) builds the site with the engine
files from a clean checkout, runs the web checks (lint, type check, unit tests) and the end to
end tests on that build, and publishes it to GitHub Pages only when they all pass. It runs on
every push to `main` that changes `web/`, `src/`, `examples/` or the workflow itself, and can
be started by hand (**Actions**, **Publish web app**, **Run workflow**). Publishes run one at a
time; a newer one waits for the one in progress instead of cancelling it.

Pages must be enabled once, with GitHub Actions as the source, either in the repository's
**Settings**, **Pages**, **Build and deployment**, **Source**: **GitHub Actions**, or with the
GitHub command line:

```sh
gh api --method POST repos/<owner>/<repository>/pages -f build_type=workflow
```

The site's address is shown on the run's `deploy` job and in **Settings**, **Pages**:
`https://<owner>.github.io/<repository>/`. The `github-pages` environment the workflow uses
allows deployments from the default branch only, unless its protection rules are changed.
