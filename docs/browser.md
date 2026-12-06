# Running in a browser

The kerteriz engine runs in a web browser through [Pyodide](https://pyodide.org), a build of
Python for WebAssembly. kerteriz is pure Python, and Pyodide ships the compiled libraries it
needs (NumPy, SciPy, pandas, PyArrow, pydantic, PyYAML, and statsmodels and scikit-learn for
the `stats` and `predict` extras), so the wheel from PyPI or from `uv build` installs as it
is, with normal dependency checking. SALib, for the `sobol` extra, installs from PyPI.

The CI job `test (pyodide)` runs the test suite in Pyodide 314.0.8 (Python 3.14) under Node
on every push ([scripts/run_pyodide_tests.mjs](../scripts/run_pyodide_tests.mjs)). Every test
runs there except the few that need what a browser does not have (listed below); those are
marked in [tests/platforms.py](../tests/platforms.py).

## Measured numbers

One machine's results, with kerteriz 0.0.1 in Pyodide 314.0.8 (Python 3.14) in headless
Chromium, against native CPython on the same machine. Expect other machines and networks to
differ.

| What | Measured |
|---|---|
| Download for the core (Pyodide, NumPy, SciPy, pandas, PyArrow, pydantic, PyYAML, kerteriz), compressed | 40.1 MB |
| Extra download for the `stats` extra (statsmodels) | 8.1 MB |
| Extra download for the `predict` extra (scikit-learn) | 4.6 MB |
| First result after opening the page (download, start, install, first run) | about 17 to 18 s |
| Later runs in the same page | about 0.2 s |
| Speed of analyses compared with native Python | 2 to 4 times slower |
| Results compared with native Python | equal within 1e-10 |
| Fitted forecasting and prediction models compared with native Python | relative differences up to about 4e-3 |

Simulations, sensitivity, decision trees, influence diagrams, optimization, schedule risk,
fitting and statistics give the same numbers as native Python, because they run the same
NumPy and SciPy code on the same seeds. Forecasting and prediction fit models with iterative
optimizers in statsmodels and scikit-learn, whose results depend on the library build; they
move by up to about 0.4 %. For the same reason the tests compare documented forecast and
prediction output only when the installed libraries are the versions in `uv.lock`.

## Limits on large data

One machine's results, with Pyodide 314.0.8 in headless Chromium, on a table of 11 columns
(8 numeric, two categorical, one date stored as text). Expect other machines and browsers to
differ.

| What | Measured |
|---|---|
| Whole table read | works up to about 1 GB of CSV (12.5 million rows, 11 columns); fails at 1.5 GB, when WebAssembly memory reaches its 4 GiB cap |
| One column read | works from a 2 GB file |
| Simulation | ran to 1e7 samples on `examples/project_cost` and 1e6 on `examples/small_build` |
| Responsiveness, engine in a module web worker | the page stayed responsive: timer gaps of 20 to 38 ms during an analysis |
| Responsiveness, engine on the main thread | the page was blocked for the whole analysis |

WebAssembly memory is capped at 4 GiB, so what fits is bounded by the largest copy of the data
an analysis makes, not by the machine. kerteriz reads only the columns an analysis uses (a
model's `fit` and `empirical` inputs, `fit`, `describe` with columns, the tests, `forecast`,
`regress`, and `train` with named features), ranks fit candidates on a subsample of large
columns, trains predictors on a sample of large tables and fits linear regressions without a
pseudo inverse of the design; see [fitting.md](fitting.md), [prediction.md](prediction.md) and
[statistics.md](statistics.md). A simulation keeps every sample in memory; beyond about 1e7
samples it needs chunked simulation with streaming statistics, which is on the roadmap.

### Run the engine in a module web worker

Run Pyodide and kerteriz in a web worker, not on the page's main thread: an analysis runs for
seconds to minutes and blocks the thread it runs on. The worker must be a module worker
(`new Worker(url, { type: "module" })`); the measured Pyodide release refused to start in a
classic worker.

### Mount user files without copying them

Writing a user's file into Pyodide's in-memory file system copies all of it into WebAssembly
memory, where it counts against the 4 GiB cap before any column is read. In a worker, mount
the `File` objects from a file input with the worker file system (WORKERFS) instead: Python
then reads them in place, and a column read takes only that column's memory.

```js
// page
const worker = new Worker("engine.js", { type: "module" });
input.onchange = () => worker.postMessage({ files: [...input.files] });

// engine.js, a module worker
import { loadPyodide } from "./pyodide/pyodide.mjs";
const pyodide = await loadPyodide();
pyodide.FS.mkdir("/data");
self.onmessage = ({ data }) => {
  pyodide.FS.mount(pyodide.FS.filesystems.WORKERFS, { files: data.files }, "/data");
  // Python now sees /data/<file name>, for example kerteriz.fit(kerteriz.load_column(...))
};
```

## What does not work there

- **The `kerteriz` console command.** A page has no shell and no executables, so the console
  entry point is not installed as a program. Call the same code in process instead:
  `kerteriz.cli.main(["simulate", "model.yaml", "--json"])` returns the exit code and prints
  what the command prints.
- **The MCP server.** `kerteriz mcp` talks over stdio to a client that starts it as a child
  process. A page cannot start processes or accept connections, and the SDK's stdio transport
  reads the standard streams from worker threads, which Pyodide does not have. Use the Python
  API directly.
- **Subprocesses.** WebAssembly in a browser has no way to start another process, so
  `subprocess` and `multiprocessing` fail. kerteriz itself never starts one.
- **Threads.** Pyodide is built without thread support, so `threading.Thread.start` fails.
  kerteriz runs everything in one thread (scikit-learn models are trained with `n_jobs=1`).
- **Direct access to local files.** A page cannot read the user's disk. Python in Pyodide sees
  an in-memory file system: write a file there first (from a file input or a download, with
  `pyodide.FS.writeFile`), or mount the user's files without copying them (see above), then
  pass its path to kerteriz as usual. Files written there are gone when the page closes
  unless the page saves them.

Some NumPy linear algebra calls behave differently too: in Pyodide, a Cholesky factorization
of a singular matrix returns NaN instead of raising an error. kerteriz checks those results
and takes the same fallback as on native Python.

## Loading the wheel in a page

Serve the page, the Pyodide release files (in `pyodide/` here) and the kerteriz wheel from
the same place. micropip installs the dependencies from the Pyodide release.

```html
<script src="pyodide/pyodide.js"></script>
<script type="module">
  const pyodide = await loadPyodide();
  await pyodide.loadPackage("micropip");
  const wheel = new URL("kerteriz-0.0.1-py3-none-any.whl", location.href).href;
  await pyodide.pyimport("micropip").install(wheel);
  document.body.textContent = await pyodide.runPythonAsync(`
from kerteriz import Model, simulate
model = Model.from_dict({"name": "cost", "outputs": {"total": "labour + material"},
    "inputs": {"labour": {"type": "pert", "low": 80, "mode": 100, "high": 150}, "material": 50}})
simulate(model, n=10_000, seed=42).summary().to_string()`);
</script>
```

For the extras, add `"statsmodels"`, `"scikit-learn"` or (from PyPI) `"SALib"` to what
micropip installs.
