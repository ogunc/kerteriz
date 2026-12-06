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
  `pyodide.FS.writeFile`), then pass its path to kerteriz as usual. Files written there are
  gone when the page closes unless the page saves them.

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
