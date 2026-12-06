# Web app

The web app in [web/](../web) is a static page that runs the kerteriz engine in the browser.
There is no server: the page, Python ([Pyodide](https://pyodide.org)), the packages kerteriz
needs and the kerteriz wheel are plain files served from one place, and the page requests
nothing from any other origin. Models and results never leave the browser.

This first version has one screen: pick one of the repository's example models, set the
number of samples and a seed, and run. The page shows the run line (samples, method, seed),
the summary table of the inputs and outputs, and the histogram of the first output, drawn by
the engine as SVG. Later slices add the model editor, sensitivity, reports, data files,
decision trees and schedules (see [ROADMAP.md](../ROADMAP.md)).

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
npm run e2e         # end to end test of dist/ in headless Chromium
npm run format      # rewrite the files in Prettier's style
```

The end to end test ([e2e/run.mjs](../web/e2e/run.mjs)) serves `dist/` under `/kerteriz/`
from a server it starts and stops itself, waits for the engine, simulates `project_cost`
with seed 1 and checks that the mean of `total` in the table equals the one the repository's
Python gives for the same run. It fails if the page requests anything from another origin. It
needs Chromium for Playwright (`npx playwright install chromium`) and `uv sync` in the
repository root. The CI job `web` runs all of these.

### Size and speed

One machine's results, Pyodide 314.0.8 in headless Chromium, files served locally:

| What | Measured |
|---|---|
| The page itself (HTML, JavaScript, CSS) | 0.24 MB, 0.08 MB compressed |
| The engine files | 48.0 MB, 40.2 MB compressed |
| From opening the page to ready (download, start, install, imports) | about 12 to 21 s |
| First simulation of `project_cost`, 10 000 samples, with its chart | about 1 s |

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
  examples are in `/home/pyodide/examples`; the working folder is `/home/pyodide`.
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

A local server engine (`kerteriz ui`, on the roadmap) can implement the same interface over
HTTP, so the screens do not change.

## Publish to GitHub Pages

The workflow [Publish web app](../.github/workflows/pages.yml) builds the site with the engine
files and publishes it to GitHub Pages. It runs only when started by hand. The repository
owner does this once:

1. In the repository on GitHub, open **Settings**, then **Pages**.
2. Under **Build and deployment**, set **Source** to **GitHub Actions**.
3. Open **Actions**, choose **Publish web app** and click **Run workflow** on `main`.
4. When it is done, the site's address is shown on the run's `deploy` job and in
   **Settings**, **Pages**: `https://<owner>.github.io/<repository>/`.

Run the workflow again to publish a newer version. The `github-pages` environment it creates
allows deployments from the default branch only, unless its protection rules are changed.
