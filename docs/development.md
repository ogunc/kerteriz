# Development

How to set up a working copy, run the checks CI runs, and build the web app locally.

## What you need

- Git.
- [uv](https://docs.astral.sh/uv/), which also installs the pinned Python (3.13, in
  `.python-version`).
- uv 0.13, from 0.13.5 on. `required-version` in `pyproject.toml` says so, and another uv
  stops with an error instead of rewriting `uv.lock`. CI's `astral-sh/setup-uv` installs the
  newest uv in that range (0.13.13 when this was written). The lock file (format version 1,
  revision 3) does not record which uv wrote it; `uv lock` with 0.13.5 leaves it byte for
  byte, and CI's `uv sync --locked` with 0.13.13 accepts it. `uv self update` or the
  installer brings uv into the range.
- Node 22.12 or later with npm, for the web app and the browser runtime tests only.

## Setting up

On Linux:

```sh
git clone https://github.com/ogunc/kerteriz.git
cd kerteriz
uv sync --locked          # .venv with the package, every extra and the dev tools
```

On Windows, in PowerShell, the same commands work. Two settings avoid known differences:

```powershell
git clone --config core.autocrlf=false https://github.com/ogunc/kerteriz.git
cd kerteriz
uv sync --locked
```

- `core.autocrlf=false` keeps the repository's LF line endings in the working copy. With
  `true` (the default of many Git installations on Windows), Prettier reports every file of
  `web/`, and one end to end test fails, most likely for the same reason (see the Windows
  section of [ROADMAP.md](../ROADMAP.md)). In an existing clone, run
  `git config core.autocrlf false`, then `git rm --cached -r -q . ; git reset --hard` to check
  the files out again (this discards uncommitted changes).
- A few tests create symbolic links, which an ordinary Windows account may not do; they fail
  with WinError 1314. Turning on Developer Mode in the system settings allows it.

## Python checks

```sh
uv run pytest                 # the default suite
uv run ruff check .           # lint
uv run ruff format --check .  # formatting; `uv run ruff format .` rewrites the files
```

The default run leaves out the tests marked `slow` (see `pyproject.toml`), which repeat a
property many times or under every processor kernel. Run them on their own:

```sh
uv run pytest -m slow
```

CI also runs the suite with the lowest versions of the direct dependencies that
`pyproject.toml` allows:

```sh
uv venv .venv-lowest
uv pip install --python .venv-lowest --resolution lowest-direct -e ".[sobol,stats,predict,mcp]" pytest
.venv-lowest/bin/python -m pytest    # .venv-lowest\Scripts\python -m pytest on Windows
```

## Browser runtime tests

The suite also runs in Pyodide (Python compiled to WebAssembly) under Node, as in a browser
(see [browser.md](browser.md)). From the repository root, with the Pyodide version pinned as
`PYODIDE_VERSION` in [.github/workflows/ci.yml](../.github/workflows/ci.yml):

```sh
uv build --wheel
npm install --no-save --no-audit --no-fund pyodide@314.0.8
node scripts/run_pyodide_tests.mjs dist/kerteriz-0.1.0-py3-none-any.whl
```

## Web checks

In `web/` (see [web.md](web.md#checks) for what each covers):

```sh
cd web
npm ci
npm run lint        # ESLint and Prettier
npm run typecheck   # TypeScript
npm test            # unit tests
```

The end to end tests run the production build in headless Chromium and compare it with the
repository's Python, so they need the build and `uv sync` in the root:

```sh
npm run engine                      # Pyodide, its packages and the kerteriz wheel
npm run build                       # dist/
npx playwright install chromium     # once
npm run e2e
```

Each test starts and stops its own server on a free local port.

## Building the web app locally

```sh
cd web
npm run engine      # again after changing the Python code
npm run build       # the site in web/dist
npm run preview     # serves web/dist at http://localhost:4173
```

`npm run dev` serves the app with reload at http://localhost:5173. Neither `public/engine`
nor `dist` is committed.

## Where caches go

| What | Default | Move it with |
|---|---|---|
| uv's package cache | the user cache folder (`~/.cache/uv`, `%LOCALAPPDATA%\uv\cache`) | `UV_CACHE_DIR` |
| Python versions uv installs | the user data folder | `UV_PYTHON_INSTALL_DIR` |
| npm's cache | `~/.npm`, `%LOCALAPPDATA%\npm-cache` | `npm_config_cache` |
| Chromium for the end to end tests | `~/.cache/ms-playwright`, `%LOCALAPPDATA%\ms-playwright` | `PLAYWRIGHT_BROWSERS_PATH` |
| Temporary files of tests and builds | the system temporary folder | `TEMP` and `TMP` (Windows), `TMPDIR` (Linux) |
| The Pyodide download of the web app | `web/.engine-cache` | |
| The virtual environment | `.venv` | `UV_PROJECT_ENVIRONMENT` |

For example, to keep everything on another drive on Windows, set these before running the
commands above:

```powershell
$env:UV_CACHE_DIR = "E:\cache\uv"
$env:UV_PYTHON_INSTALL_DIR = "E:\cache\uv-python"
$env:npm_config_cache = "E:\cache\npm"
$env:PLAYWRIGHT_BROWSERS_PATH = "E:\cache\ms-playwright"
$env:TEMP = "E:\cache\tmp"
$env:TMP = "E:\cache\tmp"
```

## Releasing

See [releasing.md](releasing.md).
