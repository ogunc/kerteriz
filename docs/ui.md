# The local engine (kerteriz ui)

`kerteriz ui` opens the [web app](web.md) on your computer with the local engine: the screens
are the same as on the public site, but the analyses run in the Python kerteriz is installed
in, not in the browser. Results are those of the [command line](cli.md), exactly, and nothing
is downloaded: there is no engine to load into the page.

```text
kerteriz ui --root /path/to/project
```

| option | meaning |
| --- | --- |
| `--root DIR` | the folder the engine may read and write; every path must lie inside it (default: the current folder) |
| `--no-browser` | print the address without opening the default browser |

The command starts a server on the loopback address 127.0.0.1, on a free port, prints the
address and opens it in the default browser:

```text
kerteriz ui: the local engine for /path/to/project
Open http://127.0.0.1:52417/?key=3K0m...
Press Ctrl+C to stop.
```

Ctrl+C stops it: the server closes, the engine process ends and the work folder is removed
(on Windows, Ctrl+Break does the same). Closing the browser tab does not stop it.

## Where the web app comes from

The command serves the first built web app it finds:

1. the folder the environment variable `KERTERIZ_UI_SITE` names, when it is set;
2. the web app the wheel ships, `kerteriz/_site` in the installed package: after
   `pip install kerteriz` the command works with no checkout;
3. in a source checkout, the build in `web/dist` (run `npm ci` and `npm run build` in `web`
   first; see [web.md](web.md#build-and-run-locally)).

Without any of them the command says so in one sentence and exits with code 2.

The wheel carries only what the local engine serves: the page and its assets, about 0.4 MB
(the wheel grows by about 120 KB compressed). The files of the engine that runs in the browser
(`web/dist/engine`: Pyodide, its packages and a kerteriz wheel, about 46 MB) are left out. The
build hook [hatch_build.py](../hatch_build.py) puts the site in when `web/dist` holds a build;
the environment variable `KERTERIZ_WHEEL_SITE` set to `require` makes the build fail without
one (the release workflow and CI set it), and `skip` leaves it out (the wheel the browser engine
loads, built by `npm run engine`).

The wheel is the supported way to install the web app. The source distribution holds the web
app's sources but no build, so a wheel built from it (`pip install --no-binary kerteriz`) has
no web app: `kerteriz ui` then says it is not built, and `KERTERIZ_UI_SITE` can name a build.

## What it does

- The page `kerteriz ui` serves carries two marks: the engine kind and the secret of the
  session. With them the page uses the local engine; without them (the public site, any static
  host) it uses the engine in the browser. The screens reach both through the same interface
  ([web.md](web.md#the-engine-interface)) and do not know which one they talk to.
- The header shows which engine is in use: **Engine: local, on this computer** or **Engine: in
  this browser**. Under the editor, the versions line gives the root folder.
- The commands run in a child Python process, one at a time, in the order the page sends them.
  **Stop** ends that process and starts a new one, as it replaces the worker in the browser.
- Models, decision trees and schedules open, validate, run and download as with the browser
  engine. The page names files by the same engine paths (`/home/pyodide/...`); the server maps
  them to its work folder, `ROOT/.kerteriz-ui/<session>`, which holds the copies of the
  examples, the saved runs and the files sent from the page. The work folder is removed at a
  clean stop. While a session runs it holds a lock on a file in its folder,
  `.session.lock`; when `kerteriz ui` starts, it removes the folders of `ROOT/.kerteriz-ui`
  whose lock is free (left by a session that crashed or was killed) and says how many. It
  leaves the folder of a session still running, a folder without the lock file and anything
  else in the root.
- The Data tab also lists the CSV and Parquet files under the root (hidden files and folders
  skipped, at most 1000) and attaches one by its path: the engine reads it where it is, the
  browser never reads it, and the browser engine's size rule (a notice above 250 MB, a refusal
  above 1 GB) does not apply. **Add file…** and dropping files still work: the page sends the
  file to the local engine, which keeps it in the work folder, within the size rule. A file
  attached from either source is linked as `models/files/<file name>` in the work folder, the
  path a linked input names (a hard link where the file system allows one, else a symbolic
  link, else a copy).
- The page remembers a file attached by path, by its path relative to the root, and after a
  reload attaches it again by itself. It lists the file as missing, with **Attach again…**,
  only when the engine answers that it is no longer there. A picked or dropped file is listed as
  missing after a reload, as with the browser engine. The page's storage belongs to its
  address, whose port changes with each start of `kerteriz ui`, so nothing is remembered from
  one session to the next.

## The safety rules

- **The loopback address only.** The server binds to 127.0.0.1 and to nothing else. There is
  no option to bind to another address.
- **A secret for every request.** The server makes a random secret at start. The address it
  prints holds it once: the server answers that address with a cookie (`HttpOnly`,
  `SameSite=Strict`) and a redirect to the address without the secret, and the page sends the
  secret in the `X-Kerteriz-Key` header with each engine request. A request without the
  secret is refused with 401.
- **Its own address only.** A request whose `Host` is not `127.0.0.1:<port>`, or whose
  `Origin` is another origin than `http://127.0.0.1:<port>`, is refused with 403. This keeps
  other web pages, and names that resolve to the loopback address, from reaching it.
- **The root rule of the MCP server.** Every path a request names is resolved, `..` and
  symbolic links included, and must lie inside the root, with the same code the MCP server
  uses ([mcp.md](mcp.md#the-root-rule-and-the-limits)); so must the data files a model reads
  and the files a saved result points to. A path outside is refused with 403 and the error
  type `PathOutsideRoot`.
- **Only the commands.** The page can run only the commands of the shared command layer
  (`kerteriz.commands.COMMANDS`, the ones the browser engine runs), with their keyword
  arguments; an unknown command is refused with 404. Nothing else runs code: the engine process
  does not put its working folder on the module search path, and no command loads a pickled
  file.
- **No outbound request.** The server and the engine make no request to another computer.

Everyone who can run programs as you on the computer can reach the server, as with any local
tool; the secret keeps other web pages and other users of a shared address out.

## The local engine and the browser engine

| | browser engine | local engine |
| --- | --- | --- |
| where the analyses run | Pyodide in a web worker of the page | the Python kerteriz is installed in |
| first visit | downloads about 40 MB, then 12 to 21 s to ready | nothing to download; a few seconds to start the engine process |
| results | the same numbers as the command line; a sum can differ in its last digit | exactly the command line's numbers |
| data files | picked or dropped, read in place in the browser; 1 GB at most, a notice above 250 MB | files under the root attached by path with no size rule (a 1.5 GB CSV measured below); picked or dropped files sent to the engine, within the same rule |
| memory | WebAssembly's 4 GiB | the computer's |
| extras (`stats`, `predict`, `sobol`) | not loaded | the ones installed, though no screen uses them yet |
| files written | kept in the page until it closes | in the work folder, removed at a clean stop or at the next start |

## A large file

A file the browser engine refuses (above 1 GB) works with the local engine. One measurement: a
1.5 GB CSV of 20.5 million rows and 11 columns (8 numeric, two categorical, one date stored as
text, like the file of the [browser limits](browser.md#limits-on-large-data)), attached by its
path. Each step ran in a new engine process; the time is that of the step's requests, and the
memory is the engine process's peak working set (its peak commit in brackets).

Machine: a laptop with a 10 core, 12 thread mobile processor, 16 GiB of memory and an NVMe
SSD, Windows, Python 3.13.

| step | wall time | peak memory |
| --- | --- | --- |
| inspect (row count, column types, first 20 rows) | 33 s | 0.33 GiB (1.0 GiB) |
| summary numbers and chart of one column (`cost`) | 25 s | 0.61 GiB (1.3 GiB) |
| fit of `cost` with charts (best: lognormal) | 34 s | 1.28 GiB (2.1 GiB) |
| a model run, 10,000 samples, with an input fitted to `cost` (a linked input) | 29 s | 1.28 GiB (2.1 GiB) |

Each step reads the file again: the engine keeps no table between commands. An earlier run on
the same machine took 14 to 21 s a step, so expect the times to vary with the disk cache and
the machine's load. The engine was not tuned for this; the steps read whole columns of the
file.

## Requests

The page and the server speak JSON over HTTP; every request carries the secret. They are not
a public interface and can change.

| request | what it does |
| --- | --- |
| `POST /api/engine` | starts an engine for the page: its `generation` number and the engine information |
| `POST /api/stop` | ends the engine of that generation (Stop) |
| `POST /api/execute` | runs a command (`generation`, `command`, `args`): its JSON document, or its error document with 422 |
| `POST /api/write`, `GET /api/read` | write or read a file by its engine path (`path`, `generation`) |
| `POST /api/upload` | a file the page sends (`name`, `generation`): its engine path |
| `POST /api/attach`, `POST /api/detach` | attach a file under the root by its path relative to the root, or detach it |
| `GET /api/files` | the CSV and Parquet files under the root |
| `POST /api/quit` | stops the server, as Ctrl+C does (the end to end test uses it) |

A request of an engine that was stopped or replaced is refused with 409 and the error type
`EngineStopped`.
