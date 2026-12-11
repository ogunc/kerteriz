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

In this version the server serves the site built in a source checkout, `web/dist` (run
`npm ci`, `npm run engine` and `npm run build` in `web` first; see
[web.md](web.md#build-and-run-locally)). Without a built site the command says so in one
sentence and exits with code 2. The environment variable `KERTERIZ_UI_SITE` names another
folder holding a built site. Shipping the site inside the wheel is on the roadmap.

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
  clean stop; after a crash, delete the leftover folder by hand.
- The Data tab also lists the CSV and Parquet files under the root (hidden files and folders
  skipped, at most 1000) and attaches one by its path: the engine reads it where it is, the
  browser never reads it, and the browser engine's size rule (a notice above 250 MB, a refusal
  above 1 GB) does not apply. **Add file…** and dropping files still work: the page sends the
  file to the local engine, which keeps it in the work folder, within the size rule. A file
  attached from either source is linked as `models/files/<file name>` in the work folder, the
  path a linked input names (a hard link where the file system allows one, else a symbolic
  link, else a copy).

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
| data files | picked or dropped, read in place in the browser; 1 GB at most, a notice above 250 MB | files under the root attached by path with no size rule; picked or dropped files sent to the engine, within the same rule |
| memory | WebAssembly's 4 GiB | the computer's |
| extras (`stats`, `predict`, `sobol`) | not loaded | the ones installed, though no screen uses them yet |
| files written | kept in the page until it closes | in the work folder, removed at a clean stop |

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
