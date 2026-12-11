"""The local engine: ``kerteriz ui`` serves the web app against the installed Python.

The web app's screens reach an engine through one interface (execute a command, write and
read a file, attach a data file). In a browser that engine is Pyodide in a web worker; here it
is this server, which runs the same commands of :mod:`kerteriz.commands` in a child Python
process, so the results are those of the command line.

The page names files by the paths the browser engine has (``/home/pyodide/...``). The server
maps them to a work folder of its own inside the root, ``ROOT/.kerteriz-ui/<session>``, which
it creates at start and removes at a clean stop. Every path a request names then goes through
the root rule of the MCP server (:class:`kerteriz.mcp_server.Root`): it is resolved, ``..``
and symbolic links included, and must lie inside the root.

The session holds a lock on a file in its folder while it runs, so a later start can tell a
folder left by a crashed session (its lock is free) from one of a session still running, and
removes only the first kind.

The safety rules:

- the server binds to the loopback address 127.0.0.1 only, on a free port;
- every request carries the secret made at start: the address the command prints and opens
  holds it once, the server answers with a cookie for the page's own files and a redirect to
  the address without it, and the page sends it in a header with each engine request;
- a request whose ``Host`` or ``Origin`` is not the server's own address is refused;
- only the commands of :data:`kerteriz.commands.COMMANDS` can be run, with their keyword
  arguments, in the child process; nothing else runs code;
- the server makes no outbound request.

Start it with ``kerteriz ui --root DIR``. It serves the built web app the wheel ships in
``kerteriz/_site``, or the repository's ``web/dist`` in a source checkout (run
``npm run build`` in ``web`` first).
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import IO, Any
from urllib.parse import parse_qs, urlsplit

from kerteriz import __version__
from kerteriz import commands as cmd
from kerteriz.commands import CommandError, invalid
from kerteriz.mcp_server import Root, data_folder

__all__ = [
    "DATA_EXTENSIONS",
    "HOME",
    "HOST",
    "WORK_FOLDER",
    "UiServer",
    "find_site",
    "remove_stale_sessions",
    "serve",
]

HOST = "127.0.0.1"
#: the engine's home folder as the page names it: the browser engine's home
HOME = "/home/pyodide"
#: the folder inside the root that holds each session's work folder
WORK_FOLDER = ".kerteriz-ui"
#: a session's folder name in the work folder: 12 hex digits
SESSION_NAME = re.compile(r"[0-9a-f]{12}")
#: the file in a session's folder that the running session holds a lock on
LOCK_FILE = ".session.lock"
DATA_EXTENSIONS = (".csv", ".parquet", ".pq")
#: the files a picker sends are held to the browser engine's size rule
UPLOAD_LIMIT = 1_000_000_000
MAX_JSON_BYTES = 64_000_000
MAX_LISTED_FILES = 1000
#: an unread body up to this size is read before a refusal is sent
MAX_DRAIN = 16_000_000
MAX_SCANNED = 50_000
#: the keyword arguments of the commands that name a file or a folder
PATH_ARGUMENTS = ("file", "base_dir", "save", "folder", "data", "source", "output")
KEY_HEADER = "X-Kerteriz-Key"
#: names the folder of a built web app to serve, in place of the one found
SITE_VARIABLE = "KERTERIZ_UI_SITE"
NO_SITE = (
    "the web app is not built: run `npm ci`, `npm run engine` and `npm run build` in the web "
    "folder of a kerteriz checkout first"
)
CONTENT_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json",
    ".svg": "image/svg+xml",
    ".wasm": "application/wasm",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".whl": "application/zip",
    ".zip": "application/zip",
    ".txt": "text/plain; charset=utf-8",
}

# imports kerteriz and what a simulation, its saved folder and its charts use, so the first
# run does not pay for them (as the browser engine does)
_WARM = (
    "pandas",
    "pyarrow.parquet",
    "scipy.stats",
    "kerteriz.charts",
    "kerteriz.fitting",
    "kerteriz.simulation",
)


def find_site() -> Path | None:
    """The folder of the built web app: the folder named by the environment variable
    ``KERTERIZ_UI_SITE`` when set, else ``kerteriz/_site`` in a wheel that ships it, else the
    repository's ``web/dist`` in a source checkout; None when none holds an index.html."""
    named = os.environ.get(SITE_VARIABLE)
    checkout = Path(__file__).resolve().parent.parent.parent / "web" / "dist"
    folders = [Path(named)] if named else [_package_site(), checkout]
    for folder in folders:
        if (folder / "index.html").is_file():
            return folder
    return None


def _package_site() -> Path:
    """Where a wheel ships the built web app: ``kerteriz/_site``."""
    return Path(__file__).resolve().parent / "_site"


class Refused(Exception):
    """A request the server will not serve: an HTTP status and the engine's error document."""

    def __init__(self, status: int, type: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.type = type


class Stopped(Exception):
    """The engine process ended (Stop, or a new engine replaced it)."""


# ---------------------------------------------------------------------------
# The engine process
# ---------------------------------------------------------------------------


def run_command(name: str, args: Any) -> dict[str, Any]:
    """One command's JSON document, or the error document ``{"error": {"type", "message"}}``
    the command line and the MCP server give."""
    try:
        if name not in cmd.COMMANDS:
            known = ", ".join(cmd.COMMANDS)
            raise CommandError(f"unknown command {name!r}; the commands are {known}")
        if not isinstance(args, dict) or "report" in args:
            raise invalid("the arguments must be an object of keyword arguments")
        return cmd.to_jsonable(cmd.execute(name, **args))
    except Exception as exc:
        _, kind, message = cmd.classify(exc)
        return {"error": {"type": kind, "message": message}}


def engine_main(home: str) -> None:
    """The child process: reads one ``[command, args]`` JSON line at a time on stdin and
    answers with one JSON line on stdout, until stdin closes."""
    import warnings

    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # the server stops it
    out = sys.stdout
    sys.stdout = sys.stderr  # anything a library prints stays out of the answers
    os.chdir(home)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        import importlib

        for module in _WARM:
            importlib.import_module(module)
    out.write('"ready"\n')
    out.flush()
    for line in sys.stdin:
        try:
            name, args = json.loads(line)
            document = run_command(str(name), args)
            text = json.dumps(document, allow_nan=False, separators=(",", ":"))
        except Exception as exc:
            _, kind, message = cmd.classify(exc)
            text = json.dumps({"error": {"type": kind, "message": message}})
        out.write(text + "\n")
        out.flush()


class EngineProcess:
    """A child Python process that runs commands one at a time; ``stop`` ends it at once."""

    def __init__(self, home: Path) -> None:
        self.started = time.perf_counter()
        self.process = subprocess.Popen(
            # -P: the work folder (the current one) is not put on the module search path
            [sys.executable, "-P", "-m", "kerteriz.ui_server", "engine", str(home)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            cwd=home,
        )
        self.lock = threading.Lock()
        self.stopped = False
        self.used = False
        self.ready_seconds: float | None = None

    def wait_ready(self) -> float:
        """Waits until the child has imported kerteriz; returns the seconds since it started."""
        with self.lock:
            if self.ready_seconds is None:
                line = self._read()
                if json.loads(line) != "ready":
                    raise Stopped("the engine did not start")
                self.ready_seconds = time.perf_counter() - self.started
        return self.ready_seconds

    def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        self.used = True
        with self.lock:
            if self.stopped:
                raise Stopped("the engine was stopped")
            try:
                assert self.process.stdin is not None
                self.process.stdin.write(json.dumps([name, args]) + "\n")
                self.process.stdin.flush()
            except (OSError, ValueError) as exc:
                raise Stopped("the engine was stopped") from exc
            line = self._read()
        return json.loads(line)

    def _read(self) -> str:
        try:
            assert self.process.stdout is not None
            line = self.process.stdout.readline()
        except (OSError, ValueError) as exc:
            raise Stopped("the engine was stopped") from exc
        if not line:
            raise Stopped("the engine was stopped")
        return line

    def stop(self) -> None:
        self.stopped = True
        if self.process.poll() is None:
            self.process.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(timeout=30)
        for stream in (self.process.stdin, self.process.stdout):
            with contextlib.suppress(OSError, ValueError):
                if stream is not None:
                    stream.close()


# ---------------------------------------------------------------------------
# The work folder and the paths of the page
# ---------------------------------------------------------------------------


def _lock(path: Path) -> IO[bytes] | None:
    """Opens ``path`` and takes an exclusive lock on it without waiting: the open file, which
    holds the lock until :func:`_unlock`, or None when another holder has it."""
    try:
        handle = path.open("a+b")
    except OSError:
        return None
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _unlock(handle: IO[bytes]) -> None:
    with contextlib.suppress(OSError):
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    handle.close()


def remove_stale_sessions(base: Path) -> list[str]:
    """Removes the folders in the work folder ``base`` that a session left when it did not stop
    cleanly: a folder named as a session's, holding the lock file, whose lock nobody holds. A
    folder of a running session (its lock is held), a folder without the lock file and anything
    else are left. Returns the names removed."""
    removed: list[str] = []
    try:
        folders = sorted(base.iterdir())
    except OSError:
        return removed
    for folder in folders:
        if not SESSION_NAME.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        lock = folder / LOCK_FILE
        if not lock.is_file():
            continue
        handle = _lock(lock)
        if handle is None:
            continue  # the session is running
        _unlock(handle)
        shutil.rmtree(folder, ignore_errors=True)
        if not folder.exists():
            removed.append(folder.name)
    return removed


def _link(target: Path, link: Path) -> None:
    """Makes ``link`` reach the file ``target``: a hard link, else a symbolic link, else a
    copy (on a file system that has neither)."""
    link.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        link.unlink()
    try:
        os.link(target, link)
    except OSError:
        try:
            link.symlink_to(target)
        except OSError:
            shutil.copyfile(target, link)


class Workspace:
    """The session's work folder inside the root, the engine paths that map to it, and the
    data files attached now."""

    def __init__(self, root: Root) -> None:
        self.root = root
        self.base = root.path / WORK_FOLDER
        #: the folders of crashed sessions removed at start
        self.removed = remove_stale_sessions(self.base)
        self.path = self.base / secrets.token_hex(6)
        self.path.mkdir(parents=True)
        self.lock_handle = _lock(self.path / LOCK_FILE)
        self.mounts: dict[str, Path] = {}  # engine path -> real file
        self.links: dict[str, str] = {}  # file name -> the engine path that holds the link
        self.count = 0
        self.lock = threading.Lock()
        self.examples, self.data_files = self._copy_examples()
        self._pattern: re.Pattern[str] | None = None
        self._engine_of: dict[str, str] = {}

    # -- the examples ------------------------------------------------------------------

    def _copy_examples(self) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
        """Copies the examples to ~/examples and the data files of the example models to the
        model folder, as the browser engine does; returns the examples and their data files."""
        source = data_folder() / "examples"
        target = self.path / "examples"
        models = self.path / "models"
        if source.is_dir():
            shutil.copytree(source, target, dirs_exist_ok=True)
        target.mkdir(exist_ok=True)
        found = []
        for path in sorted(target.rglob("*.yaml")):
            folder = path.parent.relative_to(target).as_posix()
            name = folder if path.name == "model.yaml" else f"{folder}/{path.stem}"
            try:
                kind = cmd.detect_kind(path)
            except Exception:
                continue
            found.append({"name": name, "path": self.engine_path(path), "kind": kind})
            if kind == "model":
                shutil.copytree(
                    path.parent,
                    models,
                    ignore=shutil.ignore_patterns("*.yaml", "*.yml", "*.md"),
                    dirs_exist_ok=True,
                )
        models.mkdir(exist_ok=True)
        (self.path / "data").mkdir(exist_ok=True)
        data = [
            {
                "name": p.relative_to(target).as_posix(),
                "path": self.engine_path(p),
                "size": p.stat().st_size,
            }
            for p in sorted(target.rglob("*"))
            if p.suffix.lower() in DATA_EXTENSIONS and p.is_file()
        ]
        return found, data

    # -- paths -------------------------------------------------------------------------

    def engine_path(self, real: Path) -> str:
        """The engine path of a file in the work folder."""
        return f"{HOME}/{real.relative_to(self.path).as_posix()}"

    def real(self, value: str) -> Path:
        """The real path of an engine path, before the root rule: an attached file, a path
        under the engine's home, or any other path (relative ones to the home)."""
        if value in self.mounts:
            return self.mounts[value]
        if value == HOME or value.startswith(HOME + "/"):
            return self.path / value[len(HOME) + 1 :]
        p = Path(value).expanduser()
        return p if p.is_absolute() else self.path / p

    def resolve(self, value: Any, what: str) -> Path:
        """An engine path as a real path inside the root, or the refusal PathOutsideRoot."""
        if not isinstance(value, str) or not value:
            raise Refused(400, "InvalidInput", f"{what} must be a non-empty path")
        try:
            return self.root.resolve(self.real(value), what)
        except CommandError as exc:
            raise Refused(403, exc.type, str(exc)) from exc

    def check(self, call: Callable[[], None]) -> None:
        """Runs one of the root's checks, turning its refusal into a 403."""
        try:
            call()
        except CommandError as exc:
            raise Refused(
                403 if exc.type == "PathOutsideRoot" else 400, exc.type, str(exc)
            ) from exc

    def arguments(self, command: str, args: dict[str, Any]) -> dict[str, Any]:
        """The command's arguments with every path mapped to the real one and checked by the
        root rule, as the MCP server checks them: the file itself, the data a model reads and
        the files a saved result points to."""
        out = dict(args)
        names = [n for n in PATH_ARGUMENTS if not (command == "sensitivity" and n == "output")]
        for name in names:
            if isinstance(out.get(name), str):
                out[name] = str(self.resolve(out[name], name))
        base = Path(out["base_dir"]) if isinstance(out.get("base_dir"), str) else self.path
        content = out.get("content")
        if isinstance(content, str):
            self.check(lambda: self.root.check_model_data(_yaml(content), base, "content"))
        if isinstance(out.get("document"), dict):
            document = out["document"]
            self.check(lambda: self.root.check_model_data(document, base, "document"))
        for name in ("file", "source", "folder"):
            value = out.get(name)
            if isinstance(value, str):
                path = Path(value)
                if path.is_dir():
                    self.check(lambda path=path: self.root.check_saved(path))
                else:
                    self.check(lambda path=path: self.root.check_yaml_file(path))
        return out

    def virtual(self, value: Any) -> Any:
        """A command's document with the real paths of the work folder and of the attached
        files written back as engine paths."""
        if isinstance(value, str):
            return self._pattern_now().sub(self._replace, value)
        if isinstance(value, list):
            return [self.virtual(v) for v in value]
        if isinstance(value, dict):
            return {k: self.virtual(v) for k, v in value.items()}
        return value

    def _pattern_now(self) -> re.Pattern[str]:
        if self._pattern is None:
            pairs = {str(self.path): HOME, self.path.as_posix(): HOME}
            for engine, real in self.mounts.items():
                pairs |= {str(real): engine, real.as_posix(): engine}
            self._engine_of = pairs
            alternatives = "|".join(re.escape(r) for r in sorted(pairs, key=len, reverse=True))
            self._pattern = re.compile(f"({alternatives})((?:[\\\\/][^\\s'\"]*)?)")
        return self._pattern

    def _replace(self, match: re.Match[str]) -> str:
        return self._engine_of[match.group(1)] + match.group(2).replace("\\", "/")

    # -- data files --------------------------------------------------------------------

    def _new_mount(self, name: str) -> tuple[str, Path]:
        self.count += 1
        folder = self.path / "data" / str(self.count)
        folder.mkdir(parents=True)
        return f"{HOME}/data/{self.count}/{name}", folder / name

    def _link_by_name(self, name: str, engine: str, real: Path) -> None:
        """Links ``models/files/<name>`` to the file, the path a linked input names; the newest
        file of a name takes the link."""
        _link(real, self.path / "models" / "files" / name)
        self.links[name] = engine

    def upload(self, name: str, size: int, read: Callable[[int], bytes]) -> dict[str, Any]:
        """Writes a file the page sends (a picked or dropped file) and attaches it."""
        name = _file_name(name)
        if size > UPLOAD_LIMIT:
            raise Refused(413, "FileTooLarge", f"{name} is larger than 1 GB")
        with self.lock:
            engine, real = self._new_mount(name)
        with real.open("wb") as out:
            left = size
            while left > 0:
                chunk = read(min(left, 1 << 20))
                if not chunk:
                    raise Refused(400, "InvalidInput", f"{name}: the upload ended early")
                out.write(chunk)
                left -= len(chunk)
        with self.lock:
            self._link_by_name(name, engine, real)
            self._pattern = None
        return {"path": engine, "name": name, "size": size}

    def attach_path(self, value: Any) -> dict[str, Any]:
        """Attaches a data file under the root by its path (relative to the root), without
        copying it."""
        if not isinstance(value, str) or not value:
            raise Refused(400, "InvalidInput", "path must be a non-empty path")
        try:
            real = self.root.resolve(value, "path")  # relative to the root
        except CommandError as exc:
            raise Refused(403, exc.type, str(exc)) from exc
        if real.is_relative_to(self.base):
            raise Refused(403, "PathOutsideRoot", f"{value} is in the work folder of the server")
        if not real.is_file():
            raise Refused(404, "FileNotFoundError", f"no such file: {value}")
        name = _file_name(real.name)
        with self.lock:
            self.count += 1
            engine = f"{HOME}/data/{self.count}/{name}"
            self.mounts[engine] = real
            self._link_by_name(name, engine, real)
            self._pattern = None
        return {"path": engine, "name": name, "size": real.stat().st_size}

    def detach(self, engine: str) -> None:
        with self.lock:
            real = self.mounts.pop(engine, None)
            name = engine.rsplit("/", 1)[-1]
            if self.links.get(name) == engine:
                with contextlib.suppress(FileNotFoundError):
                    (self.path / "models" / "files" / name).unlink()
                del self.links[name]
            if real is None and engine.startswith(f"{HOME}/data/"):
                folder = self.real(engine).parent
                if folder.parent == self.path / "data":
                    shutil.rmtree(folder, ignore_errors=True)
            self._pattern = None

    def detach_all(self) -> None:
        for engine in list(self.mounts) + list(self.links.values()):
            self.detach(engine)
        shutil.rmtree(self.path / "data", ignore_errors=True)
        (self.path / "data").mkdir(exist_ok=True)

    def root_files(self) -> dict[str, Any]:
        """The CSV and Parquet files under the root, by their path relative to it; hidden
        files and folders are skipped, and so are links that lead out of the root."""
        found: list[dict[str, Any]] = []
        scanned = 0
        complete = True
        for folder, dirs, names in os.walk(self.root.path):
            dirs[:] = sorted(d for d in dirs if not d.startswith("."))
            for name in sorted(names):
                scanned += 1
                if scanned > MAX_SCANNED or len(found) >= MAX_LISTED_FILES:
                    complete = False
                    break
                if name.startswith(".") or Path(name).suffix.lower() not in DATA_EXTENSIONS:
                    continue
                path = Path(folder) / name
                try:
                    resolved = path.resolve()
                    if not resolved.is_relative_to(self.root.path) or not resolved.is_file():
                        continue
                    size = resolved.stat().st_size
                except OSError:
                    continue
                found.append({"path": self.root.relative(path), "size": size})
            if not complete:
                break
        return {"root": str(self.root.path), "files": found, "complete": complete}

    def remove(self) -> None:
        if self.lock_handle is not None:
            _unlock(self.lock_handle)
            self.lock_handle = None
        # on Windows the engine process's folder can stay in use for a moment after it ends
        for _ in range(50):
            shutil.rmtree(self.path, ignore_errors=True)
            if not self.path.exists():
                break
            time.sleep(0.1)
        with contextlib.suppress(OSError):
            self.base.rmdir()  # only when no other session's folder is in it


def _file_name(name: str) -> str:
    name = re.split(r"[\\/]", name)[-1].strip()
    if not name or name in (".", ".."):
        raise Refused(400, "InvalidInput", "a file needs a name")
    if Path(name).suffix.lower() not in DATA_EXTENSIONS:
        raise Refused(
            400,
            "UnsupportedFile",
            f"{name} is not a CSV or Parquet file; the Data tab reads files ending in "
            f"{', '.join(DATA_EXTENSIONS)}",
        )
    return name


def _yaml(text: str) -> Any:
    import yaml

    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return None  # the command reports the parse error


# ---------------------------------------------------------------------------
# The server
# ---------------------------------------------------------------------------


class UiServer:
    """The local engine's HTTP server for one root, on a free port of 127.0.0.1.

    ``start`` binds and serves in a thread of its own (for tests), ``serve_forever`` in the
    calling thread; ``close`` stops serving, ends the engine process and removes the work
    folder.
    """

    def __init__(self, root: str | Path, site: Path, port: int = 0) -> None:
        self.root = Root(root)
        self.site = site.resolve()
        self.key = secrets.token_urlsafe(24)
        self.workspace = Workspace(self.root)
        self.generation = 0
        self.engine: EngineProcess | None = EngineProcess(self.workspace.path)
        self.state = threading.Lock()
        self.httpd = ThreadingHTTPServer((HOST, port), _handler(self))
        self.httpd.daemon_threads = True
        self.port = self.httpd.server_address[1]
        self.origin = f"http://{HOST}:{self.port}"
        self.cookie = f"kerteriz_ui_{self.port}"
        self.thread: threading.Thread | None = None
        self.closed = False
        self.quit = threading.Event()

    @property
    def address(self) -> str:
        """The address to open: the server's own, with the secret."""
        return f"{self.origin}/?key={self.key}"

    def start(self) -> None:
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self.thread:
            self.httpd.shutdown()
        self.httpd.server_close()
        if self.thread:
            self.thread.join(timeout=30)
        with self.state:
            if self.engine:
                self.engine.stop()
                self.engine = None
        self.workspace.remove()

    # -- the engine --------------------------------------------------------------------

    def new_engine(self) -> dict[str, Any]:
        """Starts an engine for a page (a new one unless the one waiting is unused) and
        returns its generation and the engine information."""
        started = time.perf_counter()
        with self.state:
            if self.engine is None or self.engine.used or self.engine.stopped:
                if self.engine:
                    self.engine.stop()
                self.engine = EngineProcess(self.workspace.path)
            self.engine.used = True
            self.generation += 1
            self.workspace.detach_all()
            engine, generation = self.engine, self.generation
        try:
            engine.wait_ready()
        except Stopped as exc:
            raise Refused(409, "EngineStopped", str(exc)) from exc
        return {
            "generation": generation,
            "info": {
                "pyodide": "",
                "python": sys.version.split()[0],
                "kerteriz": __version__,
                "examples": self.workspace.examples,
                "dataFiles": self.workspace.data_files,
                "root": str(self.root.path),
                "seconds": time.perf_counter() - started,
            },
        }

    def current(self, generation: Any) -> EngineProcess:
        with self.state:
            if generation != self.generation or self.engine is None or self.engine.stopped:
                raise Refused(409, "EngineStopped", "the engine was stopped")
            return self.engine

    def stop_engine(self, generation: Any) -> None:
        with self.state:
            if generation == self.generation and self.engine is not None:
                self.engine.stop()

    def execute(self, generation: Any, command: Any, args: Any) -> dict[str, Any]:
        engine = self.current(generation)
        if not isinstance(command, str) or command not in cmd.COMMANDS:
            known = ", ".join(cmd.COMMANDS)
            raise Refused(
                404, "CommandError", f"unknown command {command!r}; the commands are {known}"
            )
        if args is None:
            args = {}
        if not isinstance(args, dict) or "report" in args:
            raise Refused(
                400, "InvalidInput", "the arguments must be an object of keyword arguments"
            )
        checked = self.workspace.arguments(command, args)
        try:
            document = engine.call(command, checked)
        except Stopped as exc:
            raise Refused(409, "EngineStopped", str(exc)) from exc
        document = self.workspace.virtual(document)
        if "error" in document and "command" not in document:
            error = document["error"]
            raise Refused(422, str(error.get("type")), str(error.get("message")))
        return document


def _handler(server: UiServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "kerteriz-ui"
        sys_version = ""

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass  # quiet: the terminal shows the address and errors only

        def do_GET(self) -> None:
            self.handle_request("GET")

        def do_HEAD(self) -> None:
            self.handle_request("HEAD")

        def do_POST(self) -> None:
            self.handle_request("POST")

        def handle_request(self, method: str) -> None:
            self.consumed = False
            try:
                self.guard()
                url = urlsplit(self.path)
                if url.path.startswith("/api/"):
                    self.api(method, url.path[5:], parse_qs(url.query))
                elif method in ("GET", "HEAD"):
                    self.static(url.path, parse_qs(url.query), method == "HEAD")
                else:
                    raise Refused(405, "MethodNotAllowed", f"{method} is not served here")
            except Refused as exc:
                self.send_error_document(exc.status, exc.type, str(exc))
            except Exception as exc:  # a bug: answer, do not drop the connection
                _, kind, message = cmd.classify(exc)
                self.send_error_document(500, kind, message)

        # -- the safety rules ------------------------------------------------------------

        def guard(self) -> None:
            if self.headers.get("Host") != f"{HOST}:{server.port}":
                raise Refused(403, "Forbidden", "the Host is not this server's address")
            origin = self.headers.get("Origin")
            if origin is not None and origin != server.origin:
                raise Refused(403, "Forbidden", "the Origin is not this server's address")

        def has_key(self, query: dict[str, list[str]]) -> bool:
            given = [self.headers.get(KEY_HEADER) or "", *query.get("key", [])]
            cookies = self.headers.get("Cookie") or ""
            for part in cookies.split(";"):
                name, _, value = part.strip().partition("=")
                if name == server.cookie:
                    given.append(value)
            return any(hmac.compare_digest(g.encode(), server.key.encode()) for g in given if g)

        # -- the page's files -----------------------------------------------------------

        def static(self, path: str, query: dict[str, list[str]], head: bool) -> None:
            if not self.has_key(query):
                raise Refused(401, "Unauthorized", "open the address kerteriz ui printed")
            if "key" in query:
                # the secret leaves the address: the cookie carries it from here
                self.send_response(303)
                self.send_header("Location", path or "/")
                self.send_header(
                    "Set-Cookie",
                    f"{server.cookie}={server.key}; Path=/; HttpOnly; SameSite=Strict",
                )
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            relative = path.lstrip("/") or "index.html"
            file = (server.site / relative).resolve()
            if not file.is_relative_to(server.site):
                raise Refused(404, "NotFound", "no such file")
            if file.is_dir():
                file = file / "index.html"
            if not file.is_file():
                raise Refused(404, "NotFound", "no such file")
            body = file.read_bytes()
            if file.name == "index.html" and file.parent == server.site:
                body = _local_page(body, server.key)
            self.send_response(200)
            self.send_header(
                "Content-Type", CONTENT_TYPES.get(file.suffix.lower(), "application/octet-stream")
            )
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store" if file.suffix == ".html" else "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if not head:
                self.wfile.write(body)

        # -- the engine requests ----------------------------------------------------------

        def api(self, method: str, route: str, query: dict[str, list[str]]) -> None:
            if not self.has_key({}):
                raise Refused(401, "Unauthorized", "the request does not carry the secret")
            generation = _int(query.get("generation", [None])[0])
            match method, route:
                case "POST", "engine":
                    self.send_json(server.new_engine())
                case "POST", "stop":
                    server.stop_engine(self.json_body().get("generation"))
                    self.send_json({})
                case "POST", "execute":
                    body = self.json_body()
                    document = server.execute(
                        body.get("generation"), body.get("command"), body.get("args")
                    )
                    self.send_json(document)
                case "POST", "write":
                    server.current(generation)
                    target = server.workspace.resolve(query.get("path", [""])[0], "path")
                    data = self.body(MAX_JSON_BYTES)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    self.send_json({})
                case "GET", "read":
                    server.current(generation)
                    value = query.get("path", [""])[0]
                    target = server.workspace.resolve(value, "path")
                    if target.is_dir():
                        raise Refused(400, "IsADirectoryError", f"is a folder: {value}")
                    if not target.is_file():
                        raise Refused(404, "FileNotFoundError", f"no such file: {value}")
                    self.send_bytes(target.read_bytes())
                case "POST", "upload":
                    server.current(generation)
                    size = self.length()
                    name = query.get("name", [""])[0]
                    _file_name(name)  # a refusal here drains the body first
                    if size > UPLOAD_LIMIT:
                        raise Refused(413, "FileTooLarge", "the file is larger than 1 GB")
                    self.consumed = True  # read as it is written
                    self.send_json(server.workspace.upload(name, size, self.rfile.read))
                case "POST", "attach":
                    body = self.json_body()
                    server.current(body.get("generation"))
                    self.send_json(server.workspace.attach_path(body.get("path")))
                case "POST", "detach":
                    body = self.json_body()
                    server.current(body.get("generation"))
                    server.workspace.detach(str(body.get("path")))
                    self.send_json({})
                case "GET", "files":
                    self.send_json(server.workspace.root_files())
                case "POST", "quit":
                    self.send_json({})
                    server.quit.set()
                case _:
                    raise Refused(404, "NotFound", f"no such request: {method} /api/{route}")

        # -- reading and answering ---------------------------------------------------------

        def length(self) -> int:
            try:
                return int(self.headers.get("Content-Length") or 0)
            except ValueError as exc:
                raise Refused(400, "InvalidInput", "a bad Content-Length") from exc

        def body(self, limit: int) -> bytes:
            size = self.length()
            if size > limit:
                raise Refused(413, "LimitExceeded", f"the request is larger than {limit} bytes")
            self.consumed = True
            return self.rfile.read(size) if size else b""

        def drain(self) -> None:
            """Reads a small body the request sent and nobody read, so the client gets the
            answer rather than a reset connection."""
            if self.consumed:
                return
            self.consumed = True
            with contextlib.suppress(Exception):
                size = self.length()
                if 0 < size <= MAX_DRAIN:
                    self.rfile.read(size)

        def json_body(self) -> dict[str, Any]:
            try:
                value = json.loads(self.body(MAX_JSON_BYTES) or b"{}")
            except ValueError as exc:
                raise Refused(400, "InvalidInput", "the request is not JSON") from exc
            if not isinstance(value, dict):
                raise Refused(400, "InvalidInput", "the request must be a JSON object")
            return value

        def send_bytes(
            self, body: bytes, status: int = 200, kind: str = "application/octet-stream"
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def send_json(self, value: Any, status: int = 200) -> None:
            body = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
            self.send_bytes(body, status, "application/json")

        def send_error_document(self, status: int, type: str, message: str) -> None:
            # a body the request sent and nobody read would be taken for the next request
            self.drain()
            self.close_connection = True
            with contextlib.suppress(OSError):
                self.send_json({"error": {"type": type, "message": cmd.one_line(message)}}, status)

    return Handler


def _int(text: str | None) -> int | None:
    try:
        return int(text) if text is not None else None
    except ValueError:
        return None


def _local_page(html: bytes, key: str) -> bytes:
    """The page's HTML with the marks that make it use the local engine: the engine kind and
    the secret its engine requests carry."""
    marks = (
        '<meta name="kerteriz-engine" content="local" />'
        f'<meta name="kerteriz-key" content="{key}" />'
    ).encode()
    return html.replace(b"<head>", b"<head>" + marks, 1)


@contextlib.contextmanager
def _interrupt_on_break() -> Iterator[None]:
    """On Windows, Ctrl+Break (and a CTRL_BREAK_EVENT) stops the server as Ctrl+C does."""
    if not hasattr(signal, "SIGBREAK") or threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(signum: int, frame: Any) -> None:
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGBREAK, interrupt)
    try:
        yield
    finally:
        signal.signal(signal.SIGBREAK, previous)


def serve(root: str | Path, open_browser: bool = True, out: Any = None) -> None:
    """Serve the web app against the local engine for ``root`` until Ctrl+C (or a quit
    request); print the address and open it in the default browser unless told not to."""
    out = out or sys.stdout
    site = find_site()
    if site is None:
        raise invalid(NO_SITE, "SiteNotFound")
    server = UiServer(root, site)
    try:
        print(f"kerteriz ui: the local engine for {server.root.path}", file=out)
        if server.workspace.removed:
            count = len(server.workspace.removed)
            print(
                f"Removed {count} work folder{'s' if count > 1 else ''} left by a session "
                "that did not stop cleanly.",
                file=out,
            )
        print(f"Open {server.address}", file=out)
        print("Press Ctrl+C to stop.", file=out, flush=True)
        if open_browser:
            webbrowser.open(server.address)
        server.start()
        with _interrupt_on_break():
            while not server.quit.wait(0.5):
                pass
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        print("kerteriz ui: stopped", file=out, flush=True)


if __name__ == "__main__" and sys.argv[1:2] == ["engine"]:
    engine_main(sys.argv[2])
