"""The local engine of ``kerteriz ui``: its safety rules, the commands, files and shutdown.

The tests start a server on a free port of 127.0.0.1 themselves, with a small page in place
of the built web app, and close it: one server and one engine shared by the tests that only
make requests (an engine process takes seconds to start), and a server of their own for the
tests of Stop, of closing and of an interrupt.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from platforms import skip_module_in_browser

skip_module_in_browser()

from kerteriz import cli, ui_server  # noqa: E402
from kerteriz import commands as cmd  # noqa: E402
from kerteriz.ui_server import HOME, KEY_HEADER, WORK_FOLDER, UiServer  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
PAGE = "<!doctype html><html><head><title>kerteriz</title></head><body></body></html>"


def make_site(base: Path) -> Path:
    folder = base / "site"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(PAGE, encoding="utf-8")
    (folder / "assets" / "app.js").write_text("export {};\n", encoding="utf-8")
    return folder


def make_root(base: Path) -> Path:
    folder = base / "root"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "t.csv").write_text("a,b\n1,2\n3,5\n4,9\n", encoding="utf-8")
    (folder / ".hidden").mkdir()
    (folder / ".hidden" / "h.csv").write_text("a\n1\n", encoding="utf-8")
    (base / "outside.csv").write_text("a\n1\n", encoding="utf-8")
    return folder


@pytest.fixture
def site(tmp_path: Path) -> Path:
    return make_site(tmp_path)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory):
    base = tmp_path_factory.mktemp("ui")
    s = UiServer(make_root(base), make_site(base))
    s.start()
    yield s
    s.close()


@pytest.fixture(scope="module")
def started(shared: UiServer) -> Client:
    """A client of the shared server whose engine is started once."""
    c = Client(shared)
    c.info = c.start()
    return c


@pytest.fixture
def server(shared: UiServer) -> UiServer:
    return shared


@pytest.fixture
def client(started: Client) -> Client:
    return started


class Client:
    def __init__(self, server: UiServer) -> None:
        self.server = server
        self.generation: int | None = None
        self.info: dict = {}

    def request(
        self,
        method: str,
        path: str,
        body: bytes | dict | None = None,
        *,
        key: bool = True,
        headers: dict[str, str] | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=120)
        sent = {"Host": f"127.0.0.1:{self.server.port}"}
        if key:
            sent[KEY_HEADER] = self.server.key
        sent.update(headers or {})
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        try:
            connection.request(method, path, body=data, headers=sent)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def json(self, method: str, path: str, body: dict | None = None, **kw) -> tuple[int, dict]:
        status, _, data = self.request(method, path, body, **kw)
        return status, json.loads(data)

    def start(self) -> dict:
        status, answer = self.json("POST", "/api/engine")
        assert status == 200, answer
        self.generation = answer["generation"]
        return answer["info"]

    def execute(self, command: str, **args) -> tuple[int, dict]:
        body = {"generation": self.generation, "command": command, "args": args}
        return self.json("POST", "/api/execute", body)


# -- the safety rules -------------------------------------------------------------------------


def test_binds_to_the_loopback_address_only(server: UiServer) -> None:
    assert server.httpd.server_address[0] == "127.0.0.1"
    assert server.address.startswith(f"http://127.0.0.1:{server.port}/?key=")


def test_a_request_without_the_secret_is_refused(client: Client) -> None:
    status, answer = client.json("GET", "/api/files", key=False)
    assert status == 401
    assert answer["error"]["type"] == "Unauthorized"
    status, _, _ = client.request("GET", "/", key=False)
    assert status == 401
    wrong = {KEY_HEADER: "not-the-secret"}
    status, _ = client.json("POST", "/api/engine", key=False, headers=wrong)
    assert status == 401


def test_a_foreign_origin_or_host_is_refused(client: Client, server: UiServer) -> None:
    status, answer = client.json("GET", "/api/files", headers={"Origin": "http://example.org"})
    assert status == 403
    assert answer["error"]["type"] == "Forbidden"
    other_port = {"Origin": f"http://127.0.0.1:{server.port + 1}"}
    assert client.json("GET", "/api/files", headers=other_port)[0] == 403
    assert client.json("GET", "/api/files", headers={"Host": "localhost"})[0] == 403
    own = {"Origin": server.origin}
    assert client.json("GET", "/api/files", headers=own)[0] == 200


def test_a_path_outside_the_root_is_refused(client: Client, server: UiServer) -> None:
    root = server.root.path
    body = {"generation": client.generation, "path": "../outside.csv"}
    status, answer = client.json("POST", "/api/attach", body)
    assert status == 403
    assert answer["error"]["type"] == "PathOutsideRoot"
    status, answer = client.execute("describe", data=str(root.parent / "outside.csv"))
    assert status == 403
    assert answer["error"]["type"] == "PathOutsideRoot"
    status, answer = client.json(
        "GET", f"/api/read?generation={client.generation}&path=/home/pyodide/../../../outside.csv"
    )
    assert status == 403


def test_a_model_reading_data_outside_the_root_is_refused(client: Client) -> None:
    content = (
        "name: m\ndata:\n  d: {path: ../../../../outside.csv}\n"
        "inputs:\n  x: {type: fit, source: d, column: a}\noutputs:\n  y: x\n"
    )
    status, answer = client.execute("validate", content=content, base_dir=f"{HOME}/models")
    assert status == 403
    assert answer["error"]["type"] == "PathOutsideRoot"


def test_only_commands_of_the_command_layer_run(client: Client) -> None:
    status, answer = client.execute("__import__", name="os")
    assert status == 404
    assert "unknown command" in answer["error"]["message"]
    status, answer = client.execute("schema", kind="model", report="x")
    assert status == 400


# -- the page -----------------------------------------------------------------------------------


def test_the_address_sets_a_cookie_and_the_page_carries_the_marks(
    client: Client, server: UiServer
) -> None:
    status, headers, _ = client.request("GET", f"/?key={server.key}", key=False)
    assert status == 303
    assert headers["Location"] == "/"
    cookie = headers["Set-Cookie"].split(";")[0]
    assert cookie == f"{server.cookie}={server.key}"
    assert "HttpOnly" in headers["Set-Cookie"] and "SameSite=Strict" in headers["Set-Cookie"]
    status, headers, body = client.request("GET", "/", key=False, headers={"Cookie": cookie})
    assert status == 200
    page = body.decode()
    assert '<meta name="kerteriz-engine" content="local" />' in page
    assert f'<meta name="kerteriz-key" content="{server.key}" />' in page
    status, headers, body = client.request(
        "GET", "/assets/app.js", key=False, headers={"Cookie": cookie}
    )
    assert status == 200 and headers["Content-Type"].startswith("text/javascript")
    assert client.request("GET", "/../root/data/t.csv", key=False, headers={"Cookie": cookie})[
        0
    ] in (403, 404)


# -- commands and files -------------------------------------------------------------------------


def test_a_command_round_trip_gives_the_command_line_numbers(client: Client) -> None:
    info = client.info
    assert info["pyodide"] == "" and info["kerteriz"]
    names = {e["name"]: e for e in info["examples"]}
    model = names["project_cost"]["path"]
    assert model == f"{HOME}/examples/project_cost/model.yaml"
    status, answer = client.execute("simulate", file=model, n=2000, seed=1, save=f"{HOME}/runs/x")
    assert status == 200, answer
    assert answer["command"] == "simulate"
    expected = cmd.to_jsonable(
        cmd.execute("simulate", file=str(EXAMPLES / "project_cost" / "model.yaml"), n=2000, seed=1)
    )
    first = expected["summary"][0]
    got = answer["summary"][0]
    assert got["mean"] == first["mean"] and got["p90"] == first["p90"]
    assert answer["saved"] == f"{HOME}/runs/x"
    status, shown = client.execute("show", folder=f"{HOME}/runs/x")
    assert status == 200 and shown["summary"][0]["mean"] == first["mean"]


def test_a_failing_command_gives_its_error_document(client: Client) -> None:
    status, answer = client.execute("describe", data=f"{HOME}/none.csv")
    assert status == 422
    assert set(answer["error"]) == {"type", "message"}
    assert f"{HOME}/none.csv" in answer["error"]["message"]


def test_files_are_written_and_read_inside_the_root(client: Client, server: UiServer) -> None:
    g = client.generation
    status, _, _ = client.request(
        "POST", f"/api/write?generation={g}&path={HOME}/notes/a.yaml", b"x: 1\n"
    )
    assert status == 200
    assert (server.workspace.path / "notes" / "a.yaml").read_bytes() == b"x: 1\n"
    status, _, body = client.request("GET", f"/api/read?generation={g}&path={HOME}/notes/a.yaml")
    assert status == 200 and body == b"x: 1\n"
    status, answer = client.json("GET", f"/api/read?generation={g}&path={HOME}/notes/none.yaml")
    assert status == 404 and answer["error"]["type"] == "FileNotFoundError"


def test_a_data_file_is_listed_and_attached_by_path(client: Client, server: UiServer) -> None:
    root = server.root.path
    status, listed = client.json("GET", "/api/files")
    assert status == 200
    assert listed["files"] == [
        {"path": "data/t.csv", "size": (root / "data" / "t.csv").stat().st_size}
    ]
    status, attached = client.json(
        "POST", "/api/attach", {"generation": client.generation, "path": "data/t.csv"}
    )
    assert status == 200
    assert attached["name"] == "t.csv" and attached["path"].startswith(f"{HOME}/data/")
    status, described = client.execute("describe", data=attached["path"])
    assert status == 200, described
    assert described["data"] == attached["path"] or attached["path"] in json.dumps(described)
    # a linked input names the file by name in the model folder
    status, linked = client.execute("inspect_table", data=f"{HOME}/models/files/t.csv")
    assert status == 200 and linked["rows"] == 3


def test_a_picked_file_is_sent_and_attached(client: Client, server: UiServer) -> None:
    data = b"v\n1.5\n2.5\n"
    status, _, body = client.request(
        "POST", f"/api/upload?generation={client.generation}&name=sent.csv", data
    )
    assert status == 200
    sent = json.loads(body)
    assert sent["size"] == len(data)
    status, table = client.execute("inspect_table", data=sent["path"])
    assert status == 200 and table["rows"] == 2
    status, _, body = client.request(
        "POST", f"/api/upload?generation={client.generation}&name=notes.txt", b"x"
    )
    assert status == 400 and json.loads(body)["error"]["type"] == "UnsupportedFile"


def test_stop_ends_the_engine_and_a_new_one_starts(root: Path, site: Path) -> None:
    server = UiServer(root, site)
    server.start()
    try:
        stop_and_start(Client(server), server)
    finally:
        server.close()


def stop_and_start(client: Client, server: UiServer) -> None:
    client.start()
    old = client.generation
    process = server.engine.process
    assert client.json("POST", "/api/stop", {"generation": old})[0] == 200
    assert process.wait(timeout=60) is not None
    status, answer = client.execute("schema", kind="model")
    assert status == 409 and answer["error"]["type"] == "EngineStopped"
    client.start()
    assert client.generation != old
    assert client.execute("schema", kind="model")[0] == 200


# -- shutdown -----------------------------------------------------------------------------------


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def test_close_stops_the_server_the_engine_and_removes_the_work_folder(
    root: Path, site: Path
) -> None:
    server = UiServer(root, site)
    server.start()
    client = Client(server)
    client.start()
    process = server.engine.process
    work = server.workspace.path
    assert work.is_dir() and work.parent == root / WORK_FOLDER
    server.close()
    assert process.poll() is not None
    assert not (root / WORK_FOLDER).exists()
    assert (root / "data" / "t.csv").is_file()
    assert _port_free(server.port)


def test_ui_without_a_built_site_says_so(monkeypatch, tmp_path: Path, capsys) -> None:
    monkeypatch.setattr(ui_server, "find_site", lambda: None)
    assert cli.main(["ui", "--root", str(tmp_path), "--no-browser"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: the web app is not built")
    assert len(err.strip().splitlines()) == 1


def test_kerteriz_ui_stops_cleanly_on_an_interrupt(root: Path, site: Path) -> None:
    env = {**os.environ, ui_server.SITE_VARIABLE: str(site)}
    options: dict = {}
    if sys.platform == "win32":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    process = subprocess.Popen(
        [sys.executable, "-m", "kerteriz", "ui", "--root", str(root), "--no-browser"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        **options,
    )
    try:
        lines = []
        assert process.stdout is not None
        while not any(line.startswith("Open ") for line in lines):
            line = process.stdout.readline()
            assert line, "".join(lines)
            lines.append(line)
        address = re.search(r"http://127\.0\.0\.1:(\d+)/\?key=(\S+)", "".join(lines))
        assert address
        port = int(address.group(1))
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
        connection.request("GET", "/api/files", headers={KEY_HEADER: address.group(2)})
        assert connection.getresponse().status == 200
        connection.close()
        time.sleep(0.5)
        process.send_signal(signal.CTRL_BREAK_EVENT if sys.platform == "win32" else signal.SIGINT)
        out, _ = process.communicate(timeout=60)
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert process.returncode == 0, out
    assert "kerteriz ui: stopped" in out
    assert not (root / WORK_FOLDER).exists()
    assert _port_free(port)


def test_the_quit_request_is_refused_without_the_secret_or_from_another_origin(
    client: Client, server: UiServer
) -> None:
    status, answer = client.json("POST", "/api/quit", {}, key=False)
    assert status == 401
    assert answer["error"]["type"] == "Unauthorized"
    wrong = {KEY_HEADER: "not-the-secret"}
    assert client.json("POST", "/api/quit", {}, key=False, headers=wrong)[0] == 401
    foreign = {"Origin": "http://example.org"}
    status, answer = client.json("POST", "/api/quit", {}, headers=foreign)
    assert status == 403
    assert answer["error"]["type"] == "Forbidden"
    assert client.json("POST", "/api/quit", {}, headers={"Host": "localhost"})[0] == 403
    assert not server.quit.is_set()
    # the server still answers
    assert client.json("GET", "/api/files")[0] == 200


def test_the_quit_request_with_the_secret_stops_the_server(root: Path, site: Path) -> None:
    server = UiServer(root, site)
    server.start()
    try:
        status, _ = Client(server).json("POST", "/api/quit", {}, headers={"Origin": server.origin})
        assert status == 200
        assert server.quit.wait(10)
    finally:
        server.close()


def _session_folder(base: Path, name: str, *, lock: bool = True) -> Path:
    folder = base / name
    (folder / "models").mkdir(parents=True)
    (folder / "models" / "run.txt").write_text("left", encoding="utf-8")
    if lock:
        (folder / ui_server.LOCK_FILE).write_bytes(b"")
    return folder


def test_a_start_removes_the_folders_of_crashed_sessions_only(root: Path, site: Path) -> None:
    base = root / WORK_FOLDER
    crashed = _session_folder(base, "0123456789ab")
    running = _session_folder(base, "ba9876543210")
    held = ui_server._lock(running / ui_server.LOCK_FILE)
    assert held is not None
    no_lock = _session_folder(base, "aaaaaaaaaaaa", lock=False)
    other = _session_folder(base, "notes")
    (base / "readme.txt").write_text("mine", encoding="utf-8")
    try:
        server = UiServer(root, site)
        try:
            assert server.workspace.removed == ["0123456789ab"]
            assert not crashed.exists()
            for kept in (running, no_lock, other):
                assert (kept / "models" / "run.txt").is_file()
            assert (base / "readme.txt").is_file()
            assert (root / "data" / "t.csv").is_file()
            # this session's own folder is locked while it runs
            assert ui_server.remove_stale_sessions(base) == []
            assert server.workspace.path.is_dir()
        finally:
            server.close()
        assert not server.workspace.path.exists()
    finally:
        ui_server._unlock(held)
    # once its lock is free, the other session's folder goes too
    assert ui_server.remove_stale_sessions(base) == ["ba9876543210"]
    assert no_lock.is_dir() and other.is_dir()


def test_the_site_shipped_in_the_wheel_is_found(monkeypatch, tmp_path: Path) -> None:
    named = make_site(tmp_path / "named")
    monkeypatch.setenv(ui_server.SITE_VARIABLE, str(named))
    assert ui_server.find_site() == named
    monkeypatch.delenv(ui_server.SITE_VARIABLE)
    shipped = make_site(tmp_path / "package")
    monkeypatch.setattr(ui_server, "_package_site", lambda: shipped)
    assert ui_server.find_site() == shipped
    # the variable wins over a shipped site
    monkeypatch.setenv(ui_server.SITE_VARIABLE, str(named))
    assert ui_server.find_site() == named
