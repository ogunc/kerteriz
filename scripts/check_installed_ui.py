"""Checks `kerteriz ui` of an installed wheel, outside the repository.

    python scripts/check_installed_ui.py KERTERIZ_EXECUTABLE

Give the `kerteriz` command of an environment the wheel was installed in (not an editable
install, and not run from the repository). The script makes an empty root folder, starts
`kerteriz ui --root ROOT --no-browser`, opens the address it prints, checks that the page is
the web app with the local engine's marks, starts the engine, runs one command (a simulation of
the project_cost example) and stops the server with the quit request. It fails when any step
fails or the server does not end with code 0 and remove its work folder.

Only the standard library: it runs in the environment under test or any other Python.
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

TIMEOUT = 120


def fail(message: str) -> None:
    print(f"check_installed_ui: {message}", file=sys.stderr)
    sys.exit(1)


def main() -> None:
    if len(sys.argv) != 2:
        fail("give the kerteriz command of the environment under test")
    command = sys.argv[1]
    root = Path(tempfile.mkdtemp(prefix="kerteriz-ui-check-"))
    process = subprocess.Popen(
        [command, "ui", "--root", str(root), "--no-browser"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    lines: list[str] = []
    reader = threading.Thread(
        target=lambda: lines.extend(iter(process.stdout.readline, "")), daemon=True
    )
    reader.start()
    try:
        started = time.monotonic()
        found = None
        while found is None:
            if process.poll() is not None:
                time.sleep(0.2)
                fail(f"kerteriz ui ended with {process.returncode}: {''.join(lines)}")
            if time.monotonic() - started > TIMEOUT:
                fail(f"kerteriz ui printed no address: {''.join(lines)}")
            found = re.search(r"Open http://127\.0\.0\.1:(\d+)/\?key=(\S+)", "".join(lines))
            time.sleep(0.1)
        port, key = int(found.group(1)), found.group(2)
        host = {"Host": f"127.0.0.1:{port}"}

        def request(method: str, path: str, body: dict | None = None, **headers: str):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=TIMEOUT)
            data = json.dumps(body).encode() if body is not None else None
            try:
                connection.request(method, path, body=data, headers={**host, **headers})
                response = connection.getresponse()
                return response.status, response.getheader("Set-Cookie"), response.read()
            finally:
                connection.close()

        # the address with the secret: a cookie and a redirect; then the page with its marks
        status, cookie, _ = request("GET", f"/?key={key}")
        if status != 303 or not cookie:
            fail(f"the address answered {status}, not a redirect with a cookie")
        status, _, page = request("GET", "/", Cookie=cookie.split(";")[0])
        text = page.decode("utf-8", "replace")
        if status != 200 or '<meta name="kerteriz-engine" content="local"' not in text:
            fail(f"the page answered {status} without the local engine's mark")
        script = re.search(r'src="\./(assets/[^"]+\.js)"', text)
        if not script:
            fail("the page names no script")
        status, _, _ = request("GET", f"/{script.group(1)}", Cookie=cookie.split(";")[0])
        if status != 200:
            fail(f"the page's script answered {status}")
        print(f"page: 200, the local engine's marks and {script.group(1)}")

        api = {"X-Kerteriz-Key": key, "Content-Type": "application/json"}
        status, _, data = request("POST", "/api/engine", {}, **api)
        if status != 200:
            fail(f"starting the engine answered {status}: {data!r}")
        info = json.loads(data)
        model = next(
            (e["path"] for e in info["info"]["examples"] if e["name"] == "project_cost"), None
        )
        if model is None:
            fail("the engine lists no project_cost example")
        args = {"file": model, "n": 1000, "seed": 1}
        body = {"generation": info["generation"], "command": "simulate", "args": args}
        status, _, data = request("POST", "/api/execute", body, **api)
        document = json.loads(data)
        if status != 200 or document.get("command") != "simulate":
            fail(f"simulate answered {status}: {data[:300]!r}")
        print(
            f"simulate: 200, {document['run']['n']} samples of "
            f"{', '.join(document['run']['outputs'])} (kerteriz {info['info']['kerteriz']})"
        )
        status, _, _ = request("POST", "/api/quit", {}, **api)
        if status != 200:
            fail(f"the quit request answered {status}")
        try:
            code = process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            fail("kerteriz ui did not stop after the quit request")
        reader.join(timeout=10)
        if code != 0 or "kerteriz ui: stopped" not in "".join(lines):
            fail(f"kerteriz ui ended with {code}: {''.join(lines)}")
        if (root / ".kerteriz-ui").exists():
            fail("the work folder is still there")
        print("quit: kerteriz ui stopped with code 0 and removed its work folder")
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=30)
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
