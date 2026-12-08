/// <reference lib="webworker" />
// The kerteriz engine in a module web worker: Pyodide, the core packages and the kerteriz
// wheel, all from the engine folder on the page's own origin.
//
// On "init" it loads Pyodide, loads the core packages, installs the kerteriz wheel with
// micropip (normal dependency checking: every floor in pyproject.toml must be met by the
// packages loaded), copies the repository examples into the in-memory file system and imports
// kerteriz, posting progress events as it goes. Then it answers execute, writeFile, readFile,
// attachFile and detachFile requests, one at a time, in the order they came. An attached file
// is mounted with the worker file system (WORKERFS), which reads the File object in place: it
// is never copied into the engine's memory.

import {
  DATA_FOLDER,
  LINK_FOLDER,
  MODEL_FOLDER,
  type EngineInfo,
  type ExampleDataFile,
  type ErrorInfo,
  type ExampleFile,
  type FromWorker,
  type Request,
  type ToWorker,
} from "./protocol";

declare const self: DedicatedWorkerGlobalScope;

interface PyCallable {
  (...args: unknown[]): unknown;
  destroy(): void;
}

interface PyodideFS {
  mkdirTree(path: string): void;
  mount(type: unknown, options: { files: File[] }, mountpoint: string): void;
  unmount(mountpoint: string): void;
  rmdir(path: string): void;
  symlink(target: string, path: string): void;
  readlink(path: string): string;
  unlink(path: string): void;
  filesystems: { WORKERFS: unknown };
  writeFile(path: string, data: string | Uint8Array): void;
  readFile(path: string, options: { encoding: "utf8" }): string;
  readFile(path: string, options?: { encoding: "binary" }): Uint8Array;
}

interface Pyodide {
  version: string;
  FS: PyodideFS;
  loadPackage(
    names: string[],
    options?: { messageCallback?: (message: string) => void },
  ): Promise<unknown>;
  runPythonAsync(code: string): Promise<unknown>;
  globals: { get(name: string): unknown; set(name: string, value: unknown): void };
}

interface PyodideModule {
  loadPyodide(options: {
    indexURL: string;
    stdout?: (text: string) => void;
    stderr?: (text: string) => void;
  }): Promise<Pyodide>;
}

/** public/engine/manifest.json, written by the engine scripts */
interface Manifest {
  pyodide: string;
  packages: string[];
  runtime: string[];
  wheel: string;
  files: Record<string, number>;
}

const HOME = "/home/pyodide";

// defined once kerteriz is installed: runs a command and returns its JSON document as text,
// or the error document {"error": {"type", "message"}} the command line and MCP server give
const GLUE = `
import json
from kerteriz import commands as _commands

def _kerteriz_execute(name, args):
    try:
        if name not in _commands.COMMANDS:
            known = ", ".join(_commands.COMMANDS)
            raise _commands.CommandError(f"unknown command {name!r}; the commands are {known}")
        return _commands.dumps(_commands.execute(name, **json.loads(args)))
    except Exception as exc:
        _, kind, message = _commands.classify(exc)
        return json.dumps({"error": {"type": kind, "message": message}})
`;

// copies the examples the wheel carries (the repository's examples folder) to ~/examples and
// lists their YAML files with their kind; the data files next to example models also go to
// the model folder, where the text in the editor is validated and run
const EXAMPLES = `
import json, shutil
from importlib.resources import files
from pathlib import Path
from kerteriz.commands import detect_kind

source = Path(str(files("kerteriz") / "_data" / "examples"))
target = Path("${HOME}/examples")
shutil.copytree(source, target, dirs_exist_ok=True)
found = []
for path in sorted(target.rglob("*.yaml")):
    folder = path.parent.relative_to(target).as_posix()
    name = folder if path.name == "model.yaml" else f"{folder}/{path.stem}"
    try:
        kind = detect_kind(path)
    except Exception:
        continue
    found.append({"name": name, "path": path.as_posix(), "kind": kind})
    if kind == "model":
        shutil.copytree(
            path.parent,
            Path("${MODEL_FOLDER}"),
            ignore=shutil.ignore_patterns("*.yaml", "*.yml", "*.md"),
            dirs_exist_ok=True,
        )
Path("${MODEL_FOLDER}").mkdir(parents=True, exist_ok=True)
Path("${DATA_FOLDER}").mkdir(parents=True, exist_ok=True)
data = [
    {"name": p.relative_to(target).as_posix(), "path": p.as_posix(), "size": p.stat().st_size}
    for p in sorted(target.rglob("*"))
    if p.suffix.lower() in (".csv", ".parquet", ".pq") and p.is_file()
]
json.dumps({"examples": found, "data": data})
`;

// imports kerteriz and what a simulation, its saved folder and its charts use, so the first
// run does not pay for them; warnings from first imports (such as pandas reporting that it
// cannot write a time zone database) are not about any run
const START = `
import os, warnings
os.chdir("${HOME}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    import pandas, pyarrow.parquet, scipy.stats
    import kerteriz, kerteriz.charts, kerteriz.commands, kerteriz.fitting, kerteriz.simulation
`;

const VERSIONS = `
import json, sys
from importlib.metadata import version
json.dumps({"python": sys.version.split()[0], "kerteriz": version("kerteriz")})
`;

function post(message: FromWorker, transfer: Transferable[] = []): void {
  self.postMessage(message, transfer);
}

function errorInfo(error: unknown): ErrorInfo {
  if (error instanceof Error) {
    // Python errors come through as PythonError with the traceback as message: keep its end
    const lines = error.message.trim().split("\n");
    const last = lines[lines.length - 1] ?? error.message;
    const match = /^(\w+(?:\.\w+)*): (.*)$/.exec(last);
    if (error.name === "PythonError" && match?.[1] && match[2] !== undefined) {
      return { type: match[1].split(".").pop() ?? match[1], message: match[2] };
    }
    return { type: error.name, message: error.message };
  }
  return { type: "Error", message: String(error) };
}

/** Counts the bytes of the engine files as they download, by wrapping fetch. */
class Downloads {
  private readonly done = new Map<string, number>();
  private readonly sizes: Record<string, number>;
  readonly total: number;

  constructor(
    private readonly engineUrl: string,
    manifest: Manifest,
    private readonly report: () => void,
  ) {
    this.sizes = manifest.files;
    this.total = Object.values(manifest.files).reduce((a, b) => a + b, 0);
  }

  get loaded(): number {
    let sum = 0;
    for (const bytes of this.done.values()) sum += bytes;
    return sum;
  }

  /** Marks files as fully downloaded (those loaded by import, which fetch does not see). */
  complete(names: string[]): void {
    for (const name of names) this.done.set(name, this.sizes[name] ?? 0);
    this.report();
  }

  install(): void {
    const original = self.fetch.bind(self);
    self.fetch = async (input: RequestInfo | URL, init?: RequestInit) => {
      const response = await original(input, init);
      const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
      const name = new URL(url, this.engineUrl).href.startsWith(this.engineUrl)
        ? decodeURIComponent(url.split("/").pop() ?? "")
        : "";
      if (name in this.sizes && response.ok && response.body) {
        void this.count(name, response.clone());
      }
      return response;
    };
  }

  private async count(name: string, response: Response): Promise<void> {
    const reader = response.body?.getReader();
    if (!reader) return;
    let bytes = 0;
    let last = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      bytes += value.byteLength;
      this.done.set(name, Math.min(bytes, this.sizes[name] ?? bytes));
      const now = performance.now();
      if (now - last > 100) {
        last = now;
        this.report();
      }
    }
    this.done.set(name, this.sizes[name] ?? bytes);
    this.report();
  }
}

async function load(engineUrl: string): Promise<{ pyodide: Pyodide; info: EngineInfo }> {
  const started = performance.now();
  const response = await fetch(new URL("manifest.json", engineUrl), { cache: "no-cache" });
  if (!response.ok) {
    throw new Error(`the engine files are missing (${response.status} for manifest.json)`);
  }
  const manifest = (await response.json()) as Manifest;

  let stage = "Loading Python";
  let base = 0; // fraction reached by the steps after the downloads
  const downloads = new Downloads(engineUrl, manifest, () => {
    const share = downloads.total ? downloads.loaded / downloads.total : 0;
    post({
      type: "progress",
      stage,
      fraction: Math.max(base, 0.9 * share),
      loaded: downloads.loaded,
      total: downloads.total,
    });
  });
  const step = (name: string, fraction?: number) => {
    stage = name;
    if (fraction !== undefined) base = fraction;
    downloads.complete([]);
  };
  downloads.install();
  step("Loading Python", 0);

  const module = (await import(
    /* @vite-ignore */ new URL("pyodide.mjs", engineUrl).href
  )) as PyodideModule;
  const pyodide = await module.loadPyodide({
    indexURL: engineUrl,
    stdout: () => undefined,
    stderr: (text) => {
      console.warn(text);
    },
  });
  downloads.complete(manifest.runtime);

  step("Loading packages");
  const failures: string[] = [];
  await pyodide.loadPackage(manifest.packages, {
    messageCallback: (message) => {
      if (/^(Failed|Error)/i.test(message)) failures.push(message);
    },
  });
  if (failures.length) throw new Error(failures.join("; "));
  downloads.complete(Object.keys(manifest.files).filter((name) => name !== manifest.wheel));

  step("Installing kerteriz", 0.9);
  pyodide.globals.set("WHEEL", new URL(manifest.wheel, engineUrl).href);
  await pyodide.runPythonAsync("import micropip\nawait micropip.install(WHEEL)");
  downloads.complete([manifest.wheel]);

  step("Copying examples", 0.95);
  const copied = JSON.parse(String(await pyodide.runPythonAsync(EXAMPLES))) as {
    examples: ExampleFile[];
    data: ExampleDataFile[];
  };

  step("Starting kerteriz", 0.97);
  await pyodide.runPythonAsync(START);
  await pyodide.runPythonAsync(GLUE);
  const versions = JSON.parse(String(await pyodide.runPythonAsync(VERSIONS))) as {
    python: string;
    kerteriz: string;
  };
  step("Ready", 1);
  return {
    pyodide,
    info: {
      pyodide: pyodide.version,
      python: versions.python,
      kerteriz: versions.kerteriz,
      examples: copied.examples,
      dataFiles: copied.data,
      seconds: (performance.now() - started) / 1000,
    },
  };
}

function parentOf(path: string): string {
  const cut = path.lastIndexOf("/");
  return cut > 0 ? path.slice(0, cut) : "/";
}

let mounts = 0;

function linkOf(name: string): string {
  return `${MODEL_FOLDER}/${LINK_FOLDER}/${name}`;
}

/** The target of the link at `link`, or undefined when there is none. */
function target(pyodide: Pyodide, link: string): string | undefined {
  try {
    return pyodide.FS.readlink(link);
  } catch {
    return undefined;
  }
}

/**
 * Mounts `file` on a new folder of its own under DATA_FOLDER and links it by name in the
 * model folder (the newest file of a name takes the link); returns its path.
 */
function mount(pyodide: Pyodide, file: File): string {
  const folder = `${DATA_FOLDER}/${++mounts}`;
  pyodide.FS.mkdirTree(folder);
  pyodide.FS.mount(pyodide.FS.filesystems.WORKERFS, { files: [file] }, folder);
  const path = `${folder}/${file.name}`;
  const link = linkOf(file.name);
  pyodide.FS.mkdirTree(parentOf(link));
  if (target(pyodide, link) !== undefined) pyodide.FS.unlink(link);
  pyodide.FS.symlink(path, link);
  return path;
}

function unmount(pyodide: Pyodide, path: string): void {
  const folder = parentOf(path);
  if (!folder.startsWith(`${DATA_FOLDER}/`)) throw new Error(`not an attached file: ${path}`);
  const link = linkOf(path.slice(folder.length + 1));
  if (target(pyodide, link) === path) pyodide.FS.unlink(link);
  pyodide.FS.unmount(folder);
  pyodide.FS.rmdir(folder);
}

function answer(pyodide: Pyodide, run: PyCallable, request: Request): void {
  switch (request.type) {
    case "execute": {
      const text = String(run(request.command, JSON.stringify(request.args)));
      const document = JSON.parse(text) as Record<string, unknown>;
      if ("error" in document && !("command" in document)) {
        post({ type: "result", id: request.id, ok: false, error: document.error as ErrorInfo });
      } else {
        post({ type: "result", id: request.id, ok: true, value: document });
      }
      return;
    }
    case "writeFile":
      pyodide.FS.mkdirTree(parentOf(request.path));
      pyodide.FS.writeFile(request.path, request.data);
      post({ type: "result", id: request.id, ok: true, value: null });
      return;
    case "readFile": {
      if (request.encoding === "utf8") {
        const text = pyodide.FS.readFile(request.path, { encoding: "utf8" });
        post({ type: "result", id: request.id, ok: true, value: text });
      } else {
        const bytes = pyodide.FS.readFile(request.path);
        post({ type: "result", id: request.id, ok: true, value: bytes }, [bytes.buffer]);
      }
      return;
    }
    case "attachFile":
      post({ type: "result", id: request.id, ok: true, value: mount(pyodide, request.file) });
      return;
    case "detachFile":
      unmount(pyodide, request.path);
      post({ type: "result", id: request.id, ok: true, value: null });
      return;
  }
}

function fileError(error: unknown, path: string): ErrorInfo {
  // the in-memory file system throws ErrnoError with an errno, not a message
  const errno = (error as { errno?: number } | null)?.errno;
  if (errno === 44) return { type: "FileNotFoundError", message: `no such file: ${path}` };
  if (errno === 31) return { type: "IsADirectoryError", message: `is a folder: ${path}` };
  return errorInfo(error);
}

let engine: Promise<{ pyodide: Pyodide; run: PyCallable }> | undefined;

self.addEventListener("message", (event: MessageEvent<ToWorker>) => {
  const message = event.data;
  if (message.type === "init") {
    if (engine) return;
    engine = load(message.engineUrl).then(({ pyodide, info }) => {
      post({ type: "ready", info });
      return { pyodide, run: pyodide.globals.get("_kerteriz_execute") as PyCallable };
    });
    engine.catch((error: unknown) => {
      post({ type: "failed", error: errorInfo(error) });
    });
    return;
  }
  if (!engine) {
    post({
      type: "result",
      id: message.id,
      ok: false,
      error: { type: "EngineNotStarted", message: "the engine was not started" },
    });
    return;
  }
  engine.then(
    ({ pyodide, run }) => {
      try {
        answer(pyodide, run, message);
      } catch (error) {
        const info = "path" in message ? fileError(error, message.path) : errorInfo(error);
        post({ type: "result", id: message.id, ok: false, error: info });
      }
    },
    (error: unknown) => {
      post({ type: "result", id: message.id, ok: false, error: errorInfo(error) });
    },
  );
});
