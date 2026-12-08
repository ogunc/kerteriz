import { describe, expect, it, vi } from "vitest";
import { EngineError, WorkerEngine, type WorkerLike } from "./engine";
import type { EngineInfo, FromWorker, ToWorker } from "./protocol";

/** A worker that records what the page sends and lets the test answer. */
class FakeWorker implements WorkerLike {
  sent: ToWorker[] = [];
  transfers: (Transferable[] | undefined)[] = [];
  terminated = false;
  private messageListeners: ((event: MessageEvent) => void)[] = [];
  private errorListeners: ((event: ErrorEvent) => void)[] = [];

  postMessage(message: unknown, transfer?: Transferable[]): void {
    this.sent.push(message as ToWorker);
    this.transfers.push(transfer);
  }

  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
  addEventListener(type: "error", listener: (event: ErrorEvent) => void): void;
  addEventListener(type: "message" | "error", listener: (event: never) => void): void {
    if (type === "message") this.messageListeners.push(listener as (event: MessageEvent) => void);
    else this.errorListeners.push(listener as (event: ErrorEvent) => void);
  }

  terminate(): void {
    this.terminated = true;
  }

  reply(message: FromWorker): void {
    for (const listener of this.messageListeners) listener({ data: message } as MessageEvent);
  }

  crash(message: string): void {
    for (const listener of this.errorListeners) listener({ message } as ErrorEvent);
  }

  /** the last request sent, with its id */
  last(): ToWorker & { id: number } {
    const message = this.sent[this.sent.length - 1];
    if (!message || message.type === "init") throw new Error("no request sent");
    return message;
  }
}

const INFO: EngineInfo = {
  pyodide: "314.0.8",
  python: "3.14.2",
  kerteriz: "0.1.0",
  examples: [
    { name: "project_cost", path: "/home/pyodide/examples/project_cost/model.yaml", kind: "model" },
  ],
  dataFiles: [
    {
      name: "project_cost/data/history.csv",
      path: "/home/pyodide/examples/project_cost/data/history.csv",
      size: 335,
    },
  ],
  seconds: 12,
};

function start() {
  const worker = new FakeWorker();
  const engine = new WorkerEngine(worker, "https://example.test/app/engine/");
  return { worker, engine };
}

describe("WorkerEngine loading", () => {
  it("starts the worker with the engine folder", () => {
    const { worker } = start();
    expect(worker.sent).toEqual([{ type: "init", engineUrl: "https://example.test/app/engine/" }]);
  });

  it("resolves ready with the engine's information", async () => {
    const { worker, engine } = start();
    worker.reply({ type: "ready", info: INFO });
    await expect(engine.ready).resolves.toEqual(INFO);
  });

  it("passes progress events to listeners, the latest one at once to a new listener", () => {
    const { worker, engine } = start();
    const early = vi.fn();
    engine.onProgress(early);
    worker.reply({
      type: "progress",
      stage: "Loading Python",
      fraction: 0.1,
      loaded: 5,
      total: 50,
    });
    worker.reply({
      type: "progress",
      stage: "Loading packages",
      fraction: 0.5,
      loaded: 25,
      total: 50,
    });
    expect(early.mock.calls.map(([p]) => (p as { stage: string }).stage)).toEqual([
      "Loading Python",
      "Loading packages",
    ]);

    const late = vi.fn();
    const stop = engine.onProgress(late);
    expect(late).toHaveBeenCalledWith({
      stage: "Loading packages",
      fraction: 0.5,
      loaded: 25,
      total: 50,
    });
    stop();
    worker.reply({
      type: "progress",
      stage: "Installing kerteriz",
      fraction: 0.9,
      loaded: 50,
      total: 50,
    });
    expect(late).toHaveBeenCalledTimes(1);
    expect(early).toHaveBeenCalledTimes(3);
  });

  it("rejects ready with the type and message of a failed load", async () => {
    const { worker, engine } = start();
    worker.reply({ type: "failed", error: { type: "ValueError", message: "bad wheel" } });
    const error = await engine.ready.catch((e: unknown) => e);
    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ type: "ValueError", message: "bad wheel" });
  });

  it("reports a crashed worker as a WorkerError", async () => {
    const { worker, engine } = start();
    worker.crash("script failed to load");
    await expect(engine.ready).rejects.toMatchObject({
      type: "WorkerError",
      message: "script failed to load",
    });
  });
});

describe("WorkerEngine requests", () => {
  it("sends execute with the command and arguments and resolves with the document", async () => {
    const { worker, engine } = start();
    const result = engine.execute("simulate", { file: "model.yaml", n: 100, seed: 1 });
    expect(worker.last()).toEqual({
      type: "execute",
      id: 1,
      command: "simulate",
      args: { file: "model.yaml", n: 100, seed: 1 },
    });
    const document = { command: "simulate", summary: [], warnings: [] };
    worker.reply({ type: "result", id: 1, ok: true, value: document });
    await expect(result).resolves.toEqual(document);
  });

  it("sends an empty argument object when none is given", () => {
    const { worker, engine } = start();
    void engine.execute("schema");
    expect(worker.last()).toMatchObject({ type: "execute", command: "schema", args: {} });
  });

  it("matches answers to requests by id, in any order", async () => {
    const { worker, engine } = start();
    const first = engine.execute("validate", { file: "a.yaml" });
    const second = engine.execute("validate", { file: "b.yaml" });
    worker.reply({ type: "result", id: 2, ok: true, value: { command: "validate", name: "b" } });
    worker.reply({ type: "result", id: 1, ok: true, value: { command: "validate", name: "a" } });
    await expect(first).resolves.toMatchObject({ name: "a" });
    await expect(second).resolves.toMatchObject({ name: "b" });
  });

  it("rejects with an EngineError carrying the engine's error document", async () => {
    const { worker, engine } = start();
    const result = engine.execute("simulate", { file: "missing.yaml" });
    worker.reply({
      type: "result",
      id: 1,
      ok: false,
      error: { type: "FileNotFound", message: "no such file: missing.yaml" },
    });
    const error = await result.catch((e: unknown) => e);
    expect(error).toBeInstanceOf(EngineError);
    expect(error).toMatchObject({ type: "FileNotFound", message: "no such file: missing.yaml" });
  });

  it("writes and reads files", async () => {
    const { worker, engine } = start();
    const written = engine.writeFile("/data/a.csv", "x\n1\n");
    expect(worker.last()).toEqual({
      type: "writeFile",
      id: 1,
      path: "/data/a.csv",
      data: "x\n1\n",
    });
    worker.reply({ type: "result", id: 1, ok: true, value: null });
    await expect(written).resolves.toBeUndefined();

    const text = engine.readFile("/data/a.csv", "utf8");
    expect(worker.last()).toEqual({
      type: "readFile",
      id: 2,
      path: "/data/a.csv",
      encoding: "utf8",
    });
    worker.reply({ type: "result", id: 2, ok: true, value: "x\n1\n" });
    await expect(text).resolves.toBe("x\n1\n");

    const bytes = engine.readFile("/data/a.csv");
    expect(worker.last()).toMatchObject({ type: "readFile", id: 3, encoding: "binary" });
    worker.reply({ type: "result", id: 3, ok: true, value: new Uint8Array([120]) });
    await expect(bytes).resolves.toEqual(new Uint8Array([120]));
  });

  it("ignores an answer to no pending request", async () => {
    const { worker, engine } = start();
    worker.reply({ type: "result", id: 99, ok: true, value: null });
    const result = engine.execute("schema");
    worker.reply({ type: "result", id: 1, ok: true, value: { command: "schema" } });
    await expect(result).resolves.toMatchObject({ command: "schema" });
  });

  it("rejects pending and later requests when loading fails", async () => {
    const { worker, engine } = start();
    const pending = engine.execute("simulate");
    worker.reply({ type: "failed", error: { type: "LoadError", message: "no network" } });
    await expect(pending).rejects.toMatchObject({ type: "LoadError" });
    await expect(engine.execute("simulate")).rejects.toMatchObject({ type: "LoadError" });
    expect(worker.sent.filter((m) => m.type === "execute")).toHaveLength(1);
  });

  it("stops the worker on dispose and rejects what is pending", async () => {
    const { worker, engine } = start();
    const pending = engine.execute("simulate");
    engine.dispose();
    expect(worker.terminated).toBe(true);
    await expect(pending).rejects.toMatchObject({ type: "EngineStopped" });
    await expect(engine.ready).rejects.toMatchObject({ type: "EngineStopped" });
  });
});

describe("WorkerEngine data files", () => {
  // a File with a fake size: the size rule is checked without making a large file
  function fakeFile(name: string, size: number): File {
    return { name, size } as File;
  }

  it("mounts a file in the worker, passing the File itself, and lists it", async () => {
    const { worker, engine } = start();
    const file = fakeFile("sales.csv", 1234);
    const attaching = engine.attachFile(file);
    const request = worker.last();
    expect(request).toEqual({ type: "attachFile", file, id: request.id });
    // nothing transferred or copied: the worker gets the File object
    expect(worker.transfers[worker.transfers.length - 1]).toBeUndefined();
    worker.reply({
      type: "result",
      id: request.id,
      ok: true,
      value: "/home/pyodide/data/1/sales.csv",
    });
    await expect(attaching).resolves.toEqual({
      name: "sales.csv",
      size: 1234,
      format: "csv",
      path: "/home/pyodide/data/1/sales.csv",
      notice: undefined,
    });
    expect(engine.attached().map((f) => f.path)).toEqual(["/home/pyodide/data/1/sales.csv"]);
  });

  it("applies the size rule before mounting", async () => {
    const { worker, engine } = start();
    const sent = worker.sent.length;
    const refused = await engine
      .attachFile(fakeFile("huge.parquet", 1_000_000_001))
      .catch((e: unknown) => e);
    expect(refused).toBeInstanceOf(EngineError);
    expect((refused as EngineError).type).toBe("FileTooLarge");
    const wrong = await engine.attachFile(fakeFile("notes.txt", 10)).catch((e: unknown) => e);
    expect((wrong as EngineError).type).toBe("UnsupportedFile");
    expect(worker.sent.length).toBe(sent);
    expect(engine.attached()).toEqual([]);

    const large = engine.attachFile(fakeFile("large.pq", 250_000_001));
    worker.reply({
      type: "result",
      id: worker.last().id,
      ok: true,
      value: "/home/pyodide/data/2/large.pq",
    });
    const attached = await large;
    expect(attached.format).toBe("parquet");
    expect(attached.notice).toMatch(/^large\.pq is large/);
  });

  it("unmounts a file and forgets it; an unknown path is ignored", async () => {
    const { worker, engine } = start();
    const attaching = engine.attachFile(fakeFile("a.csv", 1));
    worker.reply({
      type: "result",
      id: worker.last().id,
      ok: true,
      value: "/home/pyodide/data/1/a.csv",
    });
    await attaching;
    const detaching = engine.detachFile("/home/pyodide/data/1/a.csv");
    const request = worker.last();
    expect(request).toEqual({
      type: "detachFile",
      path: "/home/pyodide/data/1/a.csv",
      id: request.id,
    });
    expect(engine.attached()).toEqual([]);
    worker.reply({ type: "result", id: request.id, ok: true, value: null });
    await detaching;
    const sent = worker.sent.length;
    await engine.detachFile("/home/pyodide/data/9/other.csv");
    expect(worker.sent.length).toBe(sent);
  });

  it("rejects a failed mount and lists nothing; a stopped engine has no files", async () => {
    const { worker, engine } = start();
    const failing = engine.attachFile(fakeFile("a.csv", 1));
    worker.reply({
      type: "result",
      id: worker.last().id,
      ok: false,
      error: { type: "ErrnoError", message: "mount failed" },
    });
    await expect(failing).rejects.toMatchObject({ type: "ErrnoError" });
    expect(engine.attached()).toEqual([]);

    const ok = engine.attachFile(fakeFile("b.csv", 1));
    worker.reply({
      type: "result",
      id: worker.last().id,
      ok: true,
      value: "/home/pyodide/data/2/b.csv",
    });
    await ok;
    engine.dispose();
    expect(engine.attached()).toEqual([]);
    await expect(engine.attachFile(fakeFile("c.csv", 1))).rejects.toMatchObject({
      type: "EngineStopped",
    });
  });
});
