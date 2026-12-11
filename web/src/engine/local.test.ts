import { describe, expect, it } from "vitest";
import { EngineError } from "./engine";
import { KEY_HEADER, LocalEngine, type FetchLike } from "./local";

const BASE = "http://127.0.0.1:5000/";

const INFO = {
  pyodide: "",
  python: "3.14.0",
  kerteriz: "0.1.0",
  examples: [],
  dataFiles: [],
  seconds: 0.1,
  root: "/data/project",
};

interface Call {
  method: string;
  route: string;
  query: Record<string, string>;
  key: string | undefined;
  body: unknown;
}

function json(value: unknown, status = 200): Response {
  return new Response(JSON.stringify(value), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** A fake server: records each request and answers with `answer`. */
function server(answer: (call: Call) => Response | Promise<Response>) {
  const calls: Call[] = [];
  const fetcher: FetchLike = async (url, init) => {
    const parsed = new URL(url);
    const headers = init.headers as Record<string, string>;
    const body =
      typeof init.body === "string" ? (JSON.parse(init.body) as unknown) : (init.body ?? null);
    const call: Call = {
      method: init.method ?? "GET",
      route: parsed.pathname.replace(/^\/api\//, ""),
      query: Object.fromEntries(parsed.searchParams),
      key: headers[KEY_HEADER],
      body,
    };
    calls.push(call);
    if (init.signal?.aborted) throw new DOMException("aborted", "AbortError");
    return answer(call);
  };
  return { calls, fetcher };
}

function standard(call: Call): Response {
  switch (call.route) {
    case "engine":
      return json({ generation: 7, info: INFO });
    case "execute":
      return json({ command: (call.body as { command: string }).command, warnings: [] });
    default:
      return json({});
  }
}

describe("LocalEngine", () => {
  it("starts an engine of its own and gives the server's information", async () => {
    const { calls, fetcher } = server(standard);
    const engine = new LocalEngine(BASE, "k", fetcher);
    expect(engine.kind).toBe("local");
    await expect(engine.ready).resolves.toEqual(INFO);
    expect(calls[0]).toMatchObject({ method: "POST", route: "engine", key: "k" });
  });

  it("runs a command with its generation and returns the document", async () => {
    const { calls, fetcher } = server(standard);
    const engine = new LocalEngine(BASE, "k", fetcher);
    const document = await engine.execute("validate", { content: "x" });
    expect(document).toEqual({ command: "validate", warnings: [] });
    expect(calls[1]).toMatchObject({
      route: "execute",
      key: "k",
      body: { generation: 7, command: "validate", args: { content: "x" } },
    });
  });

  it("runs requests one at a time, in order", async () => {
    const order: string[] = [];
    let release: () => void = () => undefined;
    const held = new Promise<void>((resolve) => {
      release = resolve;
    });
    const { fetcher } = server(async (call) => {
      if (call.route === "engine") return standard(call);
      const command = (call.body as { command: string }).command;
      order.push(`start ${command}`);
      if (command === "first") await held;
      order.push(`end ${command}`);
      return standard(call);
    });
    const engine = new LocalEngine(BASE, "k", fetcher);
    const first = engine.execute("first");
    const second = engine.execute("second");
    await new Promise((resolve) => setTimeout(resolve, 10));
    expect(order).toEqual(["start first"]);
    release();
    await Promise.all([first, second]);
    expect(order).toEqual(["start first", "end first", "start second", "end second"]);
  });

  it("rejects with the engine's error document", async () => {
    const { fetcher } = server((call) =>
      call.route === "engine"
        ? standard(call)
        : json({ error: { type: "PathOutsideRoot", message: "outside" } }, 403),
    );
    const engine = new LocalEngine(BASE, "k", fetcher);
    const failure = engine.execute("describe", { data: "/x.csv" });
    await expect(failure).rejects.toBeInstanceOf(EngineError);
    await expect(failure).rejects.toMatchObject({ type: "PathOutsideRoot", message: "outside" });
  });

  it("reports a failed start through ready", async () => {
    const { fetcher } = server(() => json({ error: { type: "Unauthorized", message: "no" } }, 401));
    const engine = new LocalEngine(BASE, "k", fetcher);
    await expect(engine.ready).rejects.toMatchObject({ type: "Unauthorized" });
    await expect(engine.execute("schema")).rejects.toMatchObject({ type: "Unauthorized" });
  });

  it("reads and writes files by their engine path", async () => {
    const { calls, fetcher } = server((call) =>
      call.route === "read" ? new Response("name: x\n") : standard(call),
    );
    const engine = new LocalEngine(BASE, "k", fetcher);
    await engine.writeFile("/home/pyodide/a.yaml", "x: 1\n");
    await expect(engine.readFile("/home/pyodide/a.yaml", "utf8")).resolves.toBe("name: x\n");
    const bytes = await engine.readFile("/home/pyodide/a.yaml");
    expect(bytes).toBeInstanceOf(Uint8Array);
    expect(calls[1]).toMatchObject({
      route: "write",
      query: { path: "/home/pyodide/a.yaml", generation: "7" },
    });
    expect(calls[2]).toMatchObject({ method: "GET", route: "read" });
  });

  it("attaches a file of the root by its path, with no size rule", async () => {
    const big = { path: "/home/pyodide/data/1/big.csv", name: "big.csv", size: 5e9 };
    const { calls, fetcher } = server((call) =>
      call.route === "attach" ? json(big) : standard(call),
    );
    const engine = new LocalEngine(BASE, "k", fetcher);
    const attached = await engine.attachPath("data/big.csv");
    expect(attached).toEqual({ ...big, format: "csv", notice: undefined });
    expect(engine.attached()).toEqual([attached]);
    expect(calls[1]).toMatchObject({ body: { generation: 7, path: "data/big.csv" } });
  });

  it("refuses a picked file that is not data before sending it", async () => {
    const { calls, fetcher } = server(standard);
    const engine = new LocalEngine(BASE, "k", fetcher);
    const file = new File(["x"], "notes.txt");
    await expect(engine.attachFile(file)).rejects.toMatchObject({ type: "UnsupportedFile" });
    expect(calls.map((c) => c.route)).toEqual(["engine"]);
  });

  it("lists the root folder's files", async () => {
    const listed = { root: "/data/project", files: [{ path: "a.csv", size: 3 }], complete: true };
    const { fetcher } = server((call) => (call.route === "files" ? json(listed) : standard(call)));
    const engine = new LocalEngine(BASE, "k", fetcher);
    await expect(engine.listRootFiles()).resolves.toEqual(listed);
  });

  it("stops the engine on the server when disposed; later calls reject", async () => {
    const { calls, fetcher } = server(standard);
    const engine = new LocalEngine(BASE, "k", fetcher);
    await engine.ready;
    engine.dispose();
    await expect(engine.execute("schema")).rejects.toMatchObject({ type: "EngineStopped" });
    expect(calls[1]).toMatchObject({ route: "stop", key: "k", body: { generation: 7 } });
  });
});
