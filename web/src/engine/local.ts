// The local engine: `kerteriz ui` serves this page and runs the commands in this computer's
// Python. LocalEngine implements the same Engine interface as WorkerEngine over HTTP, so the
// screens do not change.
//
// Each engine asks the server for an engine of its own (POST api/engine), which answers with a
// generation number; every later request names it, and the server refuses a request of an
// engine that was replaced or stopped. Requests run one at a time, in the order they were
// made, as in the worker. `dispose` ends the engine process on the server: that is how Stop
// ends work in progress. Every request carries the secret the server put in the page.

import { admit, formatOf } from "../data/rules";
import {
  EngineError,
  type AttachedFile,
  type CommandDocument,
  type Engine,
  type RootFiles,
  type Unsubscribe,
} from "./engine";
import type { EngineInfo, Progress } from "./protocol";

/** The header that carries the secret; the server refuses engine requests without it. */
export const KEY_HEADER = "X-Kerteriz-Key";

/** What LocalEngine needs of fetch, so tests can pass a fake one. */
export type FetchLike = (url: string, init: RequestInit) => Promise<Response>;

const STARTING: Progress = { stage: "Starting the local engine", fraction: 0, loaded: 0, total: 0 };

interface Attached {
  path: string;
  name: string;
  size: number;
}

export class LocalEngine implements Engine {
  readonly kind = "local";
  readonly ready: Promise<EngineInfo>;
  private generation: number | undefined;
  private queue: Promise<unknown> = Promise.resolve();
  private failure: EngineError | undefined;
  private readonly abort = new AbortController();
  private readonly listeners = new Set<(progress: Progress) => void>();
  private latest: Progress = STARTING;
  private readonly files: AttachedFile[] = [];

  /** `base` is the server's address (the page's folder), `key` the secret it gave the page. */
  constructor(
    private readonly base: string,
    private readonly key: string,
    private readonly fetcher: FetchLike = (url, init) => fetch(url, init),
  ) {
    this.ready = this.send("POST", "engine").then(async (response) => {
      const answer = (await response.json()) as { generation: number; info: EngineInfo };
      this.generation = answer.generation;
      this.report({ stage: "Ready", fraction: 1, loaded: 0, total: 0 });
      return answer.info;
    });
    // a failed start is reported through `ready`; keep it from counting as unhandled here
    this.ready.catch(() => undefined);
  }

  onProgress(listener: (progress: Progress) => void): Unsubscribe {
    this.listeners.add(listener);
    listener(this.latest);
    return () => this.listeners.delete(listener);
  }

  async execute(command: string, args: Record<string, unknown> = {}): Promise<CommandDocument> {
    const response = await this.inTurn(() =>
      this.send("POST", "execute", { json: { generation: this.generation, command, args } }),
    );
    return (await response.json()) as CommandDocument;
  }

  async writeFile(path: string, data: string | Uint8Array): Promise<void> {
    await this.inTurn(() =>
      this.send("POST", "write", { query: { path }, body: new Blob([data as BlobPart]) }),
    );
  }

  readFile(path: string): Promise<Uint8Array>;
  readFile(path: string, encoding: "utf8"): Promise<string>;
  async readFile(path: string, encoding?: "utf8"): Promise<Uint8Array | string> {
    const response = await this.inTurn(() => this.send("GET", "read", { query: { path } }));
    const bytes = new Uint8Array(await response.arrayBuffer());
    return encoding === "utf8" ? new TextDecoder().decode(bytes) : bytes;
  }

  /** Sends a picked or dropped file to the server, which keeps it in its work folder. */
  async attachFile(file: File): Promise<AttachedFile> {
    const admission = admit(file.name, file.size);
    if (!admission.ok) throw new EngineError(admission.type, admission.message);
    const response = await this.inTurn(() =>
      this.send("POST", "upload", { query: { name: file.name }, body: file }),
    );
    const sent = (await response.json()) as Attached;
    return this.keep({ ...sent, format: admission.format, notice: admission.notice });
  }

  async attachPath(path: string): Promise<AttachedFile> {
    const response = await this.inTurn(() =>
      this.send("POST", "attach", { json: { generation: this.generation, path } }),
    );
    const found = (await response.json()) as Attached;
    const format = formatOf(found.name);
    if (!format) throw new EngineError("UnsupportedFile", `${found.name} is not a data file`);
    return this.keep({ ...found, format, notice: undefined });
  }

  async detachFile(path: string): Promise<void> {
    const at = this.files.findIndex((f) => f.path === path);
    if (at < 0) return;
    this.files.splice(at, 1);
    await this.inTurn(() =>
      this.send("POST", "detach", { json: { generation: this.generation, path } }),
    );
  }

  attached(): AttachedFile[] {
    return [...this.files];
  }

  async listRootFiles(): Promise<RootFiles> {
    await this.ready;
    const response = await this.send("GET", "files");
    return (await response.json()) as RootFiles;
  }

  dispose(): void {
    if (this.failure) return;
    this.files.length = 0;
    this.failure = new EngineError("EngineStopped", "the engine was stopped");
    this.abort.abort();
    if (this.generation !== undefined) {
      // ends the engine process, and with it the work in progress; not tied to `abort`
      void this.fetcher(this.url("stop"), {
        method: "POST",
        headers: { [KEY_HEADER]: this.key, "Content-Type": "application/json" },
        body: JSON.stringify({ generation: this.generation }),
        keepalive: true,
      }).catch(() => undefined);
    }
  }

  /** Throws the stop error once the engine is disposed. */
  private checkStopped(): void {
    if (this.failure) throw this.failure;
  }

  private keep(file: AttachedFile): AttachedFile {
    this.files.push(file);
    return file;
  }

  private report(progress: Progress): void {
    this.latest = progress;
    for (const listener of this.listeners) listener(progress);
  }

  /** Runs `work` once the engine is ready and every earlier request has finished. */
  private inTurn(work: () => Promise<Response>): Promise<Response> {
    const turn = this.queue.then(() => this.ready).then(work);
    this.queue = turn.catch(() => undefined);
    return turn;
  }

  private url(route: string, query: Record<string, string> = {}): string {
    const url = new URL(`api/${route}`, this.base);
    for (const [name, value] of Object.entries(query)) url.searchParams.set(name, value);
    return url.href;
  }

  private async send(
    method: "GET" | "POST",
    route: string,
    options: { query?: Record<string, string>; json?: unknown; body?: BodyInit } = {},
  ): Promise<Response> {
    this.checkStopped();
    const query = { ...options.query };
    if (this.generation !== undefined) query.generation = String(this.generation);
    const headers: Record<string, string> = { [KEY_HEADER]: this.key };
    let body = options.body;
    if (options.json !== undefined) {
      headers["Content-Type"] = "application/json";
      body = JSON.stringify(options.json);
    }
    let response: Response;
    try {
      response = await this.fetcher(this.url(route, query), {
        method,
        headers,
        body: body ?? null,
        signal: this.abort.signal,
      });
    } catch (error) {
      this.checkStopped();
      throw new EngineError(
        "ConnectionError",
        "the local engine does not answer: is kerteriz ui still running? " +
          (error instanceof Error ? error.message : String(error)),
      );
    }
    this.checkStopped();
    if (!response.ok) throw await errorOf(response);
    return response;
  }
}

/** The engine's error document of a refused request, or the HTTP status when it has none. */
async function errorOf(response: Response): Promise<EngineError> {
  try {
    const document = (await response.json()) as { error?: { type?: string; message?: string } };
    if (document.error?.type && document.error.message !== undefined) {
      return new EngineError(document.error.type, document.error.message);
    }
  } catch {
    // not JSON: fall through
  }
  return new EngineError("HttpError", `the local engine answered ${response.status}`);
}
