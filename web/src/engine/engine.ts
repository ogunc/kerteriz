// The one interface the page uses to reach the kerteriz engine.
//
// The screens call `execute`, `writeFile`, `readFile`, `attachFile` and `detachFile` and listen
// to the load progress; they never see a worker, Pyodide or a server. WorkerEngine runs the
// engine in the browser, in a module web worker; LocalEngine (local.ts) reaches the local
// engine that `kerteriz ui` serves on this computer.

import { admit, type DataFormat } from "../data/rules";
import type { EngineInfo, ErrorInfo, FromWorker, Progress, Request } from "./protocol";

export type { EngineInfo, ExampleDataFile, ExampleFile, Progress } from "./protocol";

/** A user's file mounted in the engine. */
export interface AttachedFile {
  /** the file's own name */
  name: string;
  /** bytes */
  size: number;
  format: DataFormat;
  /** where the engine sees it: pass it as `data` to a command */
  path: string;
  /** the notice of a large file, from the size rule */
  notice: string | undefined;
}

/** A command's JSON document, as `kerteriz.commands.execute` returns it. */
export interface CommandDocument {
  command: string;
  warnings: string[];
  [field: string]: unknown;
}

/** An error the engine reported, with the type and message of its JSON error document. */
export class EngineError extends Error {
  readonly type: string;

  constructor(type: string, message: string) {
    super(message);
    this.name = "EngineError";
    this.type = type;
  }

  static from(info: ErrorInfo): EngineError {
    return new EngineError(info.type, info.message);
  }
}

export type Unsubscribe = () => void;

/** Where the engine runs: in this browser, or in this computer's Python (`kerteriz ui`). */
export type EngineKind = "browser" | "local";

/** A data file under the local engine's root folder, by its path relative to the root. */
export interface RootFile {
  path: string;
  /** bytes */
  size: number;
}

/** The data files under the root folder, as the local engine lists them. */
export interface RootFiles {
  /** the root folder */
  root: string;
  files: RootFile[];
  /** false when the list stopped at its limit */
  complete: boolean;
}

export interface Engine {
  /** Where the engine runs; the screens show it and use nothing else of it. */
  readonly kind: EngineKind;
  /** Resolves when the engine can run commands; rejects with an EngineError if loading fails. */
  readonly ready: Promise<EngineInfo>;
  /** Calls `listener` with each load progress event, and at once with the latest one. */
  onProgress(listener: (progress: Progress) => void): Unsubscribe;
  /** Runs a command by name with keyword arguments; rejects with an EngineError. */
  execute(command: string, args?: Record<string, unknown>): Promise<CommandDocument>;
  /** Writes a file into the engine's file system, creating its folder. */
  writeFile(path: string, data: string | Uint8Array): Promise<void>;
  /** Reads a file from the engine's file system, as bytes or as UTF-8 text. */
  readFile(path: string): Promise<Uint8Array>;
  readFile(path: string, encoding: "utf8"): Promise<string>;
  /**
   * Mounts a user's file in the engine without copying it into the engine's memory. Applies
   * the size rule first: a file that is not CSV or Parquet, or too large, rejects with an
   * EngineError (UnsupportedFile, FileTooLarge) and is not mounted.
   */
  attachFile(file: File): Promise<AttachedFile>;
  /** Unmounts a file attached before; a path that is not attached is ignored. */
  detachFile(path: string): Promise<void>;
  /** The files attached now, in the order they were attached. */
  attached(): AttachedFile[];
  /**
   * Only an engine that reads files where they are (the local engine): lists the data files
   * under its root folder.
   */
  listRootFiles?(): Promise<RootFiles>;
  /**
   * Only an engine that reads files where they are: attaches a data file under the root by its
   * path relative to the root, without the browser reading it. No size rule applies.
   */
  attachPath?(path: string): Promise<AttachedFile>;
  /** Stops the engine; pending and later calls reject. */
  dispose(): void;
}

/** What WorkerEngine needs of a Worker, so tests can pass a fake one. */
export interface WorkerLike {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: "message", listener: (event: MessageEvent) => void): void;
  addEventListener(type: "error", listener: (event: ErrorEvent) => void): void;
  terminate(): void;
}

interface Pending {
  resolve: (value: unknown) => void;
  reject: (error: EngineError) => void;
}

export class WorkerEngine implements Engine {
  readonly kind = "browser";
  readonly ready: Promise<EngineInfo>;
  private readonly worker: WorkerLike;
  private readonly pending = new Map<number, Pending>();
  private readonly listeners = new Set<(progress: Progress) => void>();
  private latest: Progress | undefined;
  private failure: EngineError | undefined;
  private nextId = 1;
  private readonly files: AttachedFile[] = [];
  private settle!: { resolve: (info: EngineInfo) => void; reject: (error: EngineError) => void };

  /** `engineUrl` is the folder that holds Pyodide, its packages and the kerteriz wheel. */
  constructor(worker: WorkerLike, engineUrl: string) {
    this.worker = worker;
    this.ready = new Promise<EngineInfo>((resolve, reject) => {
      this.settle = { resolve, reject };
    });
    // a failed load is reported through `ready`; keep it from counting as unhandled here
    this.ready.catch(() => undefined);
    worker.addEventListener("message", (event) => {
      this.receive(event.data as FromWorker);
    });
    worker.addEventListener("error", (event) => {
      this.fail(new EngineError("WorkerError", event.message || "the engine worker failed"));
    });
    worker.postMessage({ type: "init", engineUrl });
  }

  onProgress(listener: (progress: Progress) => void): Unsubscribe {
    this.listeners.add(listener);
    if (this.latest) listener(this.latest);
    return () => this.listeners.delete(listener);
  }

  async execute(command: string, args: Record<string, unknown> = {}): Promise<CommandDocument> {
    return (await this.request({ type: "execute", command, args })) as CommandDocument;
  }

  async writeFile(path: string, data: string | Uint8Array): Promise<void> {
    await this.request({ type: "writeFile", path, data });
  }

  readFile(path: string): Promise<Uint8Array>;
  readFile(path: string, encoding: "utf8"): Promise<string>;
  async readFile(path: string, encoding?: "utf8"): Promise<Uint8Array | string> {
    const value = await this.request({ type: "readFile", path, encoding: encoding ?? "binary" });
    return value as Uint8Array | string;
  }

  async attachFile(file: File): Promise<AttachedFile> {
    const admission = admit(file.name, file.size);
    if (!admission.ok) throw new EngineError(admission.type, admission.message);
    const path = (await this.request({ type: "attachFile", file })) as string;
    const attached: AttachedFile = {
      name: file.name,
      size: file.size,
      format: admission.format,
      path,
      notice: admission.notice,
    };
    this.files.push(attached);
    return attached;
  }

  async detachFile(path: string): Promise<void> {
    const at = this.files.findIndex((f) => f.path === path);
    if (at < 0) return;
    this.files.splice(at, 1);
    await this.request({ type: "detachFile", path });
  }

  attached(): AttachedFile[] {
    return [...this.files];
  }

  dispose(): void {
    this.files.length = 0;
    this.fail(new EngineError("EngineStopped", "the engine was stopped"));
    this.worker.terminate();
  }

  private request(message: DistributiveOmit<Request, "id">): Promise<unknown> {
    if (this.failure) return Promise.reject(this.failure);
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ ...message, id });
    });
  }

  private receive(message: FromWorker): void {
    switch (message.type) {
      case "progress": {
        const { stage, fraction, loaded, total } = message;
        this.latest = { stage, fraction, loaded, total };
        for (const listener of this.listeners) listener(this.latest);
        break;
      }
      case "ready":
        this.settle.resolve(message.info);
        break;
      case "failed":
        this.fail(EngineError.from(message.error));
        break;
      case "result": {
        const pending = this.pending.get(message.id);
        if (!pending) return;
        this.pending.delete(message.id);
        if (message.ok) pending.resolve(message.value);
        else pending.reject(EngineError.from(message.error));
        break;
      }
    }
  }

  private fail(error: EngineError): void {
    if (this.failure) return;
    this.failure = error;
    this.settle.reject(error);
    for (const pending of this.pending.values()) pending.reject(error);
    this.pending.clear();
  }
}

type DistributiveOmit<T, K extends PropertyKey> = T extends unknown ? Omit<T, K> : never;
