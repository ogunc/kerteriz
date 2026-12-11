// The messages between the page (WorkerEngine) and the engine worker (worker.ts).

/** The error part of the engine's JSON error document, `{"error": {"type", "message"}}`. */
export interface ErrorInfo {
  type: string;
  message: string;
}

/** Where loading the engine is: a stage name, the fraction done, and the bytes downloaded. */
export interface Progress {
  stage: string;
  /** 0 to 1, over the whole load */
  fraction: number;
  /** bytes of the engine files downloaded so far */
  loaded: number;
  /** bytes of all the engine files */
  total: number;
}

/**
 * The folder model text is validated and run in: its relative data paths resolve here. The
 * engine copies the example models' data files into it, so `data/history.csv` of the
 * project_cost example works for its text in the editor.
 */
export const MODEL_FOLDER = "/home/pyodide/models";

/**
 * The folder the user's data files are mounted under, each in a folder of its own: the
 * worker file system mounts a list of files on an empty folder, once.
 */
export const DATA_FOLDER = "/home/pyodide/data";

/**
 * The folder, relative to MODEL_FOLDER, where each attached file is also reachable by its
 * name: the worker links `files/<file name>` to the mounted file. A model input that stays
 * tied to a data file names it by this path, which is the same in every visit and every
 * engine, while the mount folder is not.
 */
export const LINK_FOLDER = "files";

/** A data file from the repository's examples (CSV or Parquet), as the engine sees it. */
export interface ExampleDataFile {
  /** the path under the examples folder, such as project_cost/data/history.csv */
  name: string;
  /** the path in the engine's file system */
  path: string;
  /** bytes */
  size: number;
}

/** A YAML file from the repository's examples, as the engine sees it. */
export interface ExampleFile {
  /** a short name: the folder, and the file name when it is not model.yaml */
  name: string;
  /** the path in the engine's file system, to pass as `file` to a command */
  path: string;
  /** model, tree, diagram or schedule */
  kind: string;
}

/** What the engine reports once it is ready. */
export interface EngineInfo {
  /** the Pyodide version; empty in the local engine, which runs this computer's Python */
  pyodide: string;
  python: string;
  kerteriz: string;
  examples: ExampleFile[];
  /** the examples' data files */
  dataFiles: ExampleDataFile[];
  /** seconds from the start of loading to ready */
  seconds: number;
  /** the local engine's root folder; the browser engine has none */
  root?: string;
}

export type Request =
  | { id: number; type: "execute"; command: string; args: Record<string, unknown> }
  | { id: number; type: "writeFile"; path: string; data: string | Uint8Array }
  | { id: number; type: "readFile"; path: string; encoding: "utf8" | "binary" }
  /** mounts a File in the worker without copying it; answers with its path */
  | { id: number; type: "attachFile"; file: File }
  /** unmounts the file at `path` */
  | { id: number; type: "detachFile"; path: string };

export type ToWorker = { type: "init"; engineUrl: string } | Request;

export type FromWorker =
  | ({ type: "progress" } & Progress)
  | { type: "ready"; info: EngineInfo }
  | { type: "failed"; error: ErrorInfo }
  | { type: "result"; id: number; ok: true; value: unknown }
  | { type: "result"; id: number; ok: false; error: ErrorInfo };
