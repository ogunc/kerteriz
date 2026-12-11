// The list of data files in the Data tab: the examples' data files, the files attached in this
// visit, and the files remembered by name from an earlier visit that are not attached now.
//
// Plain functions over a list, so the screen and the tests share them. Only names, and the
// paths of root files, are remembered between visits (see remembered.ts). A File cannot be
// kept, so after a reload a picked file is `missing` until it is attached again; a root file
// is attached again by its path, and is `missing` only when that fails because it is gone.
//
// A file comes from the browser (a File the user picked or dropped) or, with the local
// engine, from the root folder by its path: the engine reads it there, the browser never does.

import type { AttachedFile, ExampleDataFile } from "../engine/engine";
import type { Remembered } from "./remembered";
import { formatOf, type DataFormat } from "./rules";

/** A data file under the local engine's root folder, attached by its path. */
export interface RootSource {
  kind: "root";
  /** relative to the root */
  path: string;
  /** the file's own name */
  name: string;
  /** bytes */
  size: number;
}

/** Where a user's data file comes from: the browser (a File) or the root folder. */
export type Source = File | RootSource;

export function isRootSource(source: Source): source is RootSource {
  return (source as Partial<RootSource>).kind === "root";
}

/** A root file as a source: its name is the last part of its path. */
export function rootSource(path: string, size: number): RootSource {
  return { kind: "root", path, name: path.split("/").pop() ?? path, size };
}

export type Entry =
  | { id: string; state: "example"; name: string; size: number; format: DataFormat; path: string }
  /** chosen, not yet mounted in the engine (or to mount again in a new engine) */
  | { id: string; state: "attaching"; name: string; size: number; file: Source }
  | {
      id: string;
      state: "attached";
      name: string;
      size: number;
      format: DataFormat;
      file: Source;
      path: string;
      notice: string | undefined;
      /** the engine it is mounted in: a new engine has none of the mounts of the last one */
      mount: unknown;
    }
  /** remembered from an earlier visit; its content is not here */
  | { id: string; state: "missing"; name: string };

/** The entries of the examples' data files. */
export function exampleEntries(files: ExampleDataFile[]): Entry[] {
  return files.flatMap((f) => {
    const format = formatOf(f.name);
    return format ? [{ id: `example:${f.name}`, state: "example" as const, ...f, format }] : [];
  });
}

/**
 * The entries of the files remembered from an earlier visit: a picked file's name is missing;
 * a root file is attaching again by its path (its size is known once it is attached).
 */
export function restored(files: Remembered[]): Entry[] {
  return files.map((item, i): Entry => {
    if (typeof item === "string")
      return { id: `missing:${i}:${item}`, state: "missing", name: item };
    const file = rootSource(item.path, 0);
    return { id: `root:${i}:${item.path}`, state: "attaching", name: file.name, size: 0, file };
  });
}

/** A root file that could not be attached because it is gone: missing, under its name. */
export function markGone(entries: Entry[], id: string): Entry[] {
  return entries.map((e) =>
    e.id === id && e.state === "attaching" ? { id, state: "missing", name: e.name } : e,
  );
}

/**
 * Adds a chosen file as attaching. A missing entry of the same name takes it (the file is
 * attached again, in its place); otherwise it goes at the end. Returns the list and the id.
 */
export function addFile(entries: Entry[], file: Source, id: string): [Entry[], string] {
  const missing = entries.find((e) => e.state === "missing" && e.name === file.name);
  const entry: Entry = {
    id: missing?.id ?? id,
    state: "attaching",
    name: file.name,
    size: file.size,
    file,
  };
  if (missing) return [entries.map((e) => (e === missing ? entry : e)), entry.id];
  return [[...entries, entry], entry.id];
}

/** Puts a file chosen in the place of a missing entry, whatever its name. */
export function replaceMissing(entries: Entry[], id: string, file: File): Entry[] {
  return entries.map((e) =>
    e.id === id && e.state === "missing"
      ? { id, state: "attaching", name: file.name, size: file.size, file }
      : e,
  );
}

/** Marks an entry as mounted in `mount`, at the path that engine gave. */
export function markAttached(
  entries: Entry[],
  id: string,
  attached: AttachedFile,
  mount: unknown,
): Entry[] {
  return entries.map((e) =>
    e.id === id && (e.state === "attaching" || e.state === "attached")
      ? {
          id,
          state: "attached",
          name: e.name,
          size: attached.size,
          format: attached.format,
          file: e.file,
          path: attached.path,
          notice: attached.notice,
          mount,
        }
      : e,
  );
}

/**
 * The entries as the engine `mount` sees them: a file mounted in another engine (one that was
 * replaced) is attaching again, to be mounted in this one; with no engine, it waits.
 */
export function inEngine(entries: Entry[], mount: unknown): Entry[] {
  return entries.map((e) =>
    e.state === "attached" && e.mount !== mount
      ? { id: e.id, state: "attaching", name: e.name, size: e.size, file: e.file }
      : e,
  );
}

export function removeEntry(entries: Entry[], id: string): Entry[] {
  return entries.filter((e) => e.id !== id || e.state === "example");
}

/**
 * What to remember: the user's files, attached or missing, not the examples; a root file by its
 * name and path, any other by its name.
 */
export function rememberedFiles(entries: Entry[]): Remembered[] {
  return entries.flatMap((e): Remembered[] => {
    if (e.state === "example") return [];
    if ((e.state === "attaching" || e.state === "attached") && isRootSource(e.file)) {
      return [{ name: e.name, path: e.file.path }];
    }
    return [e.name];
  });
}

/** The path a command reads, for entries the engine can read now. */
export function pathOf(entry: Entry | undefined): string | undefined {
  if (entry?.state === "attached" || entry?.state === "example") return entry.path;
  return undefined;
}
