// The list of data files in the Data tab: the examples' data files, the files attached in this
// visit, and the files remembered by name from an earlier visit that are not attached now.
//
// Plain functions over a list, so the screen and the tests share them. Only names are
// remembered between visits (see remembered.ts); a File cannot be kept, so after a reload a
// remembered file is `missing` until it is attached again.
//
// A file comes from the browser (a File the user picked or dropped) or, with the local
// engine, from the root folder by its path: the engine reads it there, the browser never does.

import type { AttachedFile, ExampleDataFile } from "../engine/engine";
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

/** The entries of the names remembered from an earlier visit: all missing. */
export function restored(names: string[]): Entry[] {
  return names.map((name, i) => ({ id: `missing:${i}:${name}`, state: "missing", name }));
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
          size: e.size,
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

/** The names to remember: the user's files, attached or missing, not the examples. */
export function rememberedNames(entries: Entry[]): string[] {
  return entries.filter((e) => e.state !== "example").map((e) => e.name);
}

/** The path a command reads, for entries the engine can read now. */
export function pathOf(entry: Entry | undefined): string | undefined {
  if (entry?.state === "attached" || entry?.state === "example") return entry.path;
  return undefined;
}
