// The data files of the Data tab and their mounts in the engine.
//
// The page keeps each chosen File (a reference, not a copy) for the visit, so when Stop
// replaces the engine every attached file is mounted again in the new one. Answers of an
// engine that has been replaced are ignored. The names, and the paths of root files, are
// remembered for the next visit: a root file is attached again after a reload, and listed as
// missing only when it is no longer there.
//
// With the local engine (an engine that lists its root folder), the files under the root are
// listed too, and one is attached by its path: the engine reads it where it is.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { EngineError, type Engine, type ExampleDataFile, type RootFiles } from "../engine/engine";
import {
  addFile,
  isRootSource,
  rootSource,
  exampleEntries,
  inEngine,
  markAttached,
  markGone,
  rememberedFiles,
  removeEntry,
  replaceMissing,
  restored,
  type Entry,
} from "../data/files";
import type { NameStore } from "../data/remembered";
import { admit } from "../data/rules";

export interface Announcement {
  /** grows with each announcement, so the same text is announced again */
  id: number;
  kind: "status" | "alert";
  text: string;
}

/** The data files under the local engine's root folder, as last listed. */
export type RootList =
  { state: "listing" } | ({ state: "listed" } & RootFiles) | { state: "failed"; message: string };

export interface DataFiles {
  /** the examples' data files first, then the user's files, as the engine now sees them */
  entries: Entry[];
  announcement: Announcement | undefined;
  /**
   * Adds chosen or dropped files; with `into`, the first takes the place of that missing
   * entry. Returns the id of the last file added, if any was.
   */
  add: (files: File[], into?: string) => string | undefined;
  remove: (id: string) => void;
  /**
   * The files under the root folder, when the engine reads files where they are (the local
   * engine); undefined otherwise.
   */
  root: RootList | undefined;
  /** Lists the root folder again. */
  listRoot: () => void;
  /** Attaches a file under the root by its path; returns its entry's id. */
  addFromRoot: (path: string, size: number) => string;
}

/** Whether attaching a root file failed because the file is not there (or no path is read). */
function isGone(error: unknown): boolean {
  return (
    error instanceof EngineError &&
    (error.type === "FileNotFoundError" || error.type === "UnsupportedFile")
  );
}

export function useDataFiles(
  engine: Engine | undefined,
  examples: ExampleDataFile[] | undefined,
  store: NameStore,
): DataFiles {
  const [stored, setStored] = useState<Entry[]>(() => restored(store.load()));
  const [announcement, setAnnouncement] = useState<Announcement>();
  // the list as last rendered, for the event handlers that return an id at once
  const latest = useRef(stored);
  const engineNow = useRef(engine);
  // the ids being mounted, per engine
  const mounting = useRef(new WeakMap<Engine, Set<string>>());
  const ids = useRef(0);
  const said = useRef(0);
  const user = useMemo(() => inEngine(stored, engine), [stored, engine]);

  const announce = useCallback((kind: Announcement["kind"], text: string) => {
    setAnnouncement({ id: ++said.current, kind, text });
  }, []);

  useEffect(() => {
    latest.current = stored;
    store.save(rememberedFiles(stored));
  }, [store, stored]);

  useEffect(() => {
    engineNow.current = engine;
    if (!engine) return;
    let started = mounting.current.get(engine);
    if (!started) mounting.current.set(engine, (started = new Set()));
    for (const entry of user) {
      if (entry.state !== "attaching" || started.has(entry.id)) continue;
      started.add(entry.id);
      const source = entry.file;
      const attaching = isRootSource(source)
        ? engine.attachPath
          ? engine.attachPath(source.path)
          : Promise.reject(new EngineError("UnsupportedFile", "this engine reads no paths"))
        : engine.attachFile(source);
      attaching.then(
        (attached) => {
          if (engineNow.current !== engine) return;
          setStored((s) => markAttached(s, entry.id, attached, engine));
          announce(
            attached.notice ? "alert" : "status",
            attached.notice ?? `${attached.name} is attached.`,
          );
        },
        (error: unknown) => {
          if (engineNow.current !== engine) return;
          const message = error instanceof Error ? error.message : String(error);
          if (isRootSource(source) && isGone(error)) {
            // kept in the list as missing, to attach again from the folder or the picker
            setStored((s) => markGone(s, entry.id));
            announce("alert", `${source.path} is no longer in the folder: ${message}`);
            return;
          }
          setStored((s) => removeEntry(s, entry.id));
          announce("alert", `${entry.name} could not be attached: ${message}`);
        },
      );
    }
  }, [engine, user, announce]);

  const add = useCallback(
    (files: File[], into?: string) => {
      let next = latest.current;
      let last: string | undefined;
      const refused: string[] = [];
      for (const file of files) {
        const admission = admit(file.name, file.size);
        if (!admission.ok) {
          refused.push(admission.message);
          continue;
        }
        if (into !== undefined && last === undefined) {
          next = replaceMissing(next, into, file);
          last = into;
        } else {
          [next, last] = addFile(next, file, `file:${++ids.current}`);
        }
      }
      latest.current = next;
      setStored(next);
      if (refused.length) announce("alert", refused.join(" "));
      return last;
    },
    [announce],
  );

  const remove = useCallback(
    (id: string) => {
      const entry = latest.current.find((e) => e.id === id);
      if (!entry || entry.state === "example") return;
      if (entry.state === "attached" && entry.mount === engine) {
        void engine?.detachFile(entry.path).catch(() => undefined);
      }
      const next = removeEntry(latest.current, id);
      latest.current = next;
      setStored(next);
      announce("status", `${entry.name} is removed from the list.`);
    },
    [engine, announce],
  );

  const addFromRoot = useCallback((path: string, size: number) => {
    const known = latest.current.find(
      (e) =>
        (e.state === "attaching" || e.state === "attached") &&
        isRootSource(e.file) &&
        e.file.path === path,
    );
    if (known) return known.id;
    const [next, id] = addFile(latest.current, rootSource(path, size), `file:${++ids.current}`);
    latest.current = next;
    setStored(next);
    return id;
  }, []);

  // the root folder's files, listed once the engine is ready and again when asked
  const lister = engine?.listRootFiles ? engine : undefined;
  const [root, setRoot] = useState<{ engine: Engine; listing: number; list: RootList }>();
  const [listing, setListing] = useState(0);
  useEffect(() => {
    if (!lister?.listRootFiles) return;
    let current = true;
    lister.listRootFiles().then(
      (found) => {
        if (current) setRoot({ engine: lister, listing, list: { state: "listed", ...found } });
      },
      (error: unknown) => {
        const message = error instanceof Error ? error.message : String(error);
        if (current) setRoot({ engine: lister, listing, list: { state: "failed", message } });
      },
    );
    return () => {
      current = false;
    };
  }, [lister, listing]);
  const listRoot = useCallback(() => {
    setListing((n) => n + 1);
  }, []);
  // listing until this engine answers the latest request; while a new engine loads, the last
  // list stays
  const rootList: RootList | undefined = lister
    ? root?.engine === lister && root.listing === listing
      ? root.list
      : { state: "listing" }
    : engine
      ? undefined
      : root?.list;

  const entries = useMemo(() => [...exampleEntries(examples ?? []), ...user], [examples, user]);
  return { entries, announcement, add, remove, root: rootList, listRoot, addFromRoot };
}
