// The data files of the Data tab and their mounts in the engine.
//
// The page keeps each chosen File (a reference, not a copy) for the visit, so when Stop
// replaces the engine every attached file is mounted again in the new one. Answers of an
// engine that has been replaced are ignored. The names are remembered for the next visit.

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { Engine, ExampleDataFile } from "../engine/engine";
import {
  addFile,
  exampleEntries,
  inEngine,
  markAttached,
  rememberedNames,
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
    store.save(rememberedNames(stored));
  }, [store, stored]);

  useEffect(() => {
    engineNow.current = engine;
    if (!engine) return;
    let started = mounting.current.get(engine);
    if (!started) mounting.current.set(engine, (started = new Set()));
    for (const entry of user) {
      if (entry.state !== "attaching" || started.has(entry.id)) continue;
      started.add(entry.id);
      engine.attachFile(entry.file).then(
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
          setStored((s) => removeEntry(s, entry.id));
          const message = error instanceof Error ? error.message : String(error);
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

  const entries = useMemo(() => [...exampleEntries(examples ?? []), ...user], [examples, user]);
  return { entries, announcement, add, remove };
}
