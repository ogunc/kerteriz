// The inspections of the data files (inspect_table), kept for the visit by entry id, so the
// list shows the row and column counts and going back to a file does not read it again.
//
// The chosen file is inspected when the engine can read it. An answer from an engine that has
// been replaced is ignored; while `held` (after a Stop) nothing new starts.

import { useEffect, useRef, useState } from "react";
import { asInspection, type Inspection } from "../data/inspect";
import { pathOf, type Entry } from "../data/files";
import type { Engine } from "../engine/engine";

export const HEAD_ROWS = 20;

export type InspectionState =
  | { state: "loading" }
  | { state: "ready"; inspection: Inspection }
  | { state: "failed"; message: string };

export function useInspections(
  engine: Engine | undefined,
  chosen: Entry | undefined,
  held: boolean,
): Record<string, InspectionState> {
  const [found, setFound] = useState<Record<string, InspectionState>>({});
  const engineNow = useRef(engine);
  const started = useRef(new WeakMap<Engine, Set<string>>());
  const path = pathOf(chosen);
  const id = chosen?.id;
  const known = id !== undefined ? found[id]?.state : undefined;

  useEffect(() => {
    engineNow.current = engine;
    if (!engine || id === undefined || path === undefined || held) return;
    if (known === "ready" || known === "failed") return;
    let ids = started.current.get(engine);
    if (!ids) started.current.set(engine, (ids = new Set()));
    if (ids.has(id)) return;
    ids.add(id);
    engine.execute("inspect_table", { data: path, limit: HEAD_ROWS }).then(
      (document) => {
        if (engineNow.current !== engine) return;
        setFound((f) => ({ ...f, [id]: { state: "ready", inspection: asInspection(document) } }));
      },
      (error: unknown) => {
        if (engineNow.current !== engine) return;
        const message = error instanceof Error ? error.message : String(error);
        setFound((f) => ({ ...f, [id]: { state: "failed", message } }));
      },
    );
  }, [engine, id, path, held, known]);

  return found;
}
