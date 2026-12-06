// Validates the model text through the engine once typing pauses.

import { useEffect, useRef, useState } from "react";
import type { Engine } from "../engine/engine";
import { MODEL_FOLDER } from "../engine/protocol";
import { latest } from "../latest";
import { fromDocument, fromError, type Validation } from "../validation";

/** How long typing must pause before the text is validated, in milliseconds. */
export const PAUSE = 400;

export interface Checked {
  /** the answer for the latest text checked, "checking" before the first */
  validation: Validation;
  /** whether the text changed since that answer: it is not yet known to be valid */
  pending: boolean;
}

export function useValidation(engine: Engine | undefined, text: string | undefined): Checked {
  const [checked, setChecked] = useState<Checked>({
    validation: { state: "checking" },
    pending: true,
  });
  const requests = useRef(latest());

  useEffect(() => {
    if (!engine || text === undefined) return;
    const isLatest = requests.current.start();
    const timer = setTimeout(() => {
      engine.execute("validate", { content: text, base_dir: MODEL_FOLDER }).then(
        (document) => {
          if (isLatest()) setChecked({ validation: fromDocument(document), pending: false });
        },
        (error: unknown) => {
          if (isLatest()) setChecked({ validation: fromError(error), pending: false });
        },
      );
    }, PAUSE);
    return () => {
      clearTimeout(timer);
      // the text changed (or the engine): the answer shown is not for the text now
      setChecked((c) => (c.pending ? c : { ...c, pending: true }));
    };
  }, [engine, text]);

  return checked;
}
