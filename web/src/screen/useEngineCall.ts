// One engine command whose answer a section shows. The call runs when its arguments change and
// only the answer to the latest arguments is kept, so a slow answer never shows over a newer
// choice. `undefined` arguments make no call (a section that is closed or does not apply).

import { useEffect, useRef, useState } from "react";
import type { CommandDocument, Engine } from "../engine/engine";
import { latest } from "../latest";

export type Call =
  | { state: "loading" }
  | { state: "ready"; document: CommandDocument }
  | { state: "failed"; message: string };

export function useEngineCall(
  engine: Engine | undefined,
  command: string,
  args: Record<string, unknown> | undefined,
): Call {
  const key = args === undefined || !engine ? undefined : JSON.stringify([command, args]);
  const [answer, setAnswer] = useState<{ key: string; call: Call }>();
  const requests = useRef(latest());

  useEffect(() => {
    if (key === undefined || !engine) return;
    const isLatest = requests.current.start();
    const [name, given] = JSON.parse(key) as [string, Record<string, unknown>];
    engine.execute(name, given).then(
      (document) => {
        if (isLatest()) setAnswer({ key, call: { state: "ready", document } });
      },
      (error: unknown) => {
        if (!isLatest()) return;
        const message = error instanceof Error ? error.message : String(error);
        setAnswer({ key, call: { state: "failed", message } });
      },
    );
  }, [engine, key]);

  if (answer === undefined || answer.key !== key) return { state: "loading" };
  return answer.call;
}

/** The state of several calls together: failed if one failed, ready when all are. */
export function together(...calls: Call[]): "loading" | "ready" | "failed" {
  if (calls.some((c) => c.state === "failed")) return "failed";
  return calls.every((c) => c.state === "ready") ? "ready" : "loading";
}
