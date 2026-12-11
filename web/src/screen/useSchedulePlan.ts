// Plans the schedule text through the engine once typing pauses: `schedule` (the critical
// path, without simulating), then the plan chart from `chart`. Everything runs in the worker;
// only the answer to the latest text is kept, and a text that is not valid keeps the last
// plan on screen.

import { useEffect, useReducer, useRef } from "react";
import type { Engine } from "../engine/engine";
import { latest } from "../latest";
import { PLAN_START, planOf, planReducer, type PlanState } from "../schedule";
import { PAUSE } from "./useValidation";

export function useSchedulePlan(engine: Engine | undefined, text: string | undefined): PlanState {
  const [state, dispatch] = useReducer(planReducer, PLAN_START);
  const requests = useRef(latest());

  useEffect(() => {
    if (!engine || text === undefined) return;
    const isLatest = requests.current.start();
    const timer = setTimeout(() => {
      void (async () => {
        try {
          const schedule = await engine.execute("schedule", { content: text });
          if (!isLatest()) return;
          const chart = await engine.execute("chart", { content: text, kind: "plan" });
          if (isLatest()) dispatch({ type: "planned", plan: planOf(text, schedule, chart) });
        } catch (error) {
          if (isLatest()) dispatch({ type: "failed", error });
        }
      })();
    }, PAUSE);
    return () => {
      clearTimeout(timer);
      dispatch({ type: "edited" });
    };
  }, [engine, text]);

  return state;
}
