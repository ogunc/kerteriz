// Solves the tree text through the engine once typing pauses: `solve`, then the drawing and
// the risk profile from `chart`. Everything runs in the worker; only the answer to the latest
// text is kept, and a text that does not solve keeps the last solved tree on screen.

import { useEffect, useReducer, useRef } from "react";
import type { Engine } from "../engine/engine";
import { latest } from "../latest";
import { solvedOf, TREE_START, treeReducer, type TreeState } from "../tree";
import { PAUSE } from "./useValidation";

export function useTreeSolution(engine: Engine | undefined, text: string | undefined): TreeState {
  const [state, dispatch] = useReducer(treeReducer, TREE_START);
  const requests = useRef(latest());

  useEffect(() => {
    if (!engine || text === undefined) return;
    const isLatest = requests.current.start();
    const timer = setTimeout(() => {
      const content = { content: text };
      void (async () => {
        try {
          const solve = await engine.execute("solve", content);
          if (!isLatest()) return;
          const [drawing, riskProfile] = await Promise.all([
            engine.execute("chart", { ...content, kind: "tree" }),
            engine.execute("chart", { ...content, kind: "risk_profile" }),
          ]);
          if (isLatest()) {
            dispatch({ type: "solved", solved: solvedOf(text, solve, drawing, riskProfile) });
          }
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
