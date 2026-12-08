// Says that work is running, once it has run for a moment, with the Stop button of the
// Results tab: Stop ends the engine and loads a new one.

import { useEffect, useId, useState } from "react";
import { elapsed } from "../run";

/** How long work runs before the page says it is running. */
export const MOMENT_MS = 300;

/** Says that work is running, once it has run for a moment, with the Stop button. */
export function Busy({ what, onStop }: { what: string; onStop: () => void }) {
  const id = useId();
  const [started] = useState(() => performance.now());
  const [now, setNow] = useState(started);
  useEffect(() => {
    const timer = setInterval(() => {
      setNow(performance.now());
    }, 100);
    return () => {
      clearInterval(timer);
    };
  }, []);
  if (now - started < MOMENT_MS) return <p className="muted" aria-busy="true" />;
  return (
    <div className="running" data-testid="data-running">
      <span className="spinner" aria-hidden="true" />
      <p role="status">
        {what}… <span className="elapsed">{elapsed(started, now)}</span>
      </p>
      <button type="button" className="secondary" onClick={onStop} aria-describedby={`${id}-stop`}>
        Stop
      </button>
      <span id={`${id}-stop`} className="hint">
        Stopping reloads the engine
      </span>
    </div>
  );
}
