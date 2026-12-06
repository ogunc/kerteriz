// The run controls under the editor: samples, method, seed, probability questions and Run.

import { useEffect, useId, useRef, type SyntheticEvent } from "react";
import { METHODS, type Method, type RunSettings } from "../run";

export function RunControls({
  settings,
  onSettings,
  blocked,
  onRun,
}: {
  settings: RunSettings;
  onSettings: (settings: RunSettings) => void;
  /** why Run cannot start now, or undefined when it can */
  blocked: string | undefined;
  onRun: () => void;
}) {
  const id = useId();
  // where the focus goes after the list changes: a question's index, or -1 for Add
  const focusNext = useRef<number>(undefined);
  const questions = useRef(new Map<number, HTMLInputElement>());
  const addButton = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const next = focusNext.current;
    if (next === undefined) return;
    focusNext.current = undefined;
    if (next < 0) addButton.current?.focus();
    else questions.current.get(next)?.focus();
  });

  function set(change: Partial<RunSettings>) {
    onSettings({ ...settings, ...change });
  }

  function submit(event: SyntheticEvent) {
    event.preventDefault();
    if (blocked === undefined) onRun();
  }

  return (
    <form className="run-controls" onSubmit={submit} aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>Run</h2>
      <div className="controls">
        <div className="field">
          <label htmlFor={`${id}-samples`}>Samples</label>
          <input
            id={`${id}-samples`}
            type="number"
            inputMode="numeric"
            min={1}
            step={1}
            required
            value={settings.samples}
            onChange={(event) => {
              set({ samples: event.target.value });
            }}
          />
        </div>
        <div className="field">
          <label htmlFor={`${id}-method`}>Sampling method</label>
          <select
            id={`${id}-method`}
            value={settings.method}
            onChange={(event) => {
              set({ method: event.target.value as Method });
            }}
          >
            {METHODS.map((method) => (
              <option key={method.value} value={method.value}>
                {method.label} ({method.value})
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-seed`}>Seed</label>
          <input
            id={`${id}-seed`}
            type="number"
            inputMode="numeric"
            min={0}
            step={1}
            placeholder="new each run"
            aria-describedby={`${id}-seed-hint`}
            value={settings.seed}
            onChange={(event) => {
              set({ seed: event.target.value });
            }}
          />
          <span id={`${id}-seed-hint`} className="hint">
            Empty: a new seed, shown with the results
          </span>
        </div>
      </div>

      <fieldset className="questions">
        <legend>Probability questions</legend>
        <p id={`${id}-questions-hint`} className="hint">
          A condition on the model&apos;s names, such as <code>total &gt; 200</code>. The results
          give the share of samples where it holds.
        </p>
        {settings.questions.length > 0 && (
          <ol className="question-list">
            {settings.questions.map((question, index) => (
              // the list only grows at its end; a removal moves the later ones up
              <li key={index}>
                <label htmlFor={`${id}-q${index}`} className="visually-hidden">
                  Question {index + 1}
                </label>
                <input
                  id={`${id}-q${index}`}
                  ref={(element) => {
                    if (element) questions.current.set(index, element);
                    else questions.current.delete(index);
                  }}
                  type="text"
                  className="question"
                  spellCheck={false}
                  autoComplete="off"
                  placeholder="total > 200"
                  aria-describedby={`${id}-questions-hint`}
                  value={question}
                  onChange={(event) => {
                    const next = [...settings.questions];
                    next[index] = event.target.value;
                    set({ questions: next });
                  }}
                />
                <button
                  type="button"
                  className="secondary"
                  aria-label={`Remove question ${index + 1}`}
                  onClick={() => {
                    const next = settings.questions.filter((_, i) => i !== index);
                    set({ questions: next });
                    focusNext.current = next.length === 0 ? -1 : Math.min(index, next.length - 1);
                  }}
                >
                  Remove
                </button>
              </li>
            ))}
          </ol>
        )}
        <button
          ref={addButton}
          type="button"
          className="secondary"
          onClick={() => {
            set({ questions: [...settings.questions, ""] });
            focusNext.current = settings.questions.length;
          }}
        >
          Add a question
        </button>
      </fieldset>

      <div className="run-row">
        <button type="submit" disabled={blocked !== undefined} aria-describedby={`${id}-blocked`}>
          Run
        </button>
        <span id={`${id}-blocked`} className="hint">
          {blocked ?? ""}
        </span>
      </div>
    </form>
  );
}
