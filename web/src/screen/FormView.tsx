// The Form view of the Model tab: the model's name, inputs and outputs as fields.
//
// The YAML text stays the one stored form of the model. Opening the form converts the text
// to its dict form through the engine (model_to_document); each change makes a new document,
// which the engine writes back as text (model_from_document), together with its validation.

import { useEffect, useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { EngineError, type Engine } from "../engine/engine";
import { MODEL_FOLDER } from "../engine/protocol";
import {
  boundsText,
  changeKind,
  fieldText,
  FUNCTIONS,
  freshName,
  formulasUsing,
  inputRows,
  isName,
  kindOf,
  otherSections,
  outputRows,
  parseList,
  parseNumber,
  renameInFormulas,
  TRUNCATION,
  usableNames,
  withInputs,
  withKey,
  withOutputs,
  type CatalogParameter,
  type CatalogType,
  type InputRow,
  type ModelDocument,
  type OutputRow,
} from "../form/document";
import { takenNames, withFittedInput, type FittedInput } from "../form/fitted";
import { canRedo, canUndo, record, redo, startHistory, undo, type History } from "../form/history";
import { targetsOf, type Section, type Target } from "../form/messages";
import { changeQueue, type Queue } from "../form/queue";
import { latest } from "../latest";
import type { Validation, ValidationAnswer } from "../validation";
import { ids, NameField, ValueField } from "./FormFields";
import { DistributionPreview, usePreview } from "./Preview";
import { CorrelationsForm } from "./CorrelationsForm";
import { EstimatePanel } from "./EstimatePanel";
import {
  dropQuestion,
  isCorrelationMessage,
  readCorrelations,
  removePairs,
  renameInPairs,
} from "../form/correlations";

export const COMMENT_QUESTION =
  "Editing in the form rewrites the model text: its comments are removed and its layout " +
  "changes. Continue?";

type Loaded =
  | { state: "loading" }
  | { state: "failed"; error: { type: string; message: string } }
  | { state: "ready"; history: History<ModelDocument>; comments: boolean };

const SECTION_NOTES: Record<string, string> = {
  data: "data sources",
  correlations: "correlations between inputs, in a form the Form view does not edit",
  decisions: "decision variables",
  optimize: "the optimization",
};

function asError(error: unknown): { type: string; message: string } {
  if (error instanceof EngineError) return { type: error.type, message: error.message };
  return { type: "Error", message: error instanceof Error ? error.message : String(error) };
}

export function FormView({
  engine,
  text,
  catalog,
  validation,
  onText,
  onShowText,
  confirm,
  pending,
  onPendingDone,
}: {
  engine: Engine | undefined;
  text: string;
  catalog: CatalogType[] | undefined;
  /** the validation of the text now, whose messages are shown at their rows too */
  validation: Validation;
  /** the text a form change wrote, with its validation */
  onText: (text: string, validation: ValidationAnswer) => void;
  /** switches to the Text view */
  onShowText: () => void;
  confirm: (question: string) => boolean;
  /** an input fitted in the Data tab, to add as one change once the form has the model */
  pending?: { id: number; input: FittedInput } | undefined;
  /** called once `pending` was added, or was not (refused or cancelled) */
  onPendingDone?: (id: number) => void;
}) {
  const id = useId();
  const [loaded, setLoaded] = useState<Loaded>({ state: "loading" });
  // the text the form last read from the engine
  const readFor = useRef<string | undefined>(undefined);
  // what happened to the last input fitted in the Data tab
  const [notice, setNotice] = useState<{ kind: "status" | "alert"; text: string }>();
  // for tests and assistive tools: how many changes were made, and whether the text and its
  // validation are those of the newest one (data-changes and data-in-step on the form root)
  const [step, setStep] = useState({ changes: 0, inStep: true });
  // the text the form wrote last: a change to any other text is read again
  const written = useRef<string | undefined>(undefined);
  const reads = useRef(latest());
  const focusAfter = useRef<string | undefined>(undefined);
  // the input whose "From estimates" panel is open
  const [estimating, setEstimating] = useState<string>();
  const textOut = useRef(onText);
  useEffect(() => {
    textOut.current = onText;
  }, [onText]);

  // form changes go to the engine in order; only the answer to the newest one is used. One
  // queue per engine, made at the first change.
  const writes = useRef<{ engine: Engine; queue: Queue<ModelDocument> }>(undefined);

  function queueFor(current: Engine): Queue<ModelDocument> {
    if (writes.current?.engine !== current) {
      writes.current?.queue.cancel();
      const queue = changeQueue(
        (document: ModelDocument) =>
          current.execute("model_from_document", { document, base_dir: MODEL_FOLDER }),
        (answer) => {
          if (typeof answer.content !== "string") return;
          written.current = answer.content;
          textOut.current(answer.content, answer.validation as ValidationAnswer);
        },
        (error) => {
          setLoaded({ state: "failed", error: asError(error) });
        },
        (inStep) => {
          setStep((s) => ({ changes: inStep ? s.changes : s.changes + 1, inStep }));
        },
      );
      writes.current = { engine: current, queue };
    }
    return writes.current.queue;
  }

  // what the read below needs of the newest render, without reading again when it changes
  const now = useRef({ loaded, pending, confirm, onPendingDone, queueFor });
  useEffect(() => {
    now.current = { loaded, pending, confirm, onPendingDone, queueFor };
  });
  // the input fitted in the Data tab that is still to be added
  const [appliedId, setAppliedId] = useState<number>();
  const pendingId = pending && pending.id !== appliedId ? pending.id : undefined;

  useEffect(() => {
    if (!engine) return;
    // the text is new to the form: read it; a pending input alone reads it too, and keeps the
    // form's history when the text is the one the form has
    const fresh = text !== written.current && text !== readFor.current;
    if (!fresh && pendingId === undefined) return;
    const isLatest = reads.current.start();
    if (fresh) writes.current?.queue.cancel();
    engine.execute("model_to_document", { content: text, base_dir: MODEL_FOLDER }).then(
      (answer) => {
        if (!isLatest()) return;
        readFor.current = text;
        const before = now.current.loaded;
        const kept = !fresh && before.state === "ready";
        const history = kept
          ? before.history
          : startHistory((answer.document ?? {}) as ModelDocument);
        const comments = kept ? before.comments : answer.has_comments === true;
        const waiting = now.current.pending;
        if (waiting === undefined || waiting.id !== pendingId) {
          setLoaded({ state: "ready", history, comments });
          return;
        }
        // the fitted input, added as one change
        setAppliedId(waiting.id);
        now.current.onPendingDone?.(waiting.id);
        const { input } = waiting;
        const doc = history.present;
        if (takenNames(doc).includes(input.name)) {
          setLoaded({ state: "ready", history, comments });
          setNotice({
            kind: "alert",
            text: `The input was not added: the model already has ${input.name}.`,
          });
          return;
        }
        if (comments && !now.current.confirm(COMMENT_QUESTION)) {
          setLoaded({ state: "ready", history, comments });
          setNotice({ kind: "status", text: `The input ${input.name} was not added.` });
          return;
        }
        const next = withFittedInput(doc, input);
        focusAfter.current = `${id}-in${inputRows(doc).length}-name`;
        setLoaded({ state: "ready", history: record(history, next), comments: false });
        now.current.queueFor(engine).submit(next);
        setNotice({
          kind: "status",
          text:
            `Added the input ${input.name}: ${input.family} fitted to ${input.column} of ` +
            `${input.file.name}, ` +
            (input.mode === "fixed" ? "with its parameters fixed." : "linked to the file."),
        });
      },
      (error: unknown) => {
        if (isLatest()) setLoaded({ state: "failed", error: asError(error) });
      },
    );
  }, [engine, text, pendingId, id]);

  useEffect(() => {
    if (focusAfter.current === undefined) return;
    const wanted = focusAfter.current;
    focusAfter.current = undefined;
    const target = document.getElementById(wanted);
    // a move to the first or last place disables that move button: take the other one
    if (target instanceof HTMLButtonElement && target.disabled) {
      const other = wanted.endsWith("-up")
        ? wanted.replace(/-up$/, "-down")
        : wanted.replace(/-down$/, "-up");
      document.getElementById(other)?.focus();
    } else {
      target?.focus();
    }
  });

  if (!engine || !catalog) {
    return (
      <p className="muted" role="status">
        The form needs the engine, which is loading.
      </p>
    );
  }
  if (loaded.state === "loading") {
    return (
      <p className="muted" role="status">
        Reading the model…
      </p>
    );
  }
  if (loaded.state === "failed") {
    return (
      <div className="form-failed" role="alert">
        <p>The form cannot show this text: it is not a model the form can read.</p>
        <p className="error-text">
          {loaded.error.type}: {loaded.error.message}
        </p>
        <button type="button" onClick={onShowText}>
          Back to the Text view
        </button>
      </div>
    );
  }

  const history = loaded.history;
  const doc = history.present;
  const current = engine;

  /** Applies a change: asks first when it would remove the text's comments. Changes with the
   * same `key` (one field's keystrokes) make one undo step. Returns whether it was made. */
  function change(next: ModelDocument, key?: string): boolean {
    if (loaded.state !== "ready") return false;
    if (loaded.comments && !confirm(COMMENT_QUESTION)) return false;
    setLoaded({ state: "ready", history: record(history, next, key), comments: false });
    queueFor(current).submit(next);
    return true;
  }

  function travel(to: History<ModelDocument>) {
    if (to === history) return;
    setLoaded({ state: "ready", history: to, comments: false });
    queueFor(current).submit(to.present);
  }

  // the rows and fields the validation message is about
  const targets: Target[] =
    validation.state === "invalid"
      ? targetsOf(
          validation.message,
          Object.fromEntries(inputRows(doc).map((r) => [r.name, r.value])),
        )
      : [];
  const message = validation.state === "invalid" ? validation.message : "";
  function rowError(section: Section, name: string) {
    const fields = new Set(
      targets.filter((t) => t.section === section && t.name === name).map((t) => t.field),
    );
    return fields.size ? fields : undefined;
  }

  const inputs = inputRows(doc);
  const outputs = outputRows(doc);
  const correlations = readCorrelations(doc);
  // a correlations section the form cannot read stays in the Text view
  const others = Object.keys(doc).filter(
    (key) =>
      otherSections(doc).includes(key) || (key === "correlations" && correlations === undefined),
  );
  const correlationMessage = isCorrelationMessage(message) ? message : undefined;

  function rename(rows: { name: string }[], index: number, to: string, base: ModelDocument) {
    const from = rows[index]?.name ?? "";
    const users = formulasUsing(base, from).filter((name) => name !== from);
    if (users.length === 0) return base;
    const question =
      `Also rename ${from} to ${to} in the formula${users.length === 1 ? "" : "s"} of ` +
      `${users.join(", ")}?`;
    return confirm(question) ? renameInFormulas(base, from, to) : base;
  }

  function nameProblem(rows: { name: string }[], index: number) {
    return (name: string) => {
      if (name === "") return "A name is required.";
      if (!isName(name)) {
        return "Use letters, digits and _ only, not starting with a digit.";
      }
      if (rows.some((row, i) => i !== index && row.name === name)) {
        return `${name} is already used.`;
      }
      return undefined;
    };
  }

  function moved<R>(rows: R[], index: number, by: number): R[] | undefined {
    const to = index + by;
    if (to < 0 || to >= rows.length) return undefined;
    const next = [...rows];
    const [row] = next.splice(index, 1);
    next.splice(to, 0, row as R);
    return next;
  }

  function setInputs(rows: InputRow[], base: ModelDocument = doc, key?: string): boolean {
    return change(withInputs(base, rows), key);
  }

  function setOutputs(rows: OutputRow[], base: ModelDocument = doc, key?: string) {
    change(withOutputs(base, rows), key);
  }

  function rowKeys(event: KeyboardEvent<HTMLElement>, move: (by: number) => void) {
    if (!event.altKey || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
    event.preventDefault();
    move(event.key === "ArrowUp" ? -1 : 1);
  }

  const allNames = [...inputs.map((r) => r.name), ...outputs.map((r) => r.name)];

  return (
    <div
      className="form-view"
      data-testid="form-view"
      data-changes={step.changes}
      data-in-step={step.inStep}
      onKeyDown={(event) => {
        if (!(event.ctrlKey || event.metaKey) || event.altKey) return;
        const key = event.key.toLowerCase();
        if (key === "z" && !event.shiftKey) {
          event.preventDefault();
          travel(undo(history));
        } else if ((key === "z" && event.shiftKey) || key === "y") {
          event.preventDefault();
          travel(redo(history));
        }
      }}
    >
      <div role="status" className="announcement" data-testid="form-status">
        {notice?.kind === "status" ? notice.text : ""}
      </div>
      <div role="alert" className="announcement error-text" data-testid="form-alert">
        {notice?.kind === "alert" ? notice.text : ""}
      </div>
      <div className="form-tools" role="group" aria-label="Form history">
        <button
          type="button"
          className="secondary"
          disabled={!canUndo(history)}
          aria-keyshortcuts="Control+Z"
          onClick={() => {
            travel(undo(history));
          }}
        >
          Undo
        </button>
        <button
          type="button"
          className="secondary"
          disabled={!canRedo(history)}
          aria-keyshortcuts="Control+Y Control+Shift+Z"
          onClick={() => {
            travel(redo(history));
          }}
        >
          Redo
        </button>
      </div>
      <fieldset className="form-section">
        <legend>Model</legend>
        <div className="form-grid">
          <ValueField
            id={`${id}-name`}
            label="Name"
            required
            inputMode="text"
            value={typeof doc.name === "string" ? doc.name : (doc.name ?? undefined)}
            parse={(t) => (t.trim() === "" ? undefined : t)}
            invalid={rowError("model", "") !== undefined}
            describedBy={rowError("model", "") && `${id}-model-error`}
            onValue={(v) => {
              change(withKey(doc, "name", v), `${id}-name`);
            }}
          />
          <ValueField
            id={`${id}-description`}
            className="field wide"
            label="Description"
            inputMode="text"
            value={doc.description ?? undefined}
            parse={(t) => (t.trim() === "" ? undefined : t)}
            onValue={(v) => {
              change(withKey(doc, "description", v), `${id}-description`);
            }}
          />
        </div>
        {rowError("model", "") && (
          <p id={`${id}-model-error`} className="row-error" data-testid="row-error">
            {message}
          </p>
        )}
      </fieldset>

      <fieldset className="form-section">
        <legend>Inputs</legend>
        <p className="hint" id={`${id}-inputs-hint`}>
          A fixed number, or an uncertain value drawn from a distribution. Alt+Up and Alt+Down move
          a row.
        </p>
        {inputs.length > 0 && (
          <ol className="form-rows">
            {inputs.map((row, index) => {
              const rowId = `${id}-in${index}`;
              const kind = kindOf(row.value, catalog);
              const errors = rowError("input", row.name);
              const errorId = errors && `${rowId}-error`;
              const flagged = (field: string) => errors?.has(field) === true;
              const move = (by: number) => {
                const next = moved(inputs, index, by);
                if (!next) return;
                focusAfter.current = `${id}-in${index + by}-${by < 0 ? "up" : "down"}`;
                setInputs(next);
              };
              return (
                <li
                  key={index}
                  className="form-row"
                  data-testid="input-row"
                  data-name={row.name}
                  data-invalid={errors ? "true" : undefined}
                  onKeyDown={(event) => {
                    rowKeys(event, move);
                  }}
                >
                  <div role="group" aria-label={`Input ${row.name}`} className="form-row-fields">
                    {kind.kind === "other" ? (
                      <ReadOnlyInput id={rowId} row={row} reason={kind.reason} />
                    ) : (
                      <>
                        <NameField
                          id={`${rowId}-name`}
                          label="Name"
                          value={row.name}
                          check={nameProblem(inputs, index)}
                          invalid={flagged("name")}
                          describedBy={flagged("name") ? errorId : undefined}
                          onCommit={(to) => {
                            const base = renameInPairs(
                              rename(inputs, index, to, doc),
                              row.name,
                              to,
                            );
                            setInputs(
                              inputs.map((r, i) => (i === index ? { ...r, name: to } : r)),
                              base,
                            );
                          }}
                        />
                        <KindField
                          id={`${rowId}-kind`}
                          value={row.value}
                          kind={kind}
                          catalog={catalog}
                          errorId={flagged("kind") ? errorId : undefined}
                          onKind={(to) => {
                            let base = doc;
                            if (to === "constant") {
                              const question = dropQuestion(
                                doc,
                                row.name,
                                `Make ${row.name} a fixed number`,
                              );
                              if (question !== undefined && !confirm(question)) return;
                              base = removePairs(doc, row.name);
                            }
                            setInputs(
                              inputs.map((r, i) =>
                                i === index ? { ...r, value: changeKind(r.value, to, catalog) } : r,
                              ),
                              base,
                            );
                          }}
                        />
                        {kind.kind === "constant" ? (
                          <ValueField
                            id={`${rowId}-value`}
                            label="Value"
                            required
                            value={row.value}
                            parse={(t) => parseNumber(t) ?? ""}
                            invalid={flagged("value")}
                            describedBy={flagged("value") ? errorId : undefined}
                            onValue={(v) => {
                              setInputs(
                                inputs.map((r, i) => (i === index ? { ...r, value: v } : r)),
                                doc,
                                `${rowId}-value`,
                              );
                            }}
                          />
                        ) : (
                          <DistributionFields
                            engine={current}
                            id={rowId}
                            type={kind.type}
                            value={row.value as Record<string, unknown>}
                            errors={errors}
                            errorId={errorId}
                            onValue={(v, field) => {
                              setInputs(
                                inputs.map((r, i) => (i === index ? { ...r, value: v } : r)),
                                doc,
                                `${rowId}-${field}`,
                              );
                            }}
                          />
                        )}
                      </>
                    )}
                    {errors && (
                      <p id={errorId} className="row-error" data-testid="row-error">
                        {message}
                      </p>
                    )}
                  </div>
                  <RowActions
                    id={rowId}
                    first={
                      kind.kind === "other" ? undefined : (
                        <button
                          id={`${rowId}-estimate`}
                          type="button"
                          className="secondary"
                          aria-label={`From estimates for input ${row.name}`}
                          aria-expanded={estimating === row.name}
                          aria-controls={estimating === row.name ? `${rowId}-estimates` : undefined}
                          onClick={() => {
                            setEstimating(estimating === row.name ? undefined : row.name);
                          }}
                        >
                          From estimates
                        </button>
                      )
                    }
                    what={`input ${row.name}`}
                    index={index}
                    count={inputs.length}
                    onMove={move}
                    onDuplicate={
                      kind.kind === "other"
                        ? undefined
                        : () => {
                            const copy = {
                              name: freshName(`${row.name}_copy`, allNames),
                              value: structuredClone(row.value),
                            };
                            const next = [...inputs];
                            next.splice(index + 1, 0, copy);
                            focusAfter.current = `${id}-in${index + 1}-name`;
                            setInputs(next);
                          }
                    }
                    onRemove={() => {
                      const question = dropQuestion(doc, row.name, `Remove input ${row.name}`);
                      if (question !== undefined && !confirm(question)) return;
                      focusAfter.current =
                        inputs.length > 1
                          ? `${id}-in${Math.min(index, inputs.length - 2)}-remove`
                          : `${id}-add-input`;
                      setInputs(
                        inputs.filter((_, i) => i !== index),
                        removePairs(doc, row.name),
                      );
                    }}
                  />
                  {estimating === row.name && kind.kind !== "other" && (
                    <EstimatePanel
                      id={`${rowId}-estimates`}
                      engine={current}
                      catalog={catalog}
                      inputName={row.name}
                      onChoose={(distribution) => {
                        // one change, so one undo step; the panel stays open if it is cancelled
                        const made = setInputs(
                          inputs.map((r, i) => (i === index ? { ...r, value: distribution } : r)),
                        );
                        if (!made) return;
                        focusAfter.current = `${rowId}-estimate`;
                        setEstimating(undefined);
                      }}
                      onClose={() => {
                        focusAfter.current = `${rowId}-estimate`;
                        setEstimating(undefined);
                      }}
                    />
                  )}
                </li>
              );
            })}
          </ol>
        )}
        <button
          id={`${id}-add-input`}
          type="button"
          className="secondary"
          onClick={() => {
            const type = catalog.find((t) => t.type === "pert") ?? catalog[0];
            const value = type ? { ...type.example } : 0;
            focusAfter.current = `${id}-in${inputs.length}-name`;
            setInputs([...inputs, { name: freshName("input", allNames), value }]);
          }}
        >
          Add an input
        </button>
      </fieldset>

      {correlations && (
        <CorrelationsForm
          id={`${id}-corr`}
          doc={doc}
          correlations={correlations}
          message={correlationMessage}
          onChange={change}
        />
      )}

      <fieldset className="form-section">
        <legend>Outputs</legend>
        <p className="hint">
          A formula over the inputs and the other outputs, computed for every sample.
        </p>
        {outputs.length > 0 && (
          <ol className="form-rows">
            {outputs.map((row, index) => {
              const rowId = `${id}-out${index}`;
              const move = (by: number) => {
                const next = moved(outputs, index, by);
                if (!next) return;
                focusAfter.current = `${id}-out${index + by}-${by < 0 ? "up" : "down"}`;
                setOutputs(next);
              };
              const names = usableNames(doc, row.name);
              const errors = rowError("output", row.name);
              const errorId = errors && `${rowId}-error`;
              return (
                <li
                  key={index}
                  className="form-row"
                  data-testid="output-row"
                  data-name={row.name}
                  data-invalid={errors ? "true" : undefined}
                  onKeyDown={(event) => {
                    rowKeys(event, move);
                  }}
                >
                  <div role="group" aria-label={`Output ${row.name}`} className="form-row-fields">
                    <NameField
                      id={`${rowId}-name`}
                      label="Name"
                      value={row.name}
                      check={nameProblem(outputs, index)}
                      invalid={errors?.has("name") === true}
                      describedBy={errors?.has("name") ? errorId : undefined}
                      onCommit={(to) => {
                        const base = rename(outputs, index, to, doc);
                        const rows = outputRows(base).map((r, i) =>
                          i === index ? { ...r, name: to } : r,
                        );
                        setOutputs(rows, base);
                      }}
                    />
                    <div className="field formula">
                      <label htmlFor={`${rowId}-formula`}>
                        Formula
                        <span className="required" aria-hidden="true">
                          {" "}
                          *
                        </span>
                      </label>
                      <input
                        id={`${rowId}-formula`}
                        type="text"
                        className="formula-input"
                        spellCheck={false}
                        autoComplete="off"
                        required
                        aria-required
                        aria-invalid={errors?.has("formula") || undefined}
                        aria-describedby={ids(errors?.has("formula") && errorId, `${rowId}-names`)}
                        value={row.formula}
                        onChange={(event) => {
                          const formula = event.target.value;
                          setOutputs(
                            outputs.map((r, i) => (i === index ? { ...r, formula } : r)),
                            doc,
                            `${rowId}-formula`,
                          );
                        }}
                      />
                      <span id={`${rowId}-names`} className="hint">
                        Names: {names.length ? names.join(", ") : "none yet"}. Functions:{" "}
                        {FUNCTIONS.join(", ")}. Operators: + - * / ** %, comparisons, and, or, not.
                      </span>
                    </div>
                    {errors && (
                      <p id={errorId} className="row-error" data-testid="row-error">
                        {message}
                      </p>
                    )}
                  </div>
                  <RowActions
                    id={rowId}
                    what={`output ${row.name}`}
                    index={index}
                    count={outputs.length}
                    onMove={move}
                    onDuplicate={() => {
                      const next = [...outputs];
                      next.splice(index + 1, 0, {
                        name: freshName(`${row.name}_copy`, allNames),
                        formula: row.formula,
                      });
                      focusAfter.current = `${id}-out${index + 1}-name`;
                      setOutputs(next);
                    }}
                    onRemove={() => {
                      focusAfter.current =
                        outputs.length > 1
                          ? `${id}-out${Math.min(index, outputs.length - 2)}-remove`
                          : `${id}-add-output`;
                      setOutputs(outputs.filter((_, i) => i !== index));
                    }}
                  />
                </li>
              );
            })}
          </ol>
        )}
        <button
          id={`${id}-add-output`}
          type="button"
          className="secondary"
          onClick={() => {
            focusAfter.current = `${id}-out${outputs.length}-name`;
            setOutputs([...outputs, { name: freshName("output", allNames), formula: "" }]);
          }}
        >
          Add an output
        </button>
      </fieldset>

      {others.length > 0 && (
        <section className="form-section other-sections" aria-labelledby={`${id}-others`}>
          <h2 id={`${id}-others`}>Edited in the Text view</h2>
          <p className="hint">
            The form keeps these sections as they are. Switch to the Text view to change them.
          </p>
          <ul>
            {others.map((key) => (
              <li key={key} data-testid="other-section">
                <code>{key}</code>
                {SECTION_NOTES[key] ? `: ${SECTION_NOTES[key]}` : ""}
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}

function KindField({
  id,
  value,
  kind,
  catalog,
  errorId,
  onKind,
}: {
  id: string;
  value: unknown;
  kind: ReturnType<typeof kindOf>;
  catalog: CatalogType[];
  errorId?: string | undefined;
  onKind: (to: string) => void;
}) {
  const current =
    kind.kind === "distribution"
      ? kind.type.type
      : typeof value === "number"
        ? "constant"
        : "constant";
  const described =
    kind.kind === "distribution" ? kind.type.description : "The same value in every sample.";
  return (
    <div className="field kind-field">
      <label htmlFor={id}>Kind</label>
      <select
        id={id}
        value={current}
        aria-invalid={errorId !== undefined || undefined}
        aria-describedby={ids(errorId, `${id}-about`)}
        onChange={(event) => {
          onKind(event.target.value);
        }}
      >
        <option value="constant">Fixed number</option>
        {catalog.map((type) => (
          <option key={type.type} value={type.type}>
            {type.name}: {type.description}
          </option>
        ))}
      </select>
      <span id={`${id}-about`} className="hint">
        {described}
      </span>
    </div>
  );
}

type ParameterProps = {
  id: string;
  type: CatalogType;
  value: Record<string, unknown>;
  /** the fields the row's error message names */
  errors?: Set<string> | undefined;
  errorId?: string | undefined;
  onValue: (value: Record<string, unknown>, field: string) => void;
};

/** A distribution's parameters with the live preview of its shape next to them. */
function DistributionFields(props: ParameterProps & { engine: Engine }) {
  const { engine, ...rest } = props;
  const preview = usePreview(engine, rest.type, rest.value);
  const previewId = `${rest.id}-preview`;
  return (
    <div className="distribution">
      <Parameters
        {...rest}
        problemField={preview.problem?.field}
        problemId={preview.problem ? `${previewId}-problem` : undefined}
      />
      <DistributionPreview id={previewId} type={rest.type} preview={preview} />
    </div>
  );
}

function Parameters({
  id,
  type,
  value,
  errors,
  errorId,
  onValue,
  problemField,
  problemId,
}: ParameterProps & {
  /** the field the preview's reason is about, described by `problemId` */
  problemField?: string | undefined;
  problemId?: string | undefined;
}) {
  function set(name: string, v: unknown) {
    const next: Record<string, unknown> = {};
    const order = ["type", ...type.parameters.map((p) => p.name), ...TRUNCATION];
    for (const key of order) {
      const current = key === name ? v : value[key];
      if (current !== undefined) next[key] = current;
    }
    onValue(next, name);
  }

  function field(p: CatalogParameter, truncation = false) {
    const fieldId = `${id}-p-${p.name}`;
    const bounds = boundsText(p);
    const placeholder =
      p.default !== undefined ? `default ${fieldText(p.default)}` : p.required ? undefined : "none";
    return (
      <div key={p.name} className="param">
        <ValueField
          id={fieldId}
          label={truncation ? `${p.name} (truncate)` : p.name}
          required={p.required}
          value={value[p.name]}
          placeholder={placeholder}
          inputMode={p.kind === "list" ? "text" : "decimal"}
          parse={p.kind === "list" ? parseList : parseNumber}
          invalid={errors?.has(p.name) === true}
          describedBy={ids(
            errors?.has(p.name) && errorId,
            problemField === p.name && problemId,
            `${fieldId}-about`,
          )}
          onValue={(v) => {
            set(p.name, v);
          }}
        />
        <span id={`${fieldId}-about`} className="hint">
          {p.description}
          {bounds ? ` (${bounds})` : ""}
          {p.kind === "list" ? " Separate values with commas." : ""}
        </span>
      </div>
    );
  }

  return (
    <div className="params" role="group" aria-label={`${type.name} parameters`}>
      {type.parameters.map((p) => field(p))}
      {type.truncation &&
        TRUNCATION.map((name) =>
          field(
            {
              name,
              kind: "number",
              required: false,
              description:
                name === "lower"
                  ? "Optional: no sample falls below this value."
                  : "Optional: no sample rises above this value.",
            },
            true,
          ),
        )}
      {type.rules.length > 0 && <p className="hint rules">Rules: {type.rules.join("; ")}.</p>}
    </div>
  );
}

function ReadOnlyInput({ id, row, reason }: { id: string; row: InputRow; reason: string }) {
  const value = row.value;
  const summary =
    typeof value === "object" && value !== null
      ? Object.entries(value)
          .map(([k, v]) => `${k}: ${Array.isArray(v) ? `[${v.join(", ")}]` : String(v)}`)
          .join(", ")
      : String(value);
  return (
    <div className="read-only" id={`${id}-name`} tabIndex={-1}>
      <p>
        <strong>{row.name}</strong> <code>{summary}</code>
      </p>
      <p className="hint">Edited in the Text view: {reason}.</p>
    </div>
  );
}

function RowActions({
  id,
  first,
  what,
  index,
  count,
  onMove,
  onDuplicate,
  onRemove,
}: {
  id: string;
  /** an action before the others, such as "From estimates" */
  first?: ReactNode;
  what: string;
  index: number;
  count: number;
  onMove: (by: number) => void;
  onDuplicate: (() => void) | undefined;
  onRemove: () => void;
}) {
  return (
    <div className="row-actions">
      {first}
      <button
        id={`${id}-up`}
        type="button"
        className="secondary"
        aria-label={`Move ${what} up`}
        disabled={index === 0}
        onClick={() => {
          onMove(-1);
        }}
      >
        ↑
      </button>
      <button
        id={`${id}-down`}
        type="button"
        className="secondary"
        aria-label={`Move ${what} down`}
        disabled={index === count - 1}
        onClick={() => {
          onMove(1);
        }}
      >
        ↓
      </button>
      {onDuplicate && (
        <button
          id={`${id}-duplicate`}
          type="button"
          className="secondary"
          aria-label={`Duplicate ${what}`}
          onClick={onDuplicate}
        >
          Duplicate
        </button>
      )}
      <button
        id={`${id}-remove`}
        type="button"
        className="secondary"
        aria-label={`Remove ${what}`}
        onClick={onRemove}
      >
        Remove
      </button>
    </div>
  );
}
