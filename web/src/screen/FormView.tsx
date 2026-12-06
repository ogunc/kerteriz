// The Form view of the Model tab: the model's name, inputs and outputs as fields.
//
// The YAML text stays the one stored form of the model. Opening the form converts the text
// to its dict form through the engine (model_to_document); each change makes a new document,
// which the engine writes back as text (model_from_document), together with its validation.

import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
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
import { latest } from "../latest";
import { NameField, ValueField } from "./FormFields";

/** What the engine says of the text a form change wrote: validate's answer for it. */
export type FormValidation =
  | { valid: true; kind: string; name: string; counts: Record<string, number> }
  | { valid: false; error: { type: string; message: string } };

export const COMMENT_QUESTION =
  "Editing in the form rewrites the model text: its comments are removed and its layout " +
  "changes. Continue?";

type Loaded =
  | { state: "loading" }
  | { state: "failed"; error: { type: string; message: string } }
  | { state: "ready"; doc: ModelDocument; comments: boolean };

const SECTION_NOTES: Record<string, string> = {
  data: "data sources",
  correlations: "correlations between inputs",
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
  onText,
  onShowText,
  confirm,
}: {
  engine: Engine | undefined;
  text: string;
  catalog: CatalogType[] | undefined;
  /** the text a form change wrote, with its validation */
  onText: (text: string, validation: FormValidation) => void;
  /** switches to the Text view */
  onShowText: () => void;
  confirm: (question: string) => boolean;
}) {
  const id = useId();
  const [loaded, setLoaded] = useState<Loaded>({ state: "loading" });
  // the text the form wrote last: a change to any other text is read again
  const written = useRef<string | undefined>(undefined);
  const reads = useRef(latest());
  const writes = useRef(latest());
  const focusAfter = useRef<string | undefined>(undefined);

  useEffect(() => {
    if (!engine || text === written.current) return;
    const isLatest = reads.current.start();
    writes.current.cancel();
    engine.execute("model_to_document", { content: text, base_dir: MODEL_FOLDER }).then(
      (answer) => {
        if (!isLatest()) return;
        setLoaded({
          state: "ready",
          doc: (answer.document ?? {}) as ModelDocument,
          comments: answer.has_comments === true,
        });
      },
      (error: unknown) => {
        if (isLatest()) setLoaded({ state: "failed", error: asError(error) });
      },
    );
  }, [engine, text]);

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

  const doc = loaded.doc;
  const ready = engine;

  /** Applies a change: asks first when it would remove the text's comments. */
  function change(next: ModelDocument) {
    if (loaded.state !== "ready") return;
    if (loaded.comments && !confirm(COMMENT_QUESTION)) return;
    setLoaded({ state: "ready", doc: next, comments: false });
    const isLatest = writes.current.start();
    ready.execute("model_from_document", { document: next, base_dir: MODEL_FOLDER }).then(
      (answer) => {
        if (!isLatest() || typeof answer.content !== "string") return;
        written.current = answer.content;
        onText(answer.content, answer.validation as FormValidation);
      },
      (error: unknown) => {
        if (isLatest()) setLoaded({ state: "failed", error: asError(error) });
      },
    );
  }

  const inputs = inputRows(doc);
  const outputs = outputRows(doc);
  const others = otherSections(doc);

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

  function setInputs(rows: InputRow[], base: ModelDocument = doc) {
    change(withInputs(base, rows));
  }

  function setOutputs(rows: OutputRow[], base: ModelDocument = doc) {
    change(withOutputs(base, rows));
  }

  function rowKeys(event: KeyboardEvent<HTMLElement>, move: (by: number) => void) {
    if (!event.altKey || (event.key !== "ArrowUp" && event.key !== "ArrowDown")) return;
    event.preventDefault();
    move(event.key === "ArrowUp" ? -1 : 1);
  }

  const allNames = [...inputs.map((r) => r.name), ...outputs.map((r) => r.name)];

  return (
    <div className="form-view" data-testid="form-view">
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
            onValue={(v) => {
              change(withKey(doc, "name", v));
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
              change(withKey(doc, "description", v));
            }}
          />
        </div>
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
                          onCommit={(to) => {
                            const base = rename(inputs, index, to, doc);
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
                          onKind={(to) => {
                            setInputs(
                              inputs.map((r, i) =>
                                i === index ? { ...r, value: changeKind(r.value, to, catalog) } : r,
                              ),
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
                            onValue={(v) => {
                              setInputs(
                                inputs.map((r, i) => (i === index ? { ...r, value: v } : r)),
                              );
                            }}
                          />
                        ) : (
                          <Parameters
                            id={rowId}
                            type={kind.type}
                            value={row.value as Record<string, unknown>}
                            onValue={(v) => {
                              setInputs(
                                inputs.map((r, i) => (i === index ? { ...r, value: v } : r)),
                              );
                            }}
                          />
                        )}
                      </>
                    )}
                  </div>
                  <RowActions
                    id={rowId}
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
                      focusAfter.current =
                        inputs.length > 1
                          ? `${id}-in${Math.min(index, inputs.length - 2)}-remove`
                          : `${id}-add-input`;
                      setInputs(inputs.filter((_, i) => i !== index));
                    }}
                  />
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
              return (
                <li
                  key={index}
                  className="form-row"
                  data-testid="output-row"
                  data-name={row.name}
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
                        aria-describedby={`${rowId}-names`}
                        value={row.formula}
                        onChange={(event) => {
                          const formula = event.target.value;
                          setOutputs(outputs.map((r, i) => (i === index ? { ...r, formula } : r)));
                        }}
                      />
                      <span id={`${rowId}-names`} className="hint">
                        Names: {names.length ? names.join(", ") : "none yet"}. Functions:{" "}
                        {FUNCTIONS.join(", ")}. Operators: + - * / ** %, comparisons, and, or, not.
                      </span>
                    </div>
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
  onKind,
}: {
  id: string;
  value: unknown;
  kind: ReturnType<typeof kindOf>;
  catalog: CatalogType[];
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
        aria-describedby={`${id}-about`}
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

function Parameters({
  id,
  type,
  value,
  onValue,
}: {
  id: string;
  type: CatalogType;
  value: Record<string, unknown>;
  onValue: (value: Record<string, unknown>) => void;
}) {
  function set(name: string, v: unknown) {
    const next: Record<string, unknown> = {};
    const order = ["type", ...type.parameters.map((p) => p.name), ...TRUNCATION];
    for (const key of order) {
      const current = key === name ? v : value[key];
      if (current !== undefined) next[key] = current;
    }
    onValue(next);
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
          describedBy={`${fieldId}-about`}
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
  what,
  index,
  count,
  onMove,
  onDuplicate,
  onRemove,
}: {
  id: string;
  what: string;
  index: number;
  count: number;
  onMove: (by: number) => void;
  onDuplicate: (() => void) | undefined;
  onRemove: () => void;
}) {
  return (
    <div className="row-actions">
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
