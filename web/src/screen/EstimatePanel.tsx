// The "From estimates" panel of an input row: a low, a middle and a high value with how sure
// the person is (percentiles), optional hard limits, and the distributions that match them as
// cards to choose from. It sits in the row, not over the page, and closes with Escape.

import { useEffect, useMemo, useRef, useState, type Ref } from "react";
import type { Engine } from "../engine/engine";
import type { CatalogType } from "../form/document";
import {
  cardsOf,
  cardsStatus,
  checkFields,
  estimator,
  MAX_ROWS,
  messageField,
  MIN_ROWS,
  notOfferedOf,
  startFields,
  valueLabel,
  type Card,
  type EstimateAnswer,
  type EstimateFields,
  type EstimateRequest,
  type EstimateState,
  type Estimator,
  type FieldKey,
} from "../form/estimates";
import { previewNumbers, previewText } from "../form/preview";
import { number } from "../format";
import { ids } from "./FormFields";

export function EstimatePanel({
  id,
  engine,
  catalog,
  inputName,
  onChoose,
  onClose,
}: {
  id: string;
  engine: Engine;
  catalog: CatalogType[];
  inputName: string;
  /** sets the input to the chosen distribution */
  onChoose: (distribution: Record<string, unknown>) => void;
  onClose: () => void;
}) {
  const [fields, setFields] = useState<EstimateFields>(startFields);
  const [answer, setAnswer] = useState<{ key: string; state: EstimateState }>();
  const asker = useRef<{ engine: Engine; estimator: Estimator }>(undefined);
  const first = useRef<HTMLInputElement>(null);
  const check = useMemo(() => checkFields(fields), [fields]);
  const key = check.state === "ready" ? JSON.stringify(check.request) : "";

  useEffect(() => {
    first.current?.focus();
  }, []);

  useEffect(() => {
    if (asker.current?.engine !== engine) {
      asker.current?.estimator.cancel();
      asker.current = {
        engine,
        estimator: estimator(
          (request) =>
            engine.execute("estimate_input", { ...request }) as unknown as Promise<EstimateAnswer>,
          (state, request) => {
            setAnswer({ key: JSON.stringify(request), state });
          },
        ),
      };
    }
    if (key !== "") asker.current.estimator.request(JSON.parse(key) as EstimateRequest);
    else asker.current.estimator.cancel();
  }, [engine, key]);

  useEffect(
    () => () => {
      asker.current?.estimator.cancel();
    },
    [],
  );

  const current = check.state === "ready" && answer?.key === key ? answer.state : undefined;
  const engineProblem =
    current?.state === "failed"
      ? { field: messageField(current.message), message: current.message }
      : undefined;
  const problems: Partial<Record<FieldKey, string>> =
    check.state === "invalid"
      ? check.problems
      : engineProblem?.field
        ? { [engineProblem.field]: engineProblem.message }
        : {};
  const problemId = (field: FieldKey) => `${id}-${field}-problem`;

  function setRow(index: number, part: "percentile" | "value", text: string) {
    setFields((f) => ({
      ...f,
      rows: f.rows.map((row, i) => (i === index ? { ...row, [part]: text } : row)),
    }));
  }

  function field(
    fieldKey: FieldKey,
    label: string,
    value: string,
    onText: (text: string) => void,
    options: { hint?: string; ref?: Ref<HTMLInputElement>; className?: string } = {},
  ) {
    const fieldId = `${id}-${fieldKey}`;
    const problem = problems[fieldKey];
    return (
      <div className={options.className ?? "field"}>
        <label htmlFor={fieldId}>{label}</label>
        <input
          ref={options.ref}
          id={fieldId}
          type="text"
          inputMode="decimal"
          spellCheck={false}
          autoComplete="off"
          value={value}
          aria-invalid={problem !== undefined || undefined}
          aria-describedby={ids(
            problem !== undefined && problemId(fieldKey),
            options.hint !== undefined && `${fieldId}-hint`,
          )}
          onChange={(event) => {
            onText(event.target.value);
          }}
        />
        {options.hint !== undefined && (
          <span id={`${fieldId}-hint`} className="hint">
            {options.hint}
          </span>
        )}
        {problem !== undefined && (
          <span id={problemId(fieldKey)} className="field-error" data-testid="estimate-problem">
            {problem}
          </span>
        )}
      </div>
    );
  }

  return (
    <section
      className="estimate-panel"
      id={id}
      aria-labelledby={`${id}-title`}
      data-testid="estimate-panel"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          event.stopPropagation();
          onClose();
        }
      }}
    >
      <div className="estimate-head">
        <h3 id={`${id}-title`}>{inputName} from estimates</h3>
        <button type="button" className="secondary" onClick={onClose}>
          Close
        </button>
      </div>
      <p className="hint" id={`${id}-about`}>
        Give what you know: a low, a middle and a high value, and how sure you are of each as a
        percentile. The distributions that match are listed below; choose one to use it. Escape
        closes this panel.
      </p>
      <ol className="estimate-rows" aria-label="Estimates">
        {fields.rows.map((row, index) => (
          <li key={index} className="estimate-row" data-testid="estimate-row">
            {field(
              `p${index}`,
              `Percentile ${index + 1}`,
              row.percentile,
              (text) => {
                setRow(index, "percentile", text);
              },
              { className: "field estimate-percentile" },
            )}
            {field(
              `v${index}`,
              valueLabel(row),
              row.value,
              (text) => {
                setRow(index, "value", text);
              },
              { className: "field estimate-value", ...(index === 0 ? { ref: first } : {}) },
            )}
            {fields.rows.length > MIN_ROWS && (
              <button
                type="button"
                className="secondary"
                aria-label={`Remove estimate ${index + 1}`}
                onClick={() => {
                  setFields((f) => ({ ...f, rows: f.rows.filter((_, i) => i !== index) }));
                }}
              >
                Remove
              </button>
            )}
          </li>
        ))}
      </ol>
      {fields.rows.length < MAX_ROWS && (
        <button
          type="button"
          className="secondary"
          onClick={() => {
            setFields((f) => {
              const last = Number(f.rows[f.rows.length - 1]?.percentile);
              const next = Number.isFinite(last) && last < 95 ? Math.min(99, last + 5) : "";
              return { ...f, rows: [...f.rows, { percentile: String(next), value: "" }] };
            });
          }}
        >
          Add an estimate
        </button>
      )}
      <div className="estimate-limits" role="group" aria-label="Hard limits">
        {field(
          "lower",
          "Cannot be below",
          fields.lower,
          (text) => {
            setFields((f) => ({ ...f, lower: text }));
          },
          { hint: "Optional, such as 0 for a cost." },
        )}
        {field(
          "upper",
          "Cannot be above",
          fields.upper,
          (text) => {
            setFields((f) => ({ ...f, upper: text }));
          },
          { hint: "Optional, such as 1 for a share." },
        )}
      </div>
      <Results
        id={id}
        check={check.state}
        state={current}
        engineProblem={engineProblem?.field ? undefined : engineProblem?.message}
        catalog={catalog}
        onChoose={onChoose}
      />
    </section>
  );
}

function Results({
  id,
  check,
  state,
  engineProblem,
  catalog,
  onChoose,
}: {
  id: string;
  check: "invalid" | "incomplete" | "ready";
  state: EstimateState | undefined;
  engineProblem: string | undefined;
  catalog: CatalogType[];
  onChoose: (distribution: Record<string, unknown>) => void;
}) {
  let status: string;
  let body = null;
  if (check === "incomplete") status = "Enter a value in each row to see the distributions.";
  else if (check === "invalid") status = "Fix the marked fields to see the distributions.";
  else if (state === undefined || state.state === "waiting") {
    status = "Finding the distributions that match…";
  } else if (state.state === "failed") {
    status = engineProblem ?? "The estimates cannot be used; see the marked field.";
  } else {
    const cards = cardsOf(state.answer, catalog);
    const others = notOfferedOf(state.answer, catalog);
    status = cardsStatus(cards);
    body = (
      <>
        {cards.length > 0 && (
          <ul className="estimate-cards" aria-label="Matching distributions">
            {cards.map((card) => (
              <li key={`${card.close ? "close" : "match"}-${card.family}`}>
                <EstimateCard id={`${id}-${card.family}`} card={card} onChoose={onChoose} />
              </li>
            ))}
          </ul>
        )}
        {others.length > 0 && (
          <details className="not-offered" data-testid="not-offered">
            <summary>Not offered ({others.length})</summary>
            <ul>
              {others.map((o) => (
                <li key={o.family} data-family={o.family}>
                  <strong>{o.name}</strong>: {o.reason}
                </li>
              ))}
            </ul>
          </details>
        )}
      </>
    );
  }
  return (
    <div
      className="estimate-results"
      data-state={state ? state.state : check === "ready" ? "waiting" : check}
    >
      <p role="status" data-testid="estimate-status" className="estimate-status">
        {status}
      </p>
      {body}
    </div>
  );
}

function EstimateCard({
  id,
  card,
  onChoose,
}: {
  id: string;
  card: Card;
  onChoose: (distribution: Record<string, unknown>) => void;
}) {
  const [mean] = previewNumbers(card.preview);
  return (
    <button
      type="button"
      className="estimate-card"
      data-testid="estimate-card"
      data-family={card.family}
      data-close={card.close}
      data-achieved={card.rows.map((r) => r.achieved).join(",")}
      data-mean={card.preview.mean ?? ""}
      aria-label={`Use ${card.name}${card.close ? " (close match)" : ""}: ${card.description}`}
      aria-describedby={`${id}-numbers`}
      onClick={() => {
        onChoose(card.distribution);
      }}
    >
      <span className="estimate-card-name">
        {card.name}
        {card.close && <span className="close-tag"> close match</span>}
      </span>
      <span className="hint">{card.description}</span>
      <span
        className="preview-chart"
        aria-hidden="true"
        dangerouslySetInnerHTML={{ __html: card.preview.svg }}
      />
      <span id={`${id}-numbers`} className="estimate-card-numbers">
        <span className="visually-hidden">{previewText(card.name, card.preview, false)} </span>
        <span aria-hidden="true">
          mean <strong>{mean?.[1]}</strong>
        </span>
        {card.rows.map((r) => (
          <span key={r.percentile} className="estimate-card-row">
            P{number(r.percentile)}: wanted {number(r.wanted)}, got{" "}
            <strong>{number(r.achieved)}</strong>
            {card.close && (
              <span className="estimate-card-off">
                {" "}
                (off by {number(Number(Math.abs(r.achieved - r.wanted).toPrecision(3)))})
              </span>
            )}
          </span>
        ))}
      </span>
    </button>
  );
}
