// The Correlations section of the Form view: rank correlations between uncertain inputs, as a
// grid whose upper half is edited and whose lower half mirrors it, or, with many inputs, as a
// list of pairs; with the sampling method and the adjust option.

import { fieldText, parseNumber, type ModelDocument } from "../form/document";
import {
  DEFAULT_DF,
  GRID_LIMIT,
  METHODS,
  pairsInMessage,
  pairValue,
  setPair,
  uncertainNames,
  withCorrelations,
  type Correlations,
  type Pair,
} from "../form/correlations";
import { ids, ValueField } from "./FormFields";

/** A cell's text as a pair value: empty or 0 removes the pair. */
function parseCell(text: string): number | string | undefined {
  const value = parseNumber(text);
  return value === 0 ? undefined : value;
}

export function CorrelationsForm({
  id,
  doc,
  correlations,
  message,
  onChange,
}: {
  id: string;
  doc: ModelDocument;
  correlations: Correlations;
  /** the validation message when it is about this section */
  message: string | undefined;
  /** a new document; changes with the same `key` make one undo step */
  onChange: (next: ModelDocument, key?: string) => void;
}) {
  const names = uncertainNames(doc);
  const c = correlations;
  const errorId = `${id}-error`;
  const flagged = message ? pairsInMessage(message, c.pairs) : [];
  const isFlagged = (a: string, b: string) =>
    flagged.some(([x, y]) => (x === a && y === b) || (x === b && y === a));
  const outside = c.pairs.some((p) => !names.includes(p.a) || !names.includes(p.b));
  const asList = names.length > GRID_LIMIT || outside;
  const hasPairs = c.pairs.some((p) => p.value !== 0);
  const method = METHODS.find((m) => m.value === c.method) ?? METHODS[0];

  function write(next: Correlations, key?: string) {
    onChange(withCorrelations(doc, next), key);
  }

  function cell(a: string, b: string, value: number | string | undefined, key: string) {
    write({ ...c, pairs: setPair(c.pairs, a, b, value) }, key);
  }

  const settingsHint = hasPairs ? undefined : `${id}-settings-hint`;

  return (
    <fieldset
      className="form-section correlations"
      data-testid="correlations"
      aria-describedby={ids(`${id}-hint`, message && errorId)}
    >
      <legend>Correlations</legend>
      <p className="hint" id={`${id}-hint`}>
        Rank correlations (Spearman) from -1 to 1 between uncertain inputs: how strongly they move
        together. Empty means 0. Fixed numbers cannot be correlated.
      </p>
      {names.length < 2 && !outside ? (
        <p className="muted">Correlations need at least two uncertain inputs.</p>
      ) : asList ? (
        <PairList
          id={id}
          names={names}
          correlations={c}
          isFlagged={isFlagged}
          errorId={errorId}
          write={write}
        />
      ) : (
        <div
          className="table-wrap correlation-grid"
          role="region"
          aria-label="Correlation grid"
          tabIndex={-1}
        >
          <table data-testid="correlation-grid">
            <caption className="visually-hidden">
              Rank correlations between the uncertain inputs. Edit the cells above the diagonal; the
              cells below mirror them.
            </caption>
            <thead>
              <tr>
                <td />
                {names.map((name) => (
                  <th key={name} scope="col">
                    {name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {names.map((a, i) => (
                <tr key={a}>
                  <th scope="row">{a}</th>
                  {names.map((b, j) => {
                    const value = pairValue(c.pairs, a, b);
                    if (i === j) {
                      return (
                        <td key={b} className="diagonal" aria-label={`${a} with itself: 1`}>
                          1
                        </td>
                      );
                    }
                    if (j < i) {
                      return (
                        <td key={b} className="mirror" data-testid="mirror-cell">
                          {value === 0 ? "" : fieldText(value)}
                        </td>
                      );
                    }
                    const cellId = `${id}-c${i}-${j}`;
                    const bad = isFlagged(a, b);
                    return (
                      <td key={b}>
                        <ValueField
                          id={cellId}
                          className="cell"
                          label={<span className="visually-hidden">{`${a} and ${b}`}</span>}
                          value={value === 0 ? undefined : value}
                          placeholder="0"
                          parse={parseCell}
                          invalid={bad}
                          describedBy={bad ? errorId : undefined}
                          onValue={(v) => {
                            cell(a, b, v as number | string | undefined, cellId);
                          }}
                        />
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="correlation-settings">
        <div className="field">
          <label htmlFor={`${id}-method`}>Method</label>
          <select
            id={`${id}-method`}
            value={method.value}
            disabled={!hasPairs}
            aria-describedby={ids(`${id}-method-about`, settingsHint)}
            onChange={(event) => {
              const next = event.target.value;
              write({
                ...c,
                method: next,
                df: next === "t_copula" ? (c.df ?? DEFAULT_DF) : undefined,
              });
            }}
          >
            {METHODS.map((m) => (
              <option key={m.value} value={m.value}>
                {m.label}
              </option>
            ))}
          </select>
          <span id={`${id}-method-about`} className="hint">
            {method.description}
          </span>
        </div>
        {c.method === "t_copula" && (
          <ValueField
            id={`${id}-df`}
            label="Degrees of freedom"
            required
            value={c.df}
            parse={parseNumber}
            invalid={message !== undefined && /\bdf\b|degrees of freedom/.test(message)}
            describedBy={message && /\bdf\b|degrees of freedom/.test(message) ? errorId : undefined}
            onValue={(v) => {
              write({ ...c, df: v }, `${id}-df`);
            }}
          />
        )}
        <div className="field adjust">
          <label>
            <input
              type="checkbox"
              checked={c.adjust}
              disabled={!hasPairs}
              aria-describedby={ids(`${id}-adjust-about`, settingsHint)}
              onChange={(event) => {
                write({ ...c, adjust: event.target.checked });
              }}
            />{" "}
            Adjust
          </label>
          <span id={`${id}-adjust-about`} className="hint">
            When the values contradict each other, run with the nearest valid matrix instead of
            stopping with an error. The run records both matrices.
          </span>
        </div>
        {!hasPairs && (
          <p id={settingsHint} className="hint">
            Set a correlation first; the model has no correlations section until then.
          </p>
        )}
      </div>
      {message && (
        <p id={errorId} className="row-error" data-testid="correlation-error">
          {message}
          {!c.adjust && /not positive semidefinite|invalid correlation matrix/.test(message)
            ? `${/[.!?]$/.test(message) ? "" : "."} Turn on Adjust above to run with the nearest valid matrix.`
            : ""}
        </p>
      )}
    </fieldset>
  );
}

function PairList({
  id,
  names,
  correlations: c,
  isFlagged,
  errorId,
  write,
}: {
  id: string;
  names: string[];
  correlations: Correlations;
  isFlagged: (a: string, b: string) => boolean;
  errorId: string;
  write: (next: Correlations, key?: string) => void;
}) {
  function setAt(index: number, pair: Pair | undefined, key?: string) {
    const pairs =
      pair === undefined
        ? c.pairs.filter((_, i) => i !== index)
        : c.pairs.map((p, i) => (i === index ? pair : p));
    write({ ...c, pairs }, key);
  }

  function choices(current: string) {
    const all = names.includes(current) ? names : [current, ...names];
    return all.map((name) => (
      <option key={name} value={name}>
        {name}
      </option>
    ));
  }

  // a new pair: the first two inputs not yet paired
  function freePair(): [string, string] | undefined {
    for (let i = 0; i < names.length; i++) {
      for (let j = i + 1; j < names.length; j++) {
        const a = names[i] ?? "";
        const b = names[j] ?? "";
        if (pairValue(c.pairs, a, b) === 0) return [a, b];
      }
    }
    return undefined;
  }
  const free = freePair();

  return (
    <div className="pair-list">
      {c.pairs.length > 0 && (
        <ol className="form-rows" data-testid="pair-list">
          {c.pairs.map((pair, index) => {
            const rowId = `${id}-p${index}`;
            const bad = isFlagged(pair.a, pair.b);
            return (
              <li key={index} className="pair-row" data-testid="pair-row">
                <div role="group" aria-label={`Pair ${index + 1}`} className="form-row-fields">
                  {(["a", "b"] as const).map((side, s) => (
                    <div className="field" key={side}>
                      <label htmlFor={`${rowId}-${side}`}>{s === 0 ? "Input" : "With"}</label>
                      <select
                        id={`${rowId}-${side}`}
                        value={pair[side]}
                        aria-invalid={bad || undefined}
                        aria-describedby={bad ? errorId : undefined}
                        onChange={(event) => {
                          setAt(index, { ...pair, [side]: event.target.value });
                        }}
                      >
                        {choices(pair[side])}
                      </select>
                    </div>
                  ))}
                  <ValueField
                    id={`${rowId}-value`}
                    label="Value"
                    required
                    value={pair.value}
                    parse={(t) => parseNumber(t) ?? ""}
                    invalid={bad}
                    describedBy={bad ? errorId : undefined}
                    onValue={(v) => {
                      setAt(index, { ...pair, value: v as number | string }, `${rowId}-value`);
                    }}
                  />
                  <button
                    type="button"
                    className="secondary"
                    aria-label={`Remove pair ${pair.a} and ${pair.b}`}
                    onClick={() => {
                      setAt(index, undefined);
                    }}
                  >
                    Remove
                  </button>
                </div>
              </li>
            );
          })}
        </ol>
      )}
      <button
        type="button"
        className="secondary"
        disabled={free === undefined}
        onClick={() => {
          if (free) write({ ...c, pairs: [...c.pairs, { a: free[0], b: free[1], value: 0.5 }] });
        }}
      >
        Add a pair
      </button>
    </div>
  );
}
