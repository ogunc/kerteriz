// Fitting the chosen column of a data file: Fit runs the engine's fit command in the worker
// and lists the ranked candidates, the best marked, with the chart of the chosen one over the
// data. "Use as input" adds the chosen candidate to the model, fixed or linked to the file.

import { useId, useState } from "react";
import {
  asFitted,
  criterionName,
  criterionValue,
  fitLine,
  parametersText,
  sampleText,
  whyNoFit,
  whyNotLinked,
  type Fitted,
} from "../data/fit";
import type { ColumnInfo, Inspection } from "../data/inspect";
import type { Engine } from "../engine/engine";
import { MODEL_FOLDER } from "../engine/protocol";
import type { ModelDocument } from "../form/document";
import {
  nameProblem,
  suggestedName,
  takenNames,
  type FitFile,
  type FitMode,
  type FittedInput,
} from "../form/fitted";
import { number } from "../format";
import { ChartFigure } from "./ResultSections";
import { Busy } from "./Busy";
import { useEngineCall } from "./useEngineCall";

export function FitPanel({
  engine,
  path,
  file,
  inspection,
  column,
  text,
  onStop,
  onUse,
}: {
  engine: Engine;
  /** the path the engine reads the file at */
  path: string;
  file: FitFile;
  inspection: Inspection;
  column: ColumnInfo;
  /** the model text now, for the names an input cannot take */
  text: string | undefined;
  onStop: () => void;
  onUse: (input: FittedInput) => void;
}) {
  const id = useId();
  const reason = whyNoFit(inspection, column);
  const [asked, setAsked] = useState(false);
  const call = useEngineCall(
    engine,
    "fit",
    asked && !reason ? { data: path, column: column.name, charts: true } : undefined,
  );
  return (
    <section className="fit-panel" aria-labelledby={`${id}-title`} data-testid="fit-panel">
      <h4 id={`${id}-title`}>Fit a distribution</h4>
      {reason ? (
        <p className="muted not-applicable" data-testid="fit-reason">
          {reason}
        </p>
      ) : !asked ? (
        <>
          <p className="hint">
            Fits the candidate distributions to the values of {column.name} and ranks them.
          </p>
          <button
            type="button"
            data-testid="fit"
            onClick={() => {
              setAsked(true);
            }}
          >
            Fit
          </button>
        </>
      ) : call.state === "loading" ? (
        <Busy what={`Fitting distributions to ${column.name}`} onStop={onStop} />
      ) : call.state === "failed" ? (
        <p className="error-text" role="alert" data-testid="fit-error">
          The engine could not fit {column.name}: {call.message}
        </p>
      ) : (
        <Candidates
          key={column.name}
          fitted={asFitted(call.document)}
          engine={engine}
          file={file}
          column={column}
          text={text}
          onUse={onUse}
        />
      )}
    </section>
  );
}

function Candidates({
  fitted,
  engine,
  file,
  column,
  text,
  onUse,
}: {
  fitted: Fitted;
  engine: Engine;
  file: FitFile;
  column: ColumnInfo;
  text: string | undefined;
  onUse: (input: FittedInput) => void;
}) {
  const id = useId();
  const [chosen, setChosen] = useState(fitted.best);
  const [using, setUsing] = useState(false);
  const candidate = fitted.candidates.find((c) => c.family === chosen);
  const sample = sampleText(fitted);
  const svg = candidate ? fitted.charts[candidate.family] : undefined;
  return (
    <>
      <p data-testid="fit-line">{fitLine(fitted)}</p>
      {sample && (
        <p className="hint fit-sample" data-testid="fit-sample">
          {sample}
        </p>
      )}
      <fieldset className="candidates">
        <legend>Candidates, best first</legend>
        <div className="table-wrap" role="region" aria-label="Fitted candidates" tabIndex={0}>
          <table className="summary candidates-table" data-testid="candidates">
            <caption>
              Each fitted family with its parameters and its {criterionName(fitted.criterion)}; the
              goodness of fit p value is optimistic, as the parameters come from the same values
            </caption>
            <thead>
              <tr>
                <th scope="col">choose</th>
                <th scope="col">family</th>
                <th scope="col">parameters</th>
                <th scope="col">{criterionName(fitted.criterion)}</th>
                <th scope="col">p value</th>
              </tr>
            </thead>
            <tbody>
              {fitted.candidates.map((c) => {
                const best = c.family === fitted.best;
                return (
                  <tr
                    key={c.family}
                    data-testid="candidate"
                    data-family={c.family}
                    data-best={best}
                    data-chosen={c.family === chosen}
                  >
                    <td>
                      <input
                        type="radio"
                        name={`${id}-candidate`}
                        id={`${id}-${c.family}`}
                        checked={c.family === chosen}
                        onChange={() => {
                          setChosen(c.family);
                        }}
                      />
                    </td>
                    <th scope="row">
                      <label htmlFor={`${id}-${c.family}`}>{c.family}</label>
                      {best && (
                        <span className="close-tag best-tag" data-testid="best">
                          best
                        </span>
                      )}
                    </th>
                    <td data-testid="candidate-parameters">{parametersText(c.parameters)}</td>
                    <td data-testid="candidate-criterion">{number(criterionValue(fitted, c))}</td>
                    <td>
                      {number(c.p_value)}{" "}
                      <span className="muted">({c.test === "chi2" ? "chi square" : "KS"})</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </fieldset>
      {fitted.skipped.length > 0 && (
        <details className="not-offered" data-testid="fit-skipped">
          <summary>Not fitted ({fitted.skipped.length})</summary>
          <ul>
            {fitted.skipped.map((s) => (
              <li key={s.family}>
                <strong>{s.family}</strong>: {s.reason}
              </li>
            ))}
          </ul>
        </details>
      )}
      {candidate && svg !== undefined && (
        <ChartFigure
          call={{ state: "ready", document: { command: "fit", warnings: [], svg } }}
          testId="fit-chart"
          dataset={{ "data-family": candidate.family }}
          caption={
            `Histogram of ${fitted.column} as a density, with the density of the fitted ` +
            `${candidate.family} drawn over it. The closer the line follows the bars, the better ` +
            "the fit."
          }
          alternative={`${candidate.family}: ${parametersText(candidate.parameters)}.`}
        />
      )}
      {candidate &&
        (using ? (
          <UseAsInput
            engine={engine}
            text={text}
            column={column}
            family={candidate.family}
            onCancel={() => {
              setUsing(false);
            }}
            onUse={(name, mode) => {
              setUsing(false);
              onUse({
                name,
                mode,
                family: candidate.family,
                parameters: candidate.parameters,
                column: column.name,
                file,
              });
            }}
          />
        ) : (
          <button
            type="button"
            data-testid="use-as-input"
            onClick={() => {
              setUsing(true);
            }}
          >
            Use as input
          </button>
        ))}
    </>
  );
}

function UseAsInput({
  engine,
  text,
  column,
  family,
  onCancel,
  onUse,
}: {
  engine: Engine;
  text: string | undefined;
  column: ColumnInfo;
  family: string;
  onCancel: () => void;
  onUse: (name: string, mode: FitMode) => void;
}) {
  const id = useId();
  const read = useEngineCall(
    engine,
    "model_to_document",
    text === undefined ? undefined : { content: text, base_dir: MODEL_FOLDER },
  );
  const taken =
    read.state === "ready" ? takenNames((read.document.document ?? {}) as ModelDocument) : [];
  const [name, setName] = useState<string>();
  const shown = name ?? (read.state === "ready" ? suggestedName(column.name, taken) : "");
  const linkReason = whyNotLinked(column);
  const [mode, setMode] = useState<FitMode>("fixed");
  const [tried, setTried] = useState(false);
  const problem = read.state === "ready" ? nameProblem(shown, taken) : undefined;
  return (
    <form
      className="use-as-input"
      data-testid="use-form"
      aria-labelledby={`${id}-title`}
      onSubmit={(event) => {
        event.preventDefault();
        setTried(true);
        if (read.state !== "ready" || problem !== undefined) return;
        onUse(shown, linkReason ? "fixed" : mode);
      }}
    >
      <h4 id={`${id}-title`}>Use {family} as an input of the model</h4>
      {read.state === "loading" && <p className="muted">Reading the model…</p>}
      {read.state === "failed" && (
        <p className="error-text" role="alert" data-testid="use-model-error">
          The model text cannot be read, so no input can be added to it: {read.message}. Fix it in
          the Model tab first.
        </p>
      )}
      <div className="field">
        <label htmlFor={`${id}-name`}>Input name</label>
        <input
          id={`${id}-name`}
          type="text"
          data-testid="use-name"
          value={shown}
          spellCheck={false}
          autoComplete="off"
          aria-invalid={(tried && problem !== undefined) || undefined}
          aria-describedby={tried && problem ? `${id}-problem` : undefined}
          onChange={(event) => {
            setName(event.target.value);
            setTried(false);
          }}
        />
        {tried && problem && (
          <p id={`${id}-problem`} className="row-error" role="alert" data-testid="use-problem">
            {problem}
          </p>
        )}
      </div>
      <fieldset className="use-mode">
        <legend>How the input keeps the fit</legend>
        <label>
          <input
            type="radio"
            name={`${id}-mode`}
            value="fixed"
            data-testid="use-fixed"
            checked={mode === "fixed" || linkReason !== undefined}
            onChange={() => {
              setMode("fixed");
            }}
          />
          Fixed: the {family} distribution with these fitted parameters, written into the model.
        </label>
        <label>
          <input
            type="radio"
            name={`${id}-mode`}
            value="linked"
            data-testid="use-linked"
            disabled={linkReason !== undefined}
            aria-describedby={linkReason ? `${id}-link` : undefined}
            checked={mode === "linked" && linkReason === undefined}
            onChange={() => {
              setMode("linked");
            }}
          />
          Linked: the input stays tied to this file and column, and {family} is fitted to it again
          each time the model runs. The file must be attached in the visit the model runs.
        </label>
        {linkReason && (
          <p id={`${id}-link`} className="hint" data-testid="use-link-reason">
            {linkReason}
          </p>
        )}
      </fieldset>
      <div className="actions">
        <button type="submit" data-testid="use-add" disabled={read.state !== "ready"}>
          Add to the model
        </button>
        <button type="button" className="secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </form>
  );
}
