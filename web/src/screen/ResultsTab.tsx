// The Results tab: the run in progress with Stop, or the last run's results: the run line,
// the probabilities, the summary table and a chart of one variable drawn by the engine.

import { useEffect, useId, useRef, useState } from "react";
import type { CommandDocument, Engine } from "../engine/engine";
import { number } from "../format";
import { latest } from "../latest";
import { elapsed, type RunResult, type RunState } from "../run";

/** The folder each run is saved in, for its charts. */
export const RUN_FOLDER = "/home/pyodide/runs/latest";

interface SummaryRow {
  variable: string;
  [column: string]: unknown;
}

interface RunInfo {
  model?: string;
  n?: number;
  method?: string;
  seed?: number;
  inputs?: string[];
  outputs?: string[];
}

export function ResultsTab({
  state,
  engine,
  onStop,
  onUseSeed,
}: {
  state: RunState;
  /** the engine, while it is ready; charts need it */
  engine: Engine | undefined;
  onStop: () => void;
  /** puts a run's seed into the Seed field, to repeat the run */
  onUseSeed: (seed: number) => void;
}) {
  const id = useId();
  const panel = useRef<HTMLElement>(null);
  const phase = state.phase;

  // a run that ends moves the focus to what it shows, so keyboard and screen reader users
  // land on the results (and not on the Stop button that is gone)
  useEffect(() => {
    if (phase !== "idle" && phase !== "running") panel.current?.focus();
  }, [phase, state]);

  return (
    <section className="panel" aria-labelledby={`${id}-title`} ref={panel} tabIndex={-1}>
      <h1 id={`${id}-title`}>Results</h1>
      <div role="status" className="visually-hidden">
        {phase === "running" ? "Running the simulation." : ""}
        {phase === "done" ? "The simulation is done." : ""}
        {phase === "stopped" ? "The run was stopped." : ""}
      </div>
      {phase === "idle" && (
        <p className="muted">
          No results yet. Write or open a model in the Model tab and press Run.
        </p>
      )}
      {phase === "running" && <Running started={state.started} onStop={onStop} />}
      {phase === "stopped" && (
        <p>
          The run was stopped. Stopping ends the engine and loads it again, so nothing of that run
          is kept.
        </p>
      )}
      {phase === "failed" && (
        <div role="alert">
          <h2>The simulation failed</h2>
          <p className="error-text">
            {state.error.type}: {state.error.message}
          </p>
        </div>
      )}
      {phase === "done" && (
        <Result key={state.id} result={state.result} engine={engine} onUseSeed={onUseSeed} />
      )}
    </section>
  );
}

function Running({ started, onStop }: { started: number; onStop: () => void }) {
  const id = useId();
  const [now, setNow] = useState(() => performance.now());
  useEffect(() => {
    const timer = setInterval(() => {
      setNow(performance.now());
    }, 100);
    return () => {
      clearInterval(timer);
    };
  }, []);
  return (
    <div className="running">
      <span className="spinner" aria-hidden="true" />
      <p data-testid="running">
        Running the simulation… <span className="elapsed">{elapsed(started, now)}</span>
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

function Result({
  result,
  engine,
  onUseSeed,
}: {
  result: RunResult;
  engine: Engine | undefined;
  onUseSeed: (seed: number) => void;
}) {
  const { document } = result;
  const run = (document.run ?? {}) as RunInfo;
  const probabilities = Object.entries(
    (document.probabilities ?? {}) as Record<string, number | null>,
  );
  const rows = (document.summary as SummaryRow[] | undefined) ?? [];
  const variables = [...(run.outputs ?? []), ...(run.inputs ?? [])];
  return (
    <>
      <div className="run-head">
        <RunLine document={document} seconds={result.seconds} />
        {run.seed !== undefined && (
          <button
            type="button"
            className="secondary"
            onClick={() => {
              if (run.seed !== undefined) onUseSeed(run.seed);
            }}
          >
            Use seed {run.seed} again
          </button>
        )}
      </div>
      {probabilities.length > 0 && (
        <section aria-label="Probabilities" className="probabilities">
          <h2>Probabilities</h2>
          <ul>
            {probabilities.map(([question, p]) => (
              <li key={question} data-testid="probability" data-question={question}>
                P(<code>{question}</code>) ={" "}
                <strong title={String(p)} data-value={String(p)}>
                  {number(p)}
                </strong>
              </li>
            ))}
          </ul>
        </section>
      )}
      <SummaryTable rows={rows} />
      {variables.length > 0 && <ChartView engine={engine} variables={variables} rows={rows} />}
      {document.warnings.length > 0 && (
        <ul className="warnings" aria-label="Warnings">
          {document.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
    </>
  );
}

function RunLine({ document, seconds }: { document: CommandDocument; seconds: number }) {
  const run = (document.run ?? {}) as RunInfo;
  return (
    <p className="run-line" data-testid="run-line">
      <strong>{run.model}</strong>: {run.n} samples, method {run.method}, seed {run.seed}{" "}
      <span className="muted">({seconds.toFixed(2)} s)</span>
    </p>
  );
}

const PERCENTILE = /^p\d+(\.\d+)?$/;

function SummaryTable({ rows }: { rows: SummaryRow[] }) {
  const first = rows[0];
  if (!first) return null;
  // the columns a person reads first, as the command line shows them
  const columns = [
    "mean",
    "std",
    "min",
    ...Object.keys(first).filter((c) => PERCENTILE.test(c)),
    "max",
  ].filter((c) => c in first);
  return (
    <div className="table-wrap" role="region" aria-label="Summary table" tabIndex={0}>
      <table className="summary">
        <caption>Summary of the inputs and outputs</caption>
        <thead>
          <tr>
            <th scope="col">variable</th>
            {columns.map((column) => (
              <th scope="col" key={column}>
                {column}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.variable}>
              <th scope="row">{row.variable}</th>
              {columns.map((column) => (
                <td key={column} data-column={column} title={String(row[column])}>
                  {number(row[column])}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

const CHART_KINDS = [
  { value: "histogram", label: "Histogram" },
  { value: "cumulative", label: "Cumulative curve" },
] as const;

type ChartKind = (typeof CHART_KINDS)[number]["value"];

type Drawn =
  | { state: "drawing" }
  | { state: "drawn"; svg: string; kind: ChartKind; variable: string }
  | { state: "failed"; message: string };

function ChartView({
  engine,
  variables,
  rows,
}: {
  engine: Engine | undefined;
  variables: string[];
  rows: SummaryRow[];
}) {
  const id = useId();
  const [variable, setVariable] = useState(variables[0] ?? "");
  const [kind, setKind] = useState<ChartKind>("histogram");
  const [drawn, setDrawn] = useState<Drawn>({ state: "drawing" });
  const requests = useRef(latest());

  useEffect(() => {
    if (!engine || variable === "") return;
    const isLatest = requests.current.start();
    engine.execute("chart", { source: RUN_FOLDER, kind, name: variable }).then(
      (chart) => {
        if (!isLatest()) return;
        if (typeof chart.svg === "string") {
          setDrawn({ state: "drawn", svg: chart.svg, kind, variable });
        } else setDrawn({ state: "failed", message: "the engine returned no chart" });
      },
      (error: unknown) => {
        if (!isLatest()) return;
        const message = error instanceof Error ? error.message : String(error);
        setDrawn({ state: "failed", message });
      },
    );
    return () => {
      setDrawn({ state: "drawing" });
    };
  }, [engine, kind, variable]);

  const row = rows.find((r) => r.variable === variable);
  const label = kind === "histogram" ? "Histogram" : "Cumulative curve";
  const text = row
    ? `${label} of ${variable}: mean ${number(row.mean)}, 5th percentile ${number(row.p5)}, ` +
      `median ${number(row.p50)}, 95th percentile ${number(row.p95)}, ` +
      `from ${number(row.min)} to ${number(row.max)}.`
    : `${label} of ${variable}.`;

  return (
    <section className="chart-area" aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>Chart</h2>
      <div className="controls">
        <div className="field">
          <label htmlFor={`${id}-variable`}>Variable</label>
          <select
            id={`${id}-variable`}
            value={variable}
            onChange={(event) => {
              setVariable(event.target.value);
            }}
          >
            {variables.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>
        <fieldset className="field chart-kind">
          <legend>Chart</legend>
          <div className="inline">
            {CHART_KINDS.map((option) => (
              <label key={option.value} className="choice">
                <input
                  type="radio"
                  name={`${id}-kind`}
                  value={option.value}
                  checked={kind === option.value}
                  onChange={() => {
                    setKind(option.value);
                  }}
                />
                {option.label}
              </label>
            ))}
          </div>
        </fieldset>
      </div>
      <figure
        className="chart"
        aria-labelledby={`${id}-caption`}
        aria-busy={drawn.state === "drawing"}
      >
        {drawn.state === "drawn" && (
          // the engine's own SVG; the caption below is its text alternative
          <div
            className="chart-svg"
            data-testid="chart"
            data-kind={drawn.kind}
            data-variable={drawn.variable}
            aria-hidden="true"
            dangerouslySetInnerHTML={{ __html: drawn.svg }}
          />
        )}
        {drawn.state === "drawing" && <p className="muted">Drawing the chart…</p>}
        {drawn.state === "failed" && (
          <p className="error-text" role="alert">
            The chart failed: {drawn.message}
          </p>
        )}
        <figcaption id={`${id}-caption`}>{text}</figcaption>
      </figure>
    </section>
  );
}
