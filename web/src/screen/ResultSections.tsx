// The sections of the Results tab. Each is a headed region with a button that opens it; an
// open section loads what it shows from the folder of the last run (RUN_FOLDER), without
// simulating again. A section that does not apply to the run says why.

import { useId, useState, type ReactNode } from "react";
import type { Engine } from "../engine/engine";
import { number } from "../format";
import {
  parseTarget,
  parseTolerance,
  percent,
  percentileColumns,
  settledText,
  summaryColumns,
  targetText,
  whyNot,
  type RunShape,
  type SectionKey,
  type Settled,
} from "../results";
import { together, useEngineCall, type Call } from "./useEngineCall";

/** The folder each run is saved in; the sections read it. */
export const RUN_FOLDER = "/home/pyodide/runs/latest";

export interface SummaryRow {
  variable: string;
  [column: string]: unknown;
}

type Records = Record<string, unknown>[];

export function Section({
  sectionKey,
  title,
  open,
  onToggle,
  run,
  children,
}: {
  sectionKey: SectionKey;
  title: string;
  open: boolean;
  onToggle: () => void;
  run: RunShape;
  children: ReactNode;
}) {
  const id = useId();
  const reason = whyNot(sectionKey, run);
  return (
    <section
      className="result-section"
      aria-labelledby={`${id}-title`}
      data-section={sectionKey}
      data-open={open}
    >
      <h2 id={`${id}-title`} className="section-title">
        <button
          type="button"
          className="section-toggle"
          aria-expanded={open}
          aria-controls={`${id}-body`}
          onClick={onToggle}
        >
          <span className="section-marker" aria-hidden="true">
            {open ? "▾" : "▸"}
          </span>
          {title}
        </button>
      </h2>
      <div id={`${id}-body`} className="section-body" hidden={!open}>
        {open && (reason ? <p className="muted not-applicable">{reason}</p> : children)}
      </div>
    </section>
  );
}

/** Marks what a section has loaded, for the end to end test and screen readers. */
function Loaded({
  state,
  children,
}: {
  state: "loading" | "ready" | "failed";
  children: ReactNode;
}) {
  return (
    <div className="section-content" data-state={state} aria-busy={state === "loading"}>
      {children}
    </div>
  );
}

function Failed({ call }: { call: Call }) {
  if (call.state !== "failed") return null;
  return (
    <p className="error-text" role="alert">
      The engine could not answer: {call.message}
    </p>
  );
}

/** The engine's chart with a caption that says what it shows and how to read it. */
export function ChartFigure({
  call,
  testId,
  caption,
  alternative,
  table,
  tools,
  dataset = {},
}: {
  call: Call;
  testId: string;
  /** data attributes of the chart, for the end to end test */
  dataset?: Record<`data-${string}`, string>;
  /** what the chart shows and how to read it, in general terms */
  caption: string;
  /** the text alternative, read by screen readers in place of the chart */
  alternative?: string;
  /** the numbers drawn, next to the chart */
  table?: ReactNode;
  /** buttons for the chart, such as its download */
  tools?: (svg: string) => ReactNode;
}) {
  const id = useId();
  const svg =
    call.state === "ready" && typeof call.document.svg === "string" ? call.document.svg : "";
  return (
    <figure
      className="chart"
      aria-labelledby={`${id}-caption`}
      aria-busy={call.state === "loading"}
    >
      {call.state === "loading" && <p className="muted">Drawing the chart…</p>}
      <Failed call={call} />
      {svg !== "" && (
        <>
          {tools && <div className="chart-tools">{tools(svg)}</div>}
          <div
            className="chart-svg"
            data-testid={testId}
            {...dataset}
            aria-hidden="true"
            dangerouslySetInnerHTML={{ __html: svg }}
          />
        </>
      )}
      <figcaption id={`${id}-caption`}>
        {caption}
        {alternative && <span className="visually-hidden"> {alternative}</span>}
      </figcaption>
      {svg !== "" && table}
    </figure>
  );
}

export type ChartTools = (svg: string, what: string) => ReactNode;

// -- Summary ------------------------------------------------------------------------------------

export function SummarySection({ rows }: { rows: SummaryRow[] }) {
  const id = useId();
  const first = rows[0];
  const all = percentileColumns(first);
  const [shown, setShown] = useState<string[]>(all);
  const columns = summaryColumns(first, shown);
  if (!first) return null;
  return (
    <Loaded state="ready">
      <fieldset className="field percentile-picker">
        <legend>Percentiles shown</legend>
        <div className="inline">
          {all.map((column) => (
            <label key={column} className="choice">
              <input
                type="checkbox"
                name={`${id}-percentile`}
                value={column}
                checked={shown.includes(column)}
                onChange={(event) => {
                  const on = event.target.checked;
                  setShown((s) => (on ? [...s, column] : s.filter((c) => c !== column)));
                }}
              />
              {column.toUpperCase()}
            </label>
          ))}
        </div>
      </fieldset>
      <div className="table-wrap" role="region" aria-label="Summary table" tabIndex={0}>
        <table className="summary" data-testid="summary-table">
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
    </Loaded>
  );
}

// -- Distribution -------------------------------------------------------------------------------

const DISTRIBUTION_KINDS = [
  { value: "histogram", label: "Histogram" },
  { value: "cumulative", label: "Cumulative curve" },
] as const;

type DistributionKind = (typeof DISTRIBUTION_KINDS)[number]["value"];

interface TargetAnswer {
  value: number;
  below: number;
  above: number;
}

export function DistributionSection({
  engine,
  variables,
  rows,
  tools,
  folder = RUN_FOLDER,
  targetHint = "Draws a line at the value and gives the probability on each side.",
}: {
  engine: Engine | undefined;
  variables: string[];
  rows: SummaryRow[];
  tools: ChartTools;
  /** the folder of the run the chart reads */
  folder?: string;
  /** the hint under the target field */
  targetHint?: string;
}) {
  const id = useId();
  const [variable, setVariable] = useState(variables[0] ?? "");
  const [kind, setKind] = useState<DistributionKind>("histogram");
  const [targetText_, setTargetText] = useState("");
  const target = parseTarget(targetText_);
  const args: Record<string, unknown> = { source: folder, kind, name: variable };
  if (target.state === "ready") args.target = target.value;
  const call = useEngineCall(engine, "chart", variable === "" ? undefined : args);
  const answer =
    call.state === "ready" ? (call.document.target as TargetAnswer | undefined) : undefined;

  const row = rows.find((r) => r.variable === variable);
  const label = kind === "histogram" ? "Histogram" : "Cumulative curve";
  const alternative = row
    ? `${label} of ${variable}: mean ${number(row.mean)}, 5th percentile ${number(row.p5)}, ` +
      `median ${number(row.p50)}, 95th percentile ${number(row.p95)}, ` +
      `from ${number(row.min)} to ${number(row.max)}.`
    : `${label} of ${variable}.`;
  const caption =
    kind === "histogram"
      ? "The height of each bar is the share of samples in its range of values; the dashed " +
        "lines mark percentiles."
      : "The curve gives, for each value, the share of samples at or below it; the points " +
        "mark percentiles.";

  return (
    <Loaded state={call.state}>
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
            {DISTRIBUTION_KINDS.map((option) => (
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
        <div className="field">
          <label htmlFor={`${id}-target`}>Target value (optional)</label>
          <input
            id={`${id}-target`}
            className="number"
            inputMode="decimal"
            value={targetText_}
            aria-invalid={target.state === "invalid"}
            aria-describedby={`${id}-target-note`}
            onChange={(event) => {
              setTargetText(event.target.value);
            }}
          />
          <span
            id={`${id}-target-note`}
            className={target.state === "invalid" ? "error-text" : "hint"}
          >
            {target.state === "invalid" ? target.problem : targetHint}
          </span>
        </div>
      </div>
      <p
        className="target-probability"
        data-testid="target-probability"
        aria-live="polite"
        data-below={answer?.below ?? ""}
        data-above={answer?.above ?? ""}
      >
        {answer ? targetText(variable, answer.value, answer.below, answer.above) : ""}
      </p>
      <ChartFigure
        call={call}
        testId="chart"
        caption={
          caption + (target.state === "ready" ? " The solid line marks the target value." : "")
        }
        alternative={alternative}
        dataset={
          call.state === "ready"
            ? { "data-kind": String(call.document.kind), "data-variable": variable }
            : {}
        }
        tools={(svg) => tools(svg, `${kind}-${variable}`)}
      />
    </Loaded>
  );
}

// -- Drivers ------------------------------------------------------------------------------------

interface DriverRow {
  input: string;
  spearman: number | null;
  srrc: number | null;
  contribution: number | null;
  note: string | null;
}

interface TornadoRow {
  input: string;
  low_value: number;
  high_value: number;
  base: number;
  swing: number;
  note: string | null;
}

const DRIVER_VIEWS = [
  { value: "samples", label: "From the samples" },
  { value: "one_at_a_time", label: "One at a time" },
] as const;

type DriverView = (typeof DRIVER_VIEWS)[number]["value"];

export const SOBOL_NOTE =
  "Variance based (Sobol) indices are not offered here: they need an extra package, SALib, " +
  "that the browser engine does not load. The command line offers them: " +
  "kerteriz sensitivity --kind sobol.";

export function DriversSection({
  engine,
  outputs,
  tools,
}: {
  engine: Engine | undefined;
  outputs: string[];
  tools: ChartTools;
}) {
  const id = useId();
  const [output, setOutput] = useState(outputs[0] ?? "");
  const [view, setView] = useState<DriverView>("samples");
  const samples = view === "samples";
  const ranking = useEngineCall(
    engine,
    "sensitivity",
    samples ? { file: RUN_FOLDER, output } : undefined,
  );
  const tornado = useEngineCall(engine, "chart", {
    source: RUN_FOLDER,
    kind: "tornado",
    name: output,
    ...(samples ? {} : { one_at_a_time: true }),
  });
  const spider = useEngineCall(
    engine,
    "chart",
    samples ? undefined : { source: RUN_FOLDER, kind: "spider", name: output },
  );
  const state = samples ? together(ranking, tornado) : together(tornado, spider);

  return (
    <Loaded state={state}>
      <div className="controls">
        <div className="field">
          <label htmlFor={`${id}-output`}>Output</label>
          <select
            id={`${id}-output`}
            value={output}
            onChange={(event) => {
              setOutput(event.target.value);
            }}
          >
            {outputs.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>
        <fieldset className="field">
          <legend>View</legend>
          <div className="inline">
            {DRIVER_VIEWS.map((option) => (
              <label key={option.value} className="choice">
                <input
                  type="radio"
                  name={`${id}-view`}
                  value={option.value}
                  checked={view === option.value}
                  onChange={() => {
                    setView(option.value);
                  }}
                />
                {option.label}
              </label>
            ))}
          </div>
        </fieldset>
      </div>
      {samples && <RankingTable call={ranking} output={output} />}
      <ChartFigure
        call={tornado}
        testId="tornado"
        caption={
          samples
            ? `Each bar shows the mean of ${output} over the samples where the input is in its ` +
              "lowest tenth (one end) and in its highest tenth (other end); the longest bars, " +
              "at the top, belong to the inputs whose range moves the output most."
            : `Each bar shows ${output} with one input moved alone to its 10th and its 90th ` +
              "percentile while the others stay at their medians. Unlike the view from the " +
              "samples, it leaves out how the inputs vary together, so the order can differ."
        }
        alternative={`Tornado of ${output}; its numbers are in the table below.`}
        table={<TornadoTable call={tornado} output={output} view={view} />}
        tools={(svg) => tools(svg, `tornado-${view}-${output}`)}
      />
      {!samples && (
        <ChartFigure
          call={spider}
          testId="spider"
          caption={
            `Each line follows ${output} as one input alone moves through its percentiles ` +
            "(5th to 95th) with the others at their medians; a steeper line means a stronger " +
            "effect."
          }
          alternative={`Spider chart of ${output}; its numbers are in the table below.`}
          table={<SpiderTable call={spider} output={output} />}
          tools={(svg) => tools(svg, `spider-${output}`)}
        />
      )}
      <p className="muted small" data-testid="sobol-note">
        {SOBOL_NOTE}
      </p>
    </Loaded>
  );
}

function RankingTable({ call, output }: { call: Call; output: string }) {
  if (call.state !== "ready") return <Failed call={call} />;
  const rows = (call.document.table ?? []) as unknown as DriverRow[];
  const r2 = call.document.r_squared_rank;
  return (
    <div className="table-wrap" role="region" aria-label="Ranking of the inputs" tabIndex={0}>
      <table className="summary" data-testid="drivers-table">
        <caption>
          Inputs ranked by their effect on {output}, from the samples. The rank correlation runs
          from -1 to 1; the share of variance is that of the rank regression (R squared of the ranks{" "}
          {number(r2)}).
        </caption>
        <thead>
          <tr>
            <th scope="col">rank</th>
            <th scope="col">input</th>
            <th scope="col">rank correlation</th>
            <th scope="col">share of variance</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => (
            <tr key={row.input} data-input={row.input} data-spearman={row.spearman ?? ""}>
              <td>{i + 1}</td>
              <th scope="row">{row.input}</th>
              <td title={String(row.spearman)}>{number(row.spearman)}</td>
              <td>
                {row.contribution === null ? "n/a" : `${number(row.contribution * 100)} %`}
                {row.note ? ` (${row.note})` : ""}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TornadoTable({ call, output, view }: { call: Call; output: string; view: string }) {
  if (call.state !== "ready") return null;
  const rows = (call.document.data ?? []) as unknown as TornadoRow[];
  return (
    <div className="table-wrap" role="region" aria-label={`Tornado of ${output}`} tabIndex={0}>
      <table className="summary" data-testid="tornado-table" data-view={view}>
        <caption>The numbers of the tornado of {output}</caption>
        <thead>
          <tr>
            <th scope="col">input</th>
            <th scope="col">{output} at low</th>
            <th scope="col">{output} at high</th>
            <th scope="col">swing</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.input} data-input={row.input} data-swing={row.swing}>
              <th scope="row">{row.input}</th>
              <td>{number(row.low_value)}</td>
              <td>{number(row.high_value)}</td>
              <td>{number(row.swing)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function SpiderTable({ call, output }: { call: Call; output: string }) {
  if (call.state !== "ready") return null;
  const rows = (call.document.data ?? []) as Records;
  const percentiles = [...new Set(rows.map((r) => Number(r.percentile)))].sort((a, b) => a - b);
  const inputs = [...new Set(rows.map((r) => String(r.input)))];
  const at = (input: string, p: number) =>
    rows.find((r) => r.input === input && Number(r.percentile) === p)?.output_value;
  return (
    <div className="table-wrap" role="region" aria-label={`Spider of ${output}`} tabIndex={0}>
      <table className="summary" data-testid="spider-table">
        <caption>{output} with each input alone at its percentiles</caption>
        <thead>
          <tr>
            <th scope="col">input</th>
            {percentiles.map((p) => (
              <th scope="col" key={p}>
                P{p}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {inputs.map((input) => (
            <tr key={input}>
              <th scope="row">{input}</th>
              {percentiles.map((p) => (
                <td key={p}>{number(at(input, p))}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// -- Relationship -------------------------------------------------------------------------------

export function RelationshipSection({
  engine,
  variables,
  outputs,
  inputs,
  tools,
}: {
  engine: Engine | undefined;
  variables: string[];
  outputs: string[];
  inputs: string[];
  tools: ChartTools;
}) {
  const id = useId();
  const [x, setX] = useState(inputs[0] ?? variables[0] ?? "");
  const [y, setY] = useState(outputs.find((o) => o !== x) ?? variables.find((v) => v !== x) ?? "");
  const same = x === y;
  const call = useEngineCall(
    engine,
    "chart",
    same ? undefined : { source: RUN_FOLDER, kind: "scatter", name: `${x},${y}` },
  );
  const rho =
    call.state === "ready" ? (call.document.correlation as number | undefined) : undefined;
  const pick = (label: string, value: string, set: (v: string) => void, key: string) => (
    <div className="field">
      <label htmlFor={`${id}-${key}`}>{label}</label>
      <select
        id={`${id}-${key}`}
        value={value}
        onChange={(event) => {
          set(event.target.value);
        }}
      >
        {variables.map((name) => (
          <option key={name} value={name}>
            {name}
          </option>
        ))}
      </select>
    </div>
  );
  return (
    <Loaded state={same ? "ready" : call.state}>
      <div className="controls">
        {pick("Across (horizontal)", x, setX, "x")}
        {pick("Up (vertical)", y, setY, "y")}
      </div>
      {same ? (
        <p className="muted">Choose two different variables.</p>
      ) : (
        <>
          <p data-testid="rank-correlation" data-value={rho ?? ""}>
            Rank correlation of {x} and {y}:{" "}
            <strong title={String(rho)}>{rho === undefined ? "…" : number(rho)}</strong>
          </p>
          <ChartFigure
            call={call}
            testId="scatter"
            caption={
              `Each cell counts the samples with ${x} and ${y} in its ranges; darker cells hold ` +
              "more samples. The rank correlation runs from -1 (one falls as the other rises) " +
              "through 0 (no monotone relationship) to 1 (they rise together)."
            }
            alternative={
              `Density of the samples of ${x} across and ${y} up; rank correlation ` +
              `${rho === undefined ? "being computed" : number(rho)}.`
            }
            tools={(svg) => tools(svg, `scatter-${x}-${y}`)}
          />
        </>
      )}
    </Loaded>
  );
}

// -- Stability ----------------------------------------------------------------------------------

interface ConvergenceEntry extends Settled {
  table: { n: number; value: number }[];
}

export function StabilitySection({
  engine,
  outputs,
  n,
  tools,
}: {
  engine: Engine | undefined;
  outputs: string[];
  n: number;
  tools: ChartTools;
}) {
  const id = useId();
  const [output, setOutput] = useState(outputs[0] ?? "");
  const [toleranceText, setToleranceText] = useState("1");
  const tolerance = parseTolerance(toleranceText);
  const settled = useEngineCall(
    engine,
    "convergence",
    tolerance.ok ? { folder: RUN_FOLDER, name: output, tolerance: tolerance.value } : undefined,
  );
  const chart = useEngineCall(engine, "chart", {
    source: RUN_FOLDER,
    kind: "convergence",
    name: output,
  });
  const entries =
    settled.state === "ready" ? (settled.document.statistics as ConvergenceEntry[]) : [];
  return (
    <Loaded state={tolerance.ok ? together(settled, chart) : chart.state}>
      <div className="controls">
        <div className="field">
          <label htmlFor={`${id}-output`}>Output</label>
          <select
            id={`${id}-output`}
            value={output}
            onChange={(event) => {
              setOutput(event.target.value);
            }}
          >
            {outputs.map((name) => (
              <option key={name} value={name}>
                {name}
              </option>
            ))}
          </select>
        </div>
        <div className="field">
          <label htmlFor={`${id}-tolerance`}>Tolerance (%)</label>
          <input
            id={`${id}-tolerance`}
            className="number"
            inputMode="decimal"
            value={toleranceText}
            aria-invalid={!tolerance.ok}
            aria-describedby={`${id}-tolerance-note`}
            onChange={(event) => {
              setToleranceText(event.target.value);
            }}
          />
          <span id={`${id}-tolerance-note`} className={tolerance.ok ? "hint" : "error-text"}>
            {tolerance.ok
              ? "How much a statistic may still move over the last quarter of the run."
              : tolerance.problem}
          </span>
        </div>
      </div>
      <Failed call={settled} />
      {tolerance.ok && (
        <ul className="settled" aria-live="polite">
          {entries.map((entry) => (
            <li
              key={entry.statistic}
              data-testid="settled"
              data-statistic={entry.statistic}
              data-converged={entry.converged}
            >
              {settledText(output, entry, tolerance.value, n)}
            </li>
          ))}
        </ul>
      )}
      <ChartFigure
        call={chart}
        testId="convergence"
        caption={
          `The line follows the mean of ${output} over the first samples of the run, from a ` +
          "few to all of them; a line that has gone flat by the right end has settled."
        }
        alternative={
          entries.length
            ? `Running mean of ${output}: ${entries
                .map((e) => `${e.statistic} ends at ${number(e.final)}`)
                .join(", ")}.`
            : `Running mean of ${output}.`
        }
        table={<SettledTable entries={entries} output={output} />}
        tools={(svg) => tools(svg, `convergence-${output}`)}
      />
    </Loaded>
  );
}

function SettledTable({ entries, output }: { entries: ConvergenceEntry[]; output: string }) {
  if (!entries.length) return null;
  return (
    <div className="table-wrap" role="region" aria-label={`Stability of ${output}`} tabIndex={0}>
      <table className="summary">
        <caption>Final values and the largest change over the last quarter of the run</caption>
        <thead>
          <tr>
            <th scope="col">statistic</th>
            <th scope="col">final value</th>
            <th scope="col">largest change</th>
            <th scope="col">settled</th>
          </tr>
        </thead>
        <tbody>
          {entries.map((e) => (
            <tr key={e.statistic}>
              <th scope="row">{e.statistic}</th>
              <td>{number(e.final)}</td>
              <td>{e.change === null ? "n/a" : percent(e.change)}</td>
              <td>{e.converged ? "yes" : "no"}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
