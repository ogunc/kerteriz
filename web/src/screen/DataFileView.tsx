// What the Data tab shows of the file chosen: its columns (name, type, missing count), its
// first rows in a table that scrolls sideways in its own area, and for a chosen column its
// summary numbers and its chart. Work that takes more than a moment shows that it is running,
// with the Stop button of the Results tab: Stop ends the engine and loads a new one.

import { useEffect, useId, useState, type ReactNode } from "react";
import type { Entry } from "../data/files";
import {
  cellText,
  chartText,
  NUMERIC_FIELDS,
  OTHER_FIELDS,
  summaryOf,
  whyNoNumbers,
  whyNoValues,
  type ColumnInfo,
  type Inspection,
} from "../data/inspect";
import { pathOf } from "../data/files";
import type { Engine } from "../engine/engine";
import { elapsed } from "../run";
import { ChartFigure } from "./ResultSections";
import { useEngineCall, type Call } from "./useEngineCall";
import type { InspectionState } from "./useInspections";

/** How long work runs before the page says it is running. */
const MOMENT_MS = 300;

export function DataFileView({
  entry,
  engine,
  inspection,
  held,
  onStop,
  onAgain,
}: {
  entry: Entry;
  engine: Engine | undefined;
  inspection: InspectionState | undefined;
  /** after a Stop: nothing new starts until `onAgain` */
  held: boolean;
  onStop: () => void;
  onAgain: () => void;
}) {
  const id = useId();
  const title = (
    <h2 id={`${id}-title`} data-testid="file-title">
      {entry.name}
    </h2>
  );
  let body: ReactNode;
  if (held) {
    body = (
      <div className="stopped" data-testid="data-stopped">
        <p>
          Stopped. Stopping ends the engine and loads it again; the files stay attached, nothing of
          the stopped work is kept.
        </p>
        <button type="button" className="secondary" onClick={onAgain}>
          Read again
        </button>
      </div>
    );
  } else if (pathOf(entry) === undefined || !engine || inspection?.state === "loading") {
    body = <Busy what="Reading the file" onStop={onStop} />;
  } else if (inspection === undefined) {
    body = <Busy what="Reading the file" onStop={onStop} />;
  } else if (inspection.state === "failed") {
    body = (
      <p className="error-text" role="alert" data-testid="inspect-error">
        The file could not be read: {inspection.message}
      </p>
    );
  } else {
    body = (
      <Inspected
        key={entry.id}
        path={pathOf(entry) ?? ""}
        engine={engine}
        inspection={inspection.inspection}
        onStop={onStop}
      />
    );
  }
  return (
    <section className="data-file" aria-labelledby={`${id}-title`} data-testid="data-file-view">
      {title}
      {body}
    </section>
  );
}

function Inspected({
  path,
  engine,
  inspection,
  onStop,
}: {
  path: string;
  engine: Engine;
  inspection: Inspection;
  onStop: () => void;
}) {
  const id = useId();
  const { columns, rows } = inspection;
  const [chosen, setChosen] = useState(columns[0]?.name);
  const column = columns.find((c) => c.name === chosen);
  return (
    <>
      <p data-testid="file-line">
        {rows.toLocaleString("en")} rows, {columns.length} columns{" "}
        <span className="muted">
          ({inspection.format === "csv" ? "CSV" : "Parquet"}, read in{" "}
          {inspection.seconds.toFixed(2)} s)
        </span>
      </p>
      <h3>Columns</h3>
      <div className="table-wrap" role="region" aria-label="Columns of the file" tabIndex={0}>
        <table className="summary columns-table" data-testid="columns">
          <caption>Each column with its type and its number of missing values</caption>
          <thead>
            <tr>
              <th scope="col">column</th>
              <th scope="col">type</th>
              <th scope="col">missing</th>
            </tr>
          </thead>
          <tbody>
            {columns.map((c) => (
              <tr key={c.name} data-testid="column-row" data-name={c.name} data-type={c.type}>
                <th scope="row">{c.name}</th>
                <td>{c.type}</td>
                <td>{c.missing.toLocaleString("en")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <h3>First rows</h3>
      <FirstRows inspection={inspection} />
      {column && (
        <>
          <h3>
            <label htmlFor={`${id}-column`}>Column</label>
          </h3>
          <select
            id={`${id}-column`}
            value={column.name}
            data-testid="column-choice"
            onChange={(event) => {
              setChosen(event.target.value);
            }}
          >
            {columns.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name} ({c.type})
              </option>
            ))}
          </select>
          <ColumnDetail
            key={column.name}
            path={path}
            engine={engine}
            inspection={inspection}
            column={column}
            onStop={onStop}
          />
        </>
      )}
    </>
  );
}

function FirstRows({ inspection }: { inspection: Inspection }) {
  const { head, rows } = inspection;
  if (rows === 0) return <p className="muted">The file has no rows, only its header.</p>;
  return (
    <div
      className="table-wrap first-rows"
      role="region"
      aria-label="First rows of the file"
      tabIndex={0}
    >
      <table className="summary" data-testid="first-rows">
        <caption>
          The first {head.rows.length} of {rows.toLocaleString("en")} rows; an empty cell is a
          missing value
        </caption>
        <thead>
          <tr>
            <th scope="col">row</th>
            {head.columns.map((c) => (
              <th scope="col" key={c}>
                {c}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {head.rows.map((row, r) => (
            <tr key={r}>
              <th scope="row">{r + 1}</th>
              {row.map((value, c) => (
                <td key={c}>{cellText(value)}</td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ColumnDetail({
  path,
  engine,
  inspection,
  column,
  onStop,
}: {
  path: string;
  engine: Engine;
  inspection: Inspection;
  column: ColumnInfo;
  onStop: () => void;
}) {
  const empty = whyNoValues(inspection, column);
  const args = empty ? undefined : { data: path, columns: [column.name] };
  const chartArgs = empty ? undefined : { data: path, column: column.name };
  const summary = useEngineCall(engine, "describe", args);
  const chart = useEngineCall(engine, "column_chart", chartArgs);
  const notNumeric = whyNoNumbers(column);
  return (
    <div className="column-detail" data-testid="column-detail" data-column={column.name}>
      <h4>Summary numbers</h4>
      {empty ? (
        <p className="muted not-applicable" data-testid="summary-reason">
          {empty}
        </p>
      ) : (
        <>
          {notNumeric && (
            <p className="muted not-applicable" data-testid="summary-reason">
              {notNumeric}
            </p>
          )}
          <Summary call={summary} column={column.name} onStop={onStop} />
        </>
      )}
      <h4>Chart</h4>
      {empty ? (
        <p className="muted not-applicable" data-testid="chart-reason">
          {empty}
        </p>
      ) : (
        <>
          {chart.state === "loading" && <Busy what="Drawing the chart" onStop={onStop} />}
          <ColumnChart call={chart} column={column.name} />
        </>
      )}
    </div>
  );
}

function Summary({ call, column, onStop }: { call: Call; column: string; onStop: () => void }) {
  if (call.state === "loading") return <Busy what="Summarizing the column" onStop={onStop} />;
  if (call.state === "failed") {
    return (
      <p className="error-text" role="alert">
        The engine could not summarize {column}: {call.message}
      </p>
    );
  }
  const found = summaryOf(call.document, column);
  if (!found) return null;
  const fields = found.kind === "numeric" ? NUMERIC_FIELDS : OTHER_FIELDS;
  return (
    <div className="table-wrap" role="region" aria-label={`Summary of ${column}`} tabIndex={0}>
      <table className="summary column-summary" data-testid="column-summary">
        <caption>Summary of {column}</caption>
        <tbody>
          {fields.map(([key, label]) => (
            <tr key={key}>
              <th scope="row">{label}</th>
              <td
                data-testid={`summary-${key}`}
                data-value={JSON.stringify(found.row[key] ?? null)}
              >
                {cellText(found.row[key])}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ColumnChart({ call, column }: { call: Call; column: string }) {
  if (call.state === "loading") return null;
  const text =
    call.state === "ready"
      ? chartText(call.document, column)
      : { caption: `Chart of ${column}`, alternative: "" };
  return (
    <ChartFigure
      call={call}
      testId="column-chart"
      dataset={{ "data-kind": call.state === "ready" ? String(call.document.kind) : "" }}
      caption={text.caption}
      alternative={text.alternative}
    />
  );
}

/** Says that work is running, once it has run for a moment, with the Stop button. */
function Busy({ what, onStop }: { what: string; onStop: () => void }) {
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
