import { useCallback, useEffect, useId, useRef, useState, type SyntheticEvent } from "react";
import markDark from "../../assets/brand/kerteriz-mark-dark.svg";
import markLight from "../../assets/brand/kerteriz-mark.svg";
import { startBrowserEngine } from "./engine/browser";
import {
  EngineError,
  type CommandDocument,
  type Engine,
  type EngineInfo,
  type Progress,
} from "./engine/engine";
import { browserDraftStore, type DraftStore } from "./draft";
import { megabytes, number } from "./format";
import { fileName } from "./modelText";
import { ModelTab } from "./screen/ModelTab";
import { useValidation } from "./screen/useValidation";
import { ValidationStatus } from "./screen/ValidationStatus";

type Load =
  | { state: "loading"; progress: Progress | undefined }
  | { state: "failed"; error: EngineError }
  | { state: "ready"; info: EngineInfo; engine: Engine };

const STARTING_EXAMPLE = "project_cost";

const REPLACE_QUESTION =
  "Replace the text in the editor? The changes you have not downloaded will be lost.";

export function App({
  start = startBrowserEngine,
  drafts = defaultDrafts,
  confirm = (question: string) => window.confirm(question),
}: {
  start?: () => Engine;
  drafts?: DraftStore;
  confirm?: (question: string) => boolean;
}) {
  const [load, setLoad] = useState<Load>({ state: "loading", progress: undefined });
  const [attempt, setAttempt] = useState(0);
  // the model text; undefined until the starting example is read, when there is no draft
  const [text, setText] = useState<string | undefined>(() => drafts.load());
  // the text as last started, opened or downloaded: what Download or the file already holds
  const [saved, setSaved] = useState<string>();

  useEffect(() => {
    const engine = start();
    const stop = engine.onProgress((progress) => {
      setLoad((load) => (load.state === "loading" ? { state: "loading", progress } : load));
    });
    engine.ready.then(
      (info) => {
        setLoad({ state: "ready", info, engine });
      },
      (error: unknown) => {
        setLoad({ state: "failed", error: asEngineError(error) });
      },
    );
    return () => {
      stop();
      engine.dispose();
    };
  }, [start, attempt]);

  const engine = load.state === "ready" ? load.engine : undefined;
  const examples = load.state === "ready" ? load.info.examples : undefined;
  useEffect(() => {
    if (text !== undefined || !engine || !examples) return;
    const first =
      examples.find((e) => e.kind === "model" && e.name === STARTING_EXAMPLE) ??
      examples.find((e) => e.kind === "model");
    let current = true;
    void (first ? engine.readFile(first.path, "utf8") : Promise.resolve("")).then(
      (start) => {
        if (!current) return;
        setText(start);
        setSaved(start);
      },
      () => {
        if (current) setText("");
      },
    );
    return () => {
      current = false;
    };
  }, [engine, examples, text]);

  const checked = useValidation(engine, text);
  const statusId = useId();

  const edit = useCallback(
    (next: string) => {
      setText(next);
      drafts.save(next);
    },
    [drafts],
  );

  /** Replaces the text, asking first when that would lose text not downloaded. */
  const replace = useCallback(
    (next: string) => {
      const unsaved = text !== undefined && text.trim() !== "" && text !== saved;
      if (unsaved && text !== next && !confirm(REPLACE_QUESTION)) return;
      setText(next);
      setSaved(next);
      drafts.save(next);
    },
    [confirm, drafts, saved, text],
  );

  return (
    <>
      <header className="header">
        <picture>
          <source srcSet={markDark} media="(prefers-color-scheme: dark)" />
          <img src={markLight} alt="" width={40} height={40} />
        </picture>
        <span className="name">kerteriz</span>
        <span className="tagline">risk and decision analysis, in your browser</span>
      </header>
      <main className="main">
        {load.state === "loading" && <Loading progress={load.progress} />}
        {load.state === "failed" && (
          <Failed
            error={load.error}
            onRetry={() => {
              setLoad({ state: "loading", progress: undefined });
              setAttempt((n) => n + 1);
            }}
          />
        )}
        {load.state === "ready" && text !== undefined && (
          <ModelTab
            text={text}
            onText={edit}
            examples={load.info.examples}
            onExample={(example) => {
              void load.engine.readFile(example.path, "utf8").then(replace, () => undefined);
            }}
            onOpen={(file) => {
              void file.text().then(replace, () => undefined);
            }}
            downloadName={fileName(text)}
            onDownload={() => {
              setSaved(text);
            }}
            editorProps={{
              markedLine:
                checked.validation.state === "invalid" ? checked.validation.line : undefined,
              describedBy: statusId,
            }}
          >
            <ValidationStatus id={statusId} checked={checked} />
          </ModelTab>
        )}
        {load.state === "ready" && <Simulation engine={load.engine} info={load.info} />}
      </main>
    </>
  );
}

const defaultDrafts = browserDraftStore();

function asEngineError(error: unknown): EngineError {
  if (error instanceof EngineError) return error;
  return new EngineError("Error", error instanceof Error ? error.message : String(error));
}

function Loading({ progress }: { progress: Progress | undefined }) {
  const id = useId();
  const stage = progress?.stage ?? "Starting the engine";
  return (
    <section className="panel" aria-labelledby={`${id}-title`}>
      <h1 id={`${id}-title`}>Loading the engine</h1>
      <p>
        The kerteriz engine runs in this page. The first visit downloads it; your browser keeps it
        for the next one.
      </p>
      <label htmlFor={`${id}-bar`} className="stage">
        {stage}
      </label>
      <progress id={`${id}-bar`} max={1} value={progress?.fraction ?? 0} />
      <p className="muted" aria-live="polite">
        {progress && progress.total > 0
          ? `${megabytes(progress.loaded)} of ${megabytes(progress.total)} downloaded`
          : "Preparing the download"}
      </p>
    </section>
  );
}

function Failed({ error, onRetry }: { error: EngineError; onRetry: () => void }) {
  return (
    <section className="panel" role="alert">
      <h1>The engine could not be loaded</h1>
      <p className="error-text">
        {error.type}: {error.message}
      </p>
      <button type="button" onClick={onRetry}>
        Retry
      </button>
    </section>
  );
}

interface Run {
  document: CommandDocument;
  output: string;
  svg: string | undefined;
  chartError: EngineError | undefined;
  seconds: number;
}

interface SummaryRow {
  variable: string;
  [column: string]: unknown;
}

const RUN_FOLDER = "/home/pyodide/runs/latest";

function Simulation({ engine, info }: { engine: Engine; info: EngineInfo }) {
  const id = useId();
  const models = info.examples.filter((example) => example.kind === "model");
  const [file, setFile] = useState(
    () => (models.find((m) => m.name === "project_cost") ?? models[0])?.path ?? "",
  );
  const [samples, setSamples] = useState("10000");
  const [seed, setSeed] = useState("");
  const [running, setRunning] = useState(false);
  const [run, setRun] = useState<Run>();
  const [error, setError] = useState<EngineError>();
  const result = useRef<HTMLElement>(null);

  const submit = useCallback(
    async (event: SyntheticEvent) => {
      event.preventDefault();
      setRunning(true);
      setError(undefined);
      const started = performance.now();
      try {
        const args: Record<string, unknown> = {
          file,
          n: Number(samples),
          save: RUN_FOLDER,
        };
        if (seed.trim() !== "") args.seed = Number(seed);
        const document = await engine.execute("simulate", args);
        const outputs = (document.run as { outputs?: string[] } | undefined)?.outputs ?? [];
        const output = outputs[0] ?? "";
        let svg: string | undefined;
        let chartError: EngineError | undefined;
        try {
          const chart = await engine.execute("chart", {
            source: RUN_FOLDER,
            kind: "histogram",
            name: output,
          });
          svg = typeof chart.svg === "string" ? chart.svg : undefined;
        } catch (caught) {
          chartError = asEngineError(caught);
        }
        setRun({
          document,
          output,
          svg,
          chartError,
          seconds: (performance.now() - started) / 1000,
        });
      } catch (caught) {
        setRun(undefined);
        setError(asEngineError(caught));
      } finally {
        setRunning(false);
      }
    },
    [engine, file, samples, seed],
  );

  useEffect(() => {
    if (run) result.current?.focus();
  }, [run]);

  return (
    <>
      <section className="panel" aria-labelledby={`${id}-title`}>
        <h1 id={`${id}-title`}>Simulate an example model</h1>
        <form className="controls" onSubmit={(event) => void submit(event)}>
          <div className="field">
            <label htmlFor={`${id}-model`}>Model</label>
            <select
              id={`${id}-model`}
              value={file}
              onChange={(event) => {
                setFile(event.target.value);
              }}
            >
              {models.map((model) => (
                <option key={model.path} value={model.path}>
                  {model.name}
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor={`${id}-samples`}>Samples</label>
            <input
              id={`${id}-samples`}
              type="number"
              inputMode="numeric"
              min={1}
              step={1}
              required
              value={samples}
              onChange={(event) => {
                setSamples(event.target.value);
              }}
            />
          </div>
          <div className="field">
            <label htmlFor={`${id}-seed`}>Seed</label>
            <input
              id={`${id}-seed`}
              type="number"
              inputMode="numeric"
              min={0}
              step={1}
              placeholder="random"
              aria-describedby={`${id}-seed-hint`}
              value={seed}
              onChange={(event) => {
                setSeed(event.target.value);
              }}
            />
            <span id={`${id}-seed-hint`} className="hint">
              Leave empty for a new seed each run
            </span>
          </div>
          <button type="submit" disabled={running || file === ""}>
            {running ? "Running…" : "Run"}
          </button>
        </form>
        <p className="muted small">
          kerteriz {info.kerteriz}, Python {info.python}, Pyodide {info.pyodide}
        </p>
      </section>

      <div aria-live="polite" className="status">
        {running ? "Running the simulation…" : ""}
      </div>

      {error && (
        <section className="panel" role="alert">
          <h2>The simulation failed</h2>
          <p className="error-text">
            {error.type}: {error.message}
          </p>
        </section>
      )}

      {run && (
        <section
          className="panel result"
          aria-labelledby={`${id}-result`}
          ref={result}
          tabIndex={-1}
        >
          <h2 id={`${id}-result`}>Result</h2>
          <RunLine document={run.document} seconds={run.seconds} />
          <SummaryTable rows={(run.document.summary as SummaryRow[] | undefined) ?? []} />
          {run.svg && <Chart svg={run.svg} output={run.output} document={run.document} />}
          {run.chartError && (
            <p className="error-text" role="alert">
              The chart failed: {run.chartError.type}: {run.chartError.message}
            </p>
          )}
          {run.document.warnings.length > 0 && (
            <ul className="warnings" aria-label="Warnings">
              {run.document.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          )}
        </section>
      )}
    </>
  );
}

function RunLine({ document, seconds }: { document: CommandDocument; seconds: number }) {
  const run = (document.run ?? {}) as {
    model?: string;
    n?: number;
    method?: string;
    seed?: number;
  };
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

function Chart({
  svg,
  output,
  document,
}: {
  svg: string;
  output: string;
  document: CommandDocument;
}) {
  const id = useId();
  const row = ((document.summary as SummaryRow[] | undefined) ?? []).find(
    (r) => r.variable === output,
  );
  const text = row
    ? `Histogram of ${output}: mean ${number(row.mean)}, 5th percentile ${number(row.p5)}, ` +
      `median ${number(row.p50)}, 95th percentile ${number(row.p95)}, ` +
      `from ${number(row.min)} to ${number(row.max)}.`
    : `Histogram of ${output}.`;
  return (
    <figure className="chart" aria-labelledby={`${id}-caption`}>
      {/* the engine's own SVG; the caption below is its text alternative */}
      <div className="chart-svg" aria-hidden="true" dangerouslySetInnerHTML={{ __html: svg }} />
      <figcaption id={`${id}-caption`}>{text}</figcaption>
    </figure>
  );
}
