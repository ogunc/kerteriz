// The Results tab: the run in progress with Stop, or the last run's results: the run line,
// the probabilities and the sections (summary, distribution, drivers, relationship and
// stability), each loaded from the saved folder of the run when it is opened.

import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import type { CommandDocument, Engine } from "../engine/engine";
import { number } from "../format";
import {
  SECTIONS,
  START_OPEN,
  toggleSection,
  type Opened,
  type RunShape,
  type SectionKey,
} from "../results";
import { elapsed, type RunResult, type RunState } from "../run";
import { DownloadMenu, SvgButton } from "./DownloadMenu";
import {
  DistributionSection,
  DriversSection,
  RelationshipSection,
  Section,
  StabilitySection,
  SummarySection,
  type ChartTools,
  type SummaryRow,
} from "./ResultSections";

export { RUN_FOLDER } from "./ResultSections";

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
  const inputs = run.inputs ?? [];
  const outputs = run.outputs ?? [];
  const variables = [...outputs, ...inputs];
  const shape: RunShape = { inputs, outputs, n: run.n ?? 0 };
  const [opened, setOpened] = useState<Opened>(START_OPEN);
  const tools: ChartTools = (svg, what) => (
    <SvgButton svg={svg} what={what} model={run.model} seed={run.seed} />
  );

  function section(key: SectionKey, title: string, body: ReactNode) {
    return (
      <Section
        key={key}
        sectionKey={key}
        title={title}
        open={opened[key]}
        onToggle={() => {
          setOpened((o) => toggleSection(o, key));
        }}
        run={shape}
      >
        {body}
      </Section>
    );
  }

  return (
    <>
      <div className="run-head">
        <RunLine document={document} seconds={result.seconds} />
        <DownloadMenu
          context={{
            engine,
            model: run.model,
            seed: run.seed,
            rows: run.n ?? 0,
            columns: variables.length,
            summary: rows,
            text: result.text,
          }}
        />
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
      {document.warnings.length > 0 && (
        <ul className="warnings" aria-label="Warnings">
          {document.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}
      {SECTIONS.map(({ key, title }) => {
        switch (key) {
          case "summary":
            return section(key, title, <SummarySection rows={rows} />);
          case "distribution":
            return section(
              key,
              title,
              <DistributionSection
                engine={engine}
                variables={variables}
                rows={rows}
                tools={tools}
              />,
            );
          case "drivers":
            return section(
              key,
              title,
              <DriversSection engine={engine} outputs={outputs} tools={tools} />,
            );
          case "relationship":
            return section(
              key,
              title,
              <RelationshipSection
                engine={engine}
                variables={variables}
                inputs={inputs}
                outputs={outputs}
                tools={tools}
              />,
            );
          case "stability":
            return section(
              key,
              title,
              <StabilitySection engine={engine} outputs={outputs} n={shape.n} tools={tools} />,
            );
        }
      })}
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
