// The screens of a schedule: the Schedule tab, the schedule as text with live checking; the
// Plan tab, the plan without uncertainty (duration, finish, critical path, the task table and
// the engine's bar chart); and the Risk tab, the simulation run in the worker with Stop, its
// finish percentiles, the chance of meeting a target, how often each task is critical and the
// cost. Shown in place of the model screens while the editor holds a schedule.

import { useEffect, useId, useReducer, useRef, useState, type ReactNode } from "react";
import { saveFile, TYPES } from "../downloads";
import { EngineError, type Engine, type ExampleFile } from "../engine/engine";
import { number } from "../format";
import { fileName } from "../modelText";
import { elapsed, IDLE, runReducer, type RunResult, type RunState } from "../run";
import {
  baselineSentence,
  byCriticality,
  percentileKeys,
  planHeadline,
  planStatusText,
  scheduleFileName,
  share,
  simulatedOf,
  whyNoCost,
  type Plan,
  type PlanState,
  type Simulated,
} from "../schedule";
import { DownloadMenu, SvgButton } from "./DownloadMenu";
import { ModelTab } from "./ModelTab";
import { ChartFigure, DistributionSection, type SummaryRow } from "./ResultSections";
import { Tabs } from "./Tabs";
import { useEngineCall } from "./useEngineCall";
import { useSchedulePlan } from "./useSchedulePlan";

/** The folder a schedule's simulation is saved in, apart from a model's run. */
export const SCHEDULE_FOLDER = "/home/pyodide/runs/schedule";

type ScheduleTabKey = "schedule" | "plan" | "risk";

interface Settings {
  samples: string;
  seed: string;
}

type ParsedSettings = { ok: true; n: number; seed?: number } | { ok: false; problem: string };

const WHOLE = /^\d+$/;

export function parseScheduleSettings(settings: Settings): ParsedSettings {
  const samples = settings.samples.trim();
  if (!WHOLE.test(samples) || Number(samples) < 1 || !Number.isSafeInteger(Number(samples))) {
    return { ok: false, problem: "Samples must be a whole number of at least 1." };
  }
  const seed = settings.seed.trim();
  if (seed !== "" && (!WHOLE.test(seed) || !Number.isSafeInteger(Number(seed)))) {
    return { ok: false, problem: "Seed must be empty or a whole number of at least 0." };
  }
  return seed === ""
    ? { ok: true, n: Number(samples) }
    : { ok: true, n: Number(samples), seed: Number(seed) };
}

export function ScheduleScreens({
  engine,
  text,
  onText,
  examples,
  onExample,
  onOpen,
  onDownload,
  onStop,
  footer,
}: {
  engine: Engine | undefined;
  text: string;
  onText: (text: string) => void;
  examples: ExampleFile[];
  onExample: (example: ExampleFile) => void;
  onOpen: (file: File) => void;
  onDownload: () => void;
  /** ends the engine and loads a new one, to stop a simulation */
  onStop: () => void;
  /** what ends the Schedule tab, such as the engine versions */
  footer?: ReactNode;
}) {
  const [tab, setTab] = useState<ScheduleTabKey>("schedule");
  const state = useSchedulePlan(engine, text);
  const statusId = useId();
  const marked = state.check.state === "invalid" ? state.check.line : undefined;
  const [settings, setSettings] = useState<Settings>({ samples: "10000", seed: "" });
  const [run, dispatch] = useReducer(runReducer, IDLE);
  const runs = useRef(0);

  const parsed = parseScheduleSettings(settings);
  const blocked =
    run.phase === "running"
      ? "A simulation is in progress."
      : !engine
        ? "The engine is loading."
        : state.pending || state.check.state === "checking"
          ? "The schedule is being checked."
          : state.check.state === "invalid"
            ? "The schedule is not valid; see the Schedule tab."
            : !parsed.ok
              ? parsed.problem
              : undefined;

  function simulate() {
    if (blocked !== undefined || !engine || !parsed.ok) return;
    const id = ++runs.current;
    const started = performance.now();
    dispatch({ type: "start", id, at: started });
    const ran = text;
    const args: Record<string, unknown> = {
      content: ran,
      simulate: true,
      n: parsed.n,
      save: SCHEDULE_FOLDER,
    };
    if (parsed.seed !== undefined) args.seed = parsed.seed;
    void (async () => {
      try {
        const document = await engine.execute("schedule", args);
        const shown = await engine.execute("show", { folder: SCHEDULE_FOLDER });
        const seconds = (performance.now() - started) / 1000;
        dispatch({
          type: "finish",
          id,
          result: { document: { ...document, summary: shown.summary }, seconds, text: ran },
        });
      } catch (error) {
        const { type, message } =
          error instanceof EngineError
            ? error
            : { type: "Error", message: error instanceof Error ? error.message : String(error) };
        dispatch({ type: "fail", id, error: { type, message } });
      }
    })();
  }

  function stop() {
    dispatch({ type: "stop" });
    onStop();
  }

  return (
    <Tabs<ScheduleTabKey>
      label="Schedule, plan and risk"
      selected={tab}
      onSelect={setTab}
      tabs={[
        {
          key: "schedule",
          label: "Schedule",
          panel: (
            <ModelTab
              title="Schedule file"
              editorLabel="Schedule YAML"
              startExample="small_build"
              text={text}
              onText={onText}
              examples={examples}
              canReadExamples={engine !== undefined}
              onExample={onExample}
              onOpen={onOpen}
              downloadName={fileName(text).replace(/^model\.yaml$/, "schedule.yaml")}
              onDownload={onDownload}
              editorProps={{ markedLine: marked, describedBy: statusId }}
            >
              <PlanStatus id={statusId} state={state} />
              {state.plan && (
                <p className="tree-headline" data-testid="schedule-headline">
                  {planHeadline(state.plan)}{" "}
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => {
                      setTab("plan");
                    }}
                  >
                    See the plan
                  </button>{" "}
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => {
                      setTab("risk");
                    }}
                  >
                    Simulate the risk
                  </button>
                </p>
              )}
              {footer}
            </ModelTab>
          ),
        },
        {
          key: "plan",
          label: "Plan",
          panel: <PlanPanel state={state} />,
        },
        {
          key: "risk",
          label: run.phase === "running" ? "Risk (running)" : "Risk",
          panel: (
            <RiskPanel
              engine={engine}
              state={state}
              settings={settings}
              onSettings={setSettings}
              blocked={blocked}
              run={run}
              onRun={simulate}
              onStop={stop}
            />
          ),
        },
      ]}
    />
  );
}

function PlanStatus({ id, state }: { id: string; state: PlanState }) {
  const { check, pending } = state;
  return (
    <div
      className="validation"
      data-testid="schedule-check"
      data-state={check.state}
      data-pending={pending}
      data-answers={state.answers}
    >
      <p id={id} role="status" data-testid="schedule-status" className="validation-text">
        {planStatusText(state)}
        {check.state === "invalid" && check.line !== undefined && (
          <> Line {check.line} is marked in the editor.</>
        )}
      </p>
      <span className="muted small validation-pending" aria-hidden="true">
        {pending && check.state !== "checking" ? "checking…" : ""}
      </span>
    </div>
  );
}

function StaleNote({ state, what }: { state: PlanState; what: string }) {
  if (state.check.state !== "invalid" || !state.plan) return null;
  return (
    <p className="tree-stale" role="note" data-testid="schedule-stale">
      The text in the Schedule tab is not valid ({state.check.message}). This is the {what} of the
      last valid text.
    </p>
  );
}

// -- Plan ----------------------------------------------------------------------------------------

function PlanPanel({ state }: { state: PlanState }) {
  const id = useId();
  const { plan, check } = state;
  return (
    <section className="panel" aria-labelledby={`${id}-title`} data-testid="schedule-plan">
      <h1 id={`${id}-title`}>Plan{plan ? ` of ${plan.name}` : ""}</h1>
      {!plan && (
        <p className="muted">
          {check.state === "invalid"
            ? `The schedule has no plan yet. ${check.type}: ${check.message}`
            : "Computing the plan…"}
        </p>
      )}
      <StaleNote state={state} what="plan" />
      {plan && <PlanView plan={plan} />}
    </section>
  );
}

function PlanView({ plan }: { plan: Plan }) {
  const id = useId();
  const dated = plan.rows.some((row) => row.startDate !== undefined);
  const labelled = plan.rows.some((row) => row.label !== "");
  const chartName = scheduleFileName(plan.name, "plan", "svg");
  return (
    <>
      <p className="muted small">
        The plan without uncertainty: every duration at its planned value (the mean of its
        distribution when no planned value is given), risks left out. Times are working days from
        the start.
      </p>
      <dl className="tree-numbers">
        <div>
          <dt>Project duration</dt>
          <dd data-testid="schedule-duration" data-value={String(plan.duration)}>
            {number(plan.duration)} working days
          </dd>
        </div>
        {plan.finishDate && (
          <div>
            <dt>Finish date</dt>
            <dd data-testid="schedule-finish">{plan.finishDate}</dd>
          </div>
        )}
        <div>
          <dt>Planned cost (risks left out)</dt>
          <dd>{number(plan.cost)}</dd>
        </div>
      </dl>

      <h2 id={`${id}-path`}>Critical path</h2>
      <p className="muted small">
        The tasks with no float: a delay to any of them delays the finish.
      </p>
      <ol className="critical-path" aria-labelledby={`${id}-path`} data-testid="schedule-path">
        {plan.criticalTasks.map((task) => (
          <li key={task}>{task}</li>
        ))}
      </ol>

      <h2 id={`${id}-tasks`}>Tasks</h2>
      <div className="table-wrap" role="region" aria-labelledby={`${id}-tasks`} tabIndex={0}>
        <table className="summary" data-testid="schedule-tasks">
          <thead>
            <tr>
              <th scope="col">Task</th>
              {labelled && <th scope="col">Label</th>}
              <th scope="col">Duration</th>
              <th scope="col">Start</th>
              <th scope="col">Finish</th>
              {dated && <th scope="col">Start date</th>}
              {dated && <th scope="col">Finish date</th>}
              <th scope="col">Float</th>
              <th scope="col">Critical</th>
            </tr>
          </thead>
          <tbody>
            {plan.rows.map((row) => (
              <tr key={row.task} data-critical={row.critical}>
                <th scope="row">{row.task}</th>
                {labelled && <td>{row.label}</td>}
                <td>{number(row.duration)}</td>
                <td>{number(row.earlyStart)}</td>
                <td>{number(row.earlyFinish)}</td>
                {dated && <td>{row.startDate ?? ""}</td>}
                {dated && <td>{row.finishDate ?? ""}</td>}
                <td>{number(row.totalFloat)}</td>
                <td>{row.critical ? "yes" : "no"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small">
        Start and finish are the earliest, in working days from the start. Float is how far a task
        can slip without delaying the finish.
      </p>

      <figure className="chart tree-figure" aria-labelledby={`${id}-chart`}>
        <div className="figure-head">
          <h2 id={`${id}-chart`}>Bar chart of the plan</h2>
          <button
            type="button"
            className="secondary"
            data-testid="schedule-chart-svg"
            onClick={() => {
              saveFile(chartName, plan.chart, TYPES.svg);
            }}
          >
            SVG
          </button>
        </div>
        <div
          className="chart-svg tree-scroll"
          data-testid="schedule-chart"
          tabIndex={0}
          role="img"
          aria-label={`Bar chart of the plan. ${planHeadline(plan)} The tasks are listed in the table above.`}
          dangerouslySetInnerHTML={{ __html: plan.chart }}
        />
        <figcaption>
          The engine&apos;s drawing of the plan: a bar per task from its earliest start to its
          earliest finish, critical tasks hatched and marked, the float of the others as a dotted
          line, milestones as diamonds and the finish as a dashed line. A long schedule scrolls
          inside this area.
        </figcaption>
      </figure>

      <section className="tree-downloads" aria-labelledby={`${id}-downloads`}>
        <h2 id={`${id}-downloads`}>Download</h2>
        <p className="muted small">
          The files are made in this page and saved by the browser; nothing is sent anywhere. The
          report needs a simulation: it is in the Risk tab.
        </p>
        <div className="actions">
          <button
            type="button"
            className="secondary"
            data-testid="schedule-download-yaml"
            onClick={() => {
              saveFile(fileName(plan.text), plan.text, TYPES.yaml);
            }}
          >
            Schedule (YAML)
          </button>
          <button
            type="button"
            className="secondary"
            data-testid="schedule-download-svg"
            onClick={() => {
              saveFile(chartName, plan.chart, TYPES.svg);
            }}
          >
            Bar chart (SVG)
          </button>
        </div>
      </section>
    </>
  );
}

// -- Risk ----------------------------------------------------------------------------------------

function RiskPanel({
  engine,
  state,
  settings,
  onSettings,
  blocked,
  run,
  onRun,
  onStop,
}: {
  engine: Engine | undefined;
  state: PlanState;
  settings: Settings;
  onSettings: (settings: Settings) => void;
  blocked: string | undefined;
  run: RunState;
  onRun: () => void;
  onStop: () => void;
}) {
  const id = useId();
  const phase = run.phase;
  const results = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (phase === "done" || phase === "failed") results.current?.focus();
  }, [phase, run]);

  return (
    <section className="panel" aria-labelledby={`${id}-title`} data-testid="schedule-risk">
      <h1 id={`${id}-title`}>Risk{state.plan ? ` of ${state.plan.name}` : ""}</h1>
      <form
        className="run-controls"
        aria-labelledby={`${id}-run`}
        onSubmit={(event) => {
          event.preventDefault();
          if (blocked === undefined) onRun();
        }}
      >
        <h2 id={`${id}-run`}>Simulate</h2>
        <p className="muted small">
          Samples every uncertain duration, cost and risk (Latin hypercube) and runs the critical
          path on each sample.
        </p>
        <div className="controls">
          <div className="field">
            <label htmlFor={`${id}-samples`}>Samples</label>
            <input
              id={`${id}-samples`}
              type="number"
              inputMode="numeric"
              min={1}
              step={1}
              required
              value={settings.samples}
              onChange={(event) => {
                onSettings({ ...settings, samples: event.target.value });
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
              placeholder="new each run"
              value={settings.seed}
              onChange={(event) => {
                onSettings({ ...settings, seed: event.target.value });
              }}
            />
          </div>
          <button
            type="submit"
            data-testid="schedule-run"
            aria-disabled={blocked !== undefined}
            aria-describedby={`${id}-blocked`}
            disabled={blocked !== undefined}
          >
            Run
          </button>
        </div>
        <p id={`${id}-blocked`} className="hint" aria-live="polite">
          {blocked ?? ""}
        </p>
      </form>
      <div role="status" className="visually-hidden">
        {phase === "running" ? "Running the simulation." : ""}
        {phase === "done" ? "The simulation is done." : ""}
        {phase === "stopped" ? "The simulation was stopped." : ""}
      </div>
      <div ref={results} tabIndex={-1} className="schedule-results">
        {phase === "idle" && <p className="muted">No simulation yet. Press Run.</p>}
        {phase === "running" && <Running started={run.started} onStop={onStop} />}
        {phase === "stopped" && (
          <p>
            The simulation was stopped. Stopping ends the engine and loads it again, so nothing of
            that run is kept.
          </p>
        )}
        {phase === "failed" && (
          <div role="alert">
            <h2>The simulation failed</h2>
            <p className="error-text">
              {run.error.type}: {run.error.message}
            </p>
          </div>
        )}
        {phase === "done" && (
          <RiskResult key={run.id} engine={engine} result={run.result} current={state.plan} />
        )}
      </div>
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
      <p data-testid="schedule-running">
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

function RiskResult({
  engine,
  result,
  current,
}: {
  engine: Engine | undefined;
  result: RunResult;
  current: Plan | undefined;
}) {
  const id = useId();
  const simulated = simulatedOf(result.text ?? "", result.document);
  const rows = (result.document.summary as SummaryRow[] | undefined) ?? [];
  const costRow = rows.find((row) => row.variable === "cost");
  const noCost = whyNoCost(costRow);
  const keys = percentileKeys(simulated);
  const tools = (svg: string, what: string) => (
    <SvgButton svg={svg} what={what} model={simulated.name} seed={simulated.seed} />
  );
  const changed = current !== undefined && current.text !== simulated.text;

  return (
    <>
      <div className="run-head">
        <p className="run-line" data-testid="schedule-run-line">
          <strong>{simulated.name}</strong>: {simulated.n} samples, method lhs, seed{" "}
          {simulated.seed} <span className="muted">({result.seconds.toFixed(2)} s)</span>
        </p>
        <DownloadMenu
          context={{
            engine,
            model: simulated.name,
            seed: simulated.seed,
            rows: simulated.n,
            columns: rows.length,
            summary: rows,
            text: simulated.text,
            folder: SCHEDULE_FOLDER,
            file: "schedule",
          }}
        />
      </div>
      {changed && (
        <p className="tree-stale" role="note" data-testid="schedule-run-stale">
          The schedule text has changed since this simulation. Run again to simulate the new text.
        </p>
      )}
      {result.document.warnings.length > 0 && (
        <ul className="warnings" aria-label="Warnings">
          {result.document.warnings.map((warning) => (
            <li key={warning}>{warning}</li>
          ))}
        </ul>
      )}

      <section aria-labelledby={`${id}-finish`} className="schedule-section">
        <h2 id={`${id}-finish`}>Finish</h2>
        <p>{baselineSentence(simulated)}</p>
        <div className="table-wrap">
          <table className="summary" data-testid="schedule-percentiles">
            <caption>The project finish met with each probability</caption>
            <thead>
              <tr>
                <th scope="col">Probability</th>
                <th scope="col">Duration (working days)</th>
                {simulated.finishDates && <th scope="col">Finish date</th>}
              </tr>
            </thead>
            <tbody>
              {keys.map((key) => (
                <tr key={key} data-testid={`schedule-${key}`}>
                  <th scope="row">{key.toUpperCase()}</th>
                  <td data-value={String(simulated.durations[key])}>
                    {number(simulated.durations[key])}
                  </td>
                  {simulated.finishDates && <td>{simulated.finishDates[key] ?? ""}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">
          P80 is the duration the project finishes within in 80 % of the samples.
        </p>
      </section>

      <section aria-labelledby={`${id}-duration`} className="schedule-section">
        <h2 id={`${id}-duration`}>Distribution of the duration and a target</h2>
        <DistributionSection
          engine={engine}
          variables={["duration"]}
          rows={rows}
          tools={tools}
          folder={SCHEDULE_FOLDER}
          targetHint={
            "A duration in working days: gives the chance of finishing within it, " +
            "P(duration ≤ target), and of finishing later."
          }
        />
      </section>

      <CriticalitySection engine={engine} simulated={simulated} tools={tools} />

      <section aria-labelledby={`${id}-cost`} className="schedule-section">
        <h2 id={`${id}-cost`}>Cost</h2>
        {noCost !== undefined ? (
          <p className="muted not-applicable" data-testid="schedule-cost-empty">
            {noCost}
          </p>
        ) : (
          <DistributionSection
            engine={engine}
            variables={["cost"]}
            rows={rows}
            tools={tools}
            folder={SCHEDULE_FOLDER}
            targetHint="A budget: gives the chance that the cost stays within it, and above it."
          />
        )}
      </section>
    </>
  );
}

function CriticalitySection({
  engine,
  simulated,
  tools,
}: {
  engine: Engine | undefined;
  simulated: Simulated;
  tools: (svg: string, what: string) => ReactNode;
}) {
  const id = useId();
  // the engine draws it from the same text, samples and seed, which give the same samples
  const call = useEngineCall(engine, "chart", {
    content: simulated.text,
    kind: "criticality",
    n: simulated.n,
    seed: simulated.seed,
  });
  const tasks = byCriticality(simulated.tasks);
  const labelled = tasks.some((task) => task.label !== "");
  return (
    <section aria-labelledby={`${id}-title`} className="schedule-section">
      <h2 id={`${id}-title`}>How often each task is critical</h2>
      <p className="muted small">
        Criticality is the share of samples in which a task is on the critical path. Cruciality is
        criticality times the correlation of the task&apos;s duration with the project&apos;s: the
        tasks whose uncertainty moves the finish. It is n/a for a task whose duration does not vary.
      </p>
      <div className="table-wrap" role="region" aria-labelledby={`${id}-title`} tabIndex={0}>
        <table className="summary" data-testid="schedule-criticality">
          <thead>
            <tr>
              <th scope="col">Task</th>
              {labelled && <th scope="col">Label</th>}
              <th scope="col">Criticality</th>
              <th scope="col">Cruciality</th>
              <th scope="col">Mean duration</th>
              <th scope="col">Finish P80</th>
            </tr>
          </thead>
          <tbody>
            {tasks.map((task) => (
              <tr key={task.task}>
                <th scope="row">{task.task}</th>
                {labelled && <td>{task.label}</td>}
                <td data-value={String(task.criticality)}>{share(task.criticality)}</td>
                <td>{number(task.cruciality)}</td>
                <td>{number(task.meanDuration)}</td>
                <td>{number(task.finishP80)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <ChartFigure
        call={call}
        testId="schedule-criticality-chart"
        caption={
          "The engine's chart of the same shares, most often critical on top. It is drawn from " +
          "the same text, samples and seed as the simulation."
        }
        alternative="The shares are in the table above."
        tools={(svg) => tools(svg, "criticality")}
      />
    </section>
  );
}
