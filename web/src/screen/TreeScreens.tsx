// The screens of a decision tree: the Tree tab, the tree as text with live checking, and the
// Solution tab, the solved tree drawn by the engine with its numbers, risk profile, value of
// information and control, and downloads. Shown in place of the model screens while the
// editor holds a tree.

import { useId, useState, type ReactNode } from "react";
import type { Engine, ExampleFile } from "../engine/engine";
import { saveFile, TYPES } from "../downloads";
import { number } from "../format";
import { fileName } from "../modelText";
import {
  eventValuesOf,
  headline,
  informationNote,
  treeFileName,
  treeStatusText,
  whyNoEventValues,
  type Solved,
  type TreeState,
} from "../tree";
import { ModelTab } from "./ModelTab";
import { Tabs } from "./Tabs";
import { useEngineCall } from "./useEngineCall";
import { useTreeSolution } from "./useTreeSolution";

type TreeTabKey = "tree" | "solution";

export function TreeScreens({
  engine,
  text,
  onText,
  examples,
  onExample,
  onOpen,
  onDownload,
  footer,
}: {
  engine: Engine | undefined;
  text: string;
  onText: (text: string) => void;
  examples: ExampleFile[];
  onExample: (example: ExampleFile) => void;
  onOpen: (file: File) => void;
  onDownload: () => void;
  /** what ends the Tree tab, such as the engine versions */
  footer?: ReactNode;
}) {
  const [tab, setTab] = useState<TreeTabKey>("tree");
  const state = useTreeSolution(engine, text);
  const statusId = useId();
  const marked = state.check.state === "invalid" ? state.check.line : undefined;

  return (
    <Tabs<TreeTabKey>
      label="Tree and solution"
      selected={tab}
      onSelect={setTab}
      tabs={[
        {
          key: "tree",
          label: "Tree",
          panel: (
            <ModelTab
              title="Decision tree file"
              editorLabel="Tree YAML"
              startExample="drill_or_not"
              text={text}
              onText={onText}
              examples={examples}
              canReadExamples={engine !== undefined}
              onExample={onExample}
              onOpen={onOpen}
              downloadName={fileName(text).replace(/^model\.yaml$/, "tree.yaml")}
              onDownload={onDownload}
              editorProps={{ markedLine: marked, describedBy: statusId }}
            >
              <TreeStatus id={statusId} state={state} />
              {state.solved && (
                <p className="tree-headline" data-testid="tree-headline">
                  {headline(state.solved)}{" "}
                  <button
                    type="button"
                    className="link-button"
                    onClick={() => {
                      setTab("solution");
                    }}
                  >
                    See the solution
                  </button>
                </p>
              )}
              {footer}
            </ModelTab>
          ),
        },
        {
          key: "solution",
          label: "Solution",
          panel: <Solution engine={engine} state={state} />,
        },
      ]}
    />
  );
}

function TreeStatus({ id, state }: { id: string; state: TreeState }) {
  const { check, pending } = state;
  return (
    <div
      className="validation"
      data-testid="tree-check"
      data-state={check.state}
      data-pending={pending}
      data-answers={state.answers}
    >
      <p id={id} role="status" data-testid="tree-status" className="validation-text">
        {treeStatusText(state)}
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

function Solution({ engine, state }: { engine: Engine | undefined; state: TreeState }) {
  const id = useId();
  const { solved, check } = state;
  return (
    <section className="panel" aria-labelledby={`${id}-title`} data-testid="tree-solution">
      <h1 id={`${id}-title`}>Solution{solved ? ` of ${solved.name}` : ""}</h1>
      {!solved && (
        <p className="muted">
          {check.state === "invalid"
            ? `The tree does not solve yet. ${check.type}: ${check.message}`
            : "Solving the tree…"}
        </p>
      )}
      {solved && check.state === "invalid" && (
        <p className="tree-stale" role="note" data-testid="tree-stale">
          The text in the Tree tab is not valid ({check.message}). This is the solution of the last
          valid text.
        </p>
      )}
      {solved && <SolvedView engine={engine} solved={solved} />}
    </section>
  );
}

function SolvedView({ engine, solved }: { engine: Engine | undefined; solved: Solved }) {
  const id = useId();
  const what = solved.objective === "minimize" ? "Expected value (lowest)" : "Expected value";
  const first = solved.policy[0];
  return (
    <>
      <dl className="tree-numbers">
        <div>
          <dt>{what} of the best strategy</dt>
          <dd data-testid="tree-value">{number(solved.value)}</dd>
        </div>
        <div>
          <dt>Best choice at {first?.node ?? "the root"}</dt>
          <dd data-testid="tree-choice">{first?.choice ?? "no decision"}</dd>
        </div>
        <div>
          <dt>Objective</dt>
          <dd>{solved.objective}</dd>
        </div>
      </dl>

      <h2 id={`${id}-policy`}>The choice at each decision</h2>
      {solved.policy.length === 0 ? (
        <p className="muted">The tree has no decision node: there is nothing to choose.</p>
      ) : (
        <div className="table-wrap">
          <table className="summary" aria-labelledby={`${id}-policy`} data-testid="tree-policy">
            <thead>
              <tr>
                <th scope="col">Decision</th>
                <th scope="col">Choice</th>
                <th scope="col">Value</th>
                <th scope="col">Chance of reaching it</th>
              </tr>
            </thead>
            <tbody>
              {solved.policy.map((row) => (
                <tr key={row.path}>
                  <th scope="row" title={row.path}>
                    {row.node}
                  </th>
                  <td>{row.choice}</td>
                  <td>{number(row.value)}</td>
                  <td>{number(row.probability)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="muted small">
        A decision with a chance of 0 is not reached by the best strategy; its row still says what
        to choose there.
      </p>

      <TreeFigure
        title="The solved tree"
        svg={solved.drawing}
        testId="tree-drawing"
        scroll
        caption={
          "The tree drawn by the engine, root on the left: squares are decisions, circles " +
          "chance events and triangles end points. Each node shows its value, each end point " +
          "its total; the chosen branches are thick and the others dashed. A large tree " +
          "scrolls inside this area."
        }
        alternative={`${headline(solved)} The choices are listed in the table above.`}
        download={treeFileName(solved, "tree", "svg")}
      />

      <TreeFigure
        title="Risk profile of the best strategy"
        svg={solved.riskProfile}
        testId="tree-risk-profile"
        caption={
          "The chance of ending at or below each value when the best strategy is followed. A " +
          "step is an end point that can be reached; its height is its probability."
        }
        alternative={`The end values of the best strategy, whose expected value is ${number(solved.value)}.`}
        download={treeFileName(solved, "risk-profile", "svg")}
      />

      <EventValuesSection engine={engine} solved={solved} />

      <TreeDownloads engine={engine} solved={solved} />
    </>
  );
}

function TreeFigure({
  title,
  svg,
  testId,
  caption,
  alternative,
  download,
  scroll = false,
}: {
  title: string;
  svg: string;
  testId: string;
  caption: string;
  alternative: string;
  download: string;
  scroll?: boolean;
}) {
  const id = useId();
  return (
    <figure className="chart tree-figure" aria-labelledby={`${id}-title`}>
      <div className="figure-head">
        <h2 id={`${id}-title`}>{title}</h2>
        <button
          type="button"
          className="secondary"
          data-testid={`${testId}-svg`}
          onClick={() => {
            saveFile(download, svg, TYPES.svg);
          }}
        >
          SVG
        </button>
      </div>
      <div
        className={scroll ? "chart-svg tree-scroll" : "chart-svg"}
        data-testid={testId}
        // a scrolling area is reached by the keyboard, so it can be scrolled with the arrows
        tabIndex={scroll ? 0 : undefined}
        role={scroll ? "img" : undefined}
        aria-label={scroll ? `${title}. ${alternative}` : undefined}
        aria-hidden={scroll ? undefined : true}
        dangerouslySetInnerHTML={{ __html: svg }}
      />
      <figcaption>
        {caption}
        {!scroll && <span className="visually-hidden"> {alternative}</span>}
      </figcaption>
    </figure>
  );
}

function EventValuesSection({ engine, solved }: { engine: Engine | undefined; solved: Solved }) {
  const id = useId();
  const reason = whyNoEventValues(solved);
  const [chosen, setChosen] = useState<string>();
  const event = chosen !== undefined && solved.events.includes(chosen) ? chosen : solved.events[0];
  const call = useEngineCall(
    engine,
    "solve",
    reason === undefined && event !== undefined
      ? { content: solved.text, information: event, control: event }
      : undefined,
  );
  const values = call.state === "ready" ? eventValuesOf(call.document) : undefined;
  const note = informationNote(solved);

  return (
    <section className="tree-events" aria-labelledby={`${id}-title`} data-testid="tree-events">
      <h2 id={`${id}-title`}>Value of information and control</h2>
      {reason !== undefined ? (
        <p className="muted not-applicable" data-testid="tree-events-empty">
          {reason}
        </p>
      ) : (
        <>
          <p className="muted small">
            Information: what it would be worth to know the outcome of an event before deciding.
            Control: what it would be worth to choose its outcome. Both are differences from the
            value of the tree as it is, in the direction of its objective.
          </p>
          <div className="field">
            <label htmlFor={`${id}-event`}>Event</label>
            <select
              id={`${id}-event`}
              value={event}
              onChange={(e) => {
                setChosen(e.target.value);
              }}
            >
              {solved.events.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
          <div
            className="section-content"
            data-state={call.state}
            aria-busy={call.state === "loading"}
            aria-live="polite"
          >
            {call.state === "loading" && (
              <p className="muted">Solving the tree for each outcome…</p>
            )}
            {call.state === "failed" && (
              <p className="error-text" role="alert">
                The engine could not answer: {call.message}
              </p>
            )}
            {values && (
              <>
                <dl className="tree-numbers">
                  <div>
                    <dt>Value of information on {values.event}</dt>
                    <dd data-testid="tree-information">{number(values.information.difference)}</dd>
                  </div>
                  <div>
                    <dt>Value of control of {values.event}</dt>
                    <dd data-testid="tree-control">{number(values.control.difference)}</dd>
                  </div>
                </dl>
                <p>
                  Knowing {values.event} before deciding gives {number(values.information.with)} in
                  place of {number(values.information.without)}. Choosing its outcome, the best is{" "}
                  {values.control.best}, with {number(values.control.with)}.
                </p>
                {note && <p className="muted small">{note}</p>}
                <div className="table-wrap">
                  <table className="summary" aria-label={`Outcomes of ${values.event}`}>
                    <thead>
                      <tr>
                        <th scope="col">Outcome</th>
                        <th scope="col">Probability</th>
                        <th scope="col">Value with the event fixed to it</th>
                      </tr>
                    </thead>
                    <tbody>
                      {values.outcomes.map((row) => (
                        <tr key={row.outcome}>
                          <th scope="row">{row.outcome}</th>
                          <td>{number(row.probability)}</td>
                          <td>{number(row.value)}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}
          </div>
        </>
      )}
    </section>
  );
}

function TreeDownloads({ engine, solved }: { engine: Engine | undefined; solved: Solved }) {
  const id = useId();
  const [report, setReport] = useState<
    { state: "idle" | "making" } | { state: "failed"; message: string }
  >({
    state: "idle",
  });

  function downloadReport() {
    if (!engine) return;
    setReport({ state: "making" });
    engine.execute("report", { content: solved.text }).then(
      (document) => {
        saveFile(
          treeFileName(solved, "report", "html"),
          typeof document.html === "string" ? document.html : "",
          TYPES.html,
        );
        setReport({ state: "idle" });
      },
      (error: unknown) => {
        setReport({
          state: "failed",
          message: error instanceof Error ? error.message : String(error),
        });
      },
    );
  }

  return (
    <section className="tree-downloads" aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>Download</h2>
      <p className="muted small">
        The files are made in this page and saved by the browser; nothing is sent anywhere. They are
        of the solved text.
      </p>
      <div className="actions">
        <button
          type="button"
          className="secondary"
          data-testid="tree-download-yaml"
          onClick={() => {
            saveFile(fileName(solved.text), solved.text, TYPES.yaml);
          }}
        >
          Tree (YAML)
        </button>
        <button
          type="button"
          className="secondary"
          data-testid="tree-download-svg"
          onClick={() => {
            saveFile(treeFileName(solved, "tree", "svg"), solved.drawing, TYPES.svg);
          }}
        >
          Drawing (SVG)
        </button>
        <button
          type="button"
          className="secondary"
          data-testid="tree-download-report"
          disabled={!engine || report.state === "making"}
          onClick={downloadReport}
        >
          {report.state === "making" ? "Making the report…" : "Report (HTML)"}
        </button>
      </div>
      {report.state === "failed" && (
        <p className="error-text" role="alert">
          The report could not be made: {report.message}
        </p>
      )}
    </section>
  );
}
