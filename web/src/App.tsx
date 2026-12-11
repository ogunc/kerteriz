import { useCallback, useEffect, useId, useReducer, useRef, useState } from "react";
import markDark from "../../assets/brand/kerteriz-mark-dark.svg";
import markLight from "../../assets/brand/kerteriz-mark.svg";
import {
  EngineError,
  type Engine,
  type EngineInfo,
  type EngineKind,
  type Progress,
} from "./engine/engine";
import { MODEL_FOLDER } from "./engine/protocol";
import { startEngine } from "./engine/select";
import { browserDraftStore, type DraftStore } from "./draft";
import { browserNameStore, type NameStore } from "./data/remembered";
import { screenFor, type Screen } from "./fileKind";
import { megabytes } from "./format";
import { fileName } from "./modelText";
import { fromAnswer } from "./validation";
import { blockedBecause, DEFAULT_SETTINGS, IDLE, parseSettings, runReducer } from "./run";
import type { CatalogType } from "./form/document";
import type { FittedInput } from "./form/fitted";
import { DataFileView } from "./screen/DataFileView";
import { DataTab, type Counts } from "./screen/DataTab";
import { FormView } from "./screen/FormView";
import { ModelTab } from "./screen/ModelTab";
import { RUN_FOLDER, ResultsTab } from "./screen/ResultsTab";
import { RunControls } from "./screen/RunControls";
import { ScheduleScreens } from "./screen/ScheduleScreens";
import { Tabs } from "./screen/Tabs";
import { TreeScreens } from "./screen/TreeScreens";
import { useDataFiles } from "./screen/useDataFiles";
import { useInspections } from "./screen/useInspections";
import { useValidation, type Known } from "./screen/useValidation";
import { ValidationStatus } from "./screen/ValidationStatus";
import { browserViewStore, type View, type ViewStore } from "./view";

type Load =
  | { state: "loading"; progress: Progress | undefined }
  | { state: "failed"; error: EngineError }
  | { state: "ready"; info: EngineInfo; engine: Engine };

type TabKey = "model" | "results" | "data";

const STARTING_EXAMPLE = "project_cost";

const REPLACE_QUESTION =
  "Replace the text in the editor? The changes you have not downloaded will be lost.";

export function App({
  start = startEngine,
  drafts = defaultDrafts,
  views = defaultViews,
  names = defaultNames,
  confirm = (question: string) => window.confirm(question),
}: {
  start?: () => Engine;
  drafts?: DraftStore;
  views?: ViewStore;
  names?: NameStore;
  confirm?: (question: string) => boolean;
}) {
  const [load, setLoad] = useState<Load>({ state: "loading", progress: undefined });
  const [attempt, setAttempt] = useState(0);
  // where the engine runs, known as soon as it starts
  const [kind, setKind] = useState<EngineKind>();
  // what the engine said when it was last ready: kept while it reloads after a Stop
  const [info, setInfo] = useState<EngineInfo>();
  // the model text; undefined until the starting example is read, when there is no draft
  const [text, setText] = useState<string | undefined>(() => drafts.load());
  // the text as last started, opened or downloaded: what Download or the file already holds
  const [saved, setSaved] = useState<string>();
  const [tab, setTab] = useState<TabKey>("model");
  const [settings, setSettings] = useState(DEFAULT_SETTINGS);
  const [run, dispatch] = useReducer(runReducer, IDLE);
  const runs = useRef(0);
  const [view, setView] = useState<View>(() => views.load());
  // the distribution types, from the engine once it is ready; kept while it reloads
  const [catalog, setCatalog] = useState<CatalogType[]>();
  // which screens fit the text: a model's, a decision tree's or a schedule's, kept while the
  // kind is unclear
  const [screen, setScreen] = useState<Screen>(() => screenFor(text, "model"));
  const nextScreen = screenFor(text, screen);
  if (nextScreen !== screen) setScreen(nextScreen);

  useEffect(() => {
    const engine = start();
    const stop = engine.onProgress((progress) => {
      setKind(engine.kind);
      setLoad((load) => (load.state === "loading" ? { state: "loading", progress } : load));
    });
    engine.ready.then(
      (info) => {
        setLoad({ state: "ready", info, engine });
        setInfo(info);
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
  const examples = info?.examples;
  const files = useDataFiles(engine, info?.dataFiles, names);
  const [chosenFile, setChosenFile] = useState<string>();
  // after a Stop in the Data tab, nothing there starts again until asked
  const [dataHeld, setDataHeld] = useState(false);
  const addFiles = files.add;
  const chosenEntry = files.entries.find((e) => e.id === chosenFile);
  const inspections = useInspections(engine, chosenEntry, dataHeld);
  const counts: Record<string, Counts> = {};
  for (const [key, found] of Object.entries(inspections)) {
    if (found.state === "ready") {
      counts[key] = { rows: found.inspection.rows, columns: found.inspection.columns.length };
    }
  }
  const chooseFile = useCallback((id: string) => {
    setChosenFile(id);
    setDataHeld(false);
  }, []);

  // files dropped anywhere on the page go to the Data tab
  useEffect(() => {
    const carriesFiles = (event: DragEvent) => event.dataTransfer?.types.includes("Files") ?? false;
    const over = (event: DragEvent) => {
      if (carriesFiles(event)) event.preventDefault();
    };
    const drop = (event: DragEvent) => {
      if (!carriesFiles(event)) return;
      event.preventDefault();
      const dropped = [...(event.dataTransfer?.files ?? [])];
      if (!dropped.length) return;
      const added = addFiles(dropped);
      setTab("data");
      if (added !== undefined) chooseFile(added);
    };
    window.addEventListener("dragover", over);
    window.addEventListener("drop", drop);
    return () => {
      window.removeEventListener("dragover", over);
      window.removeEventListener("drop", drop);
    };
  }, [addFiles, chooseFile]);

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

  useEffect(() => {
    if (!engine || catalog) return;
    let current = true;
    engine.execute("distribution_catalog").then(
      (answer) => {
        if (current) setCatalog(answer.types as CatalogType[]);
      },
      () => undefined,
    );
    return () => {
      current = false;
    };
  }, [engine, catalog]);

  // the files the engine can read now: a model that names one is checked again when they change
  const filesKey = files.entries
    .map((e) => (e.state === "attached" ? e.path : ""))
    .filter(Boolean)
    .join("|");
  // the validation that came with the text of the last form change, and the files then
  const [known, setKnown] = useState<Known & { files: string }>();
  const checked = useValidation(
    engine,
    screen === "model" ? text : undefined,
    known?.files === filesKey ? known : undefined,
    filesKey,
  );
  // an input fitted in the Data tab, added by the Form view
  const [pending, setPending] = useState<{ id: number; input: FittedInput }>();
  const fits = useRef(0);
  const statusId = useId();
  const parsed = parseSettings(settings);
  const blocked = blockedBecause(engine !== undefined, checked, run, parsed);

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

  function simulate() {
    if (blocked !== undefined || !engine || text === undefined || !parsed.ok) return;
    const id = ++runs.current;
    const started = performance.now();
    dispatch({ type: "start", id, at: started });
    setTab("results");
    const ran = text;
    engine
      .execute("simulate", {
        content: text,
        base_dir: MODEL_FOLDER,
        ...parsed.args,
        save: RUN_FOLDER,
      })
      .then(
        (document) => {
          const seconds = (performance.now() - started) / 1000;
          dispatch({ type: "finish", id, result: { document, seconds, text: ran } });
        },
        (error: unknown) => {
          const { type, message } = asEngineError(error);
          dispatch({ type: "fail", id, error: { type, message } });
        },
      );
  }

  /** Ends the engine and loads a new one: the only way to stop work in progress. */
  function restartEngine() {
    setLoad({ state: "loading", progress: undefined });
    setAttempt((n) => n + 1);
  }

  /** Ends a run by ending the engine, then loads a new one. */
  function stop() {
    dispatch({ type: "stop" });
    restartEngine();
  }

  const workspace = info !== undefined && text !== undefined;
  const versions = info && (
    <p className="muted small">
      kerteriz {info.kerteriz}, Python {info.python}
      {info.pyodide ? `, Pyodide ${info.pyodide}` : ""}
      {info.root ? `. Folder: ${info.root}` : ""}
    </p>
  );

  return (
    <>
      <header className="header">
        <picture>
          <source srcSet={markDark} media="(prefers-color-scheme: dark)" />
          <img src={markLight} alt="" width={40} height={40} />
        </picture>
        <span className="name">kerteriz</span>
        <span className="tagline">risk and decision analysis</span>
        {kind && (
          <span className="engine-label" data-testid="engine-label" data-engine={kind}>
            {kind === "local" ? "Engine: local, on this computer" : "Engine: in this browser"}
          </span>
        )}
      </header>
      <main className="main">
        {load.state === "loading" && (
          <Loading progress={load.progress} again={info !== undefined} kind={kind} />
        )}
        {load.state === "failed" && (
          <Failed
            error={load.error}
            onRetry={() => {
              setLoad({ state: "loading", progress: undefined });
              setAttempt((n) => n + 1);
            }}
          />
        )}
        {workspace && screen === "tree" && (
          <TreeScreens
            engine={engine}
            text={text}
            onText={edit}
            examples={info.examples}
            onExample={(example) => {
              void engine?.readFile(example.path, "utf8").then(replace, () => undefined);
            }}
            onOpen={(file) => {
              void file.text().then(replace, () => undefined);
            }}
            onDownload={() => {
              setSaved(text);
            }}
            footer={versions}
          />
        )}
        {workspace && screen === "schedule" && (
          <ScheduleScreens
            engine={engine}
            text={text}
            onText={edit}
            examples={info.examples}
            onExample={(example) => {
              void engine?.readFile(example.path, "utf8").then(replace, () => undefined);
            }}
            onOpen={(file) => {
              void file.text().then(replace, () => undefined);
            }}
            onDownload={() => {
              setSaved(text);
            }}
            onStop={restartEngine}
            footer={versions}
          />
        )}
        {workspace && screen === "model" && (
          <Tabs<TabKey>
            label="Model, results and data"
            selected={tab}
            onSelect={setTab}
            tabs={[
              {
                key: "model",
                label: "Model",
                panel: (
                  <ModelTab
                    text={text}
                    onText={edit}
                    examples={info.examples}
                    canReadExamples={engine !== undefined}
                    onExample={(example) => {
                      void engine?.readFile(example.path, "utf8").then(replace, () => undefined);
                    }}
                    onOpen={(file) => {
                      void file.text().then(replace, () => undefined);
                    }}
                    downloadName={fileName(text)}
                    onDownload={() => {
                      setSaved(text);
                    }}
                    view={view}
                    onView={(next) => {
                      setView(next);
                      views.save(next);
                    }}
                    form={
                      <FormView
                        engine={engine}
                        text={text}
                        catalog={catalog}
                        validation={checked.validation}
                        onText={(next, answer) => {
                          setKnown({ text: next, validation: fromAnswer(answer), files: filesKey });
                          edit(next);
                        }}
                        onShowText={() => {
                          setView("text");
                          views.save("text");
                        }}
                        confirm={confirm}
                        pending={pending}
                        onPendingDone={(done) => {
                          setPending((p) => (p?.id === done ? undefined : p));
                        }}
                      />
                    }
                    editorProps={{
                      markedLine:
                        checked.validation.state === "invalid"
                          ? checked.validation.line
                          : undefined,
                      describedBy: statusId,
                    }}
                  >
                    <ValidationStatus id={statusId} checked={checked} />
                    <RunControls
                      settings={settings}
                      onSettings={setSettings}
                      blocked={blocked}
                      onRun={simulate}
                    />
                    {versions}
                  </ModelTab>
                ),
              },
              {
                key: "results",
                label: run.phase === "running" ? "Results (running)" : "Results",
                panel: (
                  <ResultsTab
                    state={run}
                    engine={engine}
                    onStop={stop}
                    onUseSeed={(seed) => {
                      setSettings((s) => ({ ...s, seed: String(seed) }));
                      setTab("model");
                    }}
                  />
                ),
              },
              {
                key: "data",
                label: "Data",
                panel: (
                  <DataTab
                    files={files}
                    selected={chosenFile}
                    onSelect={chooseFile}
                    counts={counts}
                  >
                    {chosenEntry && chosenEntry.state !== "missing" && (
                      <DataFileView
                        key={chosenEntry.id}
                        entry={chosenEntry}
                        engine={engine}
                        inspection={inspections[chosenEntry.id]}
                        held={dataHeld}
                        onStop={() => {
                          setDataHeld(true);
                          stop();
                        }}
                        onAgain={() => {
                          setDataHeld(false);
                        }}
                        text={text}
                        onUse={(input) => {
                          setPending({ id: ++fits.current, input });
                          setView("form");
                          views.save("form");
                          setTab("model");
                        }}
                      />
                    )}
                  </DataTab>
                ),
              },
            ]}
          />
        )}
      </main>
    </>
  );
}

const defaultDrafts = browserDraftStore();
const defaultViews = browserViewStore();
const defaultNames = browserNameStore();

function asEngineError(error: unknown): EngineError {
  if (error instanceof EngineError) return error;
  return new EngineError("Error", error instanceof Error ? error.message : String(error));
}

function Loading({
  progress,
  again,
  kind,
}: {
  progress: Progress | undefined;
  again: boolean;
  kind: EngineKind | undefined;
}) {
  const id = useId();
  const stage = progress?.stage ?? "Starting the engine";
  const local = kind === "local";
  return (
    <section className="panel" aria-labelledby={`${id}-title`}>
      <h1 id={`${id}-title`}>{again ? "Loading the engine again" : "Loading the engine"}</h1>
      <p>
        {again
          ? "Stopping a run ends the engine; a new one is loading. You can edit the model meanwhile."
          : local
            ? "The local engine is starting: this computer's Python runs the analyses."
            : "The kerteriz engine runs in this page. The first visit downloads it; your " +
              "browser keeps it for the next one."}
      </p>
      <label htmlFor={`${id}-bar`} className="stage">
        {stage}
      </label>
      <progress id={`${id}-bar`} max={1} value={progress?.fraction ?? 0} />
      <p className="muted" aria-live="polite">
        {progress && progress.total > 0
          ? `${megabytes(progress.loaded)} of ${megabytes(progress.total)} downloaded`
          : local
            ? "Nothing to download"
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
