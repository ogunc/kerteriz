// The Download menu of the Results tab: the HTML report of the run, the summary and the
// samples as CSV, and the model as YAML; and the SVG button of each chart. The files are made
// in the page (the engine writes the report and the samples from the saved run) and saved
// through the browser's download; nothing is sent anywhere.
//
// The menu follows the WAI-ARIA menu button pattern: Enter, Space or Arrow Down opens it on
// the first item, Arrow Up on the last; the arrow keys, Home and End move between the items;
// Escape closes it and gives the focus back to the button.

import { useEffect, useId, useRef, useState, type KeyboardEvent } from "react";
import {
  DEFAULT_LIMIT,
  downloadName,
  parseLimit,
  sampleNotice,
  saveFile,
  sizeText,
  summaryCsv,
  TYPES,
} from "../downloads";
import type { Engine } from "../engine/engine";
import { RUN_FOLDER } from "./ResultSections";

export interface DownloadContext {
  engine: Engine | undefined;
  model: string | undefined;
  seed: number | undefined;
  /** the rows and the columns of the samples */
  rows: number;
  columns: number;
  summary: Record<string, unknown>[];
  /** the model text that was run */
  text: string | undefined;
  /** the folder of the run; the Results tab's by default */
  folder?: string;
  /** what the text is, for its menu item and file name: a model by default, or a schedule */
  file?: "model" | "schedule";
}

type Item = "report" | "summary" | "samples" | "model";

function itemsOf(file: "model" | "schedule"): { key: Item; label: string }[] {
  return [
    { key: "report", label: "Report (HTML)" },
    { key: "summary", label: "Summary (CSV)" },
    { key: "samples", label: "Samples (CSV)" },
    { key: "model", label: file === "schedule" ? "Schedule (YAML)" : "Model (YAML)" },
  ];
}

type Saved =
  | { state: "idle" }
  | { state: "working"; what: string }
  | { state: "saved"; name: string; bytes: number }
  | { state: "failed"; message: string };

export function DownloadMenu({ context }: { context: DownloadContext }) {
  const id = useId();
  const ITEMS = itemsOf(context.file ?? "model");
  const folder = context.folder ?? RUN_FOLDER;
  const [open, setOpen] = useState(false);
  const [asking, setAsking] = useState(false);
  const [saved, setSaved] = useState<Saved>({ state: "idle" });
  const button = useRef<HTMLButtonElement>(null);
  const items = useRef<(HTMLButtonElement | null)[]>([]);
  const [focusAt, setFocusAt] = useState<number>();
  const menu = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (open && focusAt !== undefined) items.current[focusAt]?.focus();
  }, [open, focusAt]);

  // a click outside the open menu closes it
  useEffect(() => {
    if (!open) return;
    function outside(event: MouseEvent) {
      const target = event.target as Node;
      if (!menu.current?.contains(target) && !button.current?.contains(target)) setOpen(false);
    }
    document.addEventListener("mousedown", outside);
    return () => {
      document.removeEventListener("mousedown", outside);
    };
  }, [open]);

  function openAt(index: number) {
    setOpen(true);
    setFocusAt(index);
  }

  function close() {
    setOpen(false);
    setFocusAt(undefined);
    button.current?.focus();
  }

  function buttonKey(event: KeyboardEvent<HTMLButtonElement>) {
    if (event.key === "ArrowDown" || event.key === "Enter" || event.key === " ") {
      event.preventDefault();
      openAt(0);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      openAt(ITEMS.length - 1);
    }
  }

  function menuKey(event: KeyboardEvent<HTMLDivElement>) {
    const at = focusAt ?? 0;
    const moves: Record<string, number> = {
      ArrowDown: (at + 1) % ITEMS.length,
      ArrowUp: (at - 1 + ITEMS.length) % ITEMS.length,
      Home: 0,
      End: ITEMS.length - 1,
    };
    if (event.key === "Escape") {
      event.preventDefault();
      close();
      return;
    }
    if (event.key === "Tab") {
      setOpen(false);
      return;
    }
    const to = moves[event.key];
    if (to === undefined) return;
    event.preventDefault();
    setFocusAt(to);
  }

  async function produce(item: Item, limit?: number) {
    const { engine, model, seed } = context;
    const name = (what: string, extension: string) => downloadName(model, seed, what, extension);
    setSaved({ state: "working", what: ITEMS.find((i) => i.key === item)?.label ?? item });
    try {
      let file: { name: string; text: string; type: string };
      if (item === "summary") {
        file = { name: name("summary", "csv"), text: summaryCsv(context.summary), type: TYPES.csv };
      } else if (item === "model") {
        file = {
          name: name(context.file ?? "model", "yaml"),
          text: context.text ?? "",
          type: TYPES.yaml,
        };
      } else {
        if (!engine) throw new Error("the engine is not ready");
        if (item === "report") {
          const answer = await engine.execute("report", { source: folder });
          file = { name: name("report", "html"), text: String(answer.html), type: TYPES.html };
        } else {
          const args: Record<string, unknown> = { folder };
          if (limit !== undefined) args.limit = limit;
          const answer = await engine.execute("export_samples", args);
          const what =
            answer.rows === answer.total ? "samples" : `samples-first${String(answer.rows)}`;
          file = { name: name(what, "csv"), text: String(answer.csv), type: TYPES.csv };
        }
      }
      saveFile(file.name, file.text, file.type);
      setSaved({ state: "saved", name: file.name, bytes: new Blob([file.text]).size });
    } catch (error) {
      setSaved({
        state: "failed",
        message: error instanceof Error ? error.message : String(error),
      });
    }
  }

  function choose(item: Item) {
    close();
    if (item === "samples" && sampleNotice(context.rows, context.columns) !== undefined) {
      setAsking(true);
      return;
    }
    setAsking(false);
    void produce(item);
  }

  return (
    <div className="download">
      <button
        ref={button}
        type="button"
        id={`${id}-button`}
        className="secondary"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={`${id}-menu`}
        onClick={() => {
          if (open) close();
          else openAt(0);
        }}
        onKeyDown={buttonKey}
      >
        Download <span aria-hidden="true">▾</span>
      </button>
      {open && (
        <div
          ref={menu}
          id={`${id}-menu`}
          role="menu"
          aria-labelledby={`${id}-button`}
          className="download-menu"
          onKeyDown={menuKey}
        >
          {ITEMS.map((item, index) => (
            <button
              key={item.key}
              ref={(element) => {
                items.current[index] = element;
              }}
              type="button"
              role="menuitem"
              tabIndex={focusAt === index ? 0 : -1}
              data-item={item.key}
              disabled={item.key === "model" && context.text === undefined}
              onClick={() => {
                choose(item.key);
              }}
            >
              {item.label}
            </button>
          ))}
        </div>
      )}
      {asking && (
        <LargeSamples
          rows={context.rows}
          columns={context.columns}
          onAll={() => {
            setAsking(false);
            void produce("samples");
          }}
          onFirst={(limit) => {
            setAsking(false);
            void produce("samples", limit);
          }}
          onCancel={() => {
            setAsking(false);
            button.current?.focus();
          }}
        />
      )}
      <p
        className="download-status muted small"
        role="status"
        data-testid="download-status"
        data-state={saved.state}
      >
        {saved.state === "working" && `Making ${saved.what}…`}
        {saved.state === "saved" && `Saved ${saved.name} (${sizeText(saved.bytes)}).`}
        {saved.state === "failed" && `The download failed: ${saved.message}`}
      </p>
    </div>
  );
}

function LargeSamples({
  rows,
  columns,
  onAll,
  onFirst,
  onCancel,
}: {
  rows: number;
  columns: number;
  onAll: () => void;
  onFirst: (limit: number) => void;
  onCancel: () => void;
}) {
  const id = useId();
  const [limitText, setLimitText] = useState(String(Math.min(DEFAULT_LIMIT, rows)));
  const limit = parseLimit(limitText, rows);
  const first = useRef<HTMLButtonElement>(null);
  useEffect(() => {
    first.current?.focus();
  }, []);
  return (
    <div
      className="large-samples"
      role="group"
      aria-labelledby={`${id}-notice`}
      data-testid="large-samples"
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          onCancel();
        }
      }}
    >
      <p id={`${id}-notice`}>{sampleNotice(rows, columns)}</p>
      <div className="controls">
        <div className="field">
          <label htmlFor={`${id}-limit`}>Rows</label>
          <input
            id={`${id}-limit`}
            inputMode="numeric"
            value={limitText}
            aria-invalid={!limit.ok}
            aria-describedby={limit.ok ? undefined : `${id}-problem`}
            onChange={(event) => {
              setLimitText(event.target.value);
            }}
          />
          {!limit.ok && (
            <span id={`${id}-problem`} className="error-text">
              {limit.problem}
            </span>
          )}
        </div>
        <button
          ref={first}
          type="button"
          disabled={!limit.ok}
          onClick={() => {
            if (limit.ok) onFirst(limit.value);
          }}
        >
          Download the first {limit.ok ? limit.value.toLocaleString("en-US") : "…"} rows
        </button>
        <button type="button" className="secondary" onClick={onAll}>
          Download all {rows.toLocaleString("en-US")} rows
        </button>
        <button type="button" className="secondary" onClick={onCancel}>
          Cancel
        </button>
      </div>
    </div>
  );
}

/** The small button of a chart that saves it as an SVG file. */
export function SvgButton({
  svg,
  what,
  model,
  seed,
}: {
  svg: string;
  what: string;
  model: string | undefined;
  seed: number | undefined;
}) {
  const name = downloadName(model, seed, what, "svg");
  return (
    <button
      type="button"
      className="secondary small-button"
      data-testid="svg-download"
      aria-label={`Download this chart as SVG (${name})`}
      onClick={() => {
        saveFile(name, svg, TYPES.svg);
      }}
    >
      SVG
    </button>
  );
}
