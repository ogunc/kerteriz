// The Data tab: the data files of this visit and the examples' data files, a drop area with an
// "Add file" button, and the file chosen in the list. Files are read where they are, in this
// browser: they are mounted in the engine, never uploaded and never stored.

import { useId, useRef, useState, type DragEvent, type ReactNode } from "react";
import type { Entry } from "../data/files";
import { ACCEPT, LIMIT_BYTES, NOTICE_BYTES } from "../data/rules";
import { fileSize, megabytes } from "../format";
import type { DataFiles } from "./useDataFiles";

/** The counts an inspection found, shown in the list once a file is inspected. */
export interface Counts {
  rows: number;
  columns: number;
}

export function DataTab({
  files,
  selected,
  onSelect,
  counts,
  children,
}: {
  files: DataFiles;
  selected: string | undefined;
  onSelect: (id: string) => void;
  /** the counts of each inspected file, by entry id */
  counts: Record<string, Counts>;
  /** what is shown of the file chosen */
  children?: ReactNode;
}) {
  const id = useId();
  const picker = useRef<HTMLInputElement>(null);
  // the missing entry the picker attaches a file to, if any
  const into = useRef<string | undefined>(undefined);
  const [over, setOver] = useState(false);
  const { entries, announcement } = files;

  function pick(target?: string) {
    into.current = target;
    picker.current?.click();
  }

  function dragOver(event: DragEvent<HTMLDivElement>) {
    if (!event.dataTransfer.types.includes("Files")) return;
    setOver(true);
  }

  return (
    <section className="panel" aria-labelledby={`${id}-title`}>
      <h1 id={`${id}-title`}>Data files</h1>
      <p className="muted">
        Files are read in this browser, on your computer: they are not uploaded anywhere. CSV and
        Parquet files up to {megabytes(LIMIT_BYTES)}; above {megabytes(NOTICE_BYTES)} some analyses
        may run out of memory.
      </p>
      <div
        className="drop-area"
        data-over={over}
        data-testid="drop-area"
        onDragEnter={dragOver}
        onDragOver={dragOver}
        onDragLeave={() => {
          setOver(false);
        }}
        onDrop={() => {
          setOver(false);
        }}
      >
        <p>Drop CSV or Parquet files anywhere on the page, or</p>
        <button
          type="button"
          onClick={() => {
            pick();
          }}
        >
          Add file…
        </button>
        <input
          ref={picker}
          type="file"
          multiple
          accept={ACCEPT}
          hidden
          data-testid="data-file"
          onChange={(event) => {
            const chosen = [...(event.target.files ?? [])];
            // clear it, so choosing the same file again fires a change
            event.target.value = "";
            const added = files.add(chosen, into.current);
            into.current = undefined;
            if (added !== undefined) onSelect(added);
          }}
        />
      </div>
      <div role="status" className="announcement" data-testid="data-status">
        {announcement?.kind === "status" ? announcement.text : ""}
      </div>
      <div role="alert" className="announcement error-text" data-testid="data-alert">
        {announcement?.kind === "alert" ? announcement.text : ""}
      </div>
      <div className="table-wrap" role="region" aria-label="Data files" tabIndex={0}>
        <table className="summary files" data-testid="files">
          <caption>Data files: the examples and the files you add</caption>
          <thead>
            <tr>
              <th scope="col">file</th>
              <th scope="col">kind</th>
              <th scope="col">size</th>
              <th scope="col">rows</th>
              <th scope="col">columns</th>
              <th scope="col">
                <span className="visually-hidden">actions</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {entries.map((entry) => (
              <FileRow
                key={entry.id}
                entry={entry}
                chosen={entry.id === selected}
                counts={counts[entry.id]}
                onSelect={() => {
                  onSelect(entry.id);
                }}
                onRemove={() => {
                  files.remove(entry.id);
                }}
                onAttachAgain={() => {
                  pick(entry.id);
                }}
              />
            ))}
          </tbody>
        </table>
      </div>
      {children}
    </section>
  );
}

function FileRow({
  entry,
  chosen,
  counts,
  onSelect,
  onRemove,
  onAttachAgain,
}: {
  entry: Entry;
  chosen: boolean;
  counts: Counts | undefined;
  onSelect: () => void;
  onRemove: () => void;
  onAttachAgain: () => void;
}) {
  const readable = entry.state === "attached" || entry.state === "example";
  return (
    <tr data-testid="file-row" data-name={entry.name} data-state={entry.state} data-chosen={chosen}>
      <th scope="row">
        {readable ? (
          <button
            type="button"
            className="link-button"
            aria-pressed={chosen}
            onClick={onSelect}
            title="Show this file"
          >
            {entry.name}
          </button>
        ) : (
          entry.name
        )}
      </th>
      <td>{kindText(entry)}</td>
      <td>{entry.state === "missing" ? "" : fileSize(entry.size)}</td>
      <td data-testid="file-rows">{counts ? counts.rows.toLocaleString("en") : ""}</td>
      <td data-testid="file-columns">{counts ? String(counts.columns) : ""}</td>
      <td className="row-actions-cell">
        {entry.state === "missing" && (
          <button type="button" className="secondary" onClick={onAttachAgain}>
            Attach again…
          </button>
        )}
        {entry.state !== "example" && (
          <button
            type="button"
            className="secondary"
            onClick={onRemove}
            aria-label={`Remove ${entry.name}`}
          >
            Remove
          </button>
        )}
      </td>
    </tr>
  );
}

function kindText(entry: Entry): string {
  switch (entry.state) {
    case "example":
      return `${entry.format === "csv" ? "CSV" : "Parquet"}, example`;
    case "attached":
      return entry.format === "csv" ? "CSV" : "Parquet";
    case "attaching":
      return "attaching…";
    case "missing":
      return "missing: not attached in this visit";
  }
}
