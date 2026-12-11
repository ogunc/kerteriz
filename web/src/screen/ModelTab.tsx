// The Model tab: the model in the Form or the Text view, with its examples menu, Open and
// Download. The tree and schedule screens use it too, with the text only. The examples menu
// lists the example models, decision trees and schedules: opening one of another kind switches
// the screens.

import { useId, useRef, useState, type ReactNode } from "react";
import type { ExampleFile } from "../engine/engine";
import type { View } from "../view";
import { ModelEditor } from "./ModelEditor";

export function ModelTab({
  text,
  onText,
  examples,
  canReadExamples,
  onExample,
  onOpen,
  downloadName,
  onDownload,
  children,
  editorProps,
  view = "text",
  onView,
  form,
  title = "Model file",
  editorLabel = "Model YAML",
  startExample = "project_cost",
}: {
  title?: string;
  editorLabel?: string;
  /** the name of the example the menu shows first */
  startExample?: string;
  text: string;
  onText: (text: string) => void;
  examples: ExampleFile[];
  /** false while the engine, which holds the examples, is loading */
  canReadExamples: boolean;
  /** replaces the text with an example's, asking first when it would lose unsaved text */
  onExample: (example: ExampleFile) => void;
  /** replaces the text with an opened file's, asking first likewise */
  onOpen: (file: File) => void;
  /** the file name Download gives */
  downloadName: string;
  /** called once the text is handed to the browser as a download */
  onDownload: () => void;
  /** what follows the editor: the validation status and the run controls */
  children?: ReactNode;
  editorProps?: { markedLine?: number | undefined; describedBy?: string };
  /** which view shows the model */
  view?: View;
  onView?: (view: View) => void;
  /** the Form view, shown instead of the text in the form view */
  form?: ReactNode;
}) {
  const id = useId();
  const models = examples.filter((example) => example.kind === "model");
  const trees = examples.filter((example) => example.kind === "tree");
  const schedules = examples.filter((example) => example.kind === "schedule");
  const listed = [...models, ...trees, ...schedules];
  const [example, setExample] = useState(
    () => (listed.find((m) => shownName(m) === startExample) ?? listed[0])?.path ?? "",
  );
  const picker = useRef<HTMLInputElement>(null);

  function download() {
    const url = URL.createObjectURL(new Blob([text], { type: "application/yaml" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = downloadName;
    document.body.append(link);
    link.click();
    link.remove();
    // the download has its own copy by now
    setTimeout(() => {
      URL.revokeObjectURL(url);
    }, 0);
    onDownload();
  }

  return (
    <section className="panel" aria-labelledby={`${id}-title`}>
      <h1 id={`${id}-title`}>{title}</h1>
      <div className="toolbar" role="group" aria-label={title}>
        <div className="field">
          <label htmlFor={`${id}-example`}>Example</label>
          <div className="inline">
            <select
              id={`${id}-example`}
              value={example}
              onChange={(event) => {
                setExample(event.target.value);
              }}
            >
              {(
                [
                  ["Models", models],
                  ["Decision trees", trees],
                  ["Schedules", schedules],
                ] as const
              ).map(
                ([group, items]) =>
                  items.length > 0 && (
                    <optgroup key={group} label={group}>
                      {items.map((item) => (
                        <option key={item.path} value={item.path}>
                          {shownName(item)}
                        </option>
                      ))}
                    </optgroup>
                  ),
              )}
            </select>
            <button
              type="button"
              className="secondary"
              disabled={example === "" || !canReadExamples}
              onClick={() => {
                const chosen = listed.find((m) => m.path === example);
                if (chosen) onExample(chosen);
              }}
            >
              Start from example
            </button>
          </div>
        </div>
        <div className="actions">
          <button
            type="button"
            className="secondary"
            onClick={() => {
              picker.current?.click();
            }}
          >
            Open file…
          </button>
          <input
            ref={picker}
            type="file"
            accept=".yaml,.yml,application/yaml,text/yaml,text/plain"
            hidden
            data-testid="open-file"
            onChange={(event) => {
              const file = event.target.files?.[0];
              // clear it, so opening the same file again fires a change
              event.target.value = "";
              if (file) onOpen(file);
            }}
          />
          <button type="button" className="secondary" onClick={download}>
            Download
          </button>
        </div>
      </div>
      {onView && (
        <fieldset className="view-switch">
          <legend>View</legend>
          {(["form", "text"] as const).map((v) => (
            <label key={v}>
              <input
                type="radio"
                name={`${id}-view`}
                value={v}
                checked={view === v}
                onChange={() => {
                  onView(v);
                }}
              />
              {v === "form" ? "Form" : "Text"}
            </label>
          ))}
        </fieldset>
      )}
      {view === "form" && form !== undefined ? (
        form
      ) : (
        <>
          <label htmlFor={`${id}-text`} className="editor-label">
            {editorLabel}
          </label>
          <p id={`${id}-keys`} className="hint">
            Tab inserts two spaces. Press Escape, then Tab, to move on from the editor. The text is
            kept in this browser only.
          </p>
          <ModelEditor
            id={`${id}-text`}
            value={text}
            onChange={onText}
            markedLine={editorProps?.markedLine}
            describedBy={[`${id}-keys`, editorProps?.describedBy].filter(Boolean).join(" ")}
          />
        </>
      )}
      {children}
    </section>
  );
}

/**
 * An example's name in the menu: a tree or schedule example by its folder, such as
 * drill_or_not or small_build.
 */
function shownName(example: ExampleFile): string {
  if (example.kind === "tree") return example.name.replace(/\/tree$/, "");
  if (example.kind === "schedule") return example.name.replace(/\/schedule$/, "");
  return example.name;
}
