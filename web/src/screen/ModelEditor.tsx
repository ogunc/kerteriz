// A plain text editor for model YAML: a textarea with a line number gutter, no editor library.
//
// Tab inserts two spaces (YAML indents with spaces). So that Tab never traps keyboard users,
// Escape releases it: the next Tab moves the focus on, as everywhere else.

import { useMemo, useRef, useState, type KeyboardEvent } from "react";

const INDENT = "  ";

export function ModelEditor({
  id,
  value,
  onChange,
  markedLine,
  describedBy,
}: {
  id: string;
  value: string;
  onChange: (text: string) => void;
  /** a line to mark, counted from 1, such as the one an error names */
  markedLine?: number | undefined;
  describedBy?: string;
}) {
  const area = useRef<HTMLTextAreaElement>(null);
  const gutter = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [released, setReleased] = useState(false);
  const lines = useMemo(() => value.split("\n").length, [value]);
  const marked = markedLine !== undefined && markedLine >= 1 && markedLine <= lines;

  function keyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === "Escape") {
      setReleased(true);
      return;
    }
    if (event.key !== "Tab") {
      if (released) setReleased(false);
      return;
    }
    if (released || event.shiftKey || event.ctrlKey || event.altKey || event.metaKey) {
      setReleased(false);
      return;
    }
    event.preventDefault();
    insert(event.currentTarget, INDENT, onChange);
  }

  return (
    <div className="editor">
      <div className="editor-gutter" ref={gutter} aria-hidden="true">
        {Array.from({ length: lines }, (_, i) => (
          <span key={i} className={marked && i + 1 === markedLine ? "marked" : undefined}>
            {i + 1}
          </span>
        ))}
      </div>
      <div className="editor-text">
        {marked && (
          <div
            className="editor-mark"
            data-testid="marked-line"
            data-line={markedLine}
            aria-hidden="true"
            style={{
              top: `calc(var(--editor-pad) + ${markedLine - 1} * var(--editor-line) - ${scrollTop}px)`,
            }}
          />
        )}
        <textarea
          id={id}
          ref={area}
          value={value}
          spellCheck={false}
          autoCapitalize="off"
          autoComplete="off"
          autoCorrect="off"
          wrap="off"
          aria-describedby={describedBy}
          onChange={(event) => {
            onChange(event.target.value);
          }}
          onKeyDown={keyDown}
          onScroll={(event) => {
            const top = event.currentTarget.scrollTop;
            if (gutter.current) gutter.current.scrollTop = top;
            setScrollTop(top);
          }}
        />
      </div>
    </div>
  );
}

/** Inserts `text` at the cursor, keeping the browser's undo history where it can. */
function insert(target: HTMLTextAreaElement, text: string, onChange: (text: string) => void) {
  // execCommand is deprecated but still the one way to edit a textarea with undo kept;
  // it fires an input event, so React's onChange sees the change
  /* eslint-disable @typescript-eslint/no-deprecated */
  if (document.execCommand("insertText", false, text)) return;
  /* eslint-enable @typescript-eslint/no-deprecated */
  target.setRangeText(text, target.selectionStart, target.selectionEnd, "end");
  onChange(target.value);
}
