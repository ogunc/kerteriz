// The fields of the form view: a name that is committed when complete, and a value field that
// keeps what is being typed (such as "1." on the way to "1.5") while storing what it reads as.

import { useState, type KeyboardEvent, type ReactNode } from "react";
import { fieldText } from "../form/document";

function same(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b);
}

/** Ids joined for aria-describedby, or undefined when there are none. */
export function ids(...parts: (string | false | undefined)[]): string | undefined {
  const joined = parts.filter(Boolean).join(" ");
  return joined === "" ? undefined : joined;
}

/** A text field for a stored value: each change stores `parse(text)`; the text typed is kept
 * until the stored value changes from elsewhere (undo, another kind). */
export function ValueField({
  id,
  label,
  value,
  parse,
  onValue,
  required = false,
  placeholder,
  describedBy,
  invalid = false,
  className,
  inputMode,
}: {
  id: string;
  label: ReactNode;
  value: unknown;
  parse: (text: string) => unknown;
  onValue: (value: unknown) => void;
  required?: boolean;
  placeholder?: string | undefined;
  describedBy?: string | undefined;
  invalid?: boolean;
  className?: string;
  inputMode?: "decimal" | "text";
}) {
  const [draft, setDraft] = useState(() => fieldText(value));
  const [stored, setStored] = useState(value);
  if (!same(stored, value)) {
    setStored(value);
    if (!same(parse(draft), value)) setDraft(fieldText(value));
  }
  return (
    <div className={className ?? "field"}>
      <label htmlFor={id}>
        {label}
        {required && (
          <span className="required" aria-hidden="true">
            {" "}
            *
          </span>
        )}
      </label>
      <input
        id={id}
        type="text"
        inputMode={inputMode ?? "decimal"}
        spellCheck={false}
        autoComplete="off"
        required={required}
        aria-required={required || undefined}
        aria-invalid={invalid || undefined}
        aria-describedby={describedBy}
        placeholder={placeholder}
        value={draft}
        onChange={(event) => {
          const text = event.target.value;
          setDraft(text);
          const next = parse(text);
          setStored(next);
          onValue(next);
        }}
      />
    </div>
  );
}

/** The name of an input or output. It is stored when the field is left or Enter is pressed,
 * and only when it is a valid name not used by another row; Escape puts the stored name back. */
export function NameField({
  id,
  label,
  value,
  check,
  onCommit,
  describedBy,
  invalid = false,
}: {
  id: string;
  label: string;
  value: string;
  /** why `name` cannot be used, or undefined when it can */
  check: (name: string) => string | undefined;
  onCommit: (name: string) => void;
  describedBy?: string | undefined;
  invalid?: boolean;
}) {
  const [draft, setDraft] = useState(value);
  const [stored, setStored] = useState(value);
  if (stored !== value) {
    setStored(value);
    setDraft(value);
  }
  const problem = draft === value ? undefined : check(draft);
  const problemId = `${id}-problem`;

  function commit() {
    if (draft !== value && problem === undefined) onCommit(draft);
  }

  function keyDown(event: KeyboardEvent<HTMLInputElement>) {
    if (event.key === "Enter") {
      event.preventDefault();
      commit();
    } else if (event.key === "Escape") {
      setDraft(value);
    }
  }

  return (
    <div className="field name-field">
      <label htmlFor={id}>
        {label}
        <span className="required" aria-hidden="true">
          {" "}
          *
        </span>
      </label>
      <input
        id={id}
        type="text"
        spellCheck={false}
        autoComplete="off"
        required
        aria-required
        aria-invalid={problem !== undefined || invalid || undefined}
        aria-describedby={ids(problem !== undefined && problemId, describedBy)}
        value={draft}
        onChange={(event) => {
          setDraft(event.target.value);
        }}
        onBlur={commit}
        onKeyDown={keyDown}
      />
      {problem !== undefined && (
        <span id={problemId} className="field-error">
          {problem}
        </span>
      )}
    </div>
  );
}
