// What the page shows of the engine's validation of the model text.

import { EngineError, type CommandDocument } from "./engine/engine";
import { linkedName } from "./form/fitted";

export interface Counts {
  inputs: number;
  outputs: number;
  decisions: number;
}

export type Validation =
  /** no answer yet for the current text */
  | { state: "checking" }
  | { state: "valid"; name: string; counts: Counts }
  | { state: "invalid"; type: string; message: string; line: number | undefined };

/** The validation of a `validate` command's document; a file of another kind is invalid. */
export function fromDocument(document: CommandDocument): Validation {
  const kind = typeof document.kind === "string" ? document.kind : "unknown";
  if (kind !== "model") {
    return {
      state: "invalid",
      type: "WrongKind",
      message: `this is a ${kind} file; this screen runs models (a file with inputs and outputs)`,
      line: undefined,
    };
  }
  const counts = (document.counts ?? {}) as Partial<Counts>;
  return {
    state: "valid",
    name: typeof document.name === "string" ? document.name : "",
    counts: {
      inputs: counts.inputs ?? 0,
      outputs: counts.outputs ?? 0,
      decisions: counts.decisions ?? 0,
    },
  };
}

/** What the engine's model_from_document says of the text it wrote: validate's answer. */
export type ValidationAnswer =
  | { valid: true; kind: string; name: string; counts: Partial<Counts> }
  | { valid: false; error: { type: string; message: string } };

/** The validation of such an answer, as the status line shows it. */
export function fromAnswer(answer: ValidationAnswer): Validation {
  if (answer.valid) {
    return fromDocument({ command: "validate", warnings: [], ...answer });
  }
  const { type } = answer.error;
  const message = plainMessage(answer.error.message);
  return { state: "invalid", type, message, line: lineOf(message) };
}

/**
 * The engine's message, with a data file of the Data tab that is not attached said plainly:
 * where to attach it again. Other messages are unchanged.
 */
export function plainMessage(message: string): string {
  const m = /^(input '[^']*': )data file not found: (.*)$/.exec(message);
  const name = m ? linkedName(m[2] ?? "") : undefined;
  if (!m || name === undefined) return message;
  return (
    `${m[1] ?? ""}its data file ${name} is not attached in this visit. Attach it again in the ` +
    "Data tab with Attach again…; the model is then checked again."
  );
}

/** The validation of an error the engine reported. */
export function fromError(error: unknown): Validation {
  const type = error instanceof EngineError ? error.type : "Error";
  const message = plainMessage(error instanceof Error ? error.message : String(error));
  return { state: "invalid", type, message, line: lineOf(message) };
}

/** The line an error message names, as the engine writes it: "(line 4)" or "line 4". */
export function lineOf(message: string): number | undefined {
  const match = /\bline (\d+)\b/i.exec(message);
  const line = match ? Number(match[1]) : NaN;
  return Number.isInteger(line) && line >= 1 ? line : undefined;
}

function plural(n: number, word: string): string {
  return `${n} ${word}${n === 1 ? "" : "s"}`;
}

/** The status line a person reads. */
export function statusText(validation: Validation): string {
  switch (validation.state) {
    case "checking":
      return "Checking the model…";
    case "valid": {
      const { inputs, outputs, decisions } = validation.counts;
      return (
        `Valid model ${validation.name}: ${plural(inputs, "input")}, ` +
        `${plural(outputs, "output")}, ${plural(decisions, "decision")}.`
      );
    }
    case "invalid":
      return `Not valid. ${validation.type}: ${validation.message}`;
  }
}
