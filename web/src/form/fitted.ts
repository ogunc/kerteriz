// A fit of a data column added to the model as an input, in one of two ways:
//
// - fixed: the chosen family with its fitted parameters, a plain distribution input;
// - linked: the model's fit input, `{type: fit, data: <source>, column, candidates: [family]}`,
//   with a data source for the file, so the model fits the column again when it runs.
//
// A user's file is named by its link `files/<file name>` (LINK_FOLDER), which the engine
// keeps for every attached file, so the model text stays the same in every visit. An
// example's data file is named by its place in the examples folder.

import { LINK_FOLDER, MODEL_FOLDER } from "../engine/protocol";
import { isName, withInputs, withKey, inputRows, type ModelDocument } from "./document";

export type FitMode = "fixed" | "linked";

/** The data file a fit came from. */
export interface FitFile {
  /** the file name, or for an example its path under the examples folder */
  name: string;
  example: boolean;
}

export interface FittedInput {
  name: string;
  mode: FitMode;
  family: string;
  parameters: Record<string, unknown>;
  column: string;
  file: FitFile;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The names an input cannot take: the inputs, decisions and outputs of `doc`. */
export function takenNames(doc: ModelDocument): string[] {
  return ["inputs", "decisions", "outputs"].flatMap((key) => {
    const section = doc[key];
    return isRecord(section) ? Object.keys(section) : [];
  });
}

/** `text` made a valid name: letters, digits and _, not starting with a digit. */
export function asName(text: string): string {
  let name = text
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^\p{L}\p{N}_]+/gu, "_")
    .replace(/_+/g, "_")
    .replace(/^_+|_+$/g, "")
    .toLowerCase();
  if (name === "") name = "input";
  if (/^\p{N}/u.test(name)) name = `x_${name}`;
  return name;
}

/** A free name suggested for the input of `column`. */
export function suggestedName(column: string, taken: Iterable<string>): string {
  const used = new Set(taken);
  const stem = asName(column);
  if (!used.has(stem)) return stem;
  for (let i = 2; ; i++) {
    const name = `${stem}_${i}`;
    if (!used.has(name)) return name;
  }
}

/** Why `name` cannot name the new input, or undefined when it can. */
export function nameProblem(name: string, taken: Iterable<string>): string | undefined {
  if (name === "") return "A name is required.";
  if (!isName(name)) return "Use letters, digits and _ only, not starting with a digit.";
  if (new Set(taken).has(name)) {
    return `The model already has ${name}. Choose another name.`;
  }
  return undefined;
}

/** The data path a linked input names, relative to the model folder. */
export function linkedPath(file: FitFile): string {
  return file.example ? `../examples/${file.name}` : `${LINK_FOLDER}/${file.name}`;
}

/** `path` (relative to the model folder, or absolute) as an absolute, normalized path. */
export function resolved(path: string): string {
  const parts = path.startsWith("/") ? [] : MODEL_FOLDER.split("/").filter(Boolean);
  for (const part of path.split("/")) {
    if (part === "" || part === ".") continue;
    if (part === "..") parts.pop();
    else parts.push(part);
  }
  return `/${parts.join("/")}`;
}

/**
 * The data source of `doc` for `path`: an existing one that reads the same file, or a new
 * name for it, from the file name. Returns the name and whether it is new.
 */
export function sourceFor(doc: ModelDocument, file: FitFile): { name: string; added: boolean } {
  const path = linkedPath(file);
  const data = isRecord(doc.data) ? doc.data : {};
  for (const [name, source] of Object.entries(data)) {
    if (isRecord(source) && typeof source.path === "string") {
      if (resolved(source.path) === resolved(path)) return { name, added: false };
    }
  }
  const base = file.name.split("/").pop() ?? file.name;
  const stem = asName(base.replace(/\.[^.]*$/, ""));
  const used = new Set(Object.keys(data));
  if (!used.has(stem)) return { name: stem, added: true };
  for (let i = 2; ; i++) {
    const name = `${stem}_${i}`;
    if (!used.has(name)) return { name, added: true };
  }
}

/** The input's value in the model. */
export function inputValue(input: FittedInput, source?: string): Record<string, unknown> {
  if (input.mode === "fixed") return { type: input.family, ...input.parameters };
  return { type: "fit", data: source, column: input.column, candidates: [input.family] };
}

/** `doc` with the fitted input added after the other inputs (and its data source, when
 * linked). One document, so the form makes it one undo step. */
export function withFittedInput(doc: ModelDocument, input: FittedInput): ModelDocument {
  let next = doc;
  let source: string | undefined;
  if (input.mode === "linked") {
    const found = sourceFor(doc, input.file);
    source = found.name;
    if (found.added) {
      const data = isRecord(doc.data) ? doc.data : {};
      next = withKey(next, "data", { ...data, [found.name]: { path: linkedPath(input.file) } });
    }
  }
  return withInputs(next, [
    ...inputRows(next),
    { name: input.name, value: inputValue(input, source) },
  ]);
}

/** The file name of a linked path (`files/<name>`), or undefined for another path. */
export function linkedName(path: string): string | undefined {
  const at = path.replace(/\\/g, "/").lastIndexOf(`/${LINK_FOLDER}/`);
  if (at === -1) return undefined;
  const rest = path.slice(at + LINK_FOLDER.length + 2);
  return rest === "" || rest.includes("/") ? undefined : rest;
}
