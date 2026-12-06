// The model as the form sees it: the dict form of the YAML text, as the engine's
// model_to_document gives it, read as rows and written back as a new document.
//
// Every change returns a new document and keeps what the form does not cover (data,
// correlations, decisions, optimize and any other key) as it was, in its place.

/** The dict form of a model file. */
export type ModelDocument = Record<string, unknown>;

/** A distribution type as the engine's distribution_catalog describes it. */
export interface CatalogType {
  type: string;
  name: string;
  description: string;
  discrete: boolean;
  truncation: boolean;
  parameters: CatalogParameter[];
  rules: string[];
  example: Record<string, unknown>;
}

export interface CatalogParameter {
  name: string;
  description: string;
  kind: "number" | "integer" | "list";
  required: boolean;
  default?: unknown;
  bounds?: Partial<
    Record<"minimum" | "exclusive_minimum" | "maximum" | "min_items" | "max_items", number>
  >;
}

/** The kind of an input row: a fixed number, a distribution type, or one the form leaves
 * to the Text view. */
export type InputKind =
  | { kind: "constant" }
  | { kind: "distribution"; type: CatalogType }
  | { kind: "other"; reason: string };

export interface InputRow {
  name: string;
  value: unknown;
}

export interface OutputRow {
  name: string;
  formula: string;
}

/** Truncation bounds every continuous type takes, besides its own parameters. */
export const TRUNCATION = ["lower", "upper"] as const;

/** The top level keys in the order of model.md, for a section that is added. */
const ORDER = [
  "name",
  "description",
  "data",
  "inputs",
  "correlations",
  "decisions",
  "outputs",
  "optimize",
];

/** Sections of a model file the form covers; every other key is edited in the Text view. */
export const FORM_SECTIONS = new Set(["name", "description", "inputs", "correlations", "outputs"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

/** The keys of a document the form does not cover, in their order. */
export function otherSections(doc: ModelDocument): string[] {
  return Object.keys(doc).filter((key) => !FORM_SECTIONS.has(key));
}

/** `doc` with `key` set to `value` (in its place, or in model.md's order when new), or
 * without `key` when `value` is undefined. */
export function withKey(doc: ModelDocument, key: string, value: unknown): ModelDocument {
  if (value === undefined) {
    if (!(key in doc)) return doc;
    return Object.fromEntries(Object.entries(doc).filter(([k]) => k !== key));
  }
  if (key in doc) return { ...doc, [key]: value };
  const rank = (k: string) => {
    const at = ORDER.indexOf(k);
    return at === -1 ? ORDER.length : at;
  };
  const entries = Object.entries(doc);
  const at = entries.findIndex(([k]) => rank(k) > rank(key));
  entries.splice(at === -1 ? entries.length : at, 0, [key, value]);
  return Object.fromEntries(entries);
}

export function inputRows(doc: ModelDocument): InputRow[] {
  const inputs = doc.inputs;
  if (!isRecord(inputs)) return [];
  return Object.entries(inputs).map(([name, value]) => ({ name, value }));
}

export function outputRows(doc: ModelDocument): OutputRow[] {
  const outputs = doc.outputs;
  if (!isRecord(outputs)) return [];
  return Object.entries(outputs).map(([name, formula]) => ({
    name,
    formula: typeof formula === "string" ? formula : String(formula),
  }));
}

/** Rows back into a section: an empty list removes the section. Later rows of a repeated
 * name are dropped (the form does not let names repeat). */
function section<R>(rows: R[], entry: (row: R) => [string, unknown]): unknown {
  if (rows.length === 0) return undefined;
  const out: Record<string, unknown> = {};
  for (const row of rows) {
    const [name, value] = entry(row);
    if (!(name in out)) out[name] = value;
  }
  return out;
}

export function withInputs(doc: ModelDocument, rows: InputRow[]): ModelDocument {
  return withKey(
    doc,
    "inputs",
    section(rows, (r) => [r.name, r.value]),
  );
}

export function withOutputs(doc: ModelDocument, rows: OutputRow[]): ModelDocument {
  return withKey(
    doc,
    "outputs",
    section(rows, (r) => [r.name, r.formula]),
  );
}

/** What kind of input a value is, given the catalog. */
export function kindOf(value: unknown, catalog: CatalogType[]): InputKind {
  if (typeof value === "number" || typeof value === "string") return { kind: "constant" };
  if (!isRecord(value)) return { kind: "other", reason: "not a number or a distribution" };
  const name = value.type;
  if (name === "fit") return { kind: "other", reason: "fitted to a data column" };
  const type = catalog.find((t) => t.type === name);
  if (!type) {
    return { kind: "other", reason: `type ${JSON.stringify(name)} is not one the form knows` };
  }
  if ("data" in value || "column" in value) {
    return { kind: "other", reason: "values from a data column" };
  }
  const known = new Set<string>([
    "type",
    ...type.parameters.map((p) => p.name),
    ...(type.truncation ? TRUNCATION : []),
  ]);
  const unknown = Object.keys(value).filter((key) => !known.has(key));
  if (unknown.length) return { kind: "other", reason: `unknown key ${unknown.join(", ")}` };
  return { kind: "distribution", type };
}

/** The value of an input changed to `type` (a catalog type, or "constant"): parameters of the
 * same name are kept, the rest come from the type's example. */
export function changeKind(value: unknown, to: string, catalog: CatalogType[]): unknown {
  const old = isRecord(value) ? value : {};
  if (to === "constant") {
    if (typeof value === "number") return value;
    const mean = old.mean ?? old.mode ?? old.low;
    return typeof mean === "number" ? mean : 0;
  }
  const type = catalog.find((t) => t.type === to);
  if (!type) return value;
  const names = [...type.parameters.map((p) => p.name), ...(type.truncation ? TRUNCATION : [])];
  const next: Record<string, unknown> = { type: to };
  for (const name of names) {
    if (name in old && old.type !== undefined) next[name] = old[name];
    else if (name in type.example) next[name] = type.example[name];
  }
  return next;
}

/** A field's text as the value to store: a number when it reads as one, nothing when empty,
 * else the text itself (the engine then names the field in its message). */
export function parseNumber(text: string): number | string | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return undefined;
  const n = Number(trimmed);
  return Number.isFinite(n) && /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(trimmed) ? n : trimmed;
}

/** A list field's text (numbers separated by commas or spaces) as the value to store. */
export function parseList(text: string): unknown[] | string | undefined {
  const trimmed = text.trim();
  if (trimmed === "") return undefined;
  const parts = trimmed.split(/[\s,;]+/).filter(Boolean);
  const values = parts.map(parseNumber);
  return values.every((v) => typeof v === "number") ? values : trimmed;
}

/** A stored value as field text. */
export function fieldText(value: unknown): string {
  if (value === undefined || value === null) return "";
  if (Array.isArray(value)) return value.map(fieldText).join(", ");
  return typeof value === "string" ? value : JSON.stringify(value);
}

// ---------------------------------------------------------------------------
// Names in formulas
// ---------------------------------------------------------------------------

const NAME_CHAR = String.raw`[\p{L}\p{N}_]`;

function escape(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function wholeWord(name: string): RegExp {
  return new RegExp(`(?<!${NAME_CHAR})${escape(name)}(?!${NAME_CHAR})`, "gu");
}

/** Whether `formula` uses `name` as a whole word. */
export function usesName(formula: string, name: string): boolean {
  return name !== "" && wholeWord(name).test(formula);
}

/** `formula` with every whole word `from` replaced by `to`. */
export function renameInFormula(formula: string, from: string, to: string): string {
  if (from === "") return formula;
  // a function, so "$" in `to` is not read as a replacement pattern
  return formula.replace(wholeWord(from), () => to);
}

/** The outputs whose formula uses `name`. */
export function formulasUsing(doc: ModelDocument, name: string): string[] {
  return outputRows(doc)
    .filter((row) => usesName(row.formula, name))
    .map((row) => row.name);
}

/** `doc` with every formula's `from` renamed to `to`. */
export function renameInFormulas(doc: ModelDocument, from: string, to: string): ModelDocument {
  const rows = outputRows(doc);
  if (!rows.some((row) => usesName(row.formula, from))) return doc;
  return withOutputs(
    doc,
    rows.map((row) => ({ ...row, formula: renameInFormula(row.formula, from, to) })),
  );
}

/** Whether `name` can name an input or output: a Python identifier. */
export function isName(name: string): boolean {
  return /^[\p{L}_][\p{L}\p{N}_]*$/u.test(name);
}

/** A name not in `taken`: `stem1`, `stem2`, ... */
export function freshName(stem: string, taken: Iterable<string>): string {
  const used = new Set(taken);
  for (let i = 1; ; i++) {
    const name = `${stem}${i}`;
    if (!used.has(name)) return name;
  }
}

/** The names a formula of output `self` can use: inputs, decisions and the other outputs. */
export function usableNames(doc: ModelDocument, self?: string): string[] {
  const decisions = isRecord(doc.decisions) ? Object.keys(doc.decisions) : [];
  return [
    ...inputRows(doc).map((r) => r.name),
    ...decisions,
    ...outputRows(doc)
      .map((r) => r.name)
      .filter((n) => n !== self),
  ];
}

/** The functions a formula may call, as docs/model.md lists them. */
export const FUNCTIONS = [
  "abs",
  "min",
  "max",
  "sqrt",
  "exp",
  "log",
  "log10",
  "floor",
  "ceil",
  "round",
  "where",
  "clip",
];

/** Bounds as a person reads them: "> 0", "0 to 1", "2 to 5 values". */
export function boundsText(p: CatalogParameter): string {
  const b = p.bounds ?? {};
  const parts: string[] = [];
  if (b.min_items !== undefined || b.max_items !== undefined) {
    if (b.min_items !== undefined && b.max_items !== undefined) {
      parts.push(`${b.min_items} to ${b.max_items} values`);
    } else if (b.min_items !== undefined) {
      parts.push(`at least ${b.min_items} value${b.min_items === 1 ? "" : "s"}`);
    } else {
      parts.push(`at most ${b.max_items} values`);
    }
  }
  const each = p.kind === "list" ? "each " : "";
  if (b.minimum !== undefined && b.maximum !== undefined) {
    parts.push(`${each}${b.minimum} to ${b.maximum}`);
  } else if (b.minimum !== undefined) {
    parts.push(`${each}≥ ${b.minimum}`);
  } else if (b.exclusive_minimum !== undefined) {
    parts.push(`${each}> ${b.exclusive_minimum}`);
  } else if (b.maximum !== undefined) {
    parts.push(`${each}≤ ${b.maximum}`);
  }
  if (p.kind === "integer") parts.push("whole number");
  return parts.join(", ");
}
