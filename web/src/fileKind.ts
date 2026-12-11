// What kind of kerteriz file the editor holds, read from its top level keys as the engine
// reads them (KIND_KEYS in kerteriz.commands), and which screens fit it.

export type FileKind = "model" | "tree" | "diagram" | "schedule";

/** The screens the page shows: those of a model (Model, Results, Data), a tree or a schedule. */
export type Screen = "model" | "tree" | "schedule";

// the top level key that marks each kind, as in the engine
const KIND_KEYS: Record<FileKind, readonly string[]> = {
  tree: ["tree"],
  diagram: ["nodes"],
  schedule: ["tasks"],
  model: ["inputs", "outputs"],
};

/** The keys at the top level of YAML text: lines that start with a name and a colon. */
export function topKeys(text: string): string[] {
  const keys: string[] = [];
  for (const line of text.split(/\r?\n/)) {
    const match = /^(["']?)([A-Za-z_][\w-]*)\1[ \t]*:(?:[ \t]|$)/.exec(line);
    if (match?.[2] !== undefined) keys.push(match[2]);
  }
  return keys;
}

/**
 * The kind of the file from its top level keys, or undefined when no kind or more than one
 * matches (the engine then says why).
 */
export function fileKind(text: string): FileKind | undefined {
  const keys = new Set(topKeys(text));
  const found = (Object.keys(KIND_KEYS) as FileKind[]).filter((kind) =>
    KIND_KEYS[kind].some((key) => keys.has(key)),
  );
  return found.length === 1 ? found[0] : undefined;
}

/**
 * The screens for the text: a tree's for a decision tree, a schedule's for a schedule, a
 * model's for every other kind (whose own screen says it runs models only). Text whose kind
 * cannot be told, such as while a key is half typed, keeps the screens shown before.
 */
export function screenFor(text: string | undefined, before: Screen): Screen {
  if (text === undefined) return before;
  const kind = fileKind(text);
  if (kind === undefined) return text.trim() === "" ? "model" : before;
  if (kind === "tree" || kind === "schedule") return kind;
  return "model";
}
