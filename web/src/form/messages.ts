// Which rows and fields of the form an engine validation message is about, so the message can
// be shown there as well as in the status line.

export type Section = "model" | "input" | "output";

export interface Target {
  section: Section;
  /** the row's name; "" for the model section */
  name: string;
  /** the field: "name", "kind", "value", "formula", or a parameter name */
  field: string;
}

const QUOTED = /'((?:[^'\\]|\\.)*)'/g;

function quoted(text: string): string[] {
  return [...text.matchAll(QUOTED)].map((m) => m[1] ?? "");
}

/** The field of an input that the rest of a message, after "input 'x': ", names. */
function inputField(detail: string, value: unknown): string {
  const param = /^(\w+) must\b/.exec(detail)?.[1] ?? /argument: '(\w+)'/.exec(detail)?.[1];
  if (param !== undefined) {
    return typeof value === "number" || typeof value === "string" ? "value" : param;
  }
  if (/^constant\b/.test(detail) || /^got /.test(detail)) return "value";
  return "kind";
}

/** The rows and fields `message` is about; empty when it names none of them. `inputs` gives
 * each input's value, to tell a parameter from a fixed value. */
export function targetsOf(message: string, inputs: Record<string, unknown> = {}): Target[] {
  let m = /^(input|output) name '([^']*)' is (?:not a valid identifier|reserved)/.exec(message);
  if (m) return [{ section: m[1] as Section, name: m[2] ?? "", field: "name" }];

  m = /^name\(s\) (.*) used for both/.exec(message);
  if (m) {
    const names = quoted(m[1] ?? "");
    return names.flatMap((name) => [
      { section: "input" as const, name, field: "name" },
      { section: "output" as const, name, field: "name" },
    ]);
  }

  m = /^circular reference between outputs: (.*)$/.exec(message);
  if (m) {
    const names = [...new Set((m[1] ?? "").split(/\s*->\s*/).filter(Boolean))];
    return names.map((name) => ({ section: "output", name, field: "formula" }));
  }

  m = /^output '([^']*)'/.exec(message);
  if (m) return [{ section: "output", name: m[1] ?? "", field: "formula" }];

  m = /^input '([^']*)':? ?(.*)$/.exec(message);
  if (m) {
    const name = m[1] ?? "";
    return [{ section: "input", name, field: inputField(m[2] ?? "", inputs[name]) }];
  }

  if (/^invalid model:.*\bname: /.test(message) || /^name\b/.test(message)) {
    return [{ section: "model", name: "", field: "name" }];
  }
  return [];
}
