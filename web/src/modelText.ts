// What the page reads from model text without the engine.

/** The file name for Download: the model's `name`, made safe for a file system. */
export function fileName(text: string): string {
  const match = /^name:[ \t]*["']?([^"'#\n]*?)["']?[ \t]*(#.*)?$/m.exec(text);
  const name = (match?.[1] ?? "").replace(/[^\w.-]+/g, "_").replace(/^[._]+|_+$/g, "");
  return `${name || "model"}.yaml`;
}
