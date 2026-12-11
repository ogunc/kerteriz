// Which engine the page uses. `kerteriz ui` marks the page it serves with the engine kind and
// the secret its requests carry (two meta elements); a page without the marks (the public
// site, a static host) runs the engine in the browser.

import { startBrowserEngine } from "./browser";
import type { Engine } from "./engine";
import { LocalEngine } from "./local";

export type Choice = { kind: "browser" } | { kind: "local"; key: string };

/** What chooseEngine needs of the document, so tests can pass a fake one. */
export interface DocumentLike {
  querySelector(selector: string): { getAttribute(name: string): string | null } | null;
}

function meta(document: DocumentLike, name: string): string | undefined {
  return document.querySelector(`meta[name="${name}"]`)?.getAttribute("content") ?? undefined;
}

/** The local engine when the page carries both marks, the browser engine otherwise. */
export function chooseEngine(document: DocumentLike): Choice {
  const key = meta(document, "kerteriz-key");
  if (meta(document, "kerteriz-engine") === "local" && key) return { kind: "local", key };
  return { kind: "browser" };
}

/** Starts the engine this page should use. */
export function startEngine(): Engine {
  const choice = chooseEngine(document);
  if (choice.kind === "local") return new LocalEngine(document.baseURI, choice.key);
  return startBrowserEngine();
}
