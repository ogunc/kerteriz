// Which view of the model the Model tab shows, Form or Text, remembered in the browser.

import type { StorageLike } from "./draft";

export const VIEW_KEY = "kerteriz.view";

export type View = "form" | "text";

export interface ViewStore {
  /** The remembered view; Form when none is stored or storage cannot be read. */
  load(): View;
  save(view: View): void;
}

export function viewStore(storage: () => StorageLike | null | undefined): ViewStore {
  return {
    load() {
      try {
        return storage()?.getItem(VIEW_KEY) === "text" ? "text" : "form";
      } catch {
        return "form";
      }
    },
    save(view) {
      try {
        storage()?.setItem(VIEW_KEY, view);
      } catch {
        // not kept: the page works the same
      }
    },
  };
}

export function browserViewStore(): ViewStore {
  return viewStore(() => window.localStorage);
}
