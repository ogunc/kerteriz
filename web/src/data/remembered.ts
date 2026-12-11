// The data files attached in a visit, kept in the browser for the next one.
//
// Only the names, and for a file of the local engine's root folder its path relative to the
// root: never a file's content, size or anything read from it. After a reload a picked file is
// listed as missing and offered to attach again; a root file is attached again by its path,
// and is missing only when it is no longer there. Storage that is blocked or full just means
// nothing is kept, as for the draft.

import type { StorageLike } from "../draft";

export const FILES_KEY = "kerteriz.files";

/** A remembered file: a picked file's name, or a root file's name and path. */
export type Remembered = string | { name: string; path: string };

export interface NameStore {
  load(): Remembered[];
  save(files: Remembered[]): void;
}

function isRemembered(value: unknown): value is Remembered {
  if (typeof value === "string") return true;
  if (typeof value !== "object" || value === null) return false;
  const { name, path } = value as { name?: unknown; path?: unknown };
  return typeof name === "string" && typeof path === "string" && name !== "" && path !== "";
}

export function nameStore(storage: () => StorageLike | null | undefined): NameStore {
  return {
    load() {
      try {
        const text = storage()?.getItem(FILES_KEY);
        const value: unknown = text ? JSON.parse(text) : [];
        return Array.isArray(value)
          ? value
              .filter(isRemembered)
              .map((v) => (typeof v === "string" ? v : { name: v.name, path: v.path }))
          : [];
      } catch {
        return [];
      }
    },
    save(files) {
      try {
        const s = storage();
        if (!s) return;
        if (files.length) s.setItem(FILES_KEY, JSON.stringify(files));
        else s.removeItem(FILES_KEY);
      } catch {
        // not kept: the page works the same
      }
    },
  };
}

export function browserNameStore(): NameStore {
  return nameStore(() => window.localStorage);
}
