// The names of the data files attached in a visit, kept in the browser for the next one.
//
// Only the names: never a file's content, size or anything read from it. After a reload the
// Data tab lists them as missing and offers to attach them again. Storage that is blocked or
// full just means the names are not kept, as for the draft.

import type { StorageLike } from "../draft";

export const FILES_KEY = "kerteriz.files";

export interface NameStore {
  load(): string[];
  save(names: string[]): void;
}

export function nameStore(storage: () => StorageLike | null | undefined): NameStore {
  return {
    load() {
      try {
        const text = storage()?.getItem(FILES_KEY);
        const value: unknown = text ? JSON.parse(text) : [];
        return Array.isArray(value) ? value.filter((v): v is string => typeof v === "string") : [];
      } catch {
        return [];
      }
    },
    save(names) {
      try {
        const s = storage();
        if (!s) return;
        if (names.length) s.setItem(FILES_KEY, JSON.stringify(names));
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
