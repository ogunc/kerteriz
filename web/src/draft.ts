// The model text the person is writing, kept in the browser between visits.
//
// Only the draft text is stored, under one key in localStorage. Storage can be missing
// (a browser setting), refuse access (a blocked or sandboxed page throws on the first touch)
// or be full; none of that may break the page, so every access is caught and a failed save
// just means the draft is not kept.

export const DRAFT_KEY = "kerteriz.draft";

/** What a DraftStore needs of the Web Storage API, so tests can pass a fake one. */
export type StorageLike = Pick<Storage, "getItem" | "setItem" | "removeItem">;

export interface DraftStore {
  /** The stored draft, or undefined when there is none or storage cannot be read. */
  load(): string | undefined;
  /** Stores the draft; false when storage is blocked or full. */
  save(text: string): boolean;
  /** Removes the stored draft; false when storage is blocked. */
  clear(): boolean;
}

/** A store over `storage()`, which may itself throw (reading `window.localStorage` can). */
export function draftStore(storage: () => StorageLike | null | undefined): DraftStore {
  function guarded<T>(action: (s: StorageLike) => T, fallback: T): T {
    try {
      const s = storage();
      return s ? action(s) : fallback;
    } catch {
      return fallback;
    }
  }
  return {
    load: () =>
      guarded((s) => {
        const text = s.getItem(DRAFT_KEY);
        // an empty draft is no draft: start from the example instead
        return text === null || text.trim() === "" ? undefined : text;
      }, undefined),
    save: (text) =>
      guarded((s) => {
        s.setItem(DRAFT_KEY, text);
        return true;
      }, false),
    clear: () =>
      guarded((s) => {
        s.removeItem(DRAFT_KEY);
        return true;
      }, false),
  };
}

/** The draft store of this browser's localStorage. */
export function browserDraftStore(): DraftStore {
  return draftStore(() => window.localStorage);
}
