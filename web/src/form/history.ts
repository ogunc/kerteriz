// Undo and redo for form edits: a history of documents.
//
// Edits of one field in a row (each keystroke of a number, say) share a key and make one
// step, so undo takes back the whole field edit, not one character.

export interface History<T> {
  past: T[];
  present: T;
  future: T[];
  /** the key of the edit that made `present`, if it can take more of the same edit */
  key: string | undefined;
}

/** The most steps kept. */
export const LIMIT = 100;

export function startHistory<T>(present: T): History<T> {
  return { past: [], present, future: [], key: undefined };
}

/** `next` as the present. With the `key` of the edit before, it replaces that step. */
export function record<T>(history: History<T>, next: T, key?: string): History<T> {
  if (key !== undefined && key === history.key) {
    return { ...history, present: next, future: [] };
  }
  return {
    past: [...history.past, history.present].slice(-LIMIT),
    present: next,
    future: [],
    key,
  };
}

export function canUndo<T>(history: History<T>): boolean {
  return history.past.length > 0;
}

export function canRedo<T>(history: History<T>): boolean {
  return history.future.length > 0;
}

export function undo<T>(history: History<T>): History<T> {
  const previous = history.past[history.past.length - 1];
  if (previous === undefined) return history;
  return {
    past: history.past.slice(0, -1),
    present: previous,
    future: [history.present, ...history.future],
    key: undefined,
  };
}

export function redo<T>(history: History<T>): History<T> {
  const [next, ...rest] = history.future;
  if (next === undefined) return history;
  return {
    past: [...history.past, history.present],
    present: next,
    future: rest,
    key: undefined,
  };
}
