import { describe, expect, it } from "vitest";
import { DRAFT_KEY, draftStore, type StorageLike } from "./draft";

function memory(): StorageLike & { items: Map<string, string> } {
  const items = new Map<string, string>();
  return {
    items,
    getItem: (key) => items.get(key) ?? null,
    setItem: (key, value) => {
      items.set(key, value);
    },
    removeItem: (key) => {
      items.delete(key);
    },
  };
}

function throwing(name: string): StorageLike {
  const fail = () => {
    throw new DOMException("refused", name);
  };
  return { getItem: fail, setItem: fail, removeItem: fail };
}

describe("draftStore", () => {
  it("saves, loads and clears the draft under one key", () => {
    const storage = memory();
    const drafts = draftStore(() => storage);
    expect(drafts.load()).toBeUndefined();
    expect(drafts.save("name: x\n")).toBe(true);
    expect(storage.items.get(DRAFT_KEY)).toBe("name: x\n");
    expect(drafts.load()).toBe("name: x\n");
    expect(drafts.clear()).toBe(true);
    expect(drafts.load()).toBeUndefined();
    expect([...storage.items.keys()]).toEqual([]);
  });

  it("keeps the text exactly", () => {
    const storage = memory();
    const kept = draftStore(() => storage);
    const text = "name: ü\r\n\tinputs:  \n";
    expect(kept.save(text)).toBe(true);
    expect(kept.load()).toBe(text);
  });

  it("treats an empty or blank draft as no draft", () => {
    const storage = memory();
    const drafts = draftStore(() => storage);
    drafts.save("");
    expect(drafts.load()).toBeUndefined();
    drafts.save("  \n ");
    expect(drafts.load()).toBeUndefined();
  });

  it("works without storage when reaching it throws (blocked storage)", () => {
    const drafts = draftStore(() => {
      throw new DOMException("access denied", "SecurityError");
    });
    expect(drafts.load()).toBeUndefined();
    expect(drafts.save("name: x\n")).toBe(false);
    expect(drafts.clear()).toBe(false);
  });

  it("works when every call on the storage throws", () => {
    const drafts = draftStore(() => throwing("SecurityError"));
    expect(drafts.load()).toBeUndefined();
    expect(drafts.save("name: x\n")).toBe(false);
    expect(drafts.clear()).toBe(false);
  });

  it("reports a full storage as a failed save and keeps the older draft", () => {
    const storage = memory();
    const drafts = draftStore(() => storage);
    drafts.save("old");
    storage.setItem = () => {
      throw new DOMException("full", "QuotaExceededError");
    };
    expect(drafts.save("new")).toBe(false);
    expect(drafts.load()).toBe("old");
  });

  it("works when there is no storage at all", () => {
    for (const none of [null, undefined]) {
      const drafts = draftStore(() => none);
      expect(drafts.load()).toBeUndefined();
      expect(drafts.save("x")).toBe(false);
      expect(drafts.clear()).toBe(false);
    }
  });
});
