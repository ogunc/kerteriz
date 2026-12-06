import { describe, expect, it } from "vitest";
import { VIEW_KEY, viewStore } from "./view";

function memory() {
  const items = new Map<string, string>();
  return {
    getItem: (key: string) => items.get(key) ?? null,
    setItem: (key: string, value: string) => void items.set(key, value),
    removeItem: (key: string) => void items.delete(key),
  };
}

describe("the remembered view", () => {
  it("starts with Text and remembers Form", () => {
    const storage = memory();
    const store = viewStore(() => storage);
    expect(store.load()).toBe("text");
    store.save("form");
    expect(storage.getItem(VIEW_KEY)).toBe("form");
    expect(viewStore(() => storage).load()).toBe("form");
  });

  it("works without storage", () => {
    const store = viewStore(() => {
      throw new Error("blocked");
    });
    expect(store.load()).toBe("text");
    store.save("form");
  });
});
