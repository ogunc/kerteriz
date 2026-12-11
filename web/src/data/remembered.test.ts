import { describe, expect, it } from "vitest";
import type { StorageLike } from "../draft";
import { FILES_KEY, nameStore } from "./remembered";

function memory(): StorageLike & { data: Map<string, string> } {
  const data = new Map<string, string>();
  return {
    data,
    getItem: (key) => data.get(key) ?? null,
    setItem: (key, value) => void data.set(key, value),
    removeItem: (key) => void data.delete(key),
  };
}

describe("the remembered file names", () => {
  it("keeps only the names, under one key", () => {
    const storage = memory();
    const store = nameStore(() => storage);
    store.save(["sales.csv", "costs.parquet"]);
    expect([...storage.data.entries()]).toEqual([[FILES_KEY, '["sales.csv","costs.parquet"]']]);
    expect(store.load()).toEqual(["sales.csv", "costs.parquet"]);
    store.save([]);
    expect(storage.data.size).toBe(0);
  });

  it("reads nothing from missing, broken or blocked storage", () => {
    const storage = memory();
    storage.data.set(FILES_KEY, "{not json");
    expect(nameStore(() => storage).load()).toEqual([]);
    storage.data.set(FILES_KEY, '["a.csv", 3, null]');
    expect(nameStore(() => storage).load()).toEqual(["a.csv"]);
    const blocked = nameStore(() => {
      throw new Error("blocked");
    });
    expect(blocked.load()).toEqual([]);
    expect(() => {
      blocked.save(["a.csv"]);
    }).not.toThrow();
    expect(nameStore(() => null).load()).toEqual([]);
  });

  it("keeps a root file's name and path, nothing else of it", () => {
    const storage = memory();
    const store = nameStore(() => storage);
    store.save(["a.csv", { name: "site.csv", path: "survey/site.csv" }]);
    expect(storage.data.get(FILES_KEY)).toBe(
      '["a.csv",{"name":"site.csv","path":"survey/site.csv"}]',
    );
    expect(store.load()).toEqual(["a.csv", { name: "site.csv", path: "survey/site.csv" }]);
    storage.data.set(
      FILES_KEY,
      '[{"name":"b.csv","path":"b.csv","size":3,"rows":9},{"name":"c.csv"},{"path":"d.csv"},' +
        '{"name":"","path":"e.csv"},null,"f.csv"]',
    );
    expect(store.load()).toEqual([{ name: "b.csv", path: "b.csv" }, "f.csv"]);
  });
});
