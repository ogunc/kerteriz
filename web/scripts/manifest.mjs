// public/engine/manifest.json: what the engine folder holds, written by the engine scripts.

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";

export function readManifest(folder) {
  const path = join(folder, "manifest.json");
  return existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
}

export function writeManifest(folder, manifest) {
  writeFileSync(join(folder, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n");
}
