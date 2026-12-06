// Download the browser engine into public/engine: the Pyodide release pinned in the CI
// workflow and the packages kerteriz needs from it, so the page loads everything from its own
// origin.
//
//   node scripts/fetch-engine.mjs
//
// The Pyodide version is read from PYODIDE_VERSION in .github/workflows/ci.yml, the one pin the
// test (pyodide) job uses too. Files are downloaded once into .engine-cache/pyodide-<version>
// (CI caches that folder) and copied from there. Every package file is checked against the
// sha256 in the release's pyodide-lock.json. public/engine/manifest.json lists what was copied
// and the size of each file; the worker reads it to show the download progress.

import { createHash } from "node:crypto";
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, statSync } from "node:fs";
import { writeFile } from "node:fs/promises";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { readManifest, writeManifest } from "./manifest.mjs";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = resolve(WEB, "..");
const ENGINE = join(WEB, "public", "engine");

// the core packages: what kerteriz needs without extras, and micropip to install its wheel
export const CORE_PACKAGES = [
  "micropip",
  "numpy",
  "scipy",
  "pandas",
  "pyarrow",
  "pydantic",
  "pyyaml",
];

// the Pyodide files a page loads before any package
const RUNTIME_FILES = [
  "pyodide.mjs",
  "pyodide.asm.mjs",
  "pyodide.asm.wasm",
  "python_stdlib.zip",
  "pyodide-lock.json",
];

export function pinnedPyodideVersion() {
  const workflow = readFileSync(join(ROOT, ".github", "workflows", "ci.yml"), "utf8");
  const match = /^\s*PYODIDE_VERSION:\s*"([^"]+)"/m.exec(workflow);
  if (!match) throw new Error("PYODIDE_VERSION not found in .github/workflows/ci.yml");
  return match[1];
}

const normalize = (name) => name.toLowerCase().replace(/[-_.]+/g, "-");

// the packages and their dependencies, by the release's lock file
export function closure(lock, wanted) {
  const byName = new Map(Object.entries(lock.packages).map(([k, v]) => [normalize(k), v]));
  const seen = new Map();
  const stack = [...wanted];
  while (stack.length) {
    const name = normalize(stack.pop());
    if (seen.has(name)) continue;
    const entry = byName.get(name);
    if (!entry) throw new Error(`package ${name} is not in this Pyodide release`);
    seen.set(name, entry);
    stack.push(...entry.depends);
  }
  return [...seen.values()].sort((a, b) => a.name.localeCompare(b.name));
}

async function download(url, target, sha256) {
  if (existsSync(target)) {
    if (!sha256 || hash(readFileSync(target)) === sha256) return false;
    rmSync(target);
  }
  let lastError;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
      const bytes = Buffer.from(await response.arrayBuffer());
      if (sha256 && hash(bytes) !== sha256) throw new Error("sha256 does not match the lock file");
      await writeFile(target, bytes);
      return true;
    } catch (error) {
      lastError = error;
      await new Promise((done) => setTimeout(done, 1000 * 2 ** attempt));
    }
  }
  throw new Error(`download of ${url} failed: ${lastError?.message ?? lastError}`);
}

function hash(bytes) {
  return createHash("sha256").update(bytes).digest("hex");
}

async function main() {
  const version = pinnedPyodideVersion();
  const base = `https://cdn.jsdelivr.net/pyodide/v${version}/full/`;
  const cache = join(WEB, ".engine-cache", `pyodide-${version}`);
  mkdirSync(cache, { recursive: true });

  let fetched = 0;
  for (const name of RUNTIME_FILES) {
    if (await download(base + name, join(cache, name))) fetched++;
  }
  const lock = JSON.parse(readFileSync(join(cache, "pyodide-lock.json"), "utf8"));
  const packages = closure(lock, CORE_PACKAGES);
  for (const entry of packages) {
    if (await download(base + entry.file_name, join(cache, entry.file_name), entry.sha256)) {
      fetched++;
    }
  }

  mkdirSync(ENGINE, { recursive: true });
  const files = {};
  for (const name of [...RUNTIME_FILES, ...packages.map((p) => p.file_name)]) {
    copyFileSync(join(cache, name), join(ENGINE, name));
    files[name] = statSync(join(ENGINE, name)).size;
  }
  const manifest = readManifest(ENGINE);
  manifest.pyodide = version;
  manifest.packages = CORE_PACKAGES;
  manifest.runtime = RUNTIME_FILES;
  const wheel = manifest.wheel && manifest.files?.[manifest.wheel];
  manifest.files = wheel ? { ...files, [manifest.wheel]: wheel } : files;
  writeManifest(ENGINE, manifest);

  const total = Object.values(files).reduce((a, b) => a + b, 0);
  console.log(
    `Pyodide ${version}: ${packages.length} packages, ${(total / 1e6).toFixed(1)} MB in ` +
      `public/engine (${fetched} files downloaded, the rest from .engine-cache)`,
  );
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  main().catch((error) => {
    console.error(error.message ?? error);
    process.exit(1);
  });
}
