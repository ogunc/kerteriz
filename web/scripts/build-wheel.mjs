// Build the kerteriz wheel from this repository into public/engine, next to Pyodide.
//
//   node scripts/build-wheel.mjs
//
// Runs `uv build --wheel` in the repository root (without the web app the wheel can carry), replaces any older kerteriz wheel in
// public/engine and records the wheel's name and size in public/engine/manifest.json.

import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, renameSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { readManifest, writeManifest } from "./manifest.mjs";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = resolve(WEB, "..");
const ENGINE = join(WEB, "public", "engine");

const out = mkdtempSync(join(tmpdir(), "kerteriz-wheel-"));
try {
  // the browser engine's wheel carries no web app (see hatch_build.py)
  execFileSync("uv", ["build", "--wheel", "--out-dir", out], {
    cwd: ROOT,
    stdio: "inherit",
    env: { ...process.env, KERTERIZ_WHEEL_SITE: "skip" },
  });
  const built = readdirSync(out).filter((name) => /^kerteriz-.+-py3-none-any\.whl$/.test(name));
  if (built.length !== 1) throw new Error(`expected one kerteriz wheel, found ${built.length}`);
  const wheel = built[0];

  mkdirSync(ENGINE, { recursive: true });
  const manifest = readManifest(ENGINE);
  for (const name of readdirSync(ENGINE)) {
    if (name.startsWith("kerteriz-") && name.endsWith(".whl")) rmSync(join(ENGINE, name));
  }
  if (manifest.wheel && manifest.files) delete manifest.files[manifest.wheel];
  renameSync(join(out, wheel), join(ENGINE, wheel));
  manifest.wheel = wheel;
  manifest.files = { ...manifest.files, [wheel]: statSync(join(ENGINE, wheel)).size };
  writeManifest(ENGINE, manifest);
  console.log(`${wheel} in public/engine`);
} finally {
  rmSync(out, { recursive: true, force: true });
}
