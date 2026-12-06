// End to end test of the production build in headless Chromium.
//
//   npm run build && npm run e2e
//
// Serves web/dist under a sub path (/kerteriz/, as GitHub Pages does) from a small static
// server that this script starts and stops itself. The page must load the engine, simulate
// examples/project_cost with seed 1, and show in its summary table the mean of total that the
// Python library in this repository gives for the same run (computed here with `uv run`).
// Every request the page makes must go to the page's own origin.
//
// Writes e2e/output/screen.png and e2e/output/timings.json.

import { execFileSync } from "node:child_process";
import { createReadStream, existsSync, mkdirSync, statSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const ROOT = resolve(WEB, "..");
const DIST = join(WEB, "dist");
const OUTPUT = join(WEB, "e2e", "output");
const PREFIX = "/kerteriz/";
const SAMPLES = 10000;
const SEED = 1;
const LOAD_TIMEOUT = 240_000;
const RUN_TIMEOUT = 120_000;

const TYPES = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript",
  ".mjs": "text/javascript",
  ".css": "text/css",
  ".json": "application/json",
  ".svg": "image/svg+xml",
  ".wasm": "application/wasm",
  ".zip": "application/zip",
  ".whl": "application/zip",
  ".png": "image/png",
  ".ico": "image/x-icon",
};

function fail(message) {
  throw new Error(message);
}

// the mean of total, and how the command line writes it, from the repository's Python
function expected() {
  const code = `
import json
from kerteriz import commands
document = commands.execute("simulate", "examples/project_cost/model.yaml", n=${SAMPLES}, seed=${SEED})
row = next(r for r in commands.to_jsonable(document["summary"]) if r["variable"] == "total")
print(json.dumps({"mean": row["mean"], "shown": commands.number(row["mean"])}))
`;
  const out = execFileSync("uv", ["run", "--no-sync", "python", "-c", code], {
    cwd: ROOT,
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
  });
  return JSON.parse(out.trim().split("\n").pop());
}

function serve() {
  const server = createServer((request, response) => {
    const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
    if (!path.startsWith(PREFIX)) {
      response.writeHead(404).end();
      return;
    }
    let file = normalize(join(DIST, path.slice(PREFIX.length)));
    if (!file.startsWith(DIST)) {
      response.writeHead(403).end();
      return;
    }
    if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
    if (!existsSync(file)) {
      response.writeHead(404).end();
      return;
    }
    response.writeHead(200, {
      "content-type": TYPES[extname(file)] ?? "application/octet-stream",
      "content-length": statSync(file).size,
    });
    createReadStream(file).pipe(response);
  });
  return new Promise((done) => {
    server.listen(0, "127.0.0.1", () => {
      done(server);
    });
  });
}

async function main() {
  if (!existsSync(join(DIST, "index.html"))) fail("no build: run npm run build first");
  if (!existsSync(join(DIST, "engine", "manifest.json"))) {
    fail("the build has no engine files: run npm run engine, then npm run build");
  }
  const want = expected();
  console.log(`Python: mean of total ${want.mean} (shown as ${want.shown})`);

  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  try {
    const page = await browser.newPage({ viewport: { width: 1200, height: 900 } });
    const requests = [];
    const problems = [];
    page.on("request", (request) => requests.push(request.url()));
    page.on("worker", (worker) => {
      worker.on("console", (message) => {
        if (message.type() === "error") problems.push(`worker: ${message.text()}`);
      });
    });
    page.on("console", (message) => {
      if (message.type() === "error") problems.push(message.text());
    });
    page.on("pageerror", (error) => problems.push(error.message));

    const started = Date.now();
    await page.goto(origin + PREFIX);
    const model = page.getByLabel("Model", { exact: true });
    await model.waitFor({ timeout: LOAD_TIMEOUT }).catch(async (error) => {
      const alert = await page
        .getByRole("alert")
        .textContent({ timeout: 1000 })
        .catch(() => null);
      fail(`the engine did not get ready: ${alert ?? error.message}; ${problems.join("; ")}`);
    });
    const ready = (Date.now() - started) / 1000;
    console.log(`engine ready after ${ready.toFixed(1)} s`);

    await model.selectOption({ label: "project_cost" });
    await page.getByLabel("Samples", { exact: true }).fill(String(SAMPLES));
    await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
    const clicked = Date.now();
    await page.getByRole("button", { name: "Run" }).click();
    const runLine = page.getByTestId("run-line");
    await runLine.waitFor({ timeout: RUN_TIMEOUT }).catch(async (error) => {
      const alert = await page
        .getByRole("alert")
        .textContent({ timeout: 1000 })
        .catch(() => null);
      fail(`no result: ${alert ?? error.message}; ${problems.join("; ")}`);
    });
    await page.locator("figure svg").waitFor({ timeout: RUN_TIMEOUT });
    const run = (Date.now() - clicked) / 1000;
    console.log(`first simulation shown after ${run.toFixed(2)} s`);

    const line = await runLine.textContent();
    if (!line.includes(`${SAMPLES} samples, method lhs, seed ${SEED}`)) {
      fail(`unexpected run line: ${line}`);
    }
    const cell = page
      .getByRole("table")
      .getByRole("row")
      .filter({ has: page.getByRole("rowheader", { name: "total", exact: true }) })
      .locator('td[data-column="mean"]');
    const shown = (await cell.textContent()).trim();
    const full = Number(await cell.getAttribute("title"));
    if (shown !== want.shown) fail(`the page shows mean ${shown}, Python gives ${want.shown}`);
    if (Math.abs(full - want.mean) > 1e-9 * Math.abs(want.mean)) {
      fail(`the page has mean ${full}, Python gives ${want.mean}`);
    }
    console.log(`mean of total on the page: ${shown} (${full}), equal to Python`);

    const caption = await page.locator("figure figcaption").textContent();
    if (!caption.startsWith("Histogram of total")) fail(`unexpected chart text: ${caption}`);

    const foreign = requests.filter((url) => {
      if (url.startsWith("data:") || url.startsWith("blob:")) return false;
      return new URL(url).origin !== origin;
    });
    if (foreign.length) fail(`requests to another origin: ${foreign.join(", ")}`);
    console.log(`${requests.length} requests, all to ${origin}`);
    if (problems.length) fail(`errors in the page: ${problems.join("; ")}`);

    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "screen.png"), fullPage: true });
    writeFileSync(
      join(OUTPUT, "timings.json"),
      JSON.stringify({ readySeconds: ready, firstRunSeconds: run, requests: requests.length }) +
        "\n",
    );
  } finally {
    await browser.close();
    server.close();
  }
}

main().then(
  () => {
    console.log("e2e passed");
  },
  (error) => {
    console.error(`e2e failed: ${error.message}`);
    process.exit(1);
  },
);
