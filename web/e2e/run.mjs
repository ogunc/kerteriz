// End to end test of the production build in headless Chromium.
//
//   npm run build && npm run e2e
//
// Serves web/dist under a sub path (/kerteriz/, as GitHub Pages does) from a small static
// server that this script starts and stops itself, and checks the model editor and simulation
// screen:
//
// - the page loads the engine and starts with the project_cost example, which is valid;
// - the draft in the editor survives a reload;
// - breaking the model shows the engine's error, marks its line and disables Run; fixing it
//   enables Run again;
// - a run with seed 1 and the question total > 250 shows the probability and the mean of total
//   that the Python library in this repository gives (computed here with `uv run`);
// - switching the chart to the cumulative curve changes the chart;
// - Download returns exactly the text in the editor;
// - Stop during a long run reloads the engine and leaves the page usable: a new run works.
//
// Every request the page makes must go to the page's own origin.
//
// Writes e2e/output/screen.png and e2e/output/timings.json.

import { execFileSync } from "node:child_process";
import {
  createReadStream,
  existsSync,
  mkdirSync,
  readFileSync,
  statSync,
  writeFileSync,
} from "node:fs";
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
const QUESTION = "total > 250";
// enough for a run of tens of seconds, so Stop surely comes while it runs
const LONG_RUN = 3_000_000;
const LOAD_TIMEOUT = 240_000;
const RUN_TIMEOUT = 120_000;
const CHECK_TIMEOUT = 30_000;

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

// the mean of total and P(total > 250), and how the command line writes them, from the
// repository's Python
function expected() {
  const code = `
import json
from kerteriz import commands
document = commands.execute(
    "simulate", "examples/project_cost/model.yaml", n=${SAMPLES}, seed=${SEED},
    probability=[${JSON.stringify(QUESTION)}],
)
row = next(r for r in commands.to_jsonable(document["summary"]) if r["variable"] == "total")
p = document["probabilities"][${JSON.stringify(QUESTION)}]
print(json.dumps({
    "mean": row["mean"], "meanShown": commands.number(row["mean"]),
    "p": p, "pShown": commands.number(p),
}))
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
  console.log(
    `Python: mean of total ${want.mean} (shown as ${want.meanShown}), ` +
      `P(${QUESTION}) ${want.p} (shown as ${want.pShown})`,
  );

  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  const timings = {};
  try {
    const context = await browser.newContext({
      viewport: { width: 1200, height: 900 },
      acceptDownloads: true,
    });
    const page = await context.newPage();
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
    // no dialog is expected: nothing here replaces unsaved text
    page.on("dialog", (dialog) => {
      problems.push(`unexpected dialog: ${dialog.message()}`);
      void dialog.dismiss();
    });

    const editor = page.getByLabel("Model YAML", { exact: true });
    const status = page.getByTestId("validation");
    const runButton = page.getByRole("button", { name: "Run", exact: true });
    const modelTab = page.getByRole("tab", { name: "Model" });
    const resultsTab = page.getByRole("tab", { name: /^Results/ });

    async function whyNot(error) {
      const alert = await page
        .getByRole("alert")
        .first()
        .textContent({ timeout: 1000 })
        .catch(() => null);
      return `${alert ?? error.message}; ${problems.join("; ")}`;
    }

    // the validation answer for the text now: its status line, once no check is pending
    async function answer(prefix, timeout = CHECK_TIMEOUT) {
      await page
        .locator('.validation[data-pending="false"]')
        .filter({
          has: page.getByTestId("validation").filter({ hasText: new RegExp(`^${prefix}`) }),
        })
        .waitFor({ timeout });
      return (await status.textContent()).trim();
    }

    async function ready(what) {
      const started = Date.now();
      await editor.waitFor({ timeout: LOAD_TIMEOUT }).catch(async (error) => {
        fail(`${what}: the engine did not get ready: ${await whyNot(error)}`);
      });
      await answer("Valid", LOAD_TIMEOUT).catch(async (error) => {
        fail(
          `${what}: the model is not valid: ${await status.textContent()}; ${await whyNot(error)}`,
        );
      });
      return (Date.now() - started) / 1000;
    }

    // 1. load: the project_cost example, valid
    const started = Date.now();
    await page.goto(origin + PREFIX);
    await ready("first load");
    timings.readySeconds = (Date.now() - started) / 1000;
    console.log(`engine ready after ${timings.readySeconds.toFixed(1)} s`);
    const first = await editor.inputValue();
    if (!first.startsWith("name: project_cost"))
      fail(`unexpected start text: ${first.slice(0, 40)}`);
    const counts = (await status.textContent()).trim();
    if (counts !== "Valid model project_cost: 4 inputs, 2 outputs, 0 decisions.") {
      fail(`unexpected status: ${counts}`);
    }

    // 2. the draft survives a reload
    await editor.click();
    await page.keyboard.press("Control+End");
    await page.keyboard.type("# kept in the browser\n");
    const draft = await editor.inputValue();
    await page.reload();
    timings.reloadReadySeconds = await ready("reload");
    if ((await editor.inputValue()) !== draft) fail("the draft did not survive the reload");
    console.log(
      `the draft survived the reload (ready again after ${timings.reloadReadySeconds.toFixed(1)} s)`,
    );

    // 3. break the model at the end of line 4, then fix it
    await editor.evaluate((area) => {
      const end = area.value.split("\n").slice(0, 4).join("\n").length;
      area.focus();
      area.setSelectionRange(end, end);
    });
    await page.keyboard.type(" [1");
    const typed = Date.now();
    const broken = await answer("Not valid");
    timings.validationMs = Date.now() - typed;
    console.log(`validation answer ${timings.validationMs} ms after the last keystroke: ${broken}`);
    if (!broken.includes("YAMLError") || !broken.includes("line 5"))
      fail(`unexpected error: ${broken}`);
    const marked = await page.getByTestId("marked-line").getAttribute("data-line");
    if (marked !== "5") fail(`line ${marked} is marked, not line 5`);
    if (await runButton.isEnabled()) fail("Run is enabled for a model that is not valid");
    if (
      (await editor.getAttribute("aria-describedby"))?.includes(await status.getAttribute("id")) !==
      true
    ) {
      fail("the editor is not described by the status line");
    }
    for (let i = 0; i < 3; i++) await page.keyboard.press("Backspace");
    await answer("Valid");
    await runButton.waitFor({ state: "visible" });
    if (!(await runButton.isEnabled())) fail("Run is not enabled after the model was fixed");
    if (await page.getByTestId("marked-line").count()) fail("a line is still marked");
    if ((await editor.inputValue()) !== draft) fail("the fixed text differs from the draft");
    console.log("breaking the model disables Run, fixing it enables Run");

    // 4. run with seed 1 and a question
    await page.getByLabel("Samples", { exact: true }).fill(String(SAMPLES));
    await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
    await page.getByRole("button", { name: "Add a question" }).click();
    await page.getByLabel("Question 1", { exact: true }).fill(QUESTION);
    const clicked = Date.now();
    await runButton.click();
    if ((await resultsTab.getAttribute("aria-selected")) !== "true")
      fail("Run did not show Results");
    const runLine = page.getByTestId("run-line");
    await runLine.waitFor({ timeout: RUN_TIMEOUT }).catch(async (error) => {
      fail(`no result: ${await whyNot(error)}`);
    });
    const chart = page.getByTestId("chart");
    await page
      .locator('[data-testid="chart"][data-kind="histogram"]')
      .waitFor({ timeout: RUN_TIMEOUT });
    timings.firstRunSeconds = (Date.now() - clicked) / 1000;
    console.log(`first simulation shown after ${timings.firstRunSeconds.toFixed(2)} s`);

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
    if (shown !== want.meanShown)
      fail(`the page shows mean ${shown}, Python gives ${want.meanShown}`);
    if (Math.abs(full - want.mean) > 1e-9 * Math.abs(want.mean)) {
      fail(`the page has mean ${full}, Python gives ${want.mean}`);
    }
    console.log(`mean of total on the page: ${shown} (${full}), equal to Python`);

    const probability = page.getByTestId("probability");
    if ((await probability.getAttribute("data-question")) !== QUESTION)
      fail("the question is not shown");
    const text = (await probability.textContent()).replace(/\s+/g, " ").trim();
    if (text !== `P(${QUESTION}) = ${want.pShown}`) {
      fail(`the page shows ${text}, Python gives P(${QUESTION}) = ${want.pShown}`);
    }
    const p = Number(await probability.locator("strong").getAttribute("data-value"));
    if (p !== want.p) fail(`the page has probability ${p}, Python gives ${want.p}`);
    console.log(`P(${QUESTION}) on the page: ${want.pShown}, equal to Python`);

    // 5. the cumulative curve is another chart
    const histogram = await chart.innerHTML();
    await page.getByLabel("Cumulative curve", { exact: true }).check();
    await page
      .locator('[data-testid="chart"][data-kind="cumulative"]')
      .waitFor({ timeout: CHECK_TIMEOUT });
    const cumulative = await chart.innerHTML();
    if (cumulative === histogram) fail("the chart did not change for the cumulative curve");
    const caption = await page.locator("figure figcaption").textContent();
    if (!caption.startsWith("Cumulative curve of total")) fail(`unexpected chart text: ${caption}`);
    console.log("the cumulative curve replaced the histogram");
    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "screen.png"), fullPage: true });

    // 6. Download gives exactly the editor's text
    await modelTab.click();
    const [download] = await Promise.all([
      page.waitForEvent("download", { timeout: CHECK_TIMEOUT }),
      page.getByRole("button", { name: "Download", exact: true }).click(),
    ]);
    const downloaded = readFileSync(await download.path(), "utf8");
    if (downloaded !== (await editor.inputValue()))
      fail("the download differs from the editor text");
    if (download.suggestedFilename() !== "project_cost.yaml") {
      fail(`unexpected download name ${download.suggestedFilename()}`);
    }
    console.log(`Download gave ${download.suggestedFilename()}, equal to the editor text`);

    // 7. Stop a long run: the engine reloads and the page is usable again
    await page.getByLabel("Samples", { exact: true }).fill(String(LONG_RUN));
    await runButton.click();
    const running = page.getByTestId("running");
    await running.waitFor({ timeout: CHECK_TIMEOUT });
    await page.waitForTimeout(1000);
    if (await runLine.count()) fail("the long run ended before Stop");
    const stopped = Date.now();
    await page.getByRole("button", { name: "Stop", exact: true }).click();
    await page
      .getByRole("heading", { name: "Loading the engine again" })
      .waitFor({ timeout: CHECK_TIMEOUT });
    if (await running.count()) fail("the run still shows as running after Stop");
    await page
      .getByText("The run was stopped.", { exact: false })
      .first()
      .waitFor({ timeout: CHECK_TIMEOUT });
    await modelTab.click();
    await answer("Valid", LOAD_TIMEOUT);
    await page
      .getByRole("heading", { name: "Loading the engine again" })
      .waitFor({ state: "detached", timeout: CHECK_TIMEOUT });
    if (!(await runButton.isEnabled())) fail("Run is not enabled after the engine reloaded");
    timings.stopToUsableSeconds = (Date.now() - stopped) / 1000;
    await page.getByLabel("Samples", { exact: true }).fill("1000");
    await runButton.click();
    await runLine.waitFor({ timeout: RUN_TIMEOUT }).catch(async (error) => {
      fail(`no result after Stop: ${await whyNot(error)}`);
    });
    if (!(await runLine.textContent()).includes("1000 samples")) fail("unexpected run after Stop");
    console.log(
      `Stop reloaded the engine; usable again after ${timings.stopToUsableSeconds.toFixed(1)} s`,
    );

    const foreign = requests.filter((url) => {
      if (url.startsWith("data:") || url.startsWith("blob:")) return false;
      return new URL(url).origin !== origin;
    });
    if (foreign.length) fail(`requests to another origin: ${foreign.join(", ")}`);
    console.log(`${requests.length} requests, all to ${origin}`);
    if (problems.length) fail(`errors in the page: ${problems.join("; ")}`);

    writeFileSync(
      join(OUTPUT, "timings.json"),
      JSON.stringify({ ...timings, requests: requests.length }) + "\n",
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
