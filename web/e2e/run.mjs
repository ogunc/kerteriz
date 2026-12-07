// End to end test of the production build in headless Chromium.
//
//   npm run build && npm run e2e
//
// Serves web/dist under a sub path (/kerteriz/, as GitHub Pages does) from a small static
// server that this script starts and stops itself, and checks the model editor and simulation
// screen:
//
// - the page loads the engine and starts with the project_cost example, which is valid, in
//   the Form view; the Text view, once chosen, is remembered;
// - the draft in the editor survives a reload;
// - breaking the model shows the engine's error, marks its line and disables Run; fixing it
//   enables Run again;
// - a run with seed 1 and the question total > 250 shows the probability and the mean of total
//   that the Python library in this repository gives (computed here with `uv run`);
// - switching the chart to the cumulative curve changes the chart;
// - Download returns exactly the text in the editor;
// - Stop during a long run reloads the engine and leaves the page usable: a new run works.
// - the Form view: from an empty model, add a PERT and a normal input and an output that sums
//   them; a run with seed 1 gives the mean of that output that the Python library gives; the
//   text the form wrote loads in Python as the same model; a parameter edited in the text shows
//   in the form; a broken formula shows its error at that output's row; the comment warning
//   comes once, and cancelling it leaves the text unchanged; a form edit of project_cost keeps
//   its data and correlations sections, as parsed, and shows its pair in the correlation grid.
// - previews and correlations: a PERT input shows the preview numbers the Python library gives,
//   changing a parameter changes them, an invalid parameter shows the reason; one correlation
//   set in the grid, run with seed 1, gives in Python on the downloaded model an achieved rank
//   correlation within 0.02 of the target; an impossible three input matrix shows the engine's
//   message and adjust makes it run; renaming a correlated input keeps its pairs.
// - input from estimates: 80, 100 and 150 offer a metalog card and, after it, a PERT card
//   labelled close match, whose achieved values equal the Python library's; the percentiles of a normal distribution offer normal first; choosing a
//   card fills the row and its preview shows the card's numbers; undo restores the input;
//   limits that exclude the values show the message at the limit's field.
//
// Every request the page makes must go to the page's own origin.
//
// Writes e2e/output/screen.png, e2e/output/form.png and e2e/output/timings.json.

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

// the model the form test builds, and how it is run
const FORM_MODEL = {
  name: "sum_model",
  inputs: {
    a: { type: "pert", low: 10, mode: 20, high: 40 },
    b: { type: "normal", mean: 5, std: 2 },
  },
  outputs: { total: "a + b" },
};
const FORM_SAMPLES = 5000;

// the model of the preview and correlation steps
const CORR_TEXT = `name: corr_model
inputs:
  a:
    type: pert
    low: 10
    mode: 20
    high: 40
  b:
    type: normal
    mean: 5
    std: 2
  c:
    type: uniform
    low: 0
    high: 1
outputs:
  total: a + b + c
`;
const TARGET = 0.6;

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

// runs Python code from the repository with `input` on stdin, and returns its JSON output
function python(code, input = "") {
  const out = execFileSync("uv", ["run", "--no-sync", "python", "-c", code], {
    cwd: ROOT,
    encoding: "utf8",
    input,
    stdio: ["pipe", "pipe", "inherit"],
  });
  return JSON.parse(out.trim().split("\n").pop());
}

// the mean of total of the form model, from the repository's Python
function formExpected() {
  return python(
    `
import json, sys
from kerteriz import Model, commands
text = Model.from_dict(json.loads(sys.stdin.read())).to_yaml()
document = commands.execute("simulate", content=text, n=${FORM_SAMPLES}, seed=${SEED})
row = next(r for r in commands.to_jsonable(document["summary"]) if r["variable"] == "total")
print(json.dumps({"mean": row["mean"], "meanShown": commands.number(row["mean"])}))
`,
    JSON.stringify(FORM_MODEL),
  );
}

// whether the YAML text loads in Python as the given model
function sameModel(text, model) {
  return python(
    `
import json, sys, yaml
from kerteriz import Model
given = json.loads(sys.stdin.read())
loaded = Model.from_dict(yaml.safe_load(given["text"])).to_dict()
print(json.dumps(loaded == Model.from_dict(given["model"]).to_dict()))
`,
    JSON.stringify({ text, model }),
  );
}

// the sections of two YAML texts, parsed, and whether the second is a valid model
function parsedSections(before, after, keys) {
  return python(
    `
import json, sys, yaml
from kerteriz import Model
given = json.loads(sys.stdin.read())
a, b = yaml.safe_load(given["before"]), yaml.safe_load(given["after"])
Model.from_dict(b, base_dir="examples/project_cost")
print(json.dumps({k: [a.get(k), b.get(k)] for k in given["keys"]}))
`,
    JSON.stringify({ before, after, keys }),
  );
}

// the preview numbers of a distribution, from the repository's Python
function previewExpected(distribution) {
  return python(
    `
import json, sys
from kerteriz import commands
d = commands.execute("preview_distribution", distribution=json.loads(sys.stdin.read()))
keys = ("mean", "std", "p5", "p50", "p95")
print(json.dumps({**{k: d[k] for k in keys}, **{k + "Shown": commands.number(d[k]) for k in keys}}))
`,
    JSON.stringify(distribution),
  );
}

// what estimate_input gives in the repository's Python, and the 10th, 50th and 90th percentiles
// of Normal(100, 15) as the text to type
function estimateExpected(points) {
  return python(
    `
import json, sys
from kerteriz import commands, Normal
given = json.loads(sys.stdin.read())
d = commands.execute("estimate_input", points=given)
normal = Normal(100, 15)
typed = [repr(float(normal.ppf(q / 100))) for q in (10, 50, 90)]
print(json.dumps({"matches": d["matches"], "close": d["close"], "normalTyped": typed}))
`,
    JSON.stringify(points),
  );
}

// the rank correlation of a and b that Python achieves running the model text with the seed
function achievedCorrelation(text, n, seed) {
  return python(
    `
import json, sys
import yaml
from kerteriz import Model, simulate
given = json.loads(sys.stdin.read())
model = Model.from_dict(yaml.safe_load(given["text"]))
result = simulate(model, n=given["n"], seed=given["seed"])
print(json.dumps(float(result.correlation(names=["a", "b"]).loc["a", "b"])))
`,
    JSON.stringify({ text, n, seed }),
  );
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
    // a dialog is expected only where `dialogs.answers` holds the answer to give
    const dialogs = { answers: [], seen: [] };
    page.on("dialog", (dialog) => {
      dialogs.seen.push(dialog.message());
      const answer = dialogs.answers.shift();
      if (answer === undefined) problems.push(`unexpected dialog: ${dialog.message()}`);
      void (answer === true ? dialog.accept() : dialog.dismiss());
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

    // makes a form edit and waits until the form is in step: the engine has answered the
    // newest form change, so the text and the status line are those of the edit. Returns the
    // status line. Every read of the text or the status after a form edit goes through this.
    async function inStep(edit) {
      const form = page.getByTestId("form-view");
      const before = Number(await form.getAttribute("data-changes"));
      await edit();
      // the count only grows: a count other than before means this edit's change is made
      await page
        .locator(`[data-testid="form-view"][data-in-step="true"]:not([data-changes="${before}"])`)
        .waitFor({ timeout: CHECK_TIMEOUT });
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

    // 1. load: the project_cost example, valid, in the Form view on a first visit; the Text
    // view, once chosen, is remembered for the steps below
    const started = Date.now();
    await page.goto(origin + PREFIX);
    await page
      .getByTestId("form-view")
      .waitFor({ timeout: LOAD_TIMEOUT })
      .catch(async (error) => {
        fail(`first load: no Form view: ${await whyNot(error)}`);
      });
    if (!(await page.getByRole("radio", { name: "Form", exact: true }).isChecked())) {
      fail("the Form view is not the one chosen on a first visit");
    }
    console.log("a first visit opens the Form view");
    await page.getByRole("radio", { name: "Text", exact: true }).check();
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

    // 8. the Form view
    const formWant = formExpected();
    const formView = page.getByTestId("form-view");
    const inputRow = (n) => page.getByTestId("input-row").nth(n);
    const outputRow = (n) => page.getByTestId("output-row").nth(n);
    const viewSwitch = (name) => page.getByRole("radio", { name, exact: true });
    async function showText() {
      await viewSwitch("Text").check();
      await editor.waitFor({ timeout: CHECK_TIMEOUT });
      return editor.inputValue();
    }
    async function showForm() {
      await viewSwitch("Form").check();
      await formView.waitFor({ timeout: CHECK_TIMEOUT });
    }
    async function setName(row, name) {
      const field = row.getByRole("textbox", { name: "Name", exact: true });
      await inStep(async () => {
        await field.fill(name);
        await field.press("Enter");
      });
    }

    await modelTab.click();
    await editor.fill("");
    await showForm();
    if (await page.getByTestId("input-row").count()) fail("the empty model shows inputs");
    await page.getByRole("textbox", { name: "Name", exact: true }).fill(FORM_MODEL.name);
    await page.getByRole("button", { name: "Add an input" }).click();
    await setName(inputRow(0), "a");
    await inputRow(0).getByRole("combobox", { name: "Kind", exact: true }).selectOption("pert");
    for (const [key, value] of Object.entries(FORM_MODEL.inputs.a)) {
      if (key !== "type")
        await inputRow(0).getByRole("textbox", { name: key, exact: true }).fill(String(value));
    }
    await page.getByRole("button", { name: "Add an input" }).click();
    await setName(inputRow(1), "b");
    await inputRow(1).getByRole("combobox", { name: "Kind", exact: true }).selectOption("normal");
    for (const [key, value] of Object.entries(FORM_MODEL.inputs.b)) {
      if (key !== "type")
        await inputRow(1).getByRole("textbox", { name: key, exact: true }).fill(String(value));
    }
    await page.getByRole("button", { name: "Add an output" }).click();
    await setName(outputRow(0), "total");
    const formula = outputRow(0).getByRole("textbox", { name: "Formula", exact: true });
    const edited = Date.now();
    const formValid = await inStep(() => formula.fill(FORM_MODEL.outputs.total));
    timings.formEditToStatusMs = Date.now() - edited;
    if (formValid !== "Valid model sum_model: 2 inputs, 1 output, 0 decisions.") {
      fail(`unexpected status after the form edits: ${formValid}`);
    }
    console.log(`form edit to validation status: ${timings.formEditToStatusMs} ms`);
    await page.screenshot({ path: join(OUTPUT, "form.png"), fullPage: true });

    await page.getByLabel("Samples", { exact: true }).fill(String(FORM_SAMPLES));
    await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
    await page.getByRole("button", { name: "Remove question 1" }).click();
    await runButton.click();
    await page
      .getByTestId("run-line")
      .filter({ hasText: `${FORM_SAMPLES} samples` })
      .waitFor({ timeout: RUN_TIMEOUT })
      .catch(async (error) => {
        fail(`no result of the form model: ${await whyNot(error)}`);
      });
    const formMean = Number(await cell.getAttribute("title"));
    if (Math.abs(formMean - formWant.mean) > 1e-9 * Math.abs(formWant.mean)) {
      fail(`the form model has mean ${formMean}, Python gives ${formWant.mean}`);
    }
    console.log(`form model: mean of total ${formMean}, equal to Python`);
    await modelTab.click();

    const written = await showText();
    if (!sameModel(written, FORM_MODEL))
      fail(`the text the form wrote is another model:\n${written}`);
    console.log("the form's text loads in Python as the same model");

    await editor.fill(written.replace("std: 2", "std: 3"));
    await answer("Valid model sum_model");
    await showForm();
    const std = await inputRow(1).getByRole("textbox", { name: "std", exact: true }).inputValue();
    if (std !== "3") fail(`the form shows std ${std} after the text set 3`);
    console.log("a parameter edited in the text shows in the form");

    const brokenStatus = await inStep(() => formula.fill("a + b + nope"));
    if (!brokenStatus.startsWith("Not valid")) fail(`unexpected status: ${brokenStatus}`);
    const rowError = outputRow(0).getByTestId("row-error");
    if (!(await rowError.count())) fail("the broken formula shows no error at its row");
    if (!(await rowError.textContent()).includes("'nope'")) {
      fail(`unexpected row error: ${await rowError.textContent()}`);
    }
    const described = (await formula.getAttribute("aria-describedby")) ?? "";
    if (
      (await formula.getAttribute("aria-invalid")) !== "true" ||
      !described.split(" ").includes(await rowError.getAttribute("id"))
    ) {
      fail("the broken formula is not marked invalid and described by its error");
    }
    if (await runButton.isEnabled()) fail("Run is enabled for a broken formula");
    const fixedStatus = await inStep(() => formula.fill("a + b"));
    if (!fixedStatus.startsWith("Valid model sum_model")) fail(`unexpected status: ${fixedStatus}`);
    if (await rowError.count()) fail("the row error stays after the fix");
    console.log("a broken formula shows its error at its row");

    const commented = `# a note\n${await showText()}`;
    await editor.fill(commented);
    await answer("Valid model sum_model");
    await showForm();
    const description = page.getByRole("textbox", { name: "Description", exact: true });
    dialogs.seen.length = 0;
    dialogs.answers.push(false);
    await description.fill("cancelled");
    if (dialogs.seen.length !== 1) fail(`${dialogs.seen.length} dialogs, not 1`);
    if ((await showText()) !== commented) fail("cancelling the warning changed the text");
    await showForm();
    dialogs.answers.push(true);
    await inStep(() => description.fill("kept"));
    await inStep(() => description.fill("kept again"));
    if (dialogs.seen.length !== 2)
      fail(`the warning came ${dialogs.seen.length - 1} times after OK`);
    const rewritten = await showText();
    if (rewritten.includes("#") || !rewritten.includes("description: kept again")) {
      fail(`unexpected text after the form edits:\n${rewritten}`);
    }
    console.log("the comment warning came once; cancelling it left the text unchanged");

    const project = readFileSync(join(ROOT, "examples", "project_cost", "model.yaml"), "utf8");
    await editor.fill(project);
    await answer("Valid model project_cost");
    await showForm();
    const others = await page.getByTestId("other-section").allTextContents();
    if (
      others.some((t) => t.startsWith("correlations")) ||
      !others.some((t) => t.startsWith("data"))
    ) {
      fail(`unexpected sections left to the Text view: ${others.join(", ")}`);
    }
    const pairCell = page.getByRole("textbox", { name: "labour and material", exact: true });
    if ((await pairCell.inputValue()) !== "0.5")
      fail("the correlation grid does not show the pair");
    dialogs.answers.push(true);
    const rateStatus = await inStep(() =>
      page
        .locator('[data-testid="input-row"][data-name="rate"]')
        .getByRole("textbox", { name: "Value", exact: true })
        .fill("13"),
    );
    if (!rateStatus.startsWith("Valid model project_cost"))
      fail(`unexpected status: ${rateStatus}`);
    const afterEdit = await showText();
    const sections = parsedSections(project, afterEdit, ["data", "correlations"]);
    for (const [key, [before, after]] of Object.entries(sections)) {
      if (JSON.stringify(before) !== JSON.stringify(after)) fail(`the form changed ${key}`);
    }
    if (!afterEdit.includes("rate: 13")) fail("the form edit of rate is not in the text");
    console.log("a form edit keeps the data and correlations sections");

    // 9. previews and the correlation form
    await editor.fill(CORR_TEXT);
    await answer("Valid model corr_model");
    await showForm();
    const rowOf = (name) => page.locator(`[data-testid="input-row"][data-name="${name}"]`);
    const numbersOf = (name) => rowOf(name).getByTestId("preview-numbers");
    async function previewMatches(name, distribution) {
      const pwant = previewExpected(distribution);
      const numbers = numbersOf(name);
      await numbers.waitFor({ timeout: CHECK_TIMEOUT });
      for (const key of ["mean", "std", "p5", "p50", "p95"]) {
        const got = Number(await numbers.getAttribute(`data-${key}`));
        if (Math.abs(got - pwant[key]) > 1e-12 * Math.max(1, Math.abs(pwant[key]))) {
          fail(`preview ${key} of ${name}: page ${got}, Python ${pwant[key]}`);
        }
      }
      const line = (await numbers.textContent()).replace(/\s+/g, " ").trim();
      const wantLine =
        `mean ${pwant.meanShown} · std ${pwant.stdShown} · P5 ${pwant.p5Shown} · ` +
        `P50 ${pwant.p50Shown} · P95 ${pwant.p95Shown}`;
      if (line !== wantLine) fail(`preview of ${name} reads "${line}", Python "${wantLine}"`);
      const figure = rowOf(name).getByRole("img");
      if (!(await figure.getAttribute("aria-label")).includes(`median ${pwant.p50Shown}`)) {
        fail(`the preview of ${name} has no text alternative with its numbers`);
      }
    }
    await previewMatches("a", { type: "pert", low: 10, mode: 20, high: 40 });
    if ((await rowOf("a").locator('[data-testid="preview"]').count()) !== 1)
      fail("no preview of a");
    console.log("a PERT input shows the preview numbers Python gives");

    const before = await numbersOf("a").getAttribute("data-p95");
    const high = rowOf("a").getByRole("textbox", { name: "high", exact: true });
    const changedAt = Date.now();
    await high.fill("60");
    await rowOf("a")
      .locator(
        `[data-testid="preview"][data-state="ready"] ` +
          `[data-testid="preview-numbers"]:not([data-p95="${before}"])`,
      )
      .waitFor({ timeout: CHECK_TIMEOUT });
    timings.previewMs = Date.now() - changedAt;
    await previewMatches("a", { type: "pert", low: 10, mode: 20, high: 60 });
    console.log(`changing high updates the preview after ${timings.previewMs} ms`);

    const mode = rowOf("a").getByRole("textbox", { name: "mode", exact: true });
    await mode.fill("70");
    const reason = rowOf("a").getByTestId("preview-problem");
    await reason.waitFor({ timeout: CHECK_TIMEOUT });
    if (!(await reason.textContent()).includes("mode must be at most high")) {
      fail(`unexpected preview reason: ${await reason.textContent()}`);
    }
    if (
      !((await mode.getAttribute("aria-describedby")) ?? "").includes(
        await reason.getAttribute("id"),
      )
    ) {
      fail("the preview reason is not tied to the mode field");
    }
    const fixed = await rowOf("a").getByTestId("preview-numbers").count();
    if (fixed) fail("the preview shows numbers for invalid parameters");
    await mode.fill("20");
    await numbersOf("a").waitFor({ timeout: CHECK_TIMEOUT });
    console.log("an invalid parameter shows the reason in the preview");

    // one correlation in the grid, a run with seed 1 and Python's achieved correlation
    const corrCell = (a, b) => page.getByRole("textbox", { name: `${a} and ${b}`, exact: true });
    const corrStatus = await inStep(() => corrCell("a", "b").fill(String(TARGET)));
    if (!corrStatus.startsWith("Valid model corr_model")) fail(`unexpected status: ${corrStatus}`);
    const mirror = page.getByTestId("mirror-cell").first();
    if ((await mirror.textContent()).trim() !== String(TARGET))
      fail("the lower half does not mirror");
    await page.getByLabel("Samples", { exact: true }).fill(String(FORM_SAMPLES));
    await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
    await runButton.click();
    await page
      .getByTestId("run-line")
      .filter({ hasText: "corr_model" })
      .waitFor({ timeout: RUN_TIMEOUT })
      .catch(async (error) => {
        fail(`no result of the correlated model: ${await whyNot(error)}`);
      });
    await modelTab.click();
    const [corrDownload] = await Promise.all([
      page.waitForEvent("download", { timeout: CHECK_TIMEOUT }),
      page.getByRole("button", { name: "Download", exact: true }).click(),
    ]);
    const corrText = readFileSync(await corrDownload.path(), "utf8");
    const achieved = achievedCorrelation(corrText, FORM_SAMPLES, SEED);
    if (Math.abs(achieved - TARGET) > 0.02) {
      fail(`achieved rank correlation ${achieved}, target ${TARGET}`);
    }
    console.log(`one grid correlation: achieved ${achieved.toFixed(4)} for target ${TARGET}`);

    // an impossible matrix: the engine's message at the section, then adjust
    await inStep(() => corrCell("a", "b").fill("0.9"));
    await inStep(() => corrCell("a", "c").fill("0.9"));
    await inStep(() => corrCell("b", "c").fill("-0.9"));
    const corrError = page.getByTestId("correlation-error");
    if (!(await corrError.count())) fail("an impossible matrix shows no message");
    const corrMessage = await corrError.textContent();
    if (!corrMessage.includes("not positive semidefinite") || !corrMessage.includes("Adjust")) {
      fail(`unexpected correlation error: ${corrMessage}`);
    }
    if (await runButton.isEnabled()) fail("Run is enabled for an impossible matrix");
    const adjusted = await inStep(() => page.getByRole("checkbox", { name: "Adjust" }).check());
    if (!adjusted.startsWith("Valid model corr_model")) fail(`unexpected status: ${adjusted}`);
    if (await corrError.count()) fail("the correlation error stays after adjust");
    await runButton.click();
    await page
      .getByTestId("run-line")
      .filter({ hasText: "corr_model" })
      .waitFor({ timeout: RUN_TIMEOUT })
      .catch(async (error) => {
        fail(`no result with adjust: ${await whyNot(error)}`);
      });
    await modelTab.click();
    console.log("an impossible matrix shows the engine's message; adjust makes it run");

    // renaming a correlated input keeps its pairs
    dialogs.answers.push(true); // also rename it in the formula
    const nameField = rowOf("a").getByRole("textbox", { name: "Name", exact: true });
    const renamedStatus = await inStep(async () => {
      await nameField.fill("x");
      await nameField.press("Enter");
    });
    if (!renamedStatus.startsWith("Valid model corr_model"))
      fail(`unexpected status: ${renamedStatus}`);
    if ((await corrCell("x", "b").inputValue()) !== "0.9") fail("the renamed input lost its pair");
    const renamed = await showText();
    if (!renamed.includes("- x") || renamed.includes("- a\n")) {
      fail(`the pairs do not use the new name:\n${renamed}`);
    }
    console.log("renaming a correlated input keeps its pairs");

    // 10. an input from estimates
    await editor.fill(CORR_TEXT);
    await answer("Valid model corr_model");
    await showForm();
    const skewed = estimateExpected([
      [10, 80],
      [50, 100],
      [90, 150],
    ]);
    const estimateButton = rowOf("a").getByRole("button", { name: "From estimates for input a" });
    await estimateButton.click();
    const panel = rowOf("a").getByTestId("estimate-panel");
    await panel.waitFor({ timeout: CHECK_TIMEOUT });
    if ((await estimateButton.getAttribute("aria-expanded")) !== "true")
      fail("the From estimates button does not say the panel is open");
    const estimateValue = (words) => panel.getByRole("textbox", { name: words, exact: false });
    const low = estimateValue("Low: only 1 in 10 cases is below this");
    const middle = estimateValue("Middle: half the cases are below this");
    const highValue = estimateValue("High: only 1 in 10 cases is above this");
    if (!(await low.evaluate((field) => field === field.ownerDocument.activeElement)))
      fail("the panel does not put the focus on its first value");
    const cards = panel.getByTestId("estimate-card");
    // the cards for the values typed: once the status names a count of matches
    async function cardsFor(values) {
      const at = Date.now();
      await low.fill(values[0]);
      await middle.fill(values[1]);
      await highValue.fill(values[2]);
      // "ready" only once the engine has answered for the values now in the fields
      await panel
        .locator('.estimate-results[data-state="ready"]')
        .waitFor({ timeout: CHECK_TIMEOUT });
      timings.estimateMs = Date.now() - at;
      return cards.evaluateAll((all) =>
        all.map((card) => ({
          family: card.dataset.family,
          close: card.dataset.close === "true",
          achieved: card.dataset.achieved.split(",").map(Number),
          mean: Number(card.dataset.mean),
        })),
      );
    }
    const skewedCards = await cardsFor(["80", "100", "150"]);
    const offered = [
      ...skewed.matches.map((m) => `${m.family}:false`),
      ...skewed.close.map((m) => `${m.family}:true`),
    ];
    if (skewedCards.map((c) => `${c.family}:${c.close}`).join() !== offered.join()) {
      fail(`cards ${JSON.stringify(skewedCards)}, Python ${offered}`);
    }
    const pertCard = skewedCards.find((c) => c.family === "pert");
    const pertWant = skewed.close.find((m) => m.family === "pert");
    if (!pertCard?.close || !pertWant) fail("no close PERT card for 80, 100 and 150");
    pertWant.achieved.forEach((want, i) => {
      if (Math.abs(pertCard.achieved[i] - want) > 1e-9 * Math.abs(want)) {
        fail(`PERT achieves ${pertCard.achieved}, Python ${pertWant.achieved}`);
      }
    });
    if ((await panel.getByRole("button", { name: /^Use PERT \(close match\): / }).count()) !== 1)
      fail("the PERT card is not labelled a close match");
    const metalogCard = skewedCards.find((c) => c.family === "metalog");
    const metalogWant = skewed.matches.find((m) => m.family === "metalog");
    if (!metalogCard || !metalogWant) fail("no metalog card for 80, 100 and 150");
    metalogWant.achieved.forEach((want, i) => {
      if (Math.abs(metalogCard.achieved[i] - want) > 1e-9 * Math.abs(want)) {
        fail(`metalog achieves ${metalogCard.achieved}, Python ${metalogWant.achieved}`);
      }
    });
    const metalogButton = panel.getByRole("button", { name: /^Use Metalog: / });
    if ((await metalogButton.count()) !== 1) fail("the metalog card is not a named button");
    const notOffered = panel.getByTestId("not-offered");
    await notOffered.locator("summary").click();
    if (
      !(await notOffered.locator('[data-family="triangular"]').textContent()).includes("misses by")
    )
      fail("the families not offered do not say why");
    console.log(
      `80, 100 and 150 offer ${skewedCards.map((c) => c.family).join(", ")}, ` +
        `achieved values equal to Python's (${timings.estimateMs} ms)`,
    );

    const normalCards = await cardsFor(skewed.normalTyped);
    if (normalCards[0]?.family !== "normal")
      fail(`the percentiles of a normal offer ${normalCards[0]?.family} first`);
    const normalChosen = estimateExpected(
      skewed.normalTyped.map((v, i) => [[10, 50, 90][i], Number(v)]),
    ).matches[0].distribution;
    const textBefore = await showText();
    await showForm();
    await estimateButton.click();
    await cardsFor(skewed.normalTyped);
    await inStep(() => panel.getByRole("button", { name: /^Use Normal: / }).click());
    if (await panel.count()) fail("the panel stays open after a choice");
    if (!(await estimateButton.evaluate((button) => button === button.ownerDocument.activeElement)))
      fail("the focus does not return to the From estimates button");
    const kind = await rowOf("a").getByRole("combobox", { name: "Kind", exact: true }).inputValue();
    if (kind !== "normal") fail(`the row is ${kind} after choosing normal`);
    await previewMatches("a", normalChosen);
    if (Number(await numbersOf("a").getAttribute("data-mean")) !== normalCards[0].mean)
      fail("the row's preview differs from the card's numbers");
    console.log("choosing the normal card fills the row; its preview shows the card's numbers");

    await inStep(() => page.getByRole("button", { name: "Undo", exact: true }).click());
    const undone = parsedSections(textBefore, await showText(), ["inputs"]).inputs;
    if (JSON.stringify(undone[0]) !== JSON.stringify(undone[1]))
      fail(`undo did not restore the input: ${JSON.stringify(undone[1])}`);
    await showForm();
    console.log("undo restores the input as it was");

    await estimateButton.click();
    await low.fill("80");
    await middle.fill("100");
    await highValue.fill("150");
    const below = panel.getByRole("textbox", { name: "Cannot be below", exact: true });
    await below.fill("90");
    const limitProblem = panel.getByTestId("estimate-problem");
    await limitProblem.waitFor({ timeout: CHECK_TIMEOUT });
    if (!(await limitProblem.textContent()).includes("cannot be below 90"))
      fail(`unexpected limit message: ${await limitProblem.textContent()}`);
    if (
      !((await below.getAttribute("aria-describedby")) ?? "").includes(
        await limitProblem.getAttribute("id"),
      )
    )
      fail("the limit message is not tied to its field");
    if (await cards.count()) fail("cards are shown for limits that exclude the values");
    await below.press("Escape");
    await panel.waitFor({ state: "detached", timeout: CHECK_TIMEOUT });
    console.log("limits that exclude the values show the message at the field; Escape closes");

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
