// End to end test of the Results tab of the production build in headless Chromium.
//
//   npm run build && node e2e/results.mjs     (npm run e2e runs it next to run.mjs)
//
// Serves web/dist from a server it starts and stops itself (see helpers.mjs), runs
// project_cost with seed 1 and checks the sections and downloads against the Python library
// in this repository, which runs the same model with the same seed and saves it:
//
// - Drivers: the top input and its rank correlation equal the library's; the one at a time
//   view shows a different swing for material than the view from the samples, equal to the
//   library's tornado of the model; the note on variance based indices is there;
// - Distribution: a target value gives the probability below it that the library gives;
// - Relationship: the rank correlation of two variables equals the library's;
// - Stability: settled at 10 000 samples with the tolerance of 1 %; after a run of 50 samples
//   and a tolerance of 0.1 %, not settled, with a suggestion to increase the samples;
// - downloads, through the Download menu used by keyboard: the report is one HTML file with
//   no reference to another origin and holds the model name; the samples CSV has every sample
//   and variable; the summary CSV a row per variable; the model YAML is the text that ran; a
//   chart's SVG parses as XML; every file name carries the model name and the seed.
//
// Every request the page makes must go to the page's own origin. Writes
// e2e/output/results.png and e2e/output/results-timings.json.

import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { chromium } from "playwright";
import {
  CHECK_TIMEOUT,
  checkBuild,
  fail,
  OUTPUT,
  openPage,
  PREFIX,
  python,
  RUN_TIMEOUT,
  serve,
} from "./helpers.mjs";

const MODEL = "project_cost";
const SEED = 1;
const SAMPLES = 10000;
const FEW = 50;
const TARGET = 250;
const TIGHT = 0.1; // per cent

// what the library gives for the same runs
function expected() {
  return python(`
import json, tempfile
from kerteriz import commands
from kerteriz.simulation import Result
out = {}
with tempfile.TemporaryDirectory() as tmp:
    folder = tmp + "/run"
    commands.execute("simulate", "examples/${MODEL}/model.yaml", n=${SAMPLES}, seed=${SEED},
                     save=folder)
    result = Result.load(folder)
    table = commands.execute("sensitivity", folder, output="total")["table"]
    out["top"] = {"input": table["input"].iloc[0], "spearman": float(table["spearman"].iloc[0])}
    tornado = result.tornado("total")
    out["samplesSwing"] = float(tornado.set_index("input").loc["material", "swing"])
    from kerteriz.sensitivity import tornado as one_at_a_time
    model = one_at_a_time(result.model, "total")
    out["modelSwing"] = float(model.set_index("input").loc["material", "swing"])
    out["below"] = float((result.values("total") <= ${TARGET}).mean())
    out["rho"] = float(result.correlation("spearman", ["labour", "total"]).iloc[0, 1])
    out["columns"] = list(result.names)
    out["settled"] = [s["converged"] for s in
                      commands.execute("convergence", folder, name="total")["statistics"]]
    commands.execute("simulate", "examples/${MODEL}/model.yaml", n=${FEW}, seed=${SEED},
                     save=tmp + "/few")
    out["fewSettled"] = [s["converged"] for s in commands.execute(
        "convergence", tmp + "/few", name="total", tolerance=${TIGHT / 100})["statistics"]]
print(json.dumps(out))
`);
}

// whether an SVG file parses as XML, in Python
function parsesAsXml(text) {
  return python(
    `
import json, sys
from xml.etree import ElementTree
root = ElementTree.fromstring(sys.stdin.read())
print(json.dumps(root.tag.endswith("svg")))
`,
    text,
  );
}

function close(a, b, what) {
  if (!(Math.abs(a - b) <= 1e-9 * Math.max(1, Math.abs(b))))
    fail(`${what}: page ${a}, Python ${b}`);
}

async function main() {
  checkBuild();
  const want = expected();
  console.log(`Python: top driver ${want.top.input} (${want.top.spearman})`);

  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  const timings = { sections: {} };
  try {
    const { page, editor, whyNot, ready, checkClean } = await openPage(browser);
    const runButton = page.getByRole("button", { name: "Run", exact: true });
    const modelTab = page.getByRole("tab", { name: "Model" });
    const runLine = page.getByTestId("run-line");
    const section = (key) => page.locator(`[data-section="${key}"]`);
    const toggle = (key) => section(key).locator(".section-toggle");
    const loaded = (key) => section(key).locator('.section-content[data-state="ready"]');

    // opens a section and returns the milliseconds until what it shows has loaded
    async function open(key, record = true) {
      const at = Date.now();
      await toggle(key).click();
      if ((await toggle(key).getAttribute("aria-expanded")) !== "true") fail(`${key} did not open`);
      await loaded(key).waitFor({ timeout: CHECK_TIMEOUT });
      const ms = Date.now() - at;
      if (record) timings.sections[key] = ms;
      return ms;
    }

    async function run(samples) {
      await modelTab.click();
      await page.getByLabel("Samples", { exact: true }).fill(String(samples));
      await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
      await runButton.click();
      await page
        .locator(`[data-testid="run-line"]:has-text("${samples} samples")`)
        .waitFor({ timeout: RUN_TIMEOUT })
        .catch(async (error) => {
          fail(`no result of ${samples} samples: ${await whyNot(error)}`);
        });
    }

    // a download through the Download menu, used by keyboard: Enter opens it, the arrow keys
    // move to the item, Enter chooses it
    async function download(label) {
      const menuButton = page.getByRole("button", { name: "Download", exact: true });
      await menuButton.focus();
      await page.keyboard.press("Enter");
      const items = page.getByRole("menuitem");
      const labels = await items.allTextContents();
      const index = labels.indexOf(label);
      if (index < 0) fail(`no menu item ${label}: ${labels.join(", ")}`);
      for (let i = 0; i < index; i++) await page.keyboard.press("ArrowDown");
      const focused = await page.evaluate(() => globalThis.document.activeElement?.textContent);
      if (focused !== label) fail(`the arrow keys reached ${focused}, not ${label}`);
      const [file] = await Promise.all([
        page.waitForEvent("download", { timeout: CHECK_TIMEOUT }),
        page.keyboard.press("Enter"),
      ]);
      const text = readFileSync(await file.path(), "utf8");
      return { name: file.suggestedFilename(), text };
    }

    await page.goto(origin + PREFIX);
    await page.getByTestId("form-view").waitFor({ timeout: RUN_TIMEOUT });
    await page.getByRole("radio", { name: "Text", exact: true }).check();
    timings.readySeconds = await ready("load");
    const text = await editor.inputValue();
    await run(SAMPLES);
    if (!(await runLine.textContent()).includes(`seed ${SEED}`)) fail("the run has another seed");

    // the summary and the distribution are open; reopening measures their load
    for (const key of ["summary", "distribution"]) {
      await toggle(key).click();
      await open(key);
    }
    const percentile = section("summary").getByRole("checkbox", { name: "P5", exact: true });
    await percentile.uncheck();
    if (await section("summary").locator('td[data-column="p5"]').count())
      fail("the unchecked P5 column is still shown");
    await percentile.check();
    console.log("summary: the percentile columns follow the selector");

    // Distribution: the target value
    await section("distribution").getByLabel("Target value (optional)").fill(String(TARGET));
    const target = page.locator('[data-testid="target-probability"]:not([data-below=""])');
    await target.waitFor({ timeout: CHECK_TIMEOUT }).catch(async (error) => {
      fail(
        `no target probability: ${await section("distribution").innerText()}; ${await whyNot(error)}`,
      );
    });
    close(Number(await target.getAttribute("data-below")), want.below, "P(total <= 250)");
    console.log(`target: ${(await target.textContent()).trim()}, equal to Python`);

    // Drivers
    await open("drivers");
    const top = section("drivers").locator('[data-testid="drivers-table"] tbody tr').first();
    if ((await top.getAttribute("data-input")) !== want.top.input)
      fail(`top driver ${await top.getAttribute("data-input")}, Python ${want.top.input}`);
    close(
      Number(await top.getAttribute("data-spearman")),
      want.top.spearman,
      "top rank correlation",
    );
    const swing = async (view) =>
      Number(
        await section("drivers")
          .locator(`[data-testid="tornado-table"][data-view="${view}"] tr[data-input="material"]`)
          .getAttribute("data-swing"),
      );
    const fromSamples = await swing("samples");
    close(fromSamples, want.samplesSwing, "swing of material from the samples");
    if ((await section("drivers").getByTestId("sobol-note").textContent()).indexOf("SALib") < 0)
      fail("no note on variance based indices");
    await section("drivers").getByLabel("One at a time", { exact: true }).check();
    await loaded("drivers").waitFor({ timeout: CHECK_TIMEOUT });
    await section("drivers").getByTestId("spider").waitFor({ timeout: CHECK_TIMEOUT });
    const oneAtATime = await swing("one_at_a_time");
    close(oneAtATime, want.modelSwing, "swing of material one at a time");
    if (oneAtATime === fromSamples) fail("the two views show the same swing for material");
    console.log(
      `drivers: top ${want.top.input} (${want.top.spearman.toFixed(4)}); material swings ` +
        `${fromSamples.toFixed(2)} from the samples, ${oneAtATime.toFixed(2)} one at a time`,
    );

    // Relationship
    await open("relationship");
    const rho = page.locator('[data-testid="rank-correlation"]:not([data-value=""])');
    await rho.waitFor({ timeout: CHECK_TIMEOUT });
    close(Number(await rho.getAttribute("data-value")), want.rho, "rank correlation");
    console.log(`relationship: rank correlation of labour and total ${want.rho.toFixed(4)}`);

    // Stability
    await open("stability");
    const settled = section("stability").getByTestId("settled");
    const flags = await settled.evaluateAll((all) =>
      all.map((e) => e.dataset.converged === "true"),
    );
    if (JSON.stringify(flags) !== JSON.stringify(want.settled))
      fail(`settled ${flags}, Python ${want.settled}`);
    if (!(await settled.first().textContent()).includes("has settled"))
      fail(`unexpected sentence: ${await settled.first().textContent()}`);
    console.log(`stability at ${SAMPLES}: ${(await settled.first().textContent()).trim()}`);
    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "results.png"), fullPage: true });

    // Downloads
    const stem = `${MODEL}-seed${SEED}`;
    const report = await download("Report (HTML)");
    if (report.name !== `${stem}-report.html`) fail(`report named ${report.name}`);
    if (!report.text.includes(MODEL)) fail("the report does not hold the model name");
    const references = [
      ...report.text.matchAll(/\b(?:src|href|action|srcset)\s*=\s*["']?([^"'\s>]+)/gi),
    ].map((m) => m[1]);
    const urls = [...report.text.matchAll(/(?:https?:)?\/\/[\w.-]+/gi)].map((m) => m[0]);
    if (references.some((r) => !r.startsWith("#") && !r.startsWith("data:")))
      fail(`the report refers to other files: ${references.join(", ")}`);
    if (urls.some((u) => u !== "http://www.w3.org"))
      fail(`the report refers to another origin: ${urls.join(", ")}`);
    if (/<link\b|@import|url\((?!#|data:)/i.test(report.text))
      fail("the report loads a style sheet or resource");
    timings.reportBytes = Buffer.byteLength(report.text);
    console.log(`report: ${report.name}, ${timings.reportBytes} bytes, one file`);

    const samples = await download("Samples (CSV)");
    if (samples.name !== `${stem}-samples.csv`) fail(`samples named ${samples.name}`);
    const lines = samples.text.trimEnd().split("\n");
    if (lines[0] !== want.columns.join(",")) fail(`samples columns ${lines[0]}`);
    if (lines.length !== SAMPLES + 1) fail(`${lines.length - 1} sample rows, not ${SAMPLES}`);
    if (lines.some((l) => l.split(",").length !== want.columns.length))
      fail("a sample row has another number of columns");
    console.log(`samples: ${lines.length - 1} rows of ${want.columns.join(", ")}`);

    const summary = await download("Summary (CSV)");
    if (summary.name !== `${stem}-summary.csv`) fail(`summary named ${summary.name}`);
    if (summary.text.trimEnd().split("\n").length !== want.columns.length + 1)
      fail("the summary does not have a row per variable");
    const model = await download("Model (YAML)");
    if (model.name !== `${stem}-model.yaml` || model.text !== text)
      fail("the model download is not the text that ran");

    const [svgFile] = await Promise.all([
      page.waitForEvent("download", { timeout: CHECK_TIMEOUT }),
      section("distribution").getByTestId("svg-download").click(),
    ]);
    const svg = readFileSync(await svgFile.path(), "utf8");
    if (svgFile.suggestedFilename() !== `${stem}-histogram-total.svg`)
      fail(`chart named ${svgFile.suggestedFilename()}`);
    if (!parsesAsXml(svg)) fail("the SVG does not parse as XML");
    console.log("summary, model and chart downloads: named after the model and seed; SVG is XML");

    // a short run and a tight tolerance: not settled
    await run(FEW);
    await open("stability", false);
    await section("stability").getByLabel("Tolerance (%)").fill(String(TIGHT));
    const unsettled = section("stability").locator(
      '[data-testid="settled"][data-converged="false"]',
    );
    await unsettled.first().waitFor({ timeout: CHECK_TIMEOUT });
    const fewFlags = await section("stability")
      .getByTestId("settled")
      .evaluateAll((all) => all.map((e) => e.dataset.converged === "true"));
    if (JSON.stringify(fewFlags) !== JSON.stringify(want.fewSettled))
      fail(`settled at ${FEW}: ${fewFlags}, Python ${want.fewSettled}`);
    const sentence = (await unsettled.first().textContent()).trim();
    if (!sentence.includes("has not settled") || !sentence.includes("Increase the samples"))
      fail(`unexpected sentence: ${sentence}`);
    console.log(`stability at ${FEW}: ${sentence}`);

    const count = checkClean(origin);
    console.log(`${count} requests, all to ${origin}`);
    writeFileSync(
      join(OUTPUT, "results-timings.json"),
      JSON.stringify({ ...timings, requests: count }) + "\n",
    );
    console.log(`section load times (ms): ${JSON.stringify(timings.sections)}`);
  } finally {
    await browser.close();
    server.close();
  }
}

main().then(
  () => {
    console.log("results e2e passed");
  },
  (error) => {
    console.error(`results e2e failed: ${error.message}`);
    process.exit(1);
  },
);
