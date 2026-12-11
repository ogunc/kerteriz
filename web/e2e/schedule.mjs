// End to end test of the schedule screens, on the production build in headless Chromium.
//
//   npm run build && node e2e/schedule.mjs     (npm run e2e runs it next to the others)
//
// Serves web/dist from a server it starts and stops itself (see helpers.mjs). Python gives
// what the command line gives for examples/small_build/schedule.yaml. Starting from the model
// example:
//
// - the schedule example opens from the examples menu, under Schedules, without a reload and
//   shows the schedule screens; the project duration and the critical path in the Plan tab
//   equal the command line's;
// - a simulation of 10 000 samples with seed 1 runs in the worker while a 10 ms timer runs in
//   the page; its P50 and P80 equal the command line's for the same seed and samples, and a
//   target duration gives the probability the engine gives;
// - a dependency on a task that does not exist shows the engine's message, and the Plan tab
//   keeps the last plan, marked as that of the last valid text; repairing the text makes it
//   valid again;
// - Bar chart (SVG) downloads the engine's plan chart, which parses as XML;
// - a tree after the schedule, the schedule file from disk after the tree and the model after
//   the schedule open without a reload;
// - the page made no request to another origin.
//
// Writes e2e/output/schedule.png and e2e/output/schedule-risk.png.

import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright";
import {
  CHECK_TIMEOUT,
  checkBuild,
  fail,
  OUTPUT,
  openPage,
  LOAD_TIMEOUT,
  PREFIX,
  python,
  ROOT,
  RUN_TIMEOUT,
  serve,
} from "./helpers.mjs";

const SCHEDULE = join(ROOT, "examples", "small_build", "schedule.yaml");
const SAMPLES = 10000;
const SEED = 1;
const TARGET = 110;

function expected() {
  return python(`
import json
from kerteriz import commands
doc = commands.to_jsonable(commands.execute(
    "schedule", "examples/small_build/schedule.yaml", simulate=True, n=${SAMPLES},
    seed=${SEED}))
sim = doc["simulation"]
chart = commands.execute(
    "chart", "examples/small_build/schedule.yaml", kind="histogram", name="duration",
    n=${SAMPLES}, seed=${SEED}, target=${TARGET})
print(json.dumps({
    "duration": commands.number(doc["baseline"]["duration"]),
    "path": doc["baseline"]["critical_tasks"],
    "p50": sim["duration"]["p50"],
    "p80": sim["duration"]["p80"],
    "below": chart["target"]["below"],
}))
`);
}

async function main() {
  checkBuild();
  const folder = mkdtempSync(join(tmpdir(), "kerteriz-schedule-"));
  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  try {
    const want = expected();
    console.log(
      `command line: duration ${want.duration}, critical path ${want.path.join(" -> ")}, ` +
        `P50 ${want.p50}, P80 ${want.p80}`,
    );
    const { page, status, dialogs, whyNot, inStep, ready, checkClean } = await openPage(browser);
    const started = Date.now();
    await page.goto(`${origin}${PREFIX}`);
    await page
      .getByTestId("form-view")
      .waitFor({ timeout: LOAD_TIMEOUT })
      .catch(async (error) => {
        fail(`first load: no Form view: ${await whyNot(error)}`);
      });
    await page.getByRole("radio", { name: "Text", exact: true }).check();
    await ready("schedule");
    console.log(`engine ready after ${((Date.now() - started) / 1000).toFixed(1)} s`);

    const navigations = [];
    page.on("framenavigated", (frame) => {
      if (frame === page.mainFrame()) navigations.push(frame.url());
    });

    // the schedule example, listed under Schedules
    const example = page.getByLabel("Example", { exact: true });
    const listed = await example
      .locator('optgroup[label="Schedules"] option')
      .allTextContents();
    if (!listed.includes("small_build")) fail(`Schedules lists ${JSON.stringify(listed)}`);
    await example.selectOption({ label: "small_build" });
    await page.getByRole("button", { name: "Start from example" }).click();
    const valid = page.locator(
      '[data-testid="schedule-check"][data-pending="false"][data-state="valid"]',
    );
    await valid.waitFor({ timeout: CHECK_TIMEOUT }).catch(async (error) => {
      fail(`the schedule was not planned: ${await whyNot(error)}`);
    });
    const scheduleTab = page.getByRole("tab", { name: "Schedule", exact: true });
    const planTab = page.getByRole("tab", { name: "Plan", exact: true });
    const riskTab = page.getByRole("tab", { name: "Risk", exact: true });
    for (const tab of [scheduleTab, planTab, riskTab]) {
      if (!(await tab.isVisible())) fail("the schedule screens are not shown");
    }
    if (await page.getByRole("tab", { name: "Results" }).count()) {
      fail("the model's Results tab is shown for a schedule");
    }
    const editor = page.getByLabel("Schedule YAML", { exact: true });
    const original = await editor.inputValue();
    if (original !== readFileSync(SCHEDULE, "utf8")) fail("the editor does not hold the example");
    console.log(`status: ${(await page.getByTestId("schedule-status").textContent()).trim()}`);

    // the plan: the same duration and critical path as the command line
    await planTab.click();
    const duration = (await page.getByTestId("schedule-duration").textContent()).trim();
    const path = await page.getByTestId("schedule-path").locator("li").allTextContents();
    console.log(`app: duration ${duration}, critical path ${path.join(" -> ")}`);
    if (duration !== `${want.duration} working days`) {
      fail(`duration ${duration}, the command line gives ${want.duration}`);
    }
    if (JSON.stringify(path) !== JSON.stringify(want.path)) {
      fail(`critical path ${path.join(", ")}, the command line gives ${want.path.join(", ")}`);
    }
    const chart = page.getByTestId("schedule-chart").locator("svg");
    await chart.waitFor({ timeout: CHECK_TIMEOUT });
    const drawn = await chart.evaluate((svg) => svg.outerHTML);
    const widths = await page.evaluate(() => ({
      page: globalThis.document.documentElement.scrollWidth,
      window: globalThis.innerWidth,
    }));
    if (widths.page > widths.window) fail(`the page got wider: ${JSON.stringify(widths)}`);
    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "schedule.png"), fullPage: true });

    // the simulation, in the worker, while a timer runs in the page
    await riskTab.click();
    const risk = page.getByTestId("schedule-risk");
    await risk.getByLabel("Samples").fill(String(SAMPLES));
    await risk.getByLabel("Seed").fill(String(SEED));
    await page.evaluate(() => {
      const state = { last: performance.now(), gap: 0 };
      globalThis.__gaps = state;
      state.timer = setInterval(() => {
        const now = performance.now();
        state.gap = Math.max(state.gap, now - state.last);
        state.last = now;
      }, 10);
    });
    const ran = Date.now();
    await page.getByTestId("schedule-run").click();
    await page
      .getByTestId("schedule-run-line")
      .waitFor({ timeout: RUN_TIMEOUT })
      .catch(async (error) => {
        fail(`the simulation did not finish: ${await whyNot(error)}`);
      });
    const gap = await page.evaluate(() => {
      clearInterval(globalThis.__gaps.timer);
      return globalThis.__gaps.gap;
    });
    console.log(
      `simulation in ${((Date.now() - ran) / 1000).toFixed(1)} s, longest timer gap ` +
        `${gap.toFixed(0)} ms`,
    );
    if (gap > 250) fail(`the page did not stay responsive: a timer gap of ${gap} ms`);
    const p50 = Number(
      await page.getByTestId("schedule-p50").locator("td").first().getAttribute("data-value"),
    );
    const p80 = Number(
      await page.getByTestId("schedule-p80").locator("td").first().getAttribute("data-value"),
    );
    console.log(`app: P50 ${p50}, P80 ${p80}`);
    if (Math.abs(p50 - want.p50) > 1e-9 || Math.abs(p80 - want.p80) > 1e-9) {
      fail(`P50 ${p50} and P80 ${p80}; the command line gives ${want.p50} and ${want.p80}`);
    }

    // a target duration: the probability of finishing within it
    const target = risk.getByLabel("Target value (optional)").first();
    await target.fill(String(TARGET));
    const probability = risk.getByTestId("target-probability").first();
    await page
      .locator('[data-testid="target-probability"]:not([data-below=""])')
      .first()
      .waitFor({ timeout: CHECK_TIMEOUT });
    const below = Number(await probability.getAttribute("data-below"));
    console.log(`P(duration <= ${TARGET}) = ${below}`);
    if (Math.abs(below - want.below) > 1e-12) {
      fail(`P(duration <= ${TARGET}) is ${below}; the engine gives ${want.below}`);
    }
    await page
      .getByTestId("schedule-criticality-chart")
      .locator("svg")
      .waitFor({ timeout: CHECK_TIMEOUT });
    if (await page.getByTestId("schedule-cost-empty").count()) {
      fail("the cost section is empty for a schedule with costs");
    }
    await page.screenshot({ path: join(OUTPUT, "schedule-risk.png"), fullPage: true });

    // break the text: a dependency on a task that does not exist
    await scheduleTab.click();
    const broken = original.replace("    after: [design]\n", "    after: [desing]\n");
    if (broken === original) fail("the example has no line to break");
    const line = await inStep(() => editor.fill(broken), "schedule");
    console.log(`broken: ${line}`);
    if (!/^Not valid\. .*desing/.test(line)) fail(`the engine's message is not shown: ${line}`);
    await planTab.click();
    await page.getByTestId("schedule-stale").waitFor({ timeout: CHECK_TIMEOUT });
    const kept = await chart.evaluate((svg) => svg.outerHTML);
    if (kept !== drawn) fail("the last plan is not kept while the text is not valid");
    const keptDuration = (await page.getByTestId("schedule-duration").textContent()).trim();
    if (keptDuration !== duration) fail(`the kept duration is ${keptDuration}`);

    // repair it
    await scheduleTab.click();
    const repaired = await inStep(() => editor.fill(original), "schedule");
    if (!repaired.startsWith("Valid schedule small_build")) fail(`not repaired: ${repaired}`);
    await planTab.click();
    if (await page.getByTestId("schedule-stale").count()) {
      fail("the stale notice stays after a repair");
    }

    // download the bar chart
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByTestId("schedule-download-svg").click(),
    ]);
    const file = join(folder, download.suggestedFilename());
    await download.saveAs(file);
    const svg = readFileSync(file, "utf8");
    const parsed = await page.evaluate((text) => {
      const xml = new globalThis.DOMParser().parseFromString(text, "image/svg+xml");
      return xml.querySelector("parsererror") ? "error" : xml.documentElement.nodeName;
    }, svg);
    if (parsed !== "svg") fail(`the SVG download does not parse: ${parsed}`);
    if (!svg.startsWith("<svg") || !svg.includes("<title>Plan of small_build</title>")) {
      fail("the SVG download is not the engine's plan chart");
    }
    console.log(`downloaded ${download.suggestedFilename()}, ${svg.length} characters`);

    // a tree after the schedule, the schedule from disk after the tree, a model after it
    await scheduleTab.click();
    await example.selectOption({ label: "drill_or_not" });
    await page.getByRole("button", { name: "Start from example" }).click();
    await page
      .locator('[data-testid="tree-check"][data-pending="false"][data-state="valid"]')
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the tree did not open after the schedule: ${await whyNot(error)}`);
      });
    if (await page.getByTestId("schedule-check").count()) fail("the schedule screens stay");
    const copy = join(folder, "my_schedule.yaml");
    writeFileSync(copy, original);
    await page.getByTestId("open-file").setInputFiles(copy);
    await valid.waitFor({ timeout: CHECK_TIMEOUT }).catch(async (error) => {
      fail(`the schedule file opened from disk was not planned: ${await whyNot(error)}`);
    });
    await page.getByLabel("Example", { exact: true }).selectOption({ label: "project_cost" });
    await page.getByRole("button", { name: "Start from example" }).click();
    await page
      .locator('.validation[data-pending="false"]')
      .filter({ has: status.filter({ hasText: /^Valid model project_cost/ }) })
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the model did not open after the schedule: ${await whyNot(error)}`);
      });
    if (await page.getByTestId("schedule-check").count()) fail("the schedule screens stay");
    if (navigations.length) fail(`the page was reloaded: ${navigations.join(", ")}`);
    if (dialogs.seen.length) fail(`unexpected questions: ${dialogs.seen.join("; ")}`);

    const requests = checkClean(origin);
    console.log(`${requests} requests, all to ${origin}`);
    console.log("schedule screens: passed");
  } finally {
    await browser.close();
    await new Promise((done) => server.close(done));
    rmSync(folder, { recursive: true, force: true });
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exit(1);
});
