// End to end test of the decision tree screens, on the production build in headless Chromium.
//
//   npm run build && node e2e/tree.mjs     (npm run e2e runs it next to the others)
//
// Serves web/dist from a server it starts and stops itself (see helpers.mjs). Python gives
// what the command line gives for examples/drill_or_not/tree.yaml. Starting from the model
// example:
//
// - the tree example opens from the examples menu without a reload and shows the tree
//   screens; the expected value and the best choice at the root on screen equal the command
//   line's, and so do the value of information and of control of the event Oil;
// - probabilities that do not sum to one show the engine's message, and the Solution tab
//   keeps the last drawing, marked as that of the last valid text; repairing the text
//   makes it valid again;
// - Drawing (SVG) downloads the drawing, which parses as XML and is the engine's drawing,
//   and Report (HTML) the engine's report of the tree, with no reference to another origin;
// - the drawing scrolls inside its own area and the page does not get wider;
// - the model example opens after the tree without a reload, and the tree file opened from
//   disk shows the tree screens again;
// - the page made no request to another origin.
//
// Writes e2e/output/tree.png.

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
  serve,
} from "./helpers.mjs";

const TREE = join(ROOT, "examples", "drill_or_not", "tree.yaml");
const EVENT = "Oil";

function expected() {
  return python(`
import json
from kerteriz import commands
doc = commands.to_jsonable(commands.execute(
    "solve", "examples/drill_or_not/tree.yaml", information=${JSON.stringify(EVENT)},
    control=${JSON.stringify(EVENT)}))
print(json.dumps({
    "value": commands.number(doc["value"]),
    "choice": doc["policy"][0]["choice"],
    "information": commands.number(doc["information"]["difference"]),
    "control": commands.number(doc["control"]["difference"]),
}))
`);
}

async function main() {
  checkBuild();
  const folder = mkdtempSync(join(tmpdir(), "kerteriz-tree-"));
  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  try {
    const want = expected();
    console.log(`command line: expected value ${want.value}, best choice ${want.choice}`);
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
    await ready("tree");
    console.log(`engine ready after ${((Date.now() - started) / 1000).toFixed(1)} s`);

    // the tree example from the examples menu: the tree screens, no reload
    const navigations = [];
    page.on("framenavigated", (frame) => {
      if (frame === page.mainFrame()) navigations.push(frame.url());
    });
    await page.getByLabel("Example", { exact: true }).selectOption({ label: "drill_or_not" });
    await page.getByRole("button", { name: "Start from example" }).click();
    const check = page.getByTestId("tree-check");
    await page
      .locator('[data-testid="tree-check"][data-pending="false"][data-state="valid"]')
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the tree did not solve: ${await whyNot(error)}`);
      });
    const treeTab = page.getByRole("tab", { name: "Tree", exact: true });
    const solutionTab = page.getByRole("tab", { name: "Solution", exact: true });
    if (!(await treeTab.isVisible()) || !(await solutionTab.isVisible())) {
      fail("the tree screens are not shown");
    }
    if (await page.getByRole("tab", { name: "Results" }).count()) {
      fail("the model's Results tab is shown for a tree");
    }
    const editor = page.getByLabel("Tree YAML", { exact: true });
    const original = await editor.inputValue();
    if (original !== readFileSync(TREE, "utf8")) fail("the editor does not hold the example");
    console.log(`tree status: ${(await page.getByTestId("tree-status").textContent()).trim()}`);

    // the numbers: the same as the command line's
    await solutionTab.click();
    const value = (await page.getByTestId("tree-value").textContent()).trim();
    const choice = (await page.getByTestId("tree-choice").textContent()).trim();
    console.log(`app: expected value ${value}, best choice ${choice}`);
    if (value !== want.value) fail(`expected value ${value}, the command line gives ${want.value}`);
    if (choice !== want.choice)
      fail(`best choice ${choice}, the command line gives ${want.choice}`);
    const drawing = page.getByTestId("tree-drawing").locator("svg");
    await drawing.waitFor({ timeout: CHECK_TIMEOUT });
    await page.getByTestId("tree-risk-profile").locator("svg").waitFor({ timeout: CHECK_TIMEOUT });
    const drawn = await drawing.evaluate((svg) => svg.outerHTML);

    // the drawing scrolls in its own area; the page keeps its width
    const widths = await page.evaluate(() => {
      const area = globalThis.document.querySelector('[data-testid="tree-drawing"]');
      return {
        area: area.clientWidth,
        content: area.scrollWidth,
        page: globalThis.document.documentElement.scrollWidth,
        window: globalThis.innerWidth,
      };
    });
    if (widths.content <= widths.area)
      fail(`the drawing does not scroll: ${JSON.stringify(widths)}`);
    if (widths.page > widths.window) fail(`the page got wider: ${JSON.stringify(widths)}`);

    // value of information and control of Oil
    const events = page.getByTestId("tree-events");
    await events.getByLabel("Event").selectOption(EVENT);
    await events
      .locator('.section-content[data-state="ready"]')
      .waitFor({ timeout: CHECK_TIMEOUT });
    const information = (await page.getByTestId("tree-information").textContent()).trim();
    const control = (await page.getByTestId("tree-control").textContent()).trim();
    console.log(`value of information on ${EVENT} ${information}, of control ${control}`);
    if (information !== want.information || control !== want.control) {
      fail(
        `information ${information} and control ${control}; the command line gives ` +
          `${want.information} and ${want.control}`,
      );
    }

    // break the text: probabilities that do not sum to one
    await treeTab.click();
    // the dry branch of Oil, the node met without the test: 0.4 + 0.1 does not sum to one
    const broken = original.replace(
      "- name: dry\n                  probability: 1 - p_oil\n",
      "- name: dry\n                  probability: 0.5 - p_oil\n",
    );
    if (broken === original) fail("the example has no line to break");
    const line = await inStep(() => editor.fill(broken), "tree");
    console.log(`broken: ${line}`);
    if (!/^Not valid\. TreeError: .*probabilities sum to 0\.5, not 1/.test(line)) {
      fail(`the engine's message is not shown: ${line}`);
    }
    await solutionTab.click();
    await page.getByTestId("tree-stale").waitFor({ timeout: CHECK_TIMEOUT });
    const kept = await drawing.evaluate((svg) => svg.outerHTML);
    if (kept !== drawn) fail("the last drawing is not kept while the text is not valid");

    // repair it
    await treeTab.click();
    const repaired = await inStep(() => editor.fill(original), "tree");
    if (!repaired.startsWith("Valid tree drill_or_not")) fail(`not repaired: ${repaired}`);
    await solutionTab.click();
    if (await page.getByTestId("tree-stale").count()) fail("the stale notice stays after a repair");

    // download the drawing
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.getByTestId("tree-download-svg").click(),
    ]);
    const file = join(folder, download.suggestedFilename());
    await download.saveAs(file);
    const svg = readFileSync(file, "utf8");
    const parsed = await page.evaluate((text) => {
      const xml = new globalThis.DOMParser().parseFromString(text, "image/svg+xml");
      return xml.querySelector("parsererror") ? "error" : xml.documentElement.nodeName;
    }, svg);
    if (parsed !== "svg") fail(`the SVG download does not parse: ${parsed}`);
    if (!svg.startsWith("<svg") || !svg.includes("<title>Decision tree drill_or_not</title>")) {
      fail("the SVG download is not the engine's drawing");
    }
    console.log(`downloaded ${download.suggestedFilename()}, ${svg.length} characters`);

    // and the HTML report, the engine's report of the tree, in one file
    const [reportDownload] = await Promise.all([
      page.waitForEvent("download", { timeout: CHECK_TIMEOUT }),
      page.getByTestId("tree-download-report").click(),
    ]);
    const reportFile = join(folder, reportDownload.suggestedFilename());
    await reportDownload.saveAs(reportFile);
    const html = readFileSync(reportFile, "utf8");
    if (!html.includes("drill_or_not") || /(src|href)="https?:/.test(html)) {
      fail("the report is not the tree's, or refers to another origin");
    }
    console.log(`downloaded ${reportDownload.suggestedFilename()}, ${html.length} characters`);

    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "tree.png"), fullPage: true });

    // a model after the tree, then the tree from disk after the model, without a reload
    await treeTab.click();
    await page.getByLabel("Example", { exact: true }).selectOption({ label: "project_cost" });
    await page.getByRole("button", { name: "Start from example" }).click();
    await page
      .locator('.validation[data-pending="false"]')
      .filter({ has: status.filter({ hasText: /^Valid model project_cost/ }) })
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the model did not open after the tree: ${await whyNot(error)}`);
      });
    if (await check.count()) fail("the tree screens stay for a model");
    const copy = join(folder, "my_tree.yaml");
    writeFileSync(copy, original);
    await page.getByTestId("open-file").setInputFiles(copy);
    await page
      .locator('[data-testid="tree-check"][data-pending="false"][data-state="valid"]')
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the tree file opened from disk did not solve: ${await whyNot(error)}`);
      });
    if (navigations.length) fail(`the page was reloaded: ${navigations.join(", ")}`);
    if (dialogs.seen.length) fail(`unexpected questions: ${dialogs.seen.join("; ")}`);

    const requests = checkClean(origin);
    console.log(`${requests} requests, all to ${origin}`);
    console.log("tree screens: passed");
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
