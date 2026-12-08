// End to end test of fitting a data column and using it as a model input, on the production
// build in headless Chromium.
//
//   npm run build && node e2e/fit.mjs     (npm run e2e runs it next to the others)
//
// Serves web/dist from a server it starts and stops itself (see helpers.mjs). Python gives the
// fits the library finds. Then, starting from project_cost in the Form view:
//
// - fixed: the example data file's column overrun_pct is fitted; the candidates, the best
//   marked, and the best family's parameters equal the library's; choosing another
//   candidate redraws the chart; a name the model has is refused; the input is added with
//   its parameters, shows in the Form and the Text view, and undo and redo take it out and
//   back; used in a formula, it runs and the Drivers view lists it;
// - linked: delay_days of the same file is added as a fit input tied to the file, and runs
//   with the Drivers view listing it;
// - a linked input of a file of the user's: after a reload the model is not valid, with the
//   message at the input and in the status line pointing to Attach again; attaching the file
//   again makes it valid;
// - the page made no request to another origin and sent nothing.
//
// Writes e2e/output/fit.png.

import { mkdirSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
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

const EXAMPLE = "project_cost/data/history.csv";
const SAMPLES = 2000;
const SEED = 1;

function expected(folder) {
  return python(`
import json
import numpy as np, pandas as pd
from kerteriz import commands
folder = ${JSON.stringify(folder)}
rng = np.random.default_rng(11)
pd.DataFrame({"cost": rng.normal(200, 20, 300).round(2)}).to_csv(folder + "/costs.csv", index=False)
out = {}
for column in ("overrun_pct", "delay_days"):
    doc = commands.to_jsonable(commands.fit("examples/${EXAMPLE}", column=column))
    out[column] = {
        "best": doc["best_name"],
        "families": [r["family"] for r in doc["table"] if r["skipped"] is None],
        "parameters": doc["table"][0]["parameters"],
    }
print(json.dumps(out))
`);
}

async function main() {
  checkBuild();
  const folder = mkdtempSync(join(tmpdir(), "kerteriz-fit-"));
  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  try {
    const want = expected(folder.replaceAll("\\", "/"));
    console.log(`Python: best fits ${want.overrun_pct.best}, ${want.delay_days.best}`);
    const { page, editor, status, dialogs, whyNot, answer, inStep, ready, checkClean } =
      await openPage(browser);
    const sent = [];
    page.on("request", (request) => {
      sent.push({ method: request.method(), body: request.postDataBuffer()?.length ?? 0 });
    });
    const dataTab = page.getByRole("tab", { name: "Data" });
    const modelTab = page.getByRole("tab", { name: "Model" });
    const form = page.getByTestId("form-view");
    const row = (name) => page.locator(`[data-testid="file-row"][data-name="${name}"]`);
    const inputRow = (name) => page.locator(`[data-testid="input-row"][data-name="${name}"]`);
    const candidate = (family) =>
      page.locator(`[data-testid="candidate"][data-family="${family}"]`);

    async function showText() {
      await page.getByRole("radio", { name: "Text", exact: true }).check();
      const text = await editor.inputValue();
      await page.getByRole("radio", { name: "Form", exact: true }).check();
      await form.waitFor({ timeout: CHECK_TIMEOUT });
      return text;
    }

    // fits `column` of the file shown and returns the families listed
    async function fitColumn(column) {
      await page.getByTestId("column-choice").selectOption(column);
      await page.getByTestId("fit").click();
      await page
        .getByTestId("candidates")
        .waitFor({ timeout: RUN_TIMEOUT })
        .catch(async (error) => fail(`no candidates for ${column}: ${await whyNot(error)}`));
      return Promise.all(
        (await page.getByTestId("candidate").all()).map((c) => c.getAttribute("data-family")),
      );
    }

    // adds the chosen candidate as input `name`, the way `mode` says, and waits for the form
    async function use(name, mode) {
      await page.getByTestId("use-as-input").click();
      await page.getByTestId("use-name").fill(name);
      await page.getByTestId(`use-${mode}`).check();
      const line = await inStep(() => page.getByTestId("use-add").click());
      if ((await modelTab.getAttribute("aria-selected")) !== "true") fail("not on the Model tab");
      await inputRow(name).waitFor({ timeout: CHECK_TIMEOUT });
      return line;
    }

    // puts `name` into the formula of total, so it drives the output
    async function useInTotal(name) {
      const formula = page.locator('[data-testid="output-row"][data-name="total"] .formula-input');
      const before = await formula.inputValue();
      await inStep(() => formula.fill(`${before} + ${name}`));
    }

    async function runAndFindDriver(name) {
      await page.getByLabel("Samples", { exact: true }).fill(String(SAMPLES));
      await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
      await page.getByRole("button", { name: "Run", exact: true }).click();
      await page
        .locator(`[data-testid="run-line"]:has-text("${SAMPLES} samples")`)
        .waitFor({ timeout: RUN_TIMEOUT })
        .catch(async (error) => fail(`no result: ${await whyNot(error)}`));
      const drivers = page.locator('[data-section="drivers"]');
      const toggle = drivers.locator(".section-toggle");
      if ((await toggle.getAttribute("aria-expanded")) !== "true") await toggle.click();
      const listed = drivers.locator(`[data-testid="drivers-table"] tr[data-input="${name}"]`);
      await listed.waitFor({ timeout: CHECK_TIMEOUT }).catch(async (error) => {
        fail(`the Drivers view does not list ${name}: ${await whyNot(error)}`);
      });
      const rho = await listed.getAttribute("data-spearman");
      await modelTab.click();
      return rho;
    }

    await page.goto(origin + PREFIX);
    await form.waitFor({ timeout: RUN_TIMEOUT });
    await page.getByRole("radio", { name: "Text", exact: true }).check();
    await ready("load");
    await page.getByRole("radio", { name: "Form", exact: true }).check();
    await form.waitFor({ timeout: CHECK_TIMEOUT });

    // 1. fixed, from the example data file
    await dataTab.click();
    await row(EXAMPLE).getByRole("button").click();
    await page.getByTestId("file-line").waitFor({ timeout: CHECK_TIMEOUT });
    const families = await fitColumn("overrun_pct");
    if (JSON.stringify(families) !== JSON.stringify(want.overrun_pct.families))
      fail(`candidates ${families}, Python ${want.overrun_pct.families}`);
    const best = page.locator('[data-testid="candidate"][data-best="true"]');
    if ((await best.count()) !== 1) fail("not exactly one candidate is marked best");
    if ((await best.getAttribute("data-family")) !== want.overrun_pct.best)
      fail(`best ${await best.getAttribute("data-family")}, Python ${want.overrun_pct.best}`);
    const shownParameters = await best.getByTestId("candidate-parameters").textContent();
    for (const [key, value] of Object.entries(want.overrun_pct.parameters)) {
      const pattern = new RegExp(`\\b${key} (\\S+?)(,|$)`);
      const shown = Number(pattern.exec(shownParameters)?.[1]);
      if (!(Math.abs(shown - value) <= 1e-5 * Math.max(1, Math.abs(value))))
        fail(`${key}: page ${shownParameters}, Python ${value}`);
    }
    const chart = page.getByTestId("fit-chart");
    if ((await chart.getAttribute("data-family")) !== want.overrun_pct.best)
      fail("the chart is not of the best candidate");
    const other = want.overrun_pct.families[1];
    await candidate(other).getByRole("radio").check();
    await page
      .locator(`[data-testid="fit-chart"][data-family="${other}"]`)
      .waitFor({ timeout: CHECK_TIMEOUT });
    await candidate(want.overrun_pct.best).getByRole("radio").check();
    console.log(`fixed: ${families.length} candidates, best ${want.overrun_pct.best}`);

    // a name the model has is refused, and the default is a valid name from the column
    await page.getByTestId("use-as-input").click();
    await page.waitForFunction(
      () => globalThis.document.querySelector('[data-testid="use-name"]')?.value !== "",
      undefined,
      { timeout: CHECK_TIMEOUT },
    );
    const suggested = await page.getByTestId("use-name").inputValue();
    if (suggested !== "overrun_pct") fail(`suggested name ${suggested}`);
    await page.getByTestId("use-name").fill("labour");
    await page.getByTestId("use-add").click();
    const refused = await page.getByTestId("use-problem").textContent({ timeout: CHECK_TIMEOUT });
    if (refused !== "The model already has labour. Choose another name.")
      fail(`a taken name says: ${refused}`);
    await page.getByRole("button", { name: "Cancel" }).click();

    // the example's text has comments: the form asks once before it rewrites the text
    dialogs.answers.push(true);
    const fixedLine = await use("overrun", "fixed");
    if (!dialogs.seen.some((d) => d.includes("comments are removed")))
      fail("the form did not ask before removing the comments");
    if (!fixedLine.startsWith("Valid model project_cost: 5 inputs"))
      fail(`after the fixed input: ${fixedLine}`);
    // the form's history: undo takes the input out, redo puts it back
    await inStep(() => page.getByRole("button", { name: "Undo" }).click());
    if (await inputRow("overrun").count()) fail("undo did not take the input out");
    await inStep(() => page.getByRole("button", { name: "Redo" }).click());
    await inputRow("overrun").waitFor({ timeout: CHECK_TIMEOUT });
    let text = await showText();
    if (!new RegExp(`\\n  overrun:\\n    type: ${want.overrun_pct.best}\\n`).test(text))
      fail(`the text has no fixed input overrun:\n${text}`);
    await useInTotal("overrun");
    await answer("Valid");
    const fixedRho = await runAndFindDriver("overrun");
    console.log(`fixed: added, undone, redone, run; Drivers lists overrun (rho ${fixedRho})`);

    // 2. linked, from the same file
    await dataTab.click();
    await fitColumn("delay_days");
    const linkedLine = await use("delay_linked", "linked");
    if (!linkedLine.startsWith("Valid model project_cost: 6 inputs"))
      fail(`after the linked input: ${linkedLine}`);
    text = await showText();
    const linked =
      `  delay_linked:\n    type: fit\n    data: history_2\n    column: delay_days\n` +
      `    candidates:\n    - ${want.delay_days.best}\n`;
    if (!text.includes(linked)) fail(`the text has no linked input:\n${text}`);
    if (!text.includes("  history_2:\n    path: ../examples/project_cost/data/history.csv\n"))
      fail(`the text has no data source for the example file:\n${text}`);
    await useInTotal("delay_linked");
    await answer("Valid");
    const linkedRho = await runAndFindDriver("delay_linked");
    console.log(`linked: fit input of delay_days, run; Drivers lists it (rho ${linkedRho})`);

    // 3. a linked input of the user's file, missing after a reload
    await dataTab.click();
    await page.getByTestId("data-file").setInputFiles(join(folder, "costs.csv"));
    await page
      .locator('[data-testid="file-title"]', { hasText: /^costs\.csv$/ })
      .waitFor({ timeout: CHECK_TIMEOUT });
    await page.getByTestId("file-line").waitFor({ timeout: CHECK_TIMEOUT });
    await fitColumn("cost");
    await use("cost", "linked");
    text = await showText();
    if (!text.includes("    path: files/costs.csv\n")) fail(`no link to costs.csv:\n${text}`);
    await page.reload();
    await form.waitFor({ timeout: RUN_TIMEOUT });
    const missing = await answer("Not valid", RUN_TIMEOUT);
    const plain =
      "input 'cost': its data file costs.csv is not attached in this visit. Attach it again in " +
      "the Data tab with Attach again…";
    if (!missing.includes(plain)) fail(`after the reload the status says: ${missing}`);
    const atRow = await inputRow("cost").getByTestId("row-error").textContent();
    if (!atRow.includes(plain)) fail(`the input says: ${atRow}`);
    await dataTab.click();
    const chooser = page.waitForEvent("filechooser");
    await row("costs.csv").getByRole("button", { name: "Attach again…" }).click();
    await (await chooser).setFiles(join(folder, "costs.csv"));
    await modelTab.click();
    const again = await answer("Valid", CHECK_TIMEOUT).catch(async (error) => {
      fail(
        `attaching again did not make the model valid: ${await status.textContent()}; ${await whyNot(error)}`,
      );
    });
    console.log(`after the reload: "${plain}"; attached again: ${again}`);
    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "fit.png"), fullPage: true });

    const count = checkClean(origin);
    if (sent.some((r) => r.method !== "GET" || r.body > 0)) fail("a request sent data");
    console.log(`${count} requests, all GET to ${origin}, none with a body`);
    console.log("fit e2e passed");
  } finally {
    await browser.close();
    server.close();
    rmSync(folder, { recursive: true, force: true });
  }
}

await main();
