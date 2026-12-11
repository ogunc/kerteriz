// End to end test of the local engine: `kerteriz ui` serves the production build and runs the
// commands in this computer's Python, in headless Chromium.
//
//   npm run build && node e2e/local.mjs     (npm run e2e runs it next to the others)
//
// Starts `kerteriz ui --no-browser` itself (the repository's Python, through uv) on a new root
// folder holding one data file, opens the address it prints and checks:
//
// - the page shows that the engine is local, and requests nothing from another origin;
// - a run of project_cost with seed 1 gives the mean and P90 of its first output (total) that
//   `kerteriz simulate --json` gives, exactly; the same run in the browser engine, on the same
//   build served as a static site (the page there says the engine is in this browser), gives
//   the same P90 and a mean within 1e-12 relative (Pyodide's NumPy may sum in another order);
// - the drill_or_not tree solves to the command line's expected value, and the small_build
//   schedule to its duration, both opened from the examples menu without a reload;
// - the Data tab lists the root folder's data file, attaches it by its path, and shows its
//   rows and the mean of one column that the library gives;
// - Stop during a long run ends the engine process, and a new run works;
// - after a reload, the file attached by its path is attached again, and a file attached by
//   its path and then deleted from the folder is listed as missing;
// - a quit request stops the server: it prints that it stopped, its port is free and its work
//   folder is gone.
//
// Prints the time from starting `kerteriz ui` to the first result. Writes e2e/output/local.png.

import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, rmSync, unlinkSync, writeFileSync } from "node:fs";
import { connect } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "playwright";
import {
  CHECK_TIMEOUT,
  checkBuild,
  fail,
  LOAD_TIMEOUT,
  OUTPUT,
  openPage,
  PREFIX,
  python,
  ROOT,
  RUN_TIMEOUT,
  serve,
} from "./helpers.mjs";

const SAMPLES = 10000;
const SEED = 1;
// long enough that Stop surely comes while it runs, in native Python too
const LONG_RUN = 10_000_000;
const DATA = "survey/site.csv";
// attached, then deleted before a reload
const GONE = "survey/gone.csv";
const COLUMN = "hours";

/** What the command line gives: the first output's mean and P90, the tree and schedule. */
function expected(data) {
  const run = JSON.parse(
    execFileSync(
      "uv",
      [
        "run",
        "--no-sync",
        "kerteriz",
        "simulate",
        "examples/project_cost/model.yaml",
        "-n",
        String(SAMPLES),
        "--seed",
        String(SEED),
        "--json",
      ],
      { cwd: ROOT, encoding: "utf8", stdio: ["ignore", "pipe", "inherit"] },
    ),
  );
  const first = run.run.outputs[0];
  const row = run.summary.find((r) => r.variable === first);
  const more = python(
    `
import json, sys
from kerteriz import commands
tree = commands.execute("solve", "examples/drill_or_not/tree.yaml")
plan = commands.execute("schedule", "examples/small_build/schedule.yaml")
table = commands.to_jsonable(commands.execute("describe", data=sys.stdin.read()))
print(json.dumps({
    "value": commands.number(tree["value"]),
    "duration": commands.number(plan["baseline"]["duration"]),
    "data": table,
}))
`,
    data,
  );
  return { output: first, mean: row.mean, p90: row.p90, ...more };
}

/** Starts `kerteriz ui` on `root`; resolves with the process, its address and its output. */
function startUi(root) {
  const child = spawn(
    "uv",
    ["run", "--no-sync", "kerteriz", "ui", "--root", root, "--no-browser"],
    {
      cwd: ROOT,
      stdio: ["ignore", "pipe", "pipe"],
    },
  );
  const output = { text: "" };
  child.stderr.on("data", (chunk) => (output.text += chunk));
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      reject(new Error(`kerteriz ui printed no address: ${output.text}`));
    }, LOAD_TIMEOUT);
    child.stdout.on("data", (chunk) => {
      output.text += chunk;
      const found = /Open (http:\/\/127\.0\.0\.1:(\d+)\/\?key=(\S+))/.exec(output.text);
      if (found) {
        clearTimeout(timer);
        resolve({ child, output, address: found[1], port: Number(found[2]), key: found[3] });
      }
    });
    child.on("exit", (code) => {
      clearTimeout(timer);
      reject(new Error(`kerteriz ui ended with ${code}: ${output.text}`));
    });
  });
}

/**
 * Stops `kerteriz ui` with a quit request, as a person's Ctrl+C would; when it does not end in
 * time, ends its process tree (uv starts it as a child of its own). Resolves with its exit code.
 */
async function stopUi(ui) {
  const exited =
    ui.child.exitCode !== null
      ? Promise.resolve(ui.child.exitCode)
      : new Promise((resolve) => ui.child.on("exit", resolve));
  await fetch(`http://127.0.0.1:${ui.port}/api/quit`, {
    method: "POST",
    headers: { "X-Kerteriz-Key": ui.key },
  }).catch(() => undefined);
  const timeout = new Promise((resolve) => setTimeout(() => resolve("timeout"), 60_000));
  const code = await Promise.race([exited, timeout]);
  if (code !== "timeout") return code;
  if (process.platform === "win32") {
    execFileSync("taskkill", ["/pid", String(ui.child.pid), "/t", "/f"], { stdio: "ignore" });
  } else ui.child.kill("SIGKILL");
  return code;
}

/**
 * Deletes a file; on Windows it cannot be deleted while the engine still reads it (the page
 * summarizes a file after it shows it), so this tries again for a few seconds.
 */
async function deleteFile(path) {
  for (let tries = 0; ; tries++) {
    try {
      unlinkSync(path);
      if (tries) console.log(`deleted ${path} after ${tries} tries`);
      return;
    } catch (error) {
      if (error.code !== "EBUSY" || tries >= 100) throw error;
      await new Promise((resolve) => setTimeout(resolve, 100));
    }
  }
}

/** Whether something accepts connections on the port of 127.0.0.1. */
function listening(port) {
  return new Promise((resolve) => {
    const socket = connect(port, "127.0.0.1");
    socket.on("connect", () => {
      socket.destroy();
      resolve(true);
    });
    socket.on("error", () => {
      resolve(false);
    });
  });
}

/** Runs project_cost with seed 1 on the page; returns the first output's mean and P90. */
async function runModel(session, output) {
  const { page, whyNot } = session;
  await page.getByLabel("Samples", { exact: true }).fill(String(SAMPLES));
  await page.getByLabel("Seed", { exact: true }).fill(String(SEED));
  await page.getByRole("button", { name: "Run", exact: true }).click();
  await page
    .getByTestId("run-line")
    .waitFor({ timeout: RUN_TIMEOUT })
    .catch(async (error) => {
      fail(`no result: ${await whyNot(error)}`);
    });
  const row = page
    .getByTestId("summary-table")
    .getByRole("row")
    .filter({ has: page.getByRole("rowheader", { name: output, exact: true }) });
  const value = async (column) =>
    Number(await row.locator(`td[data-column="${column}"]`).getAttribute("title"));
  return { mean: await value("mean"), p90: await value("p90") };
}

async function startModel(session, what) {
  const { page, whyNot, ready } = session;
  await page
    .getByTestId("form-view")
    .waitFor({ timeout: LOAD_TIMEOUT })
    .catch(async (error) => {
      fail(`${what}: no Form view: ${await whyNot(error)}`);
    });
  await page.getByRole("radio", { name: "Text", exact: true }).check();
  await ready(what);
}

async function openExample(page, name) {
  await page.getByLabel("Example", { exact: true }).selectOption({ label: name });
  await page.getByRole("button", { name: "Start from example" }).click();
}

async function main() {
  checkBuild();
  const root = mkdtempSync(join(tmpdir(), "kerteriz-local-"));
  mkdirSync(join(root, "survey"));
  // the column whose mean is checked comes first: the Data tab shows the first column
  const rows = Array.from({ length: 200 }, (_, i) => `${(i * 37) % 101}.5,${i % 7}`);
  writeFileSync(join(root, DATA), `${COLUMN},crew\n${rows.join("\n")}\n`);
  writeFileSync(join(root, GONE), "a,b\n1,2\n");
  const want = expected(join(root, DATA));
  console.log(
    `command line: mean of ${want.output} ${want.mean}, P90 ${want.p90}; ` +
      `tree ${want.value}; schedule ${want.duration} working days`,
  );

  const browser = await chromium.launch();
  const started = Date.now();
  const ui = await startUi(root);
  const origin = `http://127.0.0.1:${ui.port}`;
  let quit = false;
  try {
    console.log(`kerteriz ui printed ${origin}/?key=… after ${(Date.now() - started) / 1000} s`);

    // the local engine: the label, and the first result
    const session = await openPage(browser);
    const { page, whyNot, checkClean } = session;
    await page.goto(ui.address);
    if (new URL(page.url()).search !== "") fail("the secret stays in the address");
    await startModel(session, "local engine");
    const label = page.getByTestId("engine-label");
    if ((await label.textContent()) !== "Engine: local, on this computer") {
      fail(`the engine label says ${await label.textContent()}`);
    }
    const local = await runModel(session, want.output);
    const firstResult = (Date.now() - started) / 1000;
    console.log(`local engine: mean ${local.mean}, P90 ${local.p90}`);
    console.log(`time from starting kerteriz ui to the first result: ${firstResult.toFixed(1)} s`);
    if (local.mean !== want.mean || local.p90 !== want.p90) {
      fail(`local engine ${JSON.stringify(local)}, the command line ${want.mean}, ${want.p90}`);
    }

    // the tree and the schedule from the examples menu, no reload
    await page.getByRole("tab", { name: "Model" }).click();
    await openExample(page, "drill_or_not");
    await page
      .locator('[data-testid="tree-check"][data-pending="false"][data-state="valid"]')
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the tree did not solve: ${await whyNot(error)}`);
      });
    await page.getByRole("tab", { name: "Solution", exact: true }).click();
    const value = (await page.getByTestId("tree-value").textContent()).trim();
    console.log(`local engine: drill_or_not expected value ${value}`);
    if (value !== want.value) fail(`tree value ${value}, the command line gives ${want.value}`);

    await page.getByRole("tab", { name: "Tree", exact: true }).click();
    await openExample(page, "small_build");
    await page
      .locator('[data-testid="schedule-check"][data-pending="false"][data-state="valid"]')
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the schedule was not planned: ${await whyNot(error)}`);
      });
    await page.getByRole("tab", { name: "Plan", exact: true }).click();
    const duration = (await page.getByTestId("schedule-duration").textContent()).trim();
    console.log(`local engine: small_build duration ${duration}`);
    if (duration !== `${want.duration} working days`) {
      fail(`duration ${duration}, the command line gives ${want.duration}`);
    }

    // a data file of the root folder, attached by its path
    await page.getByRole("tab", { name: "Schedule", exact: true }).click();
    await openExample(page, "project_cost");
    await page.getByRole("tab", { name: "Data" }).click();
    const listed = page.locator(`[data-testid="root-file"][data-path="${DATA}"]`);
    await listed.waitFor({ timeout: CHECK_TIMEOUT }).catch(async (error) => {
      fail(`the root folder's file is not listed: ${await whyNot(error)}`);
    });
    await listed.getByRole("button", { name: `Attach ${DATA}` }).click();
    await page
      .locator('[data-testid="file-row"][data-name="site.csv"][data-state="attached"]')
      .waitFor({ timeout: CHECK_TIMEOUT });
    const line = page.getByTestId("file-line");
    await line.waitFor({ timeout: CHECK_TIMEOUT }).catch(async (error) => {
      fail(`site.csv was not inspected: ${await whyNot(error)}`);
    });
    const rowsShown = (await line.textContent()).trim();
    if (!rowsShown.startsWith("200 rows")) fail(`site.csv: ${rowsShown}`);
    const meanCell = page.getByTestId("summary-mean");
    await page
      .locator(`[data-testid="summary-mean"]`)
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`no mean of ${COLUMN}: ${await whyNot(error)}`);
      });
    const mean = Number(await meanCell.getAttribute("data-value"));
    const wantMean = want.data.numeric.find((s) => s.column === COLUMN)?.mean;
    if (wantMean === undefined || Math.abs(mean - wantMean) > 1e-9 * Math.abs(wantMean)) {
      fail(`mean of ${COLUMN} ${mean}, the library gives ${wantMean}`);
    }
    console.log(`site.csv attached by path: ${rowsShown}; mean of ${COLUMN} ${mean}`);

    // Stop during a long run ends the engine process; a new run works
    await page.getByRole("tab", { name: "Model" }).click();
    await page.getByLabel("Samples", { exact: true }).fill(String(LONG_RUN));
    await page.getByRole("button", { name: "Run", exact: true }).click();
    await page.getByTestId("running").waitFor({ timeout: CHECK_TIMEOUT });
    await page.waitForTimeout(1000);
    if (await page.getByTestId("run-line").count()) fail("the long run ended before Stop");
    await page.getByRole("button", { name: "Stop", exact: true }).click();
    await page
      .getByText("The run was stopped.", { exact: false })
      .first()
      .waitFor({ timeout: CHECK_TIMEOUT });
    await page.getByRole("tab", { name: "Model" }).click();
    await session.answer("Valid", LOAD_TIMEOUT);
    const again = await runModel(session, want.output);
    if (again.mean !== want.mean) fail(`after Stop: mean ${again.mean}, expected ${want.mean}`);
    console.log("Stop ended the long run; a new run gives the same numbers");

    // a reload: the file attached by its path comes back; one deleted meanwhile is missing
    await page.getByRole("tab", { name: "Data" }).click();
    const goneListed = page.locator(`[data-testid="root-file"][data-path="${GONE}"]`);
    await goneListed.waitFor({ timeout: CHECK_TIMEOUT });
    await goneListed.getByRole("button", { name: `Attach ${GONE}` }).click();
    const fileRow = (name, state) =>
      page.locator(`[data-testid="file-row"][data-name="${name}"][data-state="${state}"]`);
    await fileRow("gone.csv", "attached").waitFor({ timeout: CHECK_TIMEOUT });
    // the page inspects the file it attached: delete it only once that is done
    await page
      .getByTestId("file-line")
      .filter({ hasText: /^1 row/ })
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`gone.csv was not inspected: ${await whyNot(error)}`);
      });
    await deleteFile(join(root, GONE));
    const before = session.problems.length;
    await page.reload();
    await page.getByRole("tab", { name: "Data" }).click();
    await fileRow("site.csv", "attached")
      .waitFor({ timeout: LOAD_TIMEOUT })
      .catch(async (error) => {
        fail(`site.csv is not attached again after a reload: ${await whyNot(error)}`);
      });
    await fileRow("gone.csv", "missing")
      .waitFor({ timeout: CHECK_TIMEOUT })
      .catch(async (error) => {
        fail(`the deleted gone.csv is not listed as missing: ${await whyNot(error)}`);
      });
    if (await fileRow("site.csv", "missing").count()) fail("site.csv is listed as missing");
    // attaching the deleted file again was answered 404, which the browser logs; nothing else
    const logged = session.problems.splice(before);
    const other = logged.filter((text) => !text.includes("status of 404"));
    if (logged.length !== 1 || other.length) fail(`errors after the reload: ${logged.join("; ")}`);
    console.log("after a reload: site.csv attached again by its path, the deleted file missing");

    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "local.png"), fullPage: true });
    console.log(`${checkClean(origin)} requests, all to ${origin}`);

    // the browser engine, on the same build served as a static site
    const site = await serve();
    try {
      const staticOrigin = `http://127.0.0.1:${site.address().port}`;
      const other = await openPage(browser);
      await other.page.goto(`${staticOrigin}${PREFIX}`);
      await startModel(other, "browser engine");
      const browserLabel = await other.page.getByTestId("engine-label").textContent();
      if (browserLabel !== "Engine: in this browser") {
        fail(`the static site's engine label says ${browserLabel}`);
      }
      const inBrowser = await runModel(other, want.output);
      console.log(`browser engine: mean ${inBrowser.mean}, P90 ${inBrowser.p90}`);
      // Pyodide's NumPy may sum in another order: the mean can differ in its last digits
      const off = Math.abs(inBrowser.mean - want.mean) / Math.abs(want.mean);
      console.log(`browser engine: mean differs from the command line by ${off.toExponential(1)}`);
      if (off > 1e-12 || inBrowser.p90 !== want.p90) {
        fail(`browser engine ${JSON.stringify(inBrowser)}, the command line ${want.mean}`);
      }
      other.checkClean(staticOrigin);
    } finally {
      site.close();
    }

    // quit: the server stops, its port is free and its work folder is gone
    const code = await stopUi(ui);
    quit = true;
    if (code !== 0) fail(`kerteriz ui ended with ${code}: ${ui.output.text}`);
    if (!ui.output.text.includes("kerteriz ui: stopped"))
      fail("kerteriz ui did not say it stopped");
    if (await listening(ui.port)) fail(`port ${ui.port} still accepts connections`);
    if (existsSync(join(root, ".kerteriz-ui"))) fail("the work folder is still there");
    console.log(`kerteriz ui stopped; port ${ui.port} is free and its work folder is gone`);
  } finally {
    if (!quit) await stopUi(ui);
    await browser.close();
    rmSync(root, { recursive: true, force: true, maxRetries: 5 });
  }
}

await main();
