// End to end test of the Data tab of the production build in headless Chromium.
//
//   npm run build && node e2e/data.mjs     (npm run e2e runs it next to the others)
//
// Serves web/dist from a server it starts and stops itself (see helpers.mjs). The test setup
// writes small data files with the Python library of this repository, in a temporary folder,
// and asks the library what it finds in them. Then, through the file picker:
//
// - a CSV and a Parquet file attach; the row count, the type of every column and the mean of
//   one column equal the library's (inspect_table and describe);
// - a 30 MB CSV attaches and is inspected while a 10 ms timer runs in the page: the longest gap
//   between its ticks says whether the page stayed responsive;
// - fitting one column of the 30 MB CSV runs with the same timer: it uses a sample of the
//   values, the screen says so, and the page stays responsive;
// - a file with a wrong extension is refused with the message;
// - after a reload the files are listed as missing; attaching one again restores it, with the
//   same row count;
// - the page made no request to another origin and sent nothing: every request is a GET with
//   no body.
//
// Writes e2e/output/data.png and e2e/output/data-timings.json.

import { mkdirSync, mkdtempSync, rmSync, statSync, writeFileSync } from "node:fs";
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

const SMALL_ROWS = 2000;
const LARGE_BYTES = 30_000_000;
const MEAN_COLUMN = "cost";
// a responsive page: the longest gap between ticks of a 10 ms timer while the engine works
const MAX_GAP_MS = 250;

// writes the files and returns what the library finds in them
function prepare(folder) {
  return python(`
import json, sys
import numpy as np, pandas as pd
from kerteriz import commands
folder = sys.argv[1] if len(sys.argv) > 1 else ${JSON.stringify(folder)}
rng = np.random.default_rng(3)
n = ${SMALL_ROWS}
small = pd.DataFrame({
    "cost": rng.normal(100, 15, n).round(3),
    "units": rng.integers(0, 40, n),
    "site": rng.choice(["north", "south", "east", "west"], n),
    "day": pd.date_range("2024-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
    "late": rng.random(n) < 0.3,
    "empty": np.nan,
})
small.loc[::9, "cost"] = np.nan
small.to_csv(folder + "/sales.csv", index=False)
small.drop(columns="empty").to_parquet(folder + "/sales.parquet", index=False)
# 30 MB: rows of ten numbers and a label, as many as a sample of rows says fit
def table(rows):
    t = pd.DataFrame({f"x{i}": rng.normal(0, 1, rows).round(5) for i in range(10)})
    t["label"] = rng.choice(["alpha", "beta", "gamma"], rows)
    return t
per_row = len(table(10_000).to_csv(index=False).encode()) / 10_000
table(int(${LARGE_BYTES} / per_row)).to_csv(folder + "/large.csv", index=False)
open(folder + "/notes.txt", "w").write("not a table\\n")
out = {}
for name in ("sales.csv", "sales.parquet", "large.csv"):
    path = folder + "/" + name
    found = commands.execute("inspect_table", path)
    mean = commands.execute("describe", path, columns=[found["columns"][0]["name"]])
    out[name] = {
        "rows": found["rows"],
        "types": {c["name"]: c["type"] for c in found["columns"]},
        "missing": {c["name"]: c["missing"] for c in found["columns"]},
        "mean": float(mean["numeric"]["mean"].iloc[0]),
    }
print(json.dumps(out))
`);
}

async function main() {
  checkBuild();
  const folder = mkdtempSync(join(tmpdir(), "kerteriz-data-"));
  const timings = {};
  const server = await serve();
  const origin = `http://127.0.0.1:${server.address().port}`;
  const browser = await chromium.launch();
  try {
    const want = prepare(folder.replaceAll("\\", "/"));
    timings.largeBytes = statSync(join(folder, "large.csv")).size;
    console.log(`Python: ${JSON.stringify(want["sales.csv"].types)}`);

    const { page, ready, checkClean, whyNot } = await openPage(browser);
    const sent = [];
    page.on("request", (request) => {
      sent.push({
        url: request.url(),
        method: request.method(),
        body: request.postDataBuffer()?.length ?? 0,
      });
    });
    const dataTab = page.getByRole("tab", { name: "Data" });
    const picker = page.getByTestId("data-file");
    const row = (name) => page.locator(`[data-testid="file-row"][data-name="${name}"]`);
    const fileLine = page.getByTestId("file-line");
    const title = page.getByTestId("file-title");

    async function shown(name, timeout = CHECK_TIMEOUT) {
      await page
        .locator('[data-testid="data-file-view"]')
        .filter({ has: title.filter({ hasText: new RegExp(`^${name}$`) }) })
        .getByTestId("file-line")
        .waitFor({ timeout })
        .catch(async (error) => fail(`${name} was not inspected: ${await whyNot(error)}`));
    }

    // checks what the page shows of `name` against the library: rows, types, one mean
    async function check(name) {
      const expected = want[name];
      await shown(name);
      const line = (await fileLine.textContent()).trim();
      if (!line.startsWith(`${expected.rows.toLocaleString("en")} rows`)) {
        fail(`${name}: page says ${line}, Python ${expected.rows} rows`);
      }
      const types = {};
      for (const r of await page.getByTestId("column-row").all()) {
        types[await r.getAttribute("data-name")] = await r.getAttribute("data-type");
      }
      if (JSON.stringify(types) !== JSON.stringify(expected.types)) {
        fail(`${name}: types ${JSON.stringify(types)}, Python ${JSON.stringify(expected.types)}`);
      }
      const mean = page.getByTestId("summary-mean");
      await mean.waitFor({ timeout: CHECK_TIMEOUT });
      const value = Number(await mean.getAttribute("data-value"));
      if (!(Math.abs(value - expected.mean) <= 1e-9 * Math.max(1, Math.abs(expected.mean)))) {
        fail(`${name}: mean ${value}, Python ${expected.mean}`);
      }
      await page.getByTestId("column-chart").waitFor({ timeout: CHECK_TIMEOUT });
      console.log(`${name}: ${line}; types and the mean of ${MEAN_COLUMN} equal Python's`);
    }

    await page.goto(origin + PREFIX);
    await page.getByTestId("form-view").waitFor({ timeout: RUN_TIMEOUT });
    await page.getByRole("radio", { name: "Text", exact: true }).check();
    timings.readySeconds = await ready("load");
    await dataTab.click();
    if ((await page.locator('[data-testid="file-row"][data-state="example"]').count()) < 1) {
      fail("the examples' data files are not listed");
    }

    // 1. a CSV and a Parquet file by the picker
    await picker.setInputFiles(join(folder, "sales.csv"));
    await check("sales.csv");
    await page.getByTestId("column-choice").selectOption("site");
    await page
      .locator('[data-testid="column-chart"][data-kind="frequency"]')
      .waitFor({ timeout: CHECK_TIMEOUT });
    if (
      !(await page.getByTestId("summary-reason").textContent()).includes("site is a text column")
    ) {
      fail("a text column does not say why it has no numeric statistics");
    }
    await page.getByTestId("column-choice").selectOption("empty");
    const reason = await page.getByTestId("chart-reason").textContent({ timeout: CHECK_TIMEOUT });
    if (!reason.includes("empty has no values")) fail(`a column with no values says: ${reason}`);
    await picker.setInputFiles(join(folder, "sales.parquet"));
    await check("sales.parquet");

    // 2. a wrong extension is refused with the message
    await picker.setInputFiles(join(folder, "notes.txt"));
    const alert = page.getByTestId("data-alert");
    await alert
      .filter({ hasText: "notes.txt is not a CSV or Parquet file" })
      .waitFor({ timeout: CHECK_TIMEOUT });
    if (await row("notes.txt").count()) fail("the refused file is listed");
    console.log(`refused: ${(await alert.textContent()).trim()}`);

    // 3. 30 MB of CSV, with a 10 ms timer running in the page
    await page.evaluate(() => {
      const probe = { max: 0, last: performance.now(), ticks: 0 };
      globalThis.__probe = probe;
      globalThis.__timer = setInterval(() => {
        const now = performance.now();
        probe.max = Math.max(probe.max, now - probe.last);
        probe.last = now;
        probe.ticks++;
      }, 10);
    });
    const started = Date.now();
    await picker.setInputFiles(join(folder, "large.csv"));
    await shown("large.csv", RUN_TIMEOUT);
    timings.largeAttachInspectSeconds = (Date.now() - started) / 1000;
    const probe = await page.evaluate(() => {
      clearInterval(globalThis.__timer);
      return globalThis.__probe;
    });
    timings.largeLongestGapMs = Math.round(probe.max);
    timings.largeEngineSeconds = Number(
      (await fileLine.textContent()).match(/read in ([\d.]+) s/)?.[1],
    );
    const largeLine = (await fileLine.textContent()).trim();
    if (!largeLine.startsWith(`${want["large.csv"].rows.toLocaleString("en")} rows`)) {
      fail(`large.csv: page says ${largeLine}, Python ${want["large.csv"].rows} rows`);
    }
    console.log(
      `large.csv (${(timings.largeBytes / 1e6).toFixed(1)} MB): attached and inspected in ` +
        `${timings.largeAttachInspectSeconds.toFixed(1)} s (engine ${timings.largeEngineSeconds} s); ` +
        `longest timer gap ${timings.largeLongestGapMs} ms over ${probe.ticks} ticks`,
    );
    if (probe.max > MAX_GAP_MS) fail(`the page was blocked for ${Math.round(probe.max)} ms`);
    await page.getByTestId("summary-mean").waitFor({ timeout: RUN_TIMEOUT });

    // fitting one column of it, with the timer running again
    await page.getByTestId("column-choice").selectOption("x0");
    await page.getByTestId("fit").waitFor({ timeout: CHECK_TIMEOUT });
    await page.evaluate(() => {
      const probe = { max: 0, last: performance.now(), ticks: 0 };
      globalThis.__probe = probe;
      globalThis.__timer = setInterval(() => {
        const now = performance.now();
        probe.max = Math.max(probe.max, now - probe.last);
        probe.last = now;
        probe.ticks++;
      }, 10);
    });
    const fitStarted = Date.now();
    await page.getByTestId("fit").click();
    await page
      .getByTestId("fit-chart")
      .waitFor({ timeout: RUN_TIMEOUT })
      .catch(async (error) => fail(`the fit of x0 did not finish: ${await whyNot(error)}`));
    timings.largeFitSeconds = (Date.now() - fitStarted) / 1000;
    const fitProbe = await page.evaluate(() => {
      clearInterval(globalThis.__timer);
      return globalThis.__probe;
    });
    timings.largeFitLongestGapMs = Math.round(fitProbe.max);
    const sampleNote = await page.getByTestId("fit-sample").textContent({ timeout: 1000 });
    if (!sampleNote.includes("random sample of 200,000"))
      fail(`the fit does not say it used a sample: ${sampleNote}`);
    console.log(
      `large.csv: x0 fitted in ${timings.largeFitSeconds.toFixed(1)} s, on a sample of 200,000; ` +
        `longest timer gap ${timings.largeFitLongestGapMs} ms over ${fitProbe.ticks} ticks`,
    );
    if (fitProbe.max > MAX_GAP_MS)
      fail(`the page was blocked for ${Math.round(fitProbe.max)} ms while fitting`);
    mkdirSync(OUTPUT, { recursive: true });
    await page.screenshot({ path: join(OUTPUT, "data.png"), fullPage: true });

    // 4. after a reload: listed as missing, and attaching again restores the file
    await page.reload();
    await ready("reload");
    await dataTab.click();
    for (const name of ["sales.csv", "sales.parquet", "large.csv"]) {
      if ((await row(name).getAttribute("data-state", { timeout: CHECK_TIMEOUT })) !== "missing") {
        fail(`${name} is not listed as missing after the reload`);
      }
    }
    const chooser = page.waitForEvent("filechooser");
    await row("sales.csv").getByRole("button", { name: "Attach again…" }).click();
    await (await chooser).setFiles(join(folder, "sales.csv"));
    await check("sales.csv");
    if ((await row("sales.csv").getAttribute("data-state")) !== "attached")
      fail("not attached again");
    const rows = (await row("sales.csv").getByTestId("file-rows").textContent()).trim();
    if (rows !== want["sales.csv"].rows.toLocaleString("en")) fail(`the list gives ${rows} rows`);
    console.log("after the reload the files were missing; attaching sales.csv again restored it");

    // 5. nothing went anywhere
    const count = checkClean(origin);
    const sending = sent.filter((r) => r.method !== "GET" || r.body > 0);
    if (sending.length)
      fail(`requests that send data: ${sending.map((r) => `${r.method} ${r.url}`).join(", ")}`);
    const stored = await page.evaluate(() => ({ ...localStorage }));
    if (Object.values(stored).some((v) => v.includes("north") || v.includes("alpha"))) {
      fail("file content is stored in the browser");
    }
    console.log(`${count} requests, all GET to ${origin}, none with a body`);
    writeFileSync(join(OUTPUT, "data-timings.json"), JSON.stringify(timings, null, 2));
    console.log("data e2e passed");
  } finally {
    await browser.close();
    server.close();
    rmSync(folder, { recursive: true, force: true });
  }
}

await main();
