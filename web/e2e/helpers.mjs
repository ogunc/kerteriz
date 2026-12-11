// What the end to end tests share: the paths, the static server of web/dist that each test
// starts and stops itself, Python from the repository, and a page with the checks every test
// makes (errors in the page, requests to another origin) and the waits it needs: the
// validation answer, the engine being ready and a form edit being in step.

import { execFileSync } from "node:child_process";
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, extname, join, normalize, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
export const ROOT = resolve(WEB, "..");
export const DIST = join(WEB, "dist");
export const OUTPUT = join(WEB, "e2e", "output");
export const PREFIX = "/kerteriz/";
export const LOAD_TIMEOUT = 240_000;
export const RUN_TIMEOUT = 120_000;
export const CHECK_TIMEOUT = 30_000;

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

export function fail(message) {
  throw new Error(message);
}

/** Fails unless the production build with the engine files is there. */
export function checkBuild() {
  if (!existsSync(join(DIST, "index.html"))) fail("no build: run npm run build first");
  if (!existsSync(join(DIST, "engine", "manifest.json"))) {
    fail("the build has no engine files: run npm run engine, then npm run build");
  }
}

/** Runs Python code from the repository with `input` on stdin; returns its JSON output. */
export function python(code, input = "") {
  const out = execFileSync("uv", ["run", "--no-sync", "python", "-c", code], {
    cwd: ROOT,
    encoding: "utf8",
    input,
    stdio: ["pipe", "pipe", "inherit"],
  });
  return JSON.parse(out.trim().split("\n").pop());
}

/** Serves web/dist under PREFIX on a free port of 127.0.0.1; resolves to the server. */
export function serve() {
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

// what `inStep` waits on: the element, its count of changes or answers, the attribute that
// says it is in step, and the status line it returns
const STEPS = {
  form: {
    box: "form-view",
    counter: "data-changes",
    settled: '[data-in-step="true"]',
    line: "validation",
  },
  tree: {
    box: "tree-check",
    counter: "data-answers",
    settled: '[data-pending="false"]',
    line: "tree-status",
  },
  schedule: {
    box: "schedule-check",
    counter: "data-answers",
    settled: '[data-pending="false"]',
    line: "schedule-status",
  },
};

/**
 * A new page in its own context that records its requests and errors and answers dialogs
 * from `dialogs.answers`, with the waits the tests share.
 */
export async function openPage(browser) {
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

  // makes an edit and waits until the screen is in step with it, then returns the status
  // line. On the form (the default): the engine has answered the newest form change, so the
  // text and the status line are those of the edit. On the tree screen ("tree"): the engine
  // has answered the text of the edit, valid or not. Every read of the text, the status or
  // what follows from them after an edit goes through this. On the schedule screen
  // ("schedule"): likewise, the engine has answered the text of the edit.
  async function inStep(edit, on = "form") {
    const { box, counter, settled, line } = STEPS[on] ?? fail(`no in-step target ${on}`);
    const target = page.getByTestId(box);
    const before = Number(await target.getAttribute(counter));
    await edit();
    // the count only grows: a count other than before means this edit's answer is in
    await page
      .locator(`[data-testid="${box}"]${settled}:not([${counter}="${before}"])`)
      .waitFor({ timeout: CHECK_TIMEOUT });
    return (await page.getByTestId(line).textContent()).trim();
  }

  // waits for the editor and a valid model: the engine is ready; returns the seconds waited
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

  // fails if the page requested anything from another origin or logged an error
  function checkClean(origin) {
    const foreign = requests.filter((url) => {
      if (url.startsWith("data:") || url.startsWith("blob:")) return false;
      return new URL(url).origin !== origin;
    });
    if (foreign.length) fail(`requests to another origin: ${foreign.join(", ")}`);
    if (problems.length) fail(`errors in the page: ${problems.join("; ")}`);
    return requests.length;
  }

  return {
    page,
    requests,
    problems,
    dialogs,
    editor,
    status,
    whyNot,
    answer,
    inStep,
    ready,
    checkClean,
  };
}
