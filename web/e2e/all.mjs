// Runs the end to end tests in parallel, each with its own server and browser, and fails if
// one fails. The output of each is printed when it ends, its lines marked with its name.
//
//   npm run e2e                 all of them
//   node e2e/run.mjs            one alone

import { spawn } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const HERE = dirname(fileURLToPath(import.meta.url));
const TESTS = [
  "run.mjs",
  "results.mjs",
  "data.mjs",
  "fit.mjs",
  "tree.mjs",
  "schedule.mjs",
  "local.mjs",
];

function run(file) {
  const started = Date.now();
  return new Promise((done) => {
    const child = spawn(process.execPath, [join(HERE, file)], {
      stdio: ["ignore", "pipe", "pipe"],
    });
    let output = "";
    child.stdout.on("data", (chunk) => (output += chunk));
    child.stderr.on("data", (chunk) => (output += chunk));
    child.on("close", (code) => {
      const seconds = ((Date.now() - started) / 1000).toFixed(1);
      const lines = output.trimEnd().split("\n");
      console.log(lines.map((line) => `[${file}] ${line}`).join("\n"));
      console.log(`[${file}] ${code === 0 ? "passed" : "FAILED"} in ${seconds} s`);
      done(code === 0);
    });
  });
}

const results = await Promise.all(TESTS.map(run));
if (results.every(Boolean)) console.log("all end to end tests passed");
else {
  console.error("an end to end test failed");
  process.exit(1);
}
