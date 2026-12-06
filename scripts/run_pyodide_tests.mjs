// Run the kerteriz test suite in Pyodide under Node.
//
//   npm install --no-save pyodide@<version>      (once, in the repository root)
//   uv build --wheel
//   node scripts/run_pyodide_tests.mjs dist/kerteriz-<version>-py3-none-any.whl [pytest args]
//
// The kerteriz wheel is installed with micropip's normal dependency checking, so it fails if a
// floor in pyproject.toml is above what this Pyodide release ships. SALib is installed from
// PyPI. The tests and the files they read are copied into Pyodide's own file system and run
// with pytest there. The exit code is pytest's: 0 only when nothing failed.
//
// If PYODIDE_VERSION is set (CI sets it), the installed pyodide package must be that version.

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { loadPyodide, version } from "pyodide";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const WORK = "/home/pyodide/kerteriz";

// what the repository's tests read, besides the installed package
const COPY = [
  "tests",
  "examples",
  "docs",
  "scripts",
  "assets",
  "README.md",
  "pyproject.toml",
  "uv.lock",
];

// the packages Pyodide ships for kerteriz, its stats and predict extras, SALib and the tests
const PACKAGES = [
  "micropip",
  "numpy",
  "pandas",
  "pyarrow",
  "pydantic",
  "pyyaml",
  "scipy",
  "statsmodels",
  "scikit-learn",
  "matplotlib",
  "pytest",
];

function copyInto(pyodide, source, target) {
  if (statSync(source).isDirectory()) {
    pyodide.FS.mkdirTree(target);
    for (const name of readdirSync(source)) {
      if (name === "__pycache__" || name === ".pytest_cache") continue;
      copyInto(pyodide, join(source, name), `${target}/${name}`);
    }
  } else {
    pyodide.FS.writeFile(target, readFileSync(source));
  }
}

async function main() {
  const wheel = process.argv[2];
  if (!wheel || !existsSync(wheel)) {
    console.error("usage: node scripts/run_pyodide_tests.mjs <kerteriz wheel> [pytest args]");
    return 2;
  }
  const wanted = process.env.PYODIDE_VERSION;
  if (wanted && wanted !== version) {
    console.error(`pyodide ${version} is installed, but PYODIDE_VERSION is ${wanted}`);
    return 2;
  }

  const started = Date.now();
  const pyodide = await loadPyodide();
  await pyodide.loadPackage(PACKAGES);
  console.log(`pyodide ${version} ready in ${Date.now() - started} ms`);

  const wheelPath = `/tmp/${basename(wheel)}`;
  pyodide.FS.writeFile(wheelPath, readFileSync(wheel));
  pyodide.globals.set("WHEEL", `emfs:${wheelPath}`);
  await pyodide.runPythonAsync(`
import micropip
await micropip.install(WHEEL)  # dependency checks on: every floor must be met
await micropip.install("SALib")
import sys
from importlib.metadata import version
print(f"Python {sys.version.split()[0]} on {sys.platform}")
for name in ("kerteriz", "numpy", "pandas", "pyarrow", "pydantic", "pyyaml", "scipy",
             "statsmodels", "scikit-learn", "SALib", "pytest"):
    print(f"{name} {version(name)}")
`);

  for (const entry of COPY) {
    copyInto(pyodide, join(ROOT, entry), `${WORK}/${entry}`);
  }
  pyodide.FS.chdir(WORK);
  const extra = process.argv.slice(3);
  const args = ["-p", "no:cacheprovider", "-q", "-rs", ...(extra.length ? extra : ["tests"])];
  pyodide.globals.set("ARGS", pyodide.toPy(args));
  const code = await pyodide.runPythonAsync(`
import pytest
int(pytest.main(list(ARGS)))
`);
  console.log(`pytest exit code ${code}, ${((Date.now() - started) / 1000).toFixed(1)} s in all`);
  return code;
}

main().then(
  (code) => process.exit(code),
  (error) => {
    console.error(error);
    process.exit(1);
  },
);
