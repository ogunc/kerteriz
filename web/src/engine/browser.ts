// The engine in this browser: a module worker that loads the files in the engine folder next
// to the page (public/engine in the source, engine/ in the build).

import { WorkerEngine, type Engine } from "./engine";

export function startBrowserEngine(): Engine {
  const worker = new Worker(new URL("./worker.ts", import.meta.url), {
    type: "module",
    name: "kerteriz engine",
  });
  return new WorkerEngine(worker, new URL("engine/", document.baseURI).href);
}
