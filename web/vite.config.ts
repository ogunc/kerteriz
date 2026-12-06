import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const repository = fileURLToPath(new URL("..", import.meta.url));

export default defineConfig({
  // relative paths, so the build works under any sub path (GitHub Pages serves /<repo>/)
  base: "./",
  plugins: [react()],
  // the engine runs in a module worker: the pinned Pyodide refuses a classic one
  worker: { format: "es" },
  build: { outDir: "dist", emptyOutDir: true, target: "es2022" },
  // the brand files live in the repository's assets folder
  server: { fs: { allow: [repository] } },
});
