import { build } from "esbuild";
import { cpSync, mkdirSync, rmSync } from "node:fs";
const out = new URL("../dist/", import.meta.url);
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
await build({
  entryPoints: { content: "src/content/content.ts", popup: "src/popup/popup.ts" },
  outdir: "dist", bundle: true, format: "iife", target: "chrome110", minify: false, sourcemap: false, logLevel: "info",
});
cpSync(new URL("../public/", import.meta.url), out, { recursive: true });
console.log("built dist/");
