// Packages dist/ into aria-pace-extension-<version>.zip for the Chrome Web Store (uses the system `zip`).
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
const v = JSON.parse(readFileSync(new URL("../dist/manifest.json", import.meta.url), "utf8")).version;
const name = `aria-pace-extension-${v}.zip`;
execFileSync("rm", ["-f", `../${name}`], { cwd: new URL("../dist/", import.meta.url) });
execFileSync("zip", ["-r", "-q", `../${name}`, ".", "-x", "*.DS_Store"], { cwd: new URL("../dist/", import.meta.url) });
console.log(`wrote ${name}`);
