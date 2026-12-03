#!/usr/bin/env bash
# Builds the extension and writes dist/aria-extension-store.zip, ready to upload to the Chrome Web Store.
# Checks the package first so a bad build is caught here and not by a reviewer. Needs: node, npm, zip.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v zip >/dev/null || { echo "zip is not installed" >&2; exit 1; }
npm run --silent typecheck
npm test --silent
npm run --silent build

node - <<'JS'
const fs = require("fs");
const m = JSON.parse(fs.readFileSync("dist/manifest.json", "utf8"));
const fail = (msg) => { console.error("store check failed: " + msg); process.exit(1); };
if (m.manifest_version !== 3) fail("manifest_version must be 3");
if (!m.name || !m.version || !m.description) fail("name, version and description are required");
if (m.description.length > 132) fail("description over 132 characters");
if (JSON.stringify(m.permissions) !== '["storage"]') fail("unexpected permissions: " + JSON.stringify(m.permissions));
if (m.host_permissions) fail("host_permissions should not be set");
for (const f of [m.action.default_popup, ...Object.values(m.icons), ...m.content_scripts.flatMap((c) => c.js)]) if (!fs.existsSync("dist/" + f)) fail("missing file in dist: " + f);
console.log(`manifest ok: ${m.name} ${m.version}`);
JS

rm -f dist/aria-extension-store.zip
tmp="$(mktemp -t aria-ext.XXXXXX).zip"
rm -f "$tmp"
(cd dist && zip -r -q -X "$tmp" . -x "*.DS_Store" -x "*.map" -x "*.zip")
mv "$tmp" dist/aria-extension-store.zip
unzip -Z1 dist/aria-extension-store.zip | sed "s/^/  /"
echo "wrote $(pwd)/dist/aria-extension-store.zip ($(wc -c < dist/aria-extension-store.zip) bytes)"
