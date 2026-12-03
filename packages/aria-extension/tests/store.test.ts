import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const read = (p: string) => readFileSync(new URL(`../${p}`, import.meta.url), "utf8");
const listing = read("store/LISTING.md"), policy = read("store/PRIVACY_POLICY.md"), manifest = JSON.parse(read("public/manifest.json"));
const field = (label: string) => new RegExp("\\*\\*" + label + "\\*\\*[^`]*`([^`]+)`").exec(listing)![1];

test("title and short summary fit the store limits", () => {
  assert.ok(field("Title").length <= 75);
  assert.ok(field("Short summary").length <= 132);
  assert.ok(manifest.description.length <= 132);
});
test("every manifest permission and every host match is justified in the listing, and unused ones are said to be unused", () => {
  for (const p of manifest.permissions) assert.match(listing, new RegExp("`" + p + "`"));
  for (const m of manifest.content_scripts[0].matches) assert.ok(listing.includes(m), m);
  assert.match(listing, /`activeTab`: \*\*not requested/);
  assert.equal(manifest.permissions.includes("activeTab"), false);
  assert.equal(manifest.host_permissions, undefined);
});
test("single purpose is stated and the data answers match the privacy test (no network)", () => {
  assert.match(listing, /Single purpose/);
  assert.match(listing, /collect or transmit user data off the device\? \*\*No/);
  assert.match(policy, /connect-src 'none'/);
  assert.match(policy, /makes no network requests/);
  assert.match(manifest.content_security_policy.extension_pages, /connect-src 'none'/);
});
test("no learning, health or clinical claims in any store text", () => {
  const banned = /improv\w* (?:learning|grades|scores|outcomes|focus|attention)|\bcure|\btreat(?:s|ment)?\b|clinical(?:ly)? (?:proven|validated)|\bADHD\b|dyslexia|autis|proven|guarantee|best-in-class/i;
  for (const t of [listing, policy]) {
    const stripped = t.replace(/we make no claim that it improves learning/gi, "");
    assert.doesNotMatch(stripped, banned);
  }
  assert.match(listing, /no claim that it improves learning/);
});
test("the policy names everything the extension stores", () => {
  for (const w of ["chrome.storage.local", "settings", "first-try marks", "salted hash", "12 hours"]) assert.ok(policy.includes(w), w);
});
test("the packaging script exists, is strict, and checks the manifest", () => {
  const sh = read("scripts/package_zip.sh");
  assert.match(sh, /set -euo pipefail/);
  assert.match(sh, /dist\/aria-extension-store\.zip/);
  assert.match(sh, /manifest_version !== 3/);
});
test("only the two owner-filled markers remain, and dates and links are filled in", () => {
  for (const t of [listing, policy]) {
    const markers = (t.match(/\[[A-Z_ ]{3,}\]/g) ?? []).filter((m) => !["[YOUR_EMAIL]", "[YOUR_POSTAL_ADDRESS]"].includes(m));
    assert.deepEqual(markers, []);
  }
  assert.match(policy, /Last updated: December 2, 2026/);
  assert.ok(listing.includes("https://github.com/NarenS31/aria.kls"));
  assert.match(policy, /\[YOUR_EMAIL\]/); assert.match(policy, /\[YOUR_POSTAL_ADDRESS\]/);
});
