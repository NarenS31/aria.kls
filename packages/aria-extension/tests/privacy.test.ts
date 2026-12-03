import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join } from "node:path";
import { sanitize, DEFAULT_SETTINGS } from "../src/core/settings.ts";
import { siteForHost } from "../src/content/sites.ts";

const walk = (d: string): string[] => readdirSync(d).flatMap((f) => (statSync(join(d, f)).isDirectory() ? walk(join(d, f)) : [join(d, f)]));
const root = new URL("..", import.meta.url).pathname;

test("no source file can make a network request", () => {
  const banned = /\b(fetch|XMLHttpRequest|WebSocket|EventSource|sendBeacon|importScripts)\b|navigator\.sendBeacon|https?:\/\/(?!chatgpt\.com|claude\.ai|www\.khanacademy)/;
  for (const f of walk(join(root, "src")).filter((f) => f.endsWith(".ts"))) {
    const code = readFileSync(f, "utf8").split("\n").filter((l) => !l.trim().startsWith("//")).join("\n");
    assert.doesNotMatch(code, banned, f);
  }
});
test("manifest asks only for storage, no host permissions, and blocks connections on extension pages", () => {
  const m = JSON.parse(readFileSync(join(root, "public/manifest.json"), "utf8"));
  assert.deepEqual(m.permissions, ["storage"]);
  assert.equal(m.host_permissions, undefined);
  assert.match(m.content_security_policy.extension_pages, /connect-src 'none'/);
  assert.deepEqual(m.content_scripts[0].matches, ["https://chatgpt.com/*", "https://claude.ai/*", "https://*.khanacademy.org/*", "https://*.deltamath.com/*"]);
});
test("settings from storage are clamped", () => {
  const s = sanitize({ pauseThresholdMs: -5, burstCount: 1e9, burstWindowMs: "x", enabled: false, sites: { claude: false } });
  assert.equal(s.pauseThresholdMs, 2000); assert.equal(s.burstCount, 20); assert.equal(s.burstWindowMs, DEFAULT_SETTINGS.burstWindowMs);
  assert.equal(s.enabled, false); assert.equal(s.sites.claude, false); assert.equal(s.sites.chatgpt, true);
});
test("site matching", () => {
  assert.equal(siteForHost("chatgpt.com")?.id, "chatgpt");
  assert.equal(siteForHost("www.khanacademy.org")?.id, "khan");
  assert.equal(siteForHost("app.deltamath.com")?.id, "deltamath");
  assert.equal(siteForHost("evilchatgpt.com"), null);
  assert.equal(siteForHost("deltamath.com.evil.io"), null);
});
