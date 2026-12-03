import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { shouldIntervene, PROFILES } from "../src/pace/policy.ts";
import { FROZEN } from "../src/pace/frozen.ts";

test("Layer B matches every golden vector from the Python SDK", () => {
  const gold = JSON.parse(readFileSync(new URL("./golden/pace_golden_v1.json", import.meta.url), "utf8"));
  assert.equal(gold.config_sha256, FROZEN.content_sha256);
  let n = 0;
  for (const c of gold.cases) for (const p of PROFILES) {
    const want = c.profiles[p], got = shouldIntervene(c.obs, p);
    assert.ok(Math.abs((got.risk as number) - want.risk) <= gold.tolerance, `${c.obs} ${p}`);
    assert.equal(got.speak, want.speak); assert.equal(got.reason, want.reason); assert.equal(got.framing, want.framing); n++;
  }
  assert.equal(n, 2250);
});
