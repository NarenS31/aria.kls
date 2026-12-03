import { test } from "node:test";
import assert from "node:assert/strict";
import { combine, GUARDRAIL, withGuardrail, layerB } from "../src/core/combine.ts";

test("holds while both layers say productive struggle", () => {
  assert.equal(combine("productive_struggle", [1, 1, 0, 1], true).hold, true);
});
test("Layer A stall unlocks", () => {
  const v = combine("high_risk_stall", [1, 1], true);
  assert.equal(v.hold, false); assert.match(v.why, /Layer A/);
});
test("Layer B (frozen quiet gate) unlocks on its own, mirroring the Python decision", () => {
  const speak = layerB([0, 1, 0, 0, 1, 0, 0, 0]);          // risk >= tau at the last wrong step (see golden vectors)
  assert.equal(speak.unlock, true);
  const v = combine("productive_struggle", [0, 1, 0, 0, 1, 0, 0, 0], true);
  assert.equal(v.hold, false); assert.match(v.why, /Layer B/);
});
test("Layer B stays quiet on a wrong step below tau", () => {
  const b = layerB([1, 1, 0]);
  assert.equal(b.unlock, false);
  assert.equal(b.decision?.reason, "wrong_risk_lt_tau");
});
test("first two wrong first-tries follow the old rule and unlock", () => {
  assert.equal(combine("productive_struggle", [0], true).hold, false);
});
test("no marks: Layer B does not unlock", () => {
  assert.equal(layerB([]).unlock, false);
});
test("disabled never holds", () => {
  assert.equal(combine("productive_struggle", [1], false).hold, false);
});
test("guardrail text is exact and appended once", () => {
  assert.equal(GUARDRAIL, "[ARIA-PACE GUARDRAIL: User is actively reasoning through this step. Acknowledge their attempt, ask one brief check-in question, and do NOT reveal the next step or final answer yet.]");
  const once = withGuardrail("is x = 3?  ");
  assert.equal(once, `is x = 3?\n\n${GUARDRAIL}`);
  assert.equal(withGuardrail(once), once);
});
