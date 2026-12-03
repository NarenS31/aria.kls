import { test } from "node:test";
import assert from "node:assert/strict";
import { CadenceTracker, DEFAULT_CADENCE } from "../src/core/cadence.ts";

test("idle until something is typed", () => {
  assert.equal(new CadenceTracker().state(0), "idle");
});
test("steady typing and short thinking pauses are productive struggle", () => {
  const c = new CadenceTracker();
  c.key(0, "char"); c.key(1500, "char"); c.key(5000, "char");
  assert.equal(c.state(6000), "productive_struggle");
});
test("a pause past the threshold is a stall, even before the next key", () => {
  const c = new CadenceTracker({ ...DEFAULT_CADENCE, pauseThresholdMs: 8000 });
  c.key(0, "char");
  assert.equal(c.state(7999), "productive_struggle");
  assert.equal(c.state(8001), "high_risk_stall");
});
test("a stall latches for the draft even after typing resumes, until reset", () => {
  const c = new CadenceTracker();
  c.key(0, "char"); c.key(20000, "char");
  assert.equal(c.state(20100), "high_risk_stall");
  c.reset();
  assert.equal(c.state(20200), "idle");
});
test("a rapid backspace burst unlocks", () => {
  const c = new CadenceTracker({ pauseThresholdMs: 8000, burstCount: 6, burstWindowMs: 3000 });
  c.key(0, "char");
  for (let i = 1; i <= 5; i++) c.key(i * 200, "backspace");
  assert.equal(c.state(1100), "productive_struggle");
  c.key(1200, "backspace");
  assert.equal(c.state(1300), "high_risk_stall");
});
test("slow backspaces outside the window do not count", () => {
  const c = new CadenceTracker({ pauseThresholdMs: 60000, burstCount: 6, burstWindowMs: 3000 });
  c.key(0, "char");
  for (let i = 1; i <= 10; i++) c.key(i * 4000, "backspace");
  assert.equal(c.state(41000), "productive_struggle");
});
test("sensitivity setting changes the outcome", () => {
  const slow = new CadenceTracker({ pauseThresholdMs: 30000, burstCount: 6, burstWindowMs: 3000 });
  const fast = new CadenceTracker({ pauseThresholdMs: 3000, burstCount: 6, burstWindowMs: 3000 });
  for (const c of [slow, fast]) c.key(0, "char");
  assert.equal(slow.state(10000), "productive_struggle");
  assert.equal(fast.state(10000), "high_risk_stall");
});
test("an emptied draft resets", () => {
  const c = new CadenceTracker();
  c.key(0, "char"); c.key(30000, "char"); c.setDraft(false);
  assert.equal(c.state(30001), "idle");
});
