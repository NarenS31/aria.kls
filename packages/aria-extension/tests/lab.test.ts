import { test } from "node:test";
import assert from "node:assert/strict";
import { lock, unlock, sanitizeLab, validPin, MAX_FAILURES, LOCKOUT_MS, EMPTY_LAB } from "../src/core/lab.ts";

test("PIN format", () => {
  assert.ok(validPin("0123") && !validPin("123") && !validPin("12345") && !validPin("12a4") && !validPin(1234));
  return assert.rejects(lock("12"));
});
test("the PIN is never stored in clear and each lock uses a fresh salt", async () => {
  const a = await lock("4821"), b = await lock("4821");
  assert.ok(!JSON.stringify(a).includes("4821"));
  assert.notEqual(a.salt, b.salt); assert.notEqual(a.hash, b.hash);
});
test("right PIN unlocks, wrong PIN does not", async () => {
  const st = await lock("4821");
  const bad = await unlock(st, "1111", 0);
  assert.equal(bad.ok, false); assert.equal(bad.reason, "wrong_pin"); assert.equal(bad.state.locked, true); assert.equal(bad.state.failures, 1);
  const good = await unlock(st, "4821", 0);
  assert.equal(good.ok, true); assert.deepEqual(good.state, EMPTY_LAB);
});
test("five wrong PINs lock out for five minutes, even for the right PIN", async () => {
  let st = await lock("4821");
  for (let i = 0; i < MAX_FAILURES; i++) st = (await unlock(st, "0000", 1000)).state;
  assert.equal(st.lockoutUntil, 1000 + LOCKOUT_MS);
  assert.equal((await unlock(st, "4821", 2000)).reason, "locked_out");
  assert.equal((await unlock(st, "4821", 1000 + LOCKOUT_MS + 1)).ok, true);
});
test("malformed input never unlocks", async () => {
  const st = await lock("4821");
  assert.equal((await unlock(st, "48", 0)).reason, "bad_format");
});
test("corrupt storage reads as unlocked, not as a crash", () => {
  assert.equal(sanitizeLab({ locked: true, salt: "x", hash: "y" }).locked, false);
  assert.equal(sanitizeLab(null).locked, false);
});
