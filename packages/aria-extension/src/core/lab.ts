// Lab / Tutoring Center mode: a 4-digit PIN that locks the pacing guardrail on a shared workstation.
// This is a deterrent against casual changes, NOT security: 10,000 possible PINs, and anyone with access to the browser profile or devtools can edit storage.
// The PIN is stored as a salted SHA-256 hash, never in clear. No accounts, no names, nothing leaves the device.
export type LabState = { locked: boolean; salt: string; hash: string; failures: number; lockoutUntil: number };
export const EMPTY_LAB: LabState = { locked: false, salt: "", hash: "", failures: 0, lockoutUntil: 0 };
export const MAX_FAILURES = 5;
export const LOCKOUT_MS = 5 * 60 * 1000;

const hex = (b: ArrayBuffer) => [...new Uint8Array(b)].map((x) => x.toString(16).padStart(2, "0")).join("");
async function digest(salt: string, pin: string): Promise<string> {
  return hex(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(`${salt}:${pin}`)));
}
export const validPin = (pin: unknown): pin is string => typeof pin === "string" && /^\d{4}$/.test(pin);

export async function lock(pin: string): Promise<LabState> {
  if (!validPin(pin)) throw new Error("PIN must be exactly 4 digits");
  const salt = hex(crypto.getRandomValues(new Uint8Array(16)).buffer);
  return { locked: true, salt, hash: await digest(salt, pin), failures: 0, lockoutUntil: 0 };
}

export type Attempt = { ok: boolean; state: LabState; reason?: "locked_out" | "wrong_pin" | "bad_format" };

/** Tries to unlock. On success the PIN is cleared (the lab is unlocked and must be locked again with a new PIN). */
export async function unlock(state: LabState, pin: string, now: number): Promise<Attempt> {
  if (!state.locked) return { ok: true, state };
  if (now < state.lockoutUntil) return { ok: false, state, reason: "locked_out" };
  if (!validPin(pin)) return { ok: false, state, reason: "bad_format" };
  if ((await digest(state.salt, pin)) === state.hash) return { ok: true, state: { ...EMPTY_LAB } };
  const failures = state.failures + 1;
  const next = failures >= MAX_FAILURES ? { ...state, failures: 0, lockoutUntil: now + LOCKOUT_MS } : { ...state, failures };
  return { ok: false, state: next, reason: "wrong_pin" };
}

/** Coerces whatever is in storage into a well-formed state. */
export function sanitizeLab(raw: unknown): LabState {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, unknown>;
  const ok = r.locked === true && typeof r.salt === "string" && /^[0-9a-f]{32}$/.test(r.salt) && typeof r.hash === "string" && /^[0-9a-f]{64}$/.test(r.hash);
  if (!ok) return { ...EMPTY_LAB };
  return { locked: true, salt: r.salt as string, hash: r.hash as string, failures: Number(r.failures) || 0, lockoutUntil: Number(r.lockoutUntil) || 0 };
}
