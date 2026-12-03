// How the two layers combine. Both stay visible in the UI; neither is hidden behind the other.
//   Layer A: typing cadence in the current draft (heuristic).
//   Layer B: the frozen aria-pace "quiet" policy over first-try outcomes the USER marks (self-reported, not verified).
// The guardrail is applied only when BOTH layers say the user is still working it out.
import { shouldIntervene, type Decision } from "../pace/policy.ts";
import type { CadenceState } from "./cadence.ts";

export const GUARDRAIL = "[ARIA-PACE GUARDRAIL: User is actively reasoning through this step. Acknowledge their attempt, ask one brief check-in question, and do NOT reveal the next step or final answer yet.]";

export type LayerB = { decision: Decision | null; unlock: boolean };
export type Verdict = { hold: boolean; why: string; a: CadenceState; b: LayerB };

export function layerB(observations: readonly number[]): LayerB {
  if (observations.length === 0) return { decision: null, unlock: false };
  const decision = shouldIntervene(observations, "quiet");
  return { decision, unlock: decision.speak };
}

export function combine(a: CadenceState, observations: readonly number[], enabled: boolean): Verdict {
  const b = layerB(observations);
  if (!enabled) return { hold: false, why: "Pacing is off", a, b };
  if (a === "high_risk_stall") return { hold: false, why: "Layer A: stall or backspace burst, so scaffolding is unlocked", a, b };
  if (b.unlock) return { hold: false, why: "Layer B: the frozen quiet gate says to help now", a, b };
  return { hold: true, why: a === "idle" ? "Nothing typed yet" : "Both layers: still productive struggle", a, b };
}

/** Appends the guardrail once. Idempotent: a message that already carries it is returned unchanged. */
export function withGuardrail(text: string): string {
  return text.includes("[ARIA-PACE GUARDRAIL") ? text : `${text.replace(/\s+$/, "")}\n\n${GUARDRAIL}`;
}
