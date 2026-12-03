// Port of packages/aria-pace/src/ariapace/policy.py. "productive_struggle" / "high_risk_stall" are framing for risk < tau / risk >= tau,
// not a validated classifier. Nothing here measures learning.
import { calibrate, rawRisk } from "./bkt.ts";
import { FROZEN } from "./frozen.ts";

export type Profile = "quiet" | "balanced" | "supportive";
export const PROFILES: readonly Profile[] = ["quiet", "balanced", "supportive"];
export const DEFAULT_PROFILE: Profile = "quiet"; // pooled parameters: only quiet differs meaningfully from always-help (benchmark/README.md)

export type Framing = "productive_struggle" | "high_risk_stall";
export type Decision = {
  speak: boolean;
  reason: string;
  profile: Profile;
  tau: number;
  risk: number | null;
  nObs: number;
  inWindow: boolean;
  verifiedWrong: boolean;
  framing: Framing | null;
};

export function riskOf(observations: readonly number[]): number | null {
  if (observations.length === 0) return null;
  return calibrate(rawRisk(observations, FROZEN.params, FROZEN.horizon, FROZEN.mastery_run), FROZEN.platt);
}

/** Frozen gate: inside attempts k_min..k_max a verified wrong step earns a hint only if risk >= tau; outside, every wrong step does. */
export function shouldIntervene(observations: readonly number[], profile: Profile = DEFAULT_PROFILE): Decision {
  const tau = FROZEN.taus[profile];
  const risk = riskOf(observations);
  const n = observations.length;
  if (risk === null) return { speak: false, reason: "no_observation", profile, tau, risk: null, nObs: 0, inWindow: false, verifiedWrong: false, framing: null };
  const wrong = observations[n - 1] === 0;
  const inside = n >= FROZEN.k_min && n <= FROZEN.k_max;
  const speak = wrong && (inside ? risk >= tau : true);
  let reason = "right_step";
  if (wrong) reason = inside ? (speak ? "wrong_risk_ge_tau" : "wrong_risk_lt_tau") : n < FROZEN.k_min ? "wrong_before_window" : "wrong_after_window";
  return { speak, reason, profile, tau, risk, nObs: n, inWindow: inside, verifiedWrong: wrong, framing: risk >= tau ? "high_risk_stall" : "productive_struggle" };
}

/** Control condition: speak on every verified wrong step. Risk is still computed for logging. */
export function immediateBaseline(observations: readonly number[], profile: Profile = DEFAULT_PROFILE): Decision {
  const tau = FROZEN.taus[profile];
  const risk = riskOf(observations);
  const n = observations.length;
  if (risk === null) return { speak: false, reason: "no_observation", profile, tau, risk: null, nObs: 0, inWindow: false, verifiedWrong: false, framing: null };
  const wrong = observations[n - 1] === 0;
  return { speak: wrong, reason: wrong ? "immediate_wrong_step" : "right_step", profile, tau, risk, nObs: n, inWindow: false, verifiedWrong: wrong, framing: risk >= tau ? "high_risk_stall" : "productive_struggle" };
}
