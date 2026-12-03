// LAYER A: within-problem cadence timer. A heuristic, NOT the frozen policy and NOT validated.
// Pure logic, no DOM and no network: it sees only key kinds and timestamps, never what was typed.
export type CadenceConfig = {
  pauseThresholdMs: number;   // a pause longer than this while a draft is open counts as a stall
  burstCount: number;         // this many backspaces ...
  burstWindowMs: number;      // ... within this window count as a rapid backspace burst
};
export const DEFAULT_CADENCE: CadenceConfig = { pauseThresholdMs: 8000, burstCount: 6, burstWindowMs: 3000 };

export type KeyKind = "char" | "backspace" | "other";
export type CadenceState = "idle" | "productive_struggle" | "high_risk_stall";

export class CadenceTracker {
  private lastActivity: number | null = null;
  private backspaces: number[] = [];
  private stalled = false;           // latched for the current draft; cleared by reset() when the message is sent
  private hasDraft = false;
  maxPauseMs = 0;                    // covariate for the readout; never sent anywhere

  cfg: CadenceConfig;
  constructor(cfg: CadenceConfig = DEFAULT_CADENCE) { this.cfg = cfg; }

  key(now: number, kind: KeyKind): void {
    if (this.lastActivity !== null) {
      const gap = now - this.lastActivity;
      this.maxPauseMs = Math.max(this.maxPauseMs, gap);
      if (gap > this.cfg.pauseThresholdMs) this.stalled = true;
    }
    this.lastActivity = now;
    if (kind === "backspace") {
      this.backspaces = this.backspaces.filter((t) => now - t <= this.cfg.burstWindowMs);
      this.backspaces.push(now);
      if (this.backspaces.length >= this.cfg.burstCount) this.stalled = true;
    } else if (kind === "char") this.hasDraft = true;
  }

  /** The draft became empty or was edited by something other than keys. */
  setDraft(nonEmpty: boolean): void {
    this.hasDraft = nonEmpty;
    if (!nonEmpty) this.reset();
  }

  /** Current state. A long ongoing pause counts as a stall as soon as it passes the threshold, without waiting for the next key. */
  state(now: number): CadenceState {
    if (!this.hasDraft && this.lastActivity === null) return "idle";
    if (this.stalled) return "high_risk_stall";
    if (this.lastActivity !== null && this.hasDraft && now - this.lastActivity > this.cfg.pauseThresholdMs) return "high_risk_stall";
    return "productive_struggle";
  }

  pauseMs(now: number): number { return this.lastActivity === null ? 0 : now - this.lastActivity; }

  reset(): void {
    this.lastActivity = null; this.backspaces = []; this.stalled = false; this.hasDraft = false; this.maxPauseMs = 0;
  }
}
