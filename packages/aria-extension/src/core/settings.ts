import { DEFAULT_CADENCE, type CadenceConfig } from "./cadence.ts";

export type Settings = CadenceConfig & { enabled: boolean; sites: { chatgpt: boolean; claude: boolean; khan: boolean; deltamath: boolean } };
export const DEFAULT_SETTINGS: Settings = { ...DEFAULT_CADENCE, enabled: true, sites: { chatgpt: true, claude: true, khan: true, deltamath: true } };

const clamp = (v: unknown, lo: number, hi: number, d: number) => (typeof v === "number" && Number.isFinite(v) ? Math.min(hi, Math.max(lo, Math.round(v))) : d);

/** Anything read from storage is untrusted: coerce into range. */
export function sanitize(raw: unknown): Settings {
  const r = (raw && typeof raw === "object" ? raw : {}) as Record<string, any>;
  const s = (r.sites && typeof r.sites === "object" ? r.sites : {}) as Record<string, unknown>;
  return {
    pauseThresholdMs: clamp(r.pauseThresholdMs, 2000, 60000, DEFAULT_SETTINGS.pauseThresholdMs),
    burstCount: clamp(r.burstCount, 3, 20, DEFAULT_SETTINGS.burstCount),
    burstWindowMs: clamp(r.burstWindowMs, 1000, 10000, DEFAULT_SETTINGS.burstWindowMs),
    enabled: r.enabled !== false,
    sites: { chatgpt: s.chatgpt !== false, claude: s.claude !== false, khan: s.khan !== false, deltamath: s.deltamath !== false },
  };
}
