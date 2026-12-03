// Content script. Everything is local: chrome.storage.local for settings and marks, no network calls anywhere in this package.
import { CadenceTracker, type KeyKind } from "../core/cadence.ts";
import { combine } from "../core/combine.ts";
import { DEFAULT_SETTINGS, sanitize, type Settings } from "../core/settings.ts";
import { sanitizeLab, EMPTY_LAB, type LabState } from "../core/lab.ts";
import { installInterceptor, readText } from "./inject.ts";
import { mountPill } from "./pill.ts";
import { inputFor, siteForHost } from "./sites.ts";

const TTL_MS = 12 * 3600 * 1000;
type Marks = { obs: number[]; at: number };

async function main() {
  const site = siteForHost(location.hostname);
  if (!site) return;
  let settings: Settings = DEFAULT_SETTINGS;
  let marks: Marks = { obs: [], at: Date.now() };
  const stored = await chrome.storage.local.get(["settings", "marks", "lab"]);
  let lab: LabState = sanitizeLab(stored.lab);
  settings = sanitize(stored.settings);
  if (stored.marks && Date.now() - (stored.marks.at ?? 0) < TTL_MS && Array.isArray(stored.marks.obs)) marks = stored.marks;
  // In lab mode the guardrail cannot be switched off from the page or the popup without the PIN.
  const siteOn = () => (lab.locked || settings.enabled) && settings.sites[site.id];

  const tracker = new CadenceTracker(settings);
  let note: string | undefined;
  const saveMarks = () => chrome.storage.local.set({ marks });

  const pill = mountPill(document, {
    toggle: (on) => { if (lab.locked) { note = "Locked by lab mode. Open the extension popup and enter the PIN to change this."; refresh(); return; } settings = { ...settings, enabled: on }; chrome.storage.local.set({ settings }); refresh(); },
    mark: (right) => { marks = { obs: [...marks.obs, right ? 1 : 0].slice(-50), at: Date.now() }; saveMarks(); refresh(); },
    reset: () => { marks = { obs: [], at: Date.now() }; tracker.reset(); saveMarks(); refresh(); },
  });
  const verdict = () => combine(tracker.state(Date.now()), marks.obs, siteOn());
  function refresh() { pill.render(verdict(), tracker.pauseMs(Date.now()), marks.obs.length, siteOn(), note); }

  document.addEventListener("keydown", (e) => {
    const el = inputFor(site, e.target);
    if (!el || !siteOn()) return;
    const kind: KeyKind = e.key === "Backspace" ? "backspace" : e.key.length === 1 && !e.ctrlKey && !e.metaKey ? "char" : "other";
    tracker.key(Date.now(), kind);
  }, true);
  document.addEventListener("input", (e) => { const el = inputFor(site, e.target); if (el) tracker.setDraft(readText(el).trim() !== ""); }, true);

  installInterceptor(document, site, {
    hold: () => siteOn() && verdict().hold,
    onSend: () => { tracker.reset(); note = undefined; },
    onGuardrail: (resent) => { note = resent ? "Guardrail added to your message." : "Guardrail added. Press Enter again to send."; },
  });

  chrome.storage.onChanged.addListener((c) => {
    if (c.settings) { settings = sanitize(c.settings.newValue); tracker.cfg = settings; }
    if (c.marks?.newValue) marks = c.marks.newValue;
    if (c.lab) lab = sanitizeLab(c.lab.newValue ?? EMPTY_LAB);
  });
  setInterval(refresh, 500);
  refresh();
}
main();
