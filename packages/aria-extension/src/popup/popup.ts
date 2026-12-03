import { GUARDRAIL } from "../core/combine.ts";
import { DEFAULT_SETTINGS, sanitize, type Settings } from "../core/settings.ts";
import { EMPTY_LAB, lock, sanitizeLab, unlock, validPin, type LabState } from "../core/lab.ts";

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
let s: Settings = DEFAULT_SETTINGS;
let lab: LabState = { ...EMPTY_LAB };

function paint() {
  $<HTMLInputElement>("enabled").checked = s.enabled;
  $<HTMLInputElement>("pause").value = String(s.pauseThresholdMs / 1000);
  $("pauseOut").textContent = `${s.pauseThresholdMs / 1000} s`;
  $<HTMLInputElement>("burst").value = String(s.burstCount);
  $("burstOut").textContent = `${s.burstCount} backspaces`;
  $<HTMLInputElement>("win").value = String(s.burstWindowMs / 1000);
  $("winOut").textContent = `${s.burstWindowMs / 1000} s`;
  for (const k of ["chatgpt", "claude", "khan", "deltamath"] as const) $<HTMLInputElement>("site-" + k).checked = s.sites[k];
  paintLab();
}
function paintLab() {
  $("labBtn").textContent = lab.locked ? "Unlock with PIN" : "Lock with PIN";
  $("labInfo").textContent = lab.locked ? "Locked: the guardrail is on and these settings are read-only until the PIN is entered." : "Lock the guardrail on a shared computer with a 4-digit PIN. No accounts, no student data. This deters casual changes; it is not tamper-proof.";
  for (const el of document.querySelectorAll<HTMLInputElement | HTMLButtonElement>("#settingsBlock input, #settingsBlock button")) el.disabled = lab.locked;
}
function save() { if (lab.locked) return; chrome.storage.local.set({ settings: s }); paint(); }
async function labClick() {
  const pin = $<HTMLInputElement>("pin").value, msg = $("labMsg");
  if (!validPin(pin)) { msg.textContent = "Enter exactly 4 digits."; return; }
  if (!lab.locked) {
    s = { ...s, enabled: true }; // locking always starts from guardrail on
    lab = await lock(pin);
    await chrome.storage.local.set({ settings: s, lab });
    msg.textContent = "Locked. Write the PIN down; it cannot be recovered except by removing the extension.";
  } else {
    const r = await unlock(lab, pin, Date.now());
    lab = r.state; await chrome.storage.local.set({ lab });
    msg.textContent = r.ok ? "Unlocked. Lock again with a new PIN when you are done." : r.reason === "locked_out" ? "Too many wrong PINs. Try again in 5 minutes." : "Wrong PIN.";
  }
  $<HTMLInputElement>("pin").value = ""; paint();
}

chrome.storage.local.get(["settings", "lab"]).then((r) => { s = sanitize(r.settings); lab = sanitizeLab(r.lab); paint(); });
$("labBtn").addEventListener("click", labClick);
$("enabled").addEventListener("change", (e) => { s = { ...s, enabled: (e.target as HTMLInputElement).checked }; save(); });
$("pause").addEventListener("input", (e) => { s = sanitize({ ...s, pauseThresholdMs: Number((e.target as HTMLInputElement).value) * 1000 }); save(); });
$("burst").addEventListener("input", (e) => { s = sanitize({ ...s, burstCount: Number((e.target as HTMLInputElement).value) }); save(); });
$("win").addEventListener("input", (e) => { s = sanitize({ ...s, burstWindowMs: Number((e.target as HTMLInputElement).value) * 1000 }); save(); });
for (const k of ["chatgpt", "claude", "khan", "deltamath"] as const) $("site-" + k).addEventListener("change", (e) => { s = { ...s, sites: { ...s.sites, [k]: (e.target as HTMLInputElement).checked } }; save(); });
$("guard").textContent = GUARDRAIL;
$("defaults").addEventListener("click", () => { s = DEFAULT_SETTINGS; save(); });
