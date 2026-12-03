// Edits the draft and intercepts the send. Never reads the text for any purpose except "is it empty" and "does it already carry the guardrail".
import { withGuardrail } from "../core/combine.ts";
import { inputFor, sendButton, type Site } from "./sites.ts";

export const readText = (el: HTMLElement): string =>
  el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement ? el.value : el.textContent ?? "";

/** Replaces the draft with `text`, in a way React and ProseMirror editors notice. Returns false if it could not. */
export function writeText(el: HTMLElement, text: string): boolean {
  const doc = el.ownerDocument;
  if (el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement) {
    const proto = el instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
    Object.getOwnPropertyDescriptor(proto, "value")?.set?.call(el, text);
    el.dispatchEvent(new Event("input", { bubbles: true }));
    return el.value === text;
  }
  el.focus();
  const sel = doc.defaultView?.getSelection();
  if (sel) { const r = doc.createRange(); r.selectNodeContents(el); sel.removeAllRanges(); sel.addRange(r); }
  const done = typeof doc.execCommand === "function" && doc.execCommand("insertText", false, text);
  if (!done) { el.textContent = text; el.dispatchEvent(new Event("input", { bubbles: true })); }
  return readText(el) === text;
}

export type Hooks = {
  hold: () => boolean;            // should the guardrail be added to this send?
  onSend: () => void;             // a message is going out (reset the cadence draft)
  onGuardrail: (resent: boolean) => void;
};

/** Capture-phase listeners on the document. Returns an uninstall function. */
export function installInterceptor(doc: Document, site: Site, hooks: Hooks): () => void {
  if (site.inputs.length === 0) return () => {};   // answer-field-only sites are never intercepted
  let passing = false;

  function attempt(e: Event, input: HTMLElement | null): boolean {
    if (passing || !input) return false;
    const text = readText(input);
    if (!text.trim()) return false;
    if (!hooks.hold() || text.includes("[ARIA-PACE GUARDRAIL")) { hooks.onSend(); return false; }
    e.preventDefault();
    e.stopImmediatePropagation();
    if (!writeText(input, withGuardrail(text))) { passing = true; hooks.onSend(); queueMicrotask(() => (passing = false)); return false; }
    const btn = sendButton(site, doc);
    if (btn) {
      passing = true;
      queueMicrotask(() => { btn.click(); passing = false; hooks.onSend(); hooks.onGuardrail(true); });
    } else hooks.onGuardrail(false); // no send button found: the guardrail is in the draft, the user presses Enter again
    return true;
  }

  const onKey = (e: KeyboardEvent) => {
    if (e.key !== "Enter" || e.shiftKey || e.isComposing) return;
    attempt(e, inputFor(site, e.target, true));
  };
  const onClick = (e: MouseEvent) => {
    const t = e.target instanceof Element ? e.target : null;
    const btn = sendButton(site, doc);
    if (!t || !btn || !(btn === t || btn.contains(t))) return;
    attempt(e, site.inputs.map((s) => doc.querySelector(s)).find((x): x is HTMLElement => x instanceof HTMLElement) ?? null);
  };
  doc.addEventListener("keydown", onKey, true);
  doc.addEventListener("click", onClick, true);
  return () => { doc.removeEventListener("keydown", onKey, true); doc.removeEventListener("click", onClick, true); };
}
