import { test } from "node:test";
import assert from "node:assert/strict";
import { JSDOM } from "jsdom";
import { installInterceptor, readText } from "../src/content/inject.ts";
import { SITES } from "../src/content/sites.ts";

function page(kind: "textarea" | "editable") {
  const dom = new JSDOM(`<body>${kind === "textarea" ? '<textarea id="prompt-textarea"></textarea>' : '<div id="prompt-textarea" contenteditable="true"></div>'}<button data-testid="send-button">go</button></body>`, { pretendToBeVisual: true });
  const g = globalThis as any;
  Object.assign(g, { HTMLElement: dom.window.HTMLElement, HTMLInputElement: dom.window.HTMLInputElement, HTMLTextAreaElement: dom.window.HTMLTextAreaElement, Element: dom.window.Element, Event: dom.window.Event });
  const doc = dom.window.document, input = doc.getElementById("prompt-textarea") as HTMLElement, btn = doc.querySelector("button")!;
  const sent: string[] = [];
  btn.addEventListener("click", () => sent.push(readText(input)));
  return { doc, dom, input, btn, sent };
}
const set = (el: HTMLElement, t: string) => { if (el instanceof (globalThis as any).HTMLTextAreaElement) (el as HTMLTextAreaElement).value = t; else el.textContent = t; };
const chatgpt = SITES.find((s) => s.id === "chatgpt")!;
const enter = (dom: JSDOM, el: HTMLElement) => el.dispatchEvent(new dom.window.KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true }));

for (const kind of ["textarea", "editable"] as const) {
  test(`${kind}: holding appends the guardrail once and sends it`, async () => {
    const { doc, dom, input, sent } = page(kind);
    let sends = 0, guard = 0;
    installInterceptor(doc, chatgpt, { hold: () => true, onSend: () => sends++, onGuardrail: () => guard++ });
    set(input, "is it 7?");
    enter(dom, input);
    await Promise.resolve();
    assert.equal(sent.length, 1);
    assert.match(sent[0], /^is it 7\?\n\n\[ARIA-PACE GUARDRAIL/);
    assert.equal((sent[0].match(/ARIA-PACE GUARDRAIL/g) ?? []).length, 1);
    assert.equal(guard, 1); assert.equal(sends, 1);
  });
  test(`${kind}: not holding leaves the message untouched`, async () => {
    const { doc, dom, input, btn, sent } = page(kind);
    let sends = 0;
    installInterceptor(doc, chatgpt, { hold: () => false, onSend: () => sends++, onGuardrail: () => {} });
    set(input, "help");
    const ev = new dom.window.MouseEvent("click", { bubbles: true, cancelable: true });
    btn.dispatchEvent(ev);
    assert.equal(ev.defaultPrevented, false);
    assert.deepEqual(sent, ["help"]); assert.equal(sends, 1);
  });
}
test("an empty draft is never touched", () => {
  const { doc, dom, input, sent } = page("textarea");
  installInterceptor(doc, chatgpt, { hold: () => true, onSend: () => {}, onGuardrail: () => {} });
  const ev = new dom.window.KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true });
  input.dispatchEvent(ev);
  assert.equal(ev.defaultPrevented, false); assert.equal(sent.length, 0);
});
test("shift+Enter (newline) is left alone", () => {
  const { doc, dom, input } = page("textarea");
  installInterceptor(doc, chatgpt, { hold: () => true, onSend: () => {}, onGuardrail: () => {} });
  set(input, "line");
  const ev = new dom.window.KeyboardEvent("keydown", { key: "Enter", shiftKey: true, bubbles: true, cancelable: true });
  input.dispatchEvent(ev);
  assert.equal(ev.defaultPrevented, false);
});

test("sites without chat inputs (DeltaMath) are never intercepted or edited", () => {
  const dom = new JSDOM(`<body><input type="text" id="ans"><button type="submit">Submit</button></body>`);
  const g = globalThis as any;
  Object.assign(g, { HTMLElement: dom.window.HTMLElement, HTMLInputElement: dom.window.HTMLInputElement, Element: dom.window.Element });
  const site = SITES.find((s) => s.id === "deltamath")!;
  installInterceptor(dom.window.document, site, { hold: () => true, onSend: () => { throw new Error("must not run"); }, onGuardrail: () => { throw new Error("must not run"); } });
  const input = dom.window.document.getElementById("ans") as HTMLInputElement;
  input.value = "x = 4";
  const ev = new dom.window.KeyboardEvent("keydown", { key: "Enter", bubbles: true, cancelable: true });
  input.dispatchEvent(ev);
  assert.equal(ev.defaultPrevented, false); assert.equal(input.value, "x = 4");
});
test("Khan answer fields are timed but never edited", () => {
  const khan = SITES.find((s) => s.id === "khan")!;
  assert.ok(!khan.inputs.some((s) => s.includes("input")));
  assert.ok(khan.cadenceOnly.some((s) => s.includes("input")));
});
