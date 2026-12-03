// The only place that knows about each site's DOM. These selectors are best-effort and WILL need updating when the sites change their markup.
export type SiteId = "chatgpt" | "claude" | "khan" | "deltamath";
// inputs: chat boxes, where the guardrail may be appended. cadenceOnly: answer fields, timed for Layer A but NEVER edited (appending text to a math answer would corrupt it).
export type Site = { id: SiteId; hosts: string[]; inputs: string[]; cadenceOnly: string[]; sendButtons: string[] };

export const SITES: Site[] = [
  { id: "chatgpt", hosts: ["chatgpt.com"], inputs: ["#prompt-textarea", "textarea[data-id='root']"], cadenceOnly: [], sendButtons: ["button[data-testid='send-button']", "button[aria-label='Send prompt']"] },
  { id: "claude", hosts: ["claude.ai"], inputs: ["div.ProseMirror[contenteditable='true']", "[data-testid='chat-input']"], cadenceOnly: [], sendButtons: ["button[aria-label='Send message']", "button[aria-label='Send Message']"] },
  { id: "khan", hosts: ["khanacademy.org"], inputs: ["textarea", "[contenteditable='true']"], cadenceOnly: ["input[type='text']"], sendButtons: ["button[type='submit']", "button[aria-label*='Send' i]"] },
  // DeltaMath has no tutor chat to guard, so this is a pacing readout only: Layer A times typing in answer fields and nothing is ever edited or intercepted.
  { id: "deltamath", hosts: ["deltamath.com"], inputs: [], cadenceOnly: ["input[type='text']", "input:not([type])", "textarea", "[contenteditable='true']"], sendButtons: [] },
];

export function siteForHost(host: string): Site | null {
  const h = host.toLowerCase();
  return SITES.find((s) => s.hosts.some((x) => h === x || h.endsWith("." + x))) ?? null;
}

export function inputFor(site: Site, target: EventTarget | null, chatOnly = false): HTMLElement | null {
  if (!(target instanceof Element)) return null;
  for (const sel of chatOnly ? site.inputs : [...site.inputs, ...site.cadenceOnly]) {
    const hit = target.closest(sel);
    if (hit instanceof HTMLElement) return hit;
  }
  return null;
}

export function sendButton(site: Site, doc: Document): HTMLElement | null {
  for (const sel of site.sendButtons) {
    const el = doc.querySelector(sel);
    if (el instanceof HTMLElement) return el;
  }
  return null;
}
