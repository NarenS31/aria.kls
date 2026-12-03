# ARIA Pace: browser extension (Manifest V3)

Holds back tutor hints while you are still working a problem out, on **chatgpt.com**, **claude.ai**, **khanacademy.org** and **deltamath.com**. Everything runs on your device: no network requests, no analytics, permission `storage` only.

> Research prototype. It makes no claim about learning or classroom effectiveness.

## What it does

When you send a message and pacing says you are still reasoning, the extension appends this line to your outgoing message, once:

```
[ARIA-PACE GUARDRAIL: User is actively reasoning through this step. Acknowledge their attempt, ask one brief check-in question, and do NOT reveal the next step or final answer yet.]
```

When either layer says you are stalled, the message is sent unchanged and the tutor is free to scaffold. The guardrail is **prompt text**, not enforcement: a model may ignore it.

## Two layers, kept separate and both visible in the pill

| | Layer A: cadence timer | Layer B: multi-turn gate |
|---|---|---|
| What | Typing rhythm in the current message box | The frozen `aria-pace` **quiet** BKT policy (`risk` vs `tau`) |
| Status | **Heuristic.** Not validated | **Frozen policy**, parity-tested against the Python SDK on 750 sequences |
| Input | Key timestamps and key kinds (character, backspace, other). Never the text | First-try outcomes **you mark** in the pill ("Got it on the first try" / "Not right yet") |
| Productive struggle | Pauses shorter than your threshold, no backspace burst | Decision does not speak (risk below tau, or the last mark was right) |
| Unlocks scaffolding | A pause longer than your threshold, or a rapid backspace burst, anywhere in the draft | The frozen gate says speak: marks 1 and 2 wrong follow the old rule; from mark 3 on, risk at or above tau |

The guardrail is added only while **both** layers say you are working it out. The pill states which layer unlocked.

Caveats you should know: Layer B's marks are self-reported, while the policy was fit on verified answers in ASSISTments logs; pooled parameters are used; only the `quiet` profile is exposed because it is the only one that differs meaningfully from "always help" under pooled parameters. Layer A's latch lasts for one draft and resets on send.

## Lab / Tutoring Center mode (PIN lock)

For shared workstations: open the popup, enter a 4-digit PIN and press **Lock with PIN**. The guardrail is switched on and stays on; the pill switch and every popup setting become read-only until the PIN is entered. No accounts, no names, no student data. The PIN is stored in `chrome.storage.local` as a salted SHA-256 hash, five wrong tries lock the popup for five minutes, and the PIN cannot be recovered (removing the extension resets it).

This is a deterrent against casual changes, **not security**: there are only 10,000 PINs, and anyone with access to the browser profile or devtools can edit extension storage. For managed fleets, pair it with Chrome enterprise policy that force-installs the extension and blocks removal.

## Site coverage

ChatGPT, Claude and Khan Academy's Khanmigo chat get the guardrail. **DeltaMath has no tutor chat to guard, so there it is a pacing readout only**: the extension times typing in answer fields and shows the pill, and never edits or intercepts anything. Answer fields on Khan Academy are timed but never edited, because appending text to a math answer would corrupt it.

## Privacy

- Layer A sees timestamps and key kinds, not characters. The draft is read only to check whether it is empty or already carries the guardrail.
- Settings and your marks are stored in `chrome.storage.local` (marks expire after 12 hours).
- `tests/privacy.test.ts` fails the build if any source file references `fetch`, `XMLHttpRequest`, `WebSocket`, `sendBeacon` or an external URL, and checks the manifest asks only for `storage` with `connect-src 'none'` on extension pages.

## Install (unpacked)

```bash
cd packages/aria-extension
npm install
npm run build          # writes dist/
```

1. Open `chrome://extensions` and switch on **Developer mode**.
2. **Load unpacked** and choose `packages/aria-extension/dist`.
3. Open one of the three sites. A pill appears at the bottom right. Click it to expand; the switch turns pacing on or off.
4. Click the toolbar icon for settings: stall pause (2 to 60 s), backspace burst size and window, per-site switches. A longer pause threshold suits deep-focus work.

## Package for the Chrome Web Store

```bash
./scripts/package_zip.sh   # typecheck, tests, build, manifest checks, then dist/aria-extension-store.zip
```

Copy-paste listing fields, permission justifications and the privacy policy are in `store/`.

Then, in the [Chrome Web Store developer dashboard](https://chrome.google.com/webstore/devconsole): create an item, upload the zip, and fill in the listing.

- Replace `public/icons/*.png` (the generated placeholders) with real artwork, and add 1280x800 screenshots.
- Single purpose: "Hold back tutor hints while a student is still reasoning."
- Privacy practices: collects no user data, sells none, no remote code.
- Permission justifications: `storage` keeps your settings and marks on your device; content-script matches limit the extension to the three sites.
- Bump `version` in `public/manifest.json` and `package.json` for each upload.

## Develop

```bash
npm test               # 35 tests: cadence, combination, golden-vector parity, DOM interception (jsdom), privacy
npm run typecheck
npm run sync-pace      # regenerate src/pace/frozen.ts and tests/golden from packages/aria-pace
```

Layout: `src/core` (cadence, combination, settings), `src/pace` (the frozen policy port), `src/content` (site selectors in `sites.ts`, send interception, pill), `src/popup`.

## Known limits

- **Site selectors are untested against the live sites** (they need sign-in). The interception is tested on synthetic pages with a textarea and a ProseMirror-style editable. When a site changes its markup, edit only `src/content/sites.ts`. Khan Academy uses generic selectors and is the least certain.
- If the send button cannot be found, the guardrail is added to your draft and you press Enter again; it will not be added twice.
- The extension cannot see whether an answer is right, so it cannot feed Layer B on its own.
