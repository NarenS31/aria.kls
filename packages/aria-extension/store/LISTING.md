# Chrome Web Store listing: copy and paste

Fields below are for the Developer Dashboard. Fill the `[YOUR_...]` markers (none are in the fields below; they are in `PRIVACY_POLICY.md`). Screenshots (1280x800) and a 440x280 promo tile are not generated here: capture the pill on a real chat page and the popup.

## Store listing tab

**Title** (max 75): `ARIA Pace: let AI tutors wait while you think`

**Short summary** (max 132): `Asks ChatGPT, Claude and Khan Academy's tutor not to give the next step while you are still working. Runs only in your browser.`

**Category:** Productivity > Education (confirm the current names in the dashboard)

**Language:** English

**Detailed description:**
```
ARIA Pace helps you finish thinking before an AI tutor speaks.

When you send a message on ChatGPT, Claude or Khan Academy's tutor chat, the extension can add one line to it asking the AI to acknowledge your attempt, ask a single check-in question, and not reveal the next step or the final answer yet. If you stall (a long pause, or a burst of backspaces) or say you are stuck, it steps aside and your message is sent unchanged.

How it decides, in two visible parts:
- Typing rhythm: it times pauses and backspaces in the message box (never what you type). A simple heuristic, and you choose how long a pause counts as a stall.
- A frozen timing policy from the open-source aria-pace research code, applied to first tries that you mark on the on-screen pill.

On DeltaMath it shows a pacing readout only and never edits anything.

For shared computers there is a Lab / Tutoring Center mode: a 4-digit PIN keeps the setting switched on. It deters casual changes and is not tamper-proof.

Privacy: everything runs on your device. No accounts, no analytics, no network requests, nothing sent anywhere. Settings and your marks stay in your browser storage.

Honest limits: this is a research prototype. The policy was evaluated by replaying old tutoring logs, not in a classroom study, and we make no claim that it improves learning. The added line is a request that the AI may ignore. Site layouts change and can break the extension; tell us if it does.

Open source: https://github.com/NarenS31/aria.kls. Website: https://arialearning.org
```

## Privacy tab

**Single purpose:** `Hold back an AI tutor's next-step hints, by adding one instruction line to the user's own outgoing chat message, while the user is still working on a math problem.`

**Permission justifications**

- `storage`: "Saves the user's settings (pause length, backspace-burst size, which sites are on), the Lab-mode PIN hash, and the user's own first-try marks in chrome.storage.local on the device. Nothing in it leaves the browser."
- **Host access** (the content-script matches `https://chatgpt.com/*`, `https://claude.ai/*`, `https://*.khanacademy.org/*`, `https://*.deltamath.com/*`): "The extension must run on these four sites to do its single purpose: time typing in the message box and add the guardrail line to the user's outgoing message. It runs on no other site. It reads only whether the message box is empty or already contains the guardrail; it does not read, store or transmit the conversation or anything typed."
- `activeTab`: **not requested.** The extension does not need it.
- Remote code: **none.** All code is in the package; the extension page CSP is `script-src 'self'; object-src 'self'; connect-src 'none'`. There is no background service worker.

**Data usage disclosures** (certify truthfully; do not tick "collected" unless this changes):
- Does the extension collect or transmit user data off the device? **No.** Tick none of the data-type boxes.
- It does process website content locally (the message box) and key timing locally. Mention this in the policy (see `PRIVACY_POLICY.md`) rather than in a "collected" box.
- Certify: not sold or transferred to third parties; not used for unrelated purposes; not used for creditworthiness or lending.

**Privacy policy URL:** `https://arialearning.org/privacy` (the page has a dedicated "ARIA-Pace Browser Extension" section, `#extension`; deploy the site before submitting so the URL is live).

## Review tips

- The listing, screenshots and description must match what the extension does; this listing deliberately says it does not work on any other site.
- The description makes no learning, health or clinical claim; keep it that way in edits.
- If a reviewer asks about the PIN: it is a local, hashed 4-digit lock for shared computers, described as a deterrent.
- Provide test instructions if asked: "Open chatgpt.com, type a message in the box, pause 10 seconds, send: the pill shows 'scaffolding open' and the message is unchanged. Type and send quickly: the message gains one guardrail line."
