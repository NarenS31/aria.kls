# ARIA Pace browser extension: privacy policy

*Last updated: December 2, 2026. Contact: [YOUR_EMAIL]. Publisher: ARIA research initiative, [YOUR_POSTAL_ADDRESS].*

**In short: the extension runs only on your device and sends nothing anywhere.**

**What it does.** On chatgpt.com, claude.ai, khanacademy.org and deltamath.com it times your typing in the message or answer box and, on the first three, may append one instruction line to your outgoing message asking the AI tutor to wait before revealing the next step.

**What it reads.** Key timing and key kinds (character, backspace, other), never the characters themselves; and whether your message box is empty or already contains the instruction line. It does not read, copy, store or transmit your conversations, answers, names or anything else on the page.

**What it stores, and where.** In your browser's extension storage (`chrome.storage.local`) only: your settings (pause length, backspace-burst size, which sites are on); your own first-try marks from the on-screen pill (they expire after 12 hours); and, if you use Lab / Tutoring Center mode, a salted hash of your 4-digit PIN and a failed-attempt counter. This data never leaves your device. Removing the extension deletes it.

**What it sends.** Nothing. The extension makes no network requests: it has no analytics, no tracking, no accounts, no remote code and no servers. The extension's pages block network connections (`connect-src 'none'`), and an automated test in the open-source repository fails if any source file could make a request.

**Third parties.** None receive data from the extension. The AI sites you use (ChatGPT, Claude, Khan Academy, DeltaMath) receive your messages as usual, including the added instruction line when it is on; their own privacy policies apply to that.

**Children.** The extension collects no personal information from anyone. Because it asks the AI to hold back hints, we describe it for students aged 18 and over in our outreach; schools and parents should decide whether it suits younger students.

**Lab mode.** The PIN is a deterrent against casual changes on a shared computer, not security; anyone with access to the browser profile can edit extension storage.

**Changes.** If this ever changes, we will update this page and the extension's store listing before any change takes effect.

**Your choices.** Switch it off from the on-page pill or the toolbar popup, or remove the extension.

**Contact.** [YOUR_EMAIL]

---

*Hosting note (delete before publishing):* the website's `/privacy` page now carries this policy as its "ARIA-Pace Browser Extension" section (anchor `#extension`), using the contact address already published on that page. This file is the store-side copy: put your email and postal address in the two `[YOUR_...]` markers if you publish it anywhere else. The text is a draft, not legal advice.
