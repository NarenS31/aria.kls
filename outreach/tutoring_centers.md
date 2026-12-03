# Tutoring centers and disability resource centers

## Cold email (3 sentences)

**Subject:** Free, no-login Chrome tool that stops AI tutors from giving the answer too early

Hi [NAME], I'm [YOUR NAME] from the ARIA research initiative; we built a free Chrome extension that keeps ChatGPT, Claude and Khan Academy's tutor from handing over the next step while a student is still working it out, and it makes no network requests and collects no student data. In replay on held-out ASSISTments logs the underlying policy gave 43.9% fewer hints than speaking on every wrong first try, while 3.4% of struggling sequences never got help (offline replay, not a learning result). Could I set it up on your lab computers for free in 10 minutes (no accounts, PIN-lockable), or send a one-page overview first? [LINK to arialearning.org]

## One-page overview (print this)

**ARIA Pace: lets students finish thinking before the tutor speaks**

*What it is.* A Chrome extension for ChatGPT, Claude, Khan Academy (Khanmigo chat) and DeltaMath. When a student is still working a problem out, it adds one line to their message asking the AI tutor to acknowledge the attempt, ask one check-in question, and not reveal the next step yet. When the student stalls (a long pause, or a burst of backspaces) or says they are stuck, it steps aside and the tutor can help.

*Two layers, both shown on screen.*
- Typing rhythm (a simple heuristic, adjustable pause length; longer suits deep-focus work).
- A frozen timing policy from our open-source `aria-pace` research code, run over first tries the student or tutor marks.

*Privacy.* Runs entirely in the browser. No accounts, no names, no emails, no analytics, no network requests (an automated test enforces this). Nothing to sign for students; nothing for your staff to manage.

*For shared computers.* **Lab mode**: a 4-digit PIN locks the guardrail on so it cannot be switched off casually. It is a deterrent, not tamper-proof security; for managed fleets pair it with Chrome's force-install policy.

*What we measured.* Replay of held-out validation students in ASSISTments 2009-10 logs: 43.9% fewer hints than speaking on every wrong first try, 3.4% of struggling sequences never helped. This is offline replay of old logs; **we make no claim that it improves learning**. A study is not yet running.

*What we offer.* Free setup on your lab computers (about 10 minutes, no login), a walkthrough for your tutors, and fixes if a site changes. In return: tell us what works and what annoys students.

*Limits, honestly.* The guardrail is a request to the AI, which may ignore it. Site support depends on each site's page layout and can break when they change it. DeltaMath is a pacing readout only (it has no tutor chat to guard).

Contact: [NAME, EMAIL] · Try it without installing: [arialearning.org] · Code: [GitHub link]
