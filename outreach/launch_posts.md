# Launch posts

Check each venue's current rules before posting. Post as yourself, say you built it, answer comments honestly, and do not ask friends to upvote. Replace brackets; swap "load unpacked" for the store link once it exists.

## Show HN

**Title:** Show HN: ARIA Pace, an open-source policy for when an AI math tutor should stay quiet

**Text:**
I'm [NAME], one of the students behind this. AI tutors tend to answer immediately, which takes away the part of math where you do the thinking. ARIA Pace is a small frozen policy (Bayesian knowledge tracing plus a risk threshold) that decides whether a tutor should speak after a wrong first try, and some things built on it.

Try it without installing: [arialearning.org] replays three scripted sessions with a speak-on-every-wrong-step baseline beside the gate, shows risk against the threshold, and has a one-click API key (no login) for the stateless `/api/pace` endpoint.

What exists: a zero-dependency Python package (`aria-pace`) [on PyPI / install from source], a Chrome extension for ChatGPT, Claude and Khan Academy that appends a "don't reveal the next step yet" line while you're still working (no network requests, enforced by a test; PIN-lock for shared computers), and LiveKit/Pipecat turn-taking adapters for voice tutors.

Numbers, with the caveats: replaying held-out validation students from ASSISTments 2009-10 logs, the quiet profile with pooled parameters gave 43.9% fewer hints than speaking on every wrong first try, and 3.4% of struggling sequences never got help. `python benchmark/evaluate.py --reproduce` regenerates it. That is old-log replay, not a learning result, and I'm not claiming one. The extension's typing-cadence layer is a heuristic; the guardrail is a prompt the model can ignore; site selectors break when sites change. Feedback on the policy and on what I'm getting wrong is what I'm after. Repo: [link]

## Product Hunt

**Name:** ARIA Pace
**Tagline (60 chars):** Make AI math tutors wait while you think
**Description:** A free, open-source Chrome extension for ChatGPT, Claude and Khan Academy that asks the tutor to acknowledge your attempt and ask one question instead of revealing the next step, until you stall or ask for help. Runs entirely in your browser: no account, no network requests. Includes a PIN-lock mode for shared computers, a Python SDK and a voice-tutor plugin.
**First comment:** I'm [NAME]. We replayed old ASSISTments logs and the policy behind this gave 43.9% fewer hints than speaking after every wrong first try, with 3.4% of struggling sequences never helped. That is replay, not proof it helps learning, and the typing layer is a heuristic. Try the no-install sandbox at [arialearning.org]. Tell us what annoys you.
**Topics:** Education, Chrome Extensions, Open Source, Artificial Intelligence

## r/ADHD_Programmers

Read the sub's self-promotion rules first; if tool posts are not allowed, ask a mod or post as a discussion.

**Title:** I made a Chrome extension that stops AI tutors from jumping in while I'm mid-thought (free, runs locally)

I kept losing my train of thought when ChatGPT or Claude answered the second I paused on a math problem. This extension watches only the *rhythm* of typing in the message box (not what you type) and, while you're still going, adds one line asking the AI to acknowledge your attempt and ask a single check-in question instead of giving the next step. If you stall or hammer backspace it steps aside. You set how long a pause counts as a stall, so a long one for deep-focus work is fine.

No account, no analytics, no network requests (a test fails the build otherwise), source is open: [link]. It's a research prototype and not a treatment or a claim about ADHD or learning; the cadence layer is a heuristic and the AI can ignore the line. I'd like to know what pause length actually feels right to you and where it gets in your way. I built it, and I'm a [STUDENT/DEV]; I'm not a clinician.

## r/learnmath

Check that the sub allows posting your own tools; lead with the question, not the product.

**Title:** Do you want your AI tutor to wait while you work out the next step? I built something to test that

When I use ChatGPT or Khan Academy's tutor, it often gives the next step before I've finished thinking. I built a free browser extension that, while you're still working, asks the tutor to acknowledge your attempt and ask one question instead, and steps aside if you stall or say you're stuck. There's a no-install demo that replays three sessions with a tutor that answers every wrong try beside one that waits: [arialearning.org]. Old-log replay says the waiting policy gives 43.9% fewer hints with 3.4% of struggling cases never helped, but that does **not** show it helps you learn, and I'd like honest opinions: when does waiting help you and when is it just annoying? Extension and code are free and open source, nothing leaves your browser: [link]. I built it.
