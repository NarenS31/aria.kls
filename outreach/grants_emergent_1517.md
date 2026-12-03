# Grant application answers

Adapt to the live form's exact questions and word limits; these are answer blocks, not a form. Replace brackets. Do not add claims beyond the facts in `README.md`.

## Emergent Ventures: short answers

**What are you building, in two sentences?**
Open-source infrastructure for one question AI tutors get wrong: when to speak and when to wait. A frozen, dependency-free timing policy (`aria-pace`), a Chrome extension that applies it to ChatGPT, Claude and Khan Academy, and a turn-taking plugin so voice tutors stop interrupting mental math.

**Why does it matter?**
Tutors that answer instantly can take away the part of math where the student does the thinking. Nobody has a shared, testable standard for when a tutor should hold back, so every product guesses. We publish the policy, the numbers behind it, and a benchmark anyone can rerun.

**What exists today (all verifiable)?**
- `aria-pace` Python SDK: zero dependencies, 21 tests, golden-vector parity with a TypeScript port. [PyPI release: DONE / PENDING]
- Chrome extension (Manifest V3): on-device only, no network requests (enforced by a test), PIN-lockable lab mode, 35 tests. [Web Store: LIVE / PENDING]
- LiveKit Agents and Pipecat turn-taking adapters, tested against the current releases, 38 tests. [Upstream PR: NOT SUBMITTED]
- Public benchmark: `python benchmark/evaluate.py` verifies the frozen files and pinned numbers; `--reproduce` replays the validation split.
- Live sandbox where anyone can replay three sessions with a baseline tutor beside the gated one: [arialearning.org]

**What have you measured?**
On a replay of held-out validation students in ASSISTments 2009-10 logs (pooled parameters, quiet profile): 43.9% fewer hints than speaking on every wrong first try, with 3.4% of struggling sequences never helped. The research pipeline reached 52.0% fewer with 3.7% missed on a single locked test evaluation. This is replay of old logs. **We do not claim it improves learning**; that is what the study is for.

**What will you do with the money?** [AMOUNT, ITEMS: e.g. ethics review and an adult-participant validation study, a Chrome Web Store release, real-audio testing of the voice plugin, hosting]

**What are you missing?** An adult sponsor for ethics review, real-student data, and tutoring-center partners.

**About you:** [Your own words: what you built, when, what you have shipped. Do not copy this paragraph from anywhere else.]

## 1517 Fund, Medici Project: short answers

**Project in one line:** Open-source tools that make AI math tutors wait while students think: an SDK, a browser extension and a voice turn-taking plugin.

**What did you make that shows you can build?** Link the repo, the sandbox, and the benchmark command. Lead with the thing a reviewer can run in ten seconds: the homepage sandbox.

**What is the hardest problem you solved?** Making the timing policy identical in Python and TypeScript: a golden-vector test checks 750 sequences across three profiles (2,250 decisions) between the two implementations to 1e-9.

**What was a result that surprised you?** With pooled parameters (no per-skill fit) only the quiet profile differs from "always help" (43.9% fewer hints); balanced gave 6.9% and supportive 0%. We found it before launching a study that would have compared two near-identical arms, and changed the plan.

**What is the next 6 months?** Ship to the Web Store and PyPI, run the adult validation study once ethics review is in place, pilot with [N] tutoring centers, submit the voice plugin upstream if maintainers want it.

**What would you do without funding?** [HONEST ANSWER]
