# Tutor pacing audit: simulated multi-step replay

Two tutors answered the same 300 simulated students (10 problems each, drawn from 20 problems of the 30-problem bank). The **baseline** speaks after every verified wrong attempt. The **treatment** is the frozen ARIA-Pace `quiet` gate: from the third problem on it speaks only when calibrated risk reaches tau.

**Result.** The gate triggered 2,399 hints against 2,852 (15.9% fewer) and an estimated 101,489 fewer tutor tokens (15.9%). Of 122 wheel-spinning sequences (not mastered within 10 problems), the gate never spoke in 1 (0.8%). Counted the way the validation replay counts (one intervention per sequence: did the tutor speak at any wrong first try on problems 3 to 9?), the gate interrupted 194 of 300 students against 238 (18.5% fewer). The offline replay of held-out validation students in ASSISTments 2009-10 logs gave 43.9% fewer and 3.4% missed help with the same pooled `quiet` policy.

| simulated archetype | students | baseline hints | ARIA-Pace hints | fewer hints | missed help |
|---|---|---|---|---|---|
| steady | 75 | 310 | 227 | 26.8% | 0.0% (0/4) |
| occasional slips | 75 | 567 | 414 | 27.0% | 0.0% (0/20) |
| struggling | 75 | 785 | 689 | 12.2% | 0.0% (0/35) |
| wheel spinning | 75 | 1190 | 1069 | 10.2% | 1.6% (1/63) |

**How to read this.** The numbers are lower than the validation reference because this audit counts every hint after every wrong attempt, including retries on a problem and the first two problems where the frozen policy keeps the old rule, while the replay counts one intervention per sequence; and because the simulated mix is a design choice (75 students of each of four archetypes, with half struggling or wheel-spinning), not a population estimate. The reduction is largest for students who slip occasionally and smallest for those who are stuck, which is what a pacing gate should do. The students come from BKT-style generators, the same family as the policy, so this is a consistency check on interruption volume, not independent evidence.

**Assumptions and limits.** Students are simulated with seed 20261203. Retries succeed with probability 0.4 whether or not a hint was shown, so hints are not modelled as helping; this counts interruptions, not learning. Token counts are estimates (characters/4 + 120 system + 80 reply per hint (estimate, not measured)). The authored wrong and correct answers were checked with SymPy. **Simulated multi-step replay; no classroom efficacy claims.**

Reproduce: `python benchmark/tutor_audit.py` (deterministic, no API keys).
