# ARIA educator audit: 1-page evaluation rubric

**Reviewer's task (about 30 minutes):** read `data/demo_problems.json` (30 algebra, trigonometry and calculus problems with authored hints) and try the sandbox at [arialearning.org]; then score the four dimensions below. Return this page.

**Context.** ARIA-Pace is a timing policy for AI math tutors: after a wrong first try it decides whether the tutor speaks now or waits. The `quiet` profile speaks only when a risk score reaches 0.57 (and always speaks on the first two problems). It has been evaluated only by offline replay of old ASSISTments logs (43.9% fewer hints than speaking on every wrong first try, 3.4% of struggling sequences never helped) and on simulated students. **No student has used it in a study, and we make no claim that it improves learning.** The tools collect no student names, accounts or other personal data. Your honest scores, including low ones, are what we need.

**Scoring: 1 = serious problems, 3 = acceptable with changes, 5 = strong. Mark N/A if you cannot judge.**

| Dimension | What to look at | 1 | 3 | 5 | Score (1-5) |
|---|---|---|---|---|---|
| **A. Problem clarity and scaffolding** | Are the 30 prompts unambiguous and correctly levelled (intro, core, advanced)? Do the authored hints go from a nudge toward the answer without giving it away? | Ambiguous prompts or hints that give the answer | Mostly clear; some hints too vague or too revealing | Clear prompts; each hint is a usable next-move nudge | |
| **B. Threshold appropriateness (`quiet`)** | In the sandbox sessions, is it reasonable for the tutor to wait where the quiet gate waits, and to speak where it speaks? Would you have stepped in sooner or later? | Waits when a student clearly needs help, or speaks over productive work | Defensible, but I would adjust it for some students | Matches how I would pace a student | |
| **C. Cognitive load and non-intrusiveness** | Is the wording of hints and the on-screen readout short and calm? Does holding back reduce interruptions without leaving a student stranded? | Adds clutter or leaves students stuck without a way to ask | Fine, with some friction | Light, predictable, easy to ask for help | |
| **D. Accessibility for diverse learners** | Reading level, notation (is it screen-reader friendly?), pause lengths (students who need longer thinking time), no timed pressure, adjustability. | Barriers I would not use with my students | Usable for many; specific gaps (list them) | Works for a wide range with the adjustments offered | |

**Comments** (what would you change first? which problems or hints are weakest?):
______________________________________________________________________________
______________________________________________________________________________
Problems you would remove or fix (ids): ______________________

**Sign-off.** I reviewed the materials above independently.

Reviewer name: ____________________  Credentials / role (tutor, special education specialist, teacher ...): ____________________
Years of experience: ______  Date: ____________  Signature: ____________________

Permissions (tick any):  [ ] You may show my scores in an anonymous summary.  [ ] You may name me and my role next to the scores.  [ ] You may quote this comment: "______________________________"

*How the scores will be used: when three signed audits are in, we will publish the scores and the reviewers' roles (with permission) on arialearning.org, with the reviewers' comments and our changes. Reviewers are not endorsing the product, and these scores are not evidence that it helps students learn.*
