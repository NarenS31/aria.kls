# Outreach kit

Copy-paste drafts. **Nothing here has been sent.** Fill every `[BRACKET]` before use.

## Verified facts you may use (and where each comes from)

| claim | exact wording to use | source |
|---|---|---|
| Interruptions | "43.9% fewer hints than speaking on every wrong first try" | `benchmark/expected.json` > `shipped_policy_validation_replay.quiet`; `python benchmark/evaluate.py --reproduce` |
| Missed help | "3.4% of struggling sequences never got help" | same |
| Where it was measured | "replay of held-out validation students in ASSISTments 2009-10 logs, quiet profile, pooled parameters" | `benchmark/README.md` |
| Research pipeline | "49.8% fewer on validation and 52.0% on a one-time locked test split, with 4.8% and 3.7% missed help (per-skill parameters)" | `benchmark/expected.json` |
| On-device | "the extension makes no network requests; a test fails the build if any source file could" | `packages/aria-extension/tests/privacy.test.ts` |
| No PII | "no accounts, no names, no emails; settings and your marks stay in the browser" | extension README |
| Tests | 21 SDK tests, 35 extension tests, 38 voice-plugin tests, 9 benchmark tests | each package |

## Do not say

- That ARIA improves learning, grades, test scores, or helps any clinical group (ADHD, dyslexia, etc.). Offline replay cannot show it, and `research/ADHD_POSITION.md` says no clinical claim.
- "Validated" or "proven". Layer A in the extension is a heuristic; Layer B uses self-reported marks while the policy was fit on verified answers.
- That anything is on PyPI, in the Chrome Web Store, or merged upstream until it is. At the time of writing none of them is.
- Names of contacts, funders, or partners you have not confirmed.

## Before sending anything

- [ ] The site with the sandbox is deployed at the URL you link (the feature branches are not pushed or merged yet).
- [ ] `aria-pace` is published (tag `aria-pace-v0.1.0` and PyPI trusted publisher set up), or the text says "install from source".
- [ ] The extension is either in the Web Store or the text says "load unpacked".
- [ ] A named adult sponsor or advisor is in place if you contact schools or disability offices; `/study` stays closed until ethics review.
- [ ] You checked the destination's own rules (grant form fields, subreddit self-promotion rules, Show HN guidelines).
