# aria-pace

A zero-dependency Python gate for **when a math tutor should speak and when it should wait**. It wraps the frozen ARIA-Pace rule: a Bayesian knowledge-tracing risk score, Platt-calibrated, compared with a per-profile threshold. The parameters were fit on ASSISTments logs and frozen before testing.

> **Scope.** ARIA-Pace is evaluated by offline log replay. It does not measure learning, and no classroom or efficacy claim is made. "Productive struggle" (`risk < tau`) and "high-risk stall" (`risk >= tau`) are interface framing for the two sides of the threshold, not a validated classifier of student states.

## Install

```bash
pip install aria-pace
```

## Quickstart: 3 lines

```python
from ariapace import SessionState, should_intervene

state = SessionState(profile="balanced")          # "quiet" | "balanced" | "supportive"
state.observe(correct=False, pause_ms=4200)       # a verified wrong step (pause_ms is logged, never used)
if should_intervene(state).speak:
    ...                                           # send the hint
```

`should_intervene` returns a `Decision` with `speak`, `reason`, `risk`, `tau`, `n_obs`, `in_window`, `verified_wrong` and `framing`.

**The rule.** Only verified answers update the state. On attempts 3 to 9 a verified wrong step earns a hint only if calibrated risk is at least tau. Outside that window (attempts 1 to 2 and 10 onward), and for a right step, the old rule applies: speak on every verified wrong step, never on a right one. `immediate_baseline(state)` is that old rule everywhere, for use as a control condition.

You supply the verdict (right or wrong). The package does not check math.

## Wrap an LLM tutor

Adapters never import a vendor SDK; pass the client you already have. You choose the model.

```python
from ariapace.adapters import paced_openai, paced_anthropic, PacedTutor

# OpenAI
tutor = paced_openai(client, model="<your-model>", messages=build_hint_prompt, profile="quiet")
# Anthropic
tutor = paced_anthropic(client, model="<your-model>", messages=build_hint_prompt)
# Anything else: give it a function that returns a hint string
tutor = PacedTutor(lambda: my_llm_hint(), profile="balanced")

result = tutor.step(correct=False, pause_ms=3100)
if result.hint:
    show(result.hint)                              # the LLM is called only when the gate speaks
```

## Profiles

| profile | tau (calibrated risk) | intent |
|---|---|---|
| quiet | 0.57 | interrupts least |
| balanced | 0.19 | default |
| supportive | 0.09 | helps earliest |

Profiles are cost weights (how much an unnecessary interruption costs relative to delayed help), not learner types. Values are read from `src/ariapace/frozen/pace_v1.json`, whose sha256 is checked on load.

## Provenance and parity

`scripts/export_frozen.py` exports the numbers from the research repo's sha256-pinned frozen files. Tests check the port against the repo's demo tracker on every right/wrong sequence of length 1 to 8, and `scripts/export_golden.py` writes golden vectors that the TypeScript port on the website must reproduce.

## Develop

```bash
pip install -e ".[dev]" && pytest && mypy
```

## Limits

Fit on 2009 ASSISTments skill-builder logs, pooled BKT parameters (no per-skill fit), opportunities rather than wall-clock time, and tested only by replay. Pause or keystroke data is not used by the policy.
