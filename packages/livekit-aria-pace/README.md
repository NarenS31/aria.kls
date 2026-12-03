# livekit-aria-pace

Turn-taking for **voice math tutors**: stop the tutor barging in while a student is doing mental math, and answer quickly when they ask for help. Works with **LiveKit Agents** and **Pipecat**. Built on the frozen [`aria-pace`](../aria-pace) policy. CPU-only, microseconds per decision, one dependency (`aria-pace`, itself dependency-free).

> Research prototype. The cue lists and silence values are heuristics, not validated on real student speech. Nothing here measures learning or classroom effectiveness.

## How it decides

`AriaTurnDetector.decide(partial_transcript, silence_ms)` returns how much silence is needed before the tutor may speak:

| cue at the end of the transcript | example | silence required |
|---|---|---|
| explicit help request | "I'm stuck", "what's the next step" | 500 ms |
| clear final answer or question | "so x equals four", "is that right?" | 900 ms |
| neutral | "forty times six is two forty" | 1200 ms (same as a standard VAD barge-in) |
| hesitation | "um", "let me think" | 5000 ms |
| mid-calculation | "so x equals...", "seven times" | 8000 ms |

Patience for the last two is **halved while the frozen quiet gate says high-risk stall** (`SessionState` over first-try answers you report with `observe_answer`). Never more than 15 s. Negated requests ("I don't need a hint") are not help requests.

## LiveKit Agents (1.9.x)

```python
from livekit_aria_pace.livekit import AriaTurnDetection

aria = AriaTurnDetection()
lo, hi = aria.recommended_endpointing()
session = AgentSession(..., turn_detection=aria, min_endpointing_delay=lo, max_endpointing_delay=hi)
# after your tutor has verified an answer:
aria.observe_answer(correct=False)
```

LiveKit waits out its maximum endpointing delay when the detector's probability is below `unlikely_threshold` (0.5), and replies at the minimum otherwise. See `examples/livekit_math_tutor.py`.

## Pipecat (1.17.x)

```python
from livekit_aria_pace.pipecat import AriaUserTurnStopStrategy

strategy = AriaUserTurnStopStrategy()           # use it as the user-turn stop strategy
strategy.observe_answer(correct=True)
```

## Measured on 10 scripted multi-turn transcripts (`tests/`)

Against a plain 1.2 s VAD barge-in: `pytest -s tests/test_transcripts.py` prints the counts (premature barge-ins, help latency, final-answer latency). The transcripts are invented illustrations, so these are a regression check on the logic, not evidence about real students. `tests/test_latency.py` asserts p99 under 15 ms per decision.

## Limits

English only; regex cues; the held-back tutor can leave a student who has truly stopped waiting up to 8 s unless the stall state or a help cue shortens it; both adapters rely on version-specific internals (LiveKit's underscore-private `_TurnDetector` protocol, three private members of Pipecat's `SpeechTimeoutUserTurnStopStrategy`).

## Develop

```bash
pip install -e ../aria-pace -e ".[dev,livekit,pipecat]" && pytest && mypy
```
