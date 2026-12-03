# Upstream submission guide

Drafts for proposing this upstream. **Nothing has been submitted.** Open an issue first and ask maintainers whether they want a community turn-detector or strategy in their repo or only a link in docs.

## LiveKit Agents (`livekit/agents`, or the `livekit-examples` / docs listing)

1. Read their CONTRIBUTING and check how community plugins are listed; most are separate packages.
2. Issue title: "Community turn detector for voice math tutoring (cue + knowledge-tracing gate)".
3. Body: what it does (table in README), that it implements `predict_end_of_turn` / `unlikely_threshold` / `supports_language`, **that it relies on the underscore-private `_TurnDetector` protocol** and asks whether a public one is planned, and the honest limits (English, regex cues, scripted-transcript evidence only).
4. PR (if invited): `examples/voice_agents/math_tutor_aria_pace.py` from `examples/livekit_math_tutor.py`, a docs link, no vendored policy (depend on `aria-pace` from PyPI).
5. Checklist: tests pass against the current livekit-agents release (`tests/test_livekit_adapter.py`), `ruff`/format per their config, example runs with their sample providers, license headers as required, no claims about learning outcomes.

## Pipecat (`pipecat-ai/pipecat`)

1. Check whether they accept third-party turn strategies in `pipecat/turns/user_stop/` or prefer a community-integrations page.
2. Issue: "User-turn stop strategy that varies the post-VAD wait by transcript cue".
3. Disclose that it subclasses `SpeechTimeoutUserTurnStopStrategy` and touches `_text`, `_user_speech_timeout` and `_restart_user_speech_timer`; offer to rework as a proper hook if they prefer.
4. Add an example under `examples/` (adapt `tests/test_pipecat_adapter.py` setup into a pipeline) and a CHANGELOG entry in their format.

## Before either

- Publish `aria-pace` and `livekit-aria-pace` to PyPI first so examples can `pip install` them.
- Record a short real-audio demo; the repository tests use scripted text only.
- Keep the project's no-efficacy-claims language in every description.
