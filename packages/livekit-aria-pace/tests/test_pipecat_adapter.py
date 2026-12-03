import asyncio
from typing import Any

import pytest

pytest.importorskip("pipecat")
from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy  # noqa: E402

from livekit_aria_pace.pipecat import AriaUserTurnStopStrategy  # noqa: E402


def timeout_for(text: str, observed: "list[bool]") -> float:
    s = AriaUserTurnStopStrategy()
    for ok in observed:
        s.observe_answer(ok)
    s._text = text
    seen: "list[float]" = []

    async def fake(self: Any) -> None:
        seen.append(self._user_speech_timeout)

    orig = SpeechTimeoutUserTurnStopStrategy._restart_user_speech_timer
    SpeechTimeoutUserTurnStopStrategy._restart_user_speech_timer = fake  # type: ignore[method-assign]
    try:
        asyncio.run(s._restart_user_speech_timer())
    finally:
        SpeechTimeoutUserTurnStopStrategy._restart_user_speech_timer = orig  # type: ignore[method-assign]
    return seen[0]


def test_wait_depends_on_the_transcript_and_the_stall_state() -> None:
    assert timeout_for("I'm stuck", []) == pytest.approx(0.3)          # 500 ms total minus the 200 ms VAD stop
    assert timeout_for("so x equals", []) == pytest.approx(7.8)
    assert timeout_for("so x equals", [False, False, False]) == pytest.approx(3.8)   # stall halves patience


def test_parent_still_has_the_members_we_rely_on() -> None:
    s = SpeechTimeoutUserTurnStopStrategy()
    assert hasattr(s, "_text") and hasattr(s, "_user_speech_timeout") and hasattr(SpeechTimeoutUserTurnStopStrategy, "_restart_user_speech_timer")
