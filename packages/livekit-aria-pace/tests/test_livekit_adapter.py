import asyncio
import inspect

import pytest

from livekit_aria_pace.livekit import AriaTurnDetection, last_user_text

lk = pytest.importorskip("livekit.agents")


def ctx(*msgs: "tuple[str, str]"):  # type: ignore[no-untyped-def]
    c = lk.llm.ChatContext.empty()
    for role, text in msgs:
        c.add_message(role=role, content=text)  # type: ignore[arg-type]
    return c


def test_reads_the_last_user_message_from_a_real_chat_context() -> None:
    assert last_user_text(ctx(("user", "hi"), ("assistant", "hello"), ("user", "so x equals"))) == "so x equals"


def test_probability_and_threshold_drive_livekits_hold_rule() -> None:
    a = AriaTurnDetection()
    thr = asyncio.run(a.unlikely_threshold(None))
    assert asyncio.run(a.predict_end_of_turn(ctx(("user", "so x equals")))) < thr           # holds: waits out max endpointing delay
    assert asyncio.run(a.predict_end_of_turn(ctx(("user", "I'm stuck")))) >= thr            # replies at the minimum delay


def test_matches_the_installed_turn_detector_protocol() -> None:
    from livekit.agents.voice.turn import _TurnDetector  # type: ignore[attr-defined]
    for name in ("unlikely_threshold", "supports_language", "predict_end_of_turn", "model", "provider"):
        assert hasattr(AriaTurnDetection(), name)
    want = inspect.signature(_TurnDetector.predict_end_of_turn)
    got = inspect.signature(AriaTurnDetection.predict_end_of_turn)
    assert list(want.parameters) == list(got.parameters)


async def test_agent_session_accepts_it() -> None:
    from livekit.agents import AgentSession
    s = AgentSession(turn_detection=AriaTurnDetection())
    assert s is not None
