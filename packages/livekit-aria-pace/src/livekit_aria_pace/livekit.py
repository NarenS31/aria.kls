"""LiveKit Agents adapter.

``AgentSession(turn_detection=AriaTurnDetection(...))``. LiveKit calls ``predict_end_of_turn`` with the chat context when the user pauses; a probability below
``unlikely_threshold`` makes the session wait out its maximum endpointing delay instead of replying at the minimum. Tune both delays on the session
(see examples/livekit_math_tutor.py and ``recommended_endpointing``).

This targets livekit-agents 1.9.x, where the turn-detector protocol is still underscore-private (``_TurnDetector``); it may change. It needs no LiveKit import
at module load, so the package imports without LiveKit installed.
"""
from __future__ import annotations

from typing import Any, Optional, Tuple

from .detector import AriaTurnDetector, TurnConfig

UNLIKELY_THRESHOLD = 0.5


def last_user_text(chat_ctx: Any) -> str:
    """Text of the most recent user message in a LiveKit ChatContext (or anything with ``.items`` of message-like objects)."""
    for item in reversed(list(getattr(chat_ctx, "items", []))):
        if getattr(item, "type", "message") == "message" and getattr(item, "role", None) == "user":
            text = getattr(item, "text_content", None)
            if text is None:
                content = getattr(item, "content", "")
                text = content if isinstance(content, str) else " ".join(c for c in content if isinstance(c, str))
            return str(text)
    return ""


class AriaTurnDetection:
    """Implements LiveKit's turn-detector protocol with the ARIA cue + frozen-policy logic."""

    model = "aria-pace"
    provider = "aria-pace"

    def __init__(self, config: TurnConfig = TurnConfig(), detector: Optional[AriaTurnDetector] = None) -> None:
        self.detector = detector or AriaTurnDetector(config)

    async def unlikely_threshold(self, language: Any = None) -> float:
        return UNLIKELY_THRESHOLD

    async def supports_language(self, language: Any = None) -> bool:
        return language is None or str(language).lower().startswith("en")

    async def predict_end_of_turn(self, chat_ctx: Any, *, timeout: Optional[float] = None) -> float:
        return self.detector.end_of_turn_probability(last_user_text(chat_ctx))

    def observe_answer(self, correct: bool, pause_ms: Optional[int] = None) -> None:
        self.detector.observe_answer(correct, pause_ms)

    def recommended_endpointing(self) -> Tuple[float, float]:
        """(min_delay_s, max_delay_s) for AgentSession: reply fast when the cue says finished, wait out thinking when it does not."""
        c = self.detector.config
        return c.help_ms / 1000, c.mid_calc_ms / 1000
