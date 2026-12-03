"""Pipecat adapter: a user-turn stop strategy that picks the post-VAD wait from the partial transcript.

Subclasses pipecat's SpeechTimeoutUserTurnStopStrategy and overrides how long it waits after VAD reports silence. Pipecat's wait is on top of the VAD's own
``stop_secs``, so the extra wait is the detector's required silence minus ``stop_secs``.

Targets pipecat-ai 1.17.x and touches three private members of the parent (``_text``, ``_user_speech_timeout``, ``_restart_user_speech_timer``);
pin the version and rerun tests/test_pipecat_adapter.py when upgrading. Importing this module requires pipecat-ai.
"""
from __future__ import annotations

from typing import Any, Optional

from pipecat.turns.user_stop.speech_timeout_user_turn_stop_strategy import SpeechTimeoutUserTurnStopStrategy

from .detector import AriaTurnDetector, TurnConfig


class AriaUserTurnStopStrategy(SpeechTimeoutUserTurnStopStrategy):  # type: ignore[no-untyped-call]
    def __init__(self, config: TurnConfig = TurnConfig(), detector: Optional[AriaTurnDetector] = None, *, vad_stop_secs: float = 0.2, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.detector = detector or AriaTurnDetector(config)
        self._vad_stop_secs = vad_stop_secs

    def observe_answer(self, correct: bool, pause_ms: Optional[int] = None) -> None:
        self.detector.observe_answer(correct, pause_ms)

    async def _restart_user_speech_timer(self) -> None:
        need_ms, _ = self.detector.required_silence_ms(self._text)
        self._user_speech_timeout = max(0.0, need_ms / 1000 - self._vad_stop_secs)
        await super()._restart_user_speech_timer()  # type: ignore[no-untyped-call]
