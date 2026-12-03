"""The comparison point: a plain VAD barge-in that ends the turn after a fixed silence (1.2 s by default), whatever was said."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class VadBaseline:
    silence_ms: int = 1200

    def required_silence_ms(self, text: str) -> int:
        return self.silence_ms

    def decide_end(self, text: str, silence_ms: float) -> bool:
        return silence_ms >= self.silence_ms
