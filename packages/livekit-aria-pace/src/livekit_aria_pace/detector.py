"""AriaTurnDetector: how much silence to wait before the tutor may speak, given what the student just said and where they are in the session.

Layer 1 (cues): the tail of the partial transcript says whether the student is mid-calculation, hesitating, asking for help, or giving a final answer.
Layer 2 (frozen policy): ``ariapace.SessionState`` over verified first-try answers (supplied by your tutor logic). If the frozen quiet gate says the student
is in a high-risk stall, patience is cut so scaffolding arrives sooner; otherwise (productive struggle, or no data yet) patience is full.

Framework-agnostic and CPU-only: a few regexes and a cached risk value, microseconds per call. The silence values are heuristics, not validated on real speech.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ariapace import HIGH_RISK_STALL, SessionState, should_intervene

from .cues import FINAL, HELP, HESITATION, MID_CALC, NEUTRAL, classify

BASELINE_SILENCE_MS = 1200      # the "standard VAD barge-in" this is compared with


@dataclass(frozen=True)
class TurnConfig:
    profile: str = "quiet"
    help_ms: int = 500                  # explicit help request: answer quickly
    final_ms: int = 900                 # clear final answer or question
    neutral_ms: int = BASELINE_SILENCE_MS
    hesitation_ms: int = 5000           # "um", "let me think"
    mid_calc_ms: int = 8000             # "so x equals...", "seven times"
    stall_factor: float = 0.5           # patience multiplier while the frozen gate says high-risk stall
    max_hold_ms: int = 15000            # never wait longer than this, whatever the cue


@dataclass(frozen=True)
class TurnDecision:
    end_of_turn: bool           # may the tutor speak now?
    required_silence_ms: int    # silence needed before it may
    remaining_ms: int           # more silence still needed (0 when end_of_turn)
    cue: str
    framing: Optional[str]      # productive_struggle / high_risk_stall / None (no answers observed yet)
    p_end_of_turn: float        # for engines that want a probability (LiveKit)
    reason: str


class AriaTurnDetector:
    def __init__(self, config: TurnConfig = TurnConfig(), state: Optional[SessionState] = None) -> None:
        self.config = config
        self.state = state or SessionState(profile=config.profile)
        self._stalled = False

    # ---- session state (your tutor logic calls this after it has verified an answer)
    def observe_answer(self, correct: bool, pause_ms: Optional[int] = None) -> None:
        self.state.observe(correct, pause_ms)
        d = should_intervene(self.state)
        self._stalled = d.framing == HIGH_RISK_STALL

    def reset(self) -> None:
        self.state.reset()
        self._stalled = False

    @property
    def stalled(self) -> bool:
        return self._stalled

    # ---- the decision
    def required_silence_ms(self, text: str) -> "tuple[int, str]":
        c = self.config
        cue = classify(text)
        base = {HELP: c.help_ms, FINAL: c.final_ms, NEUTRAL: c.neutral_ms, HESITATION: c.hesitation_ms, MID_CALC: c.mid_calc_ms}[cue]
        if cue in (HESITATION, MID_CALC) and self._stalled:
            base = int(base * c.stall_factor)
        return min(base, c.max_hold_ms), cue

    def decide(self, text: str, silence_ms: float) -> TurnDecision:
        need, cue = self.required_silence_ms(text)
        done = silence_ms >= need
        framing = None if not self.state.observations else (HIGH_RISK_STALL if self._stalled else "productive_struggle")
        reason = f"{cue}: need {need} ms of silence" + (" (stall: patience halved)" if self._stalled and cue in (HESITATION, MID_CALC) else "")
        return TurnDecision(done, need, 0 if done else int(need - silence_ms), cue, framing, self.end_of_turn_probability(text), reason)

    def end_of_turn_probability(self, text: str) -> float:
        """High when the tutor may speak soon; low when the student is probably still working. Used by engines that threshold a probability."""
        cue = classify(text)
        if cue == HELP:
            return 0.99
        if cue == FINAL:
            return 0.9
        if cue in (HESITATION, MID_CALC):
            return 0.6 if self._stalled else 0.1
        return 0.7
