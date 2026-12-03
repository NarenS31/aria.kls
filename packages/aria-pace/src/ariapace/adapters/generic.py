"""Generic wrapper for any tutor loop: bring a function that writes a hint; the gate decides whether it is called."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

from ..policy import Decision, immediate_baseline, should_intervene
from ..state import SessionState


@dataclass(frozen=True)
class StepResult:
    decision: Decision
    hint: Optional[str]         # None when the gate stayed quiet


class PacedTutor:
    """``PacedTutor(write_hint).step(correct=False)`` returns a hint only when the frozen gate says to speak.

    ``immediate=True`` swaps in the control rule (speak on every verified wrong step) so both conditions share one code path.
    """

    def __init__(self, write_hint: Callable[[], str], profile: str = "balanced", immediate: bool = False) -> None:
        self.write_hint = write_hint
        self.immediate = immediate
        self.state = SessionState(profile=profile)

    def step(self, correct: bool, pause_ms: Optional[int] = None) -> StepResult:
        self.state.observe(correct, pause_ms)
        decision = immediate_baseline(self.state) if self.immediate else should_intervene(self.state)
        return StepResult(decision, self.write_hint() if decision.speak else None)

    def reset(self) -> None:
        self.state.reset()
