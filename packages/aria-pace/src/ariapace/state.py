"""Per-session state: verified right/wrong answers, plus optional timing covariates that never affect the decision."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from .config import DEFAULT_PROFILE, PROFILE_ORDER


@dataclass
class SessionState:
    profile: str = DEFAULT_PROFILE
    observations: List[int] = field(default_factory=list)        # 1 = verified right, 0 = verified wrong
    pause_ms: List[Optional[int]] = field(default_factory=list)  # observational covariate only; the policy ignores it

    def __post_init__(self) -> None:
        if self.profile not in PROFILE_ORDER:
            raise ValueError(f"profile must be one of {PROFILE_ORDER}, got {self.profile!r}")

    def observe(self, correct: bool, pause_ms: Optional[int] = None) -> "SessionState":
        """Record one verified answer. Returns self so calls can chain."""
        self.observations.append(1 if correct else 0)
        self.pause_ms.append(pause_ms)
        return self

    def reset(self) -> None:
        self.observations.clear()
        self.pause_ms.clear()
