"""``should_intervene``: the frozen ARIA-Pace gate, plus the immediate-intervention baseline it is compared against.

Inside attempts k_min..k_max (3..9) a verified wrong step earns a hint only if calibrated risk >= tau for the chosen profile.
Outside that window, and for the baseline everywhere, every verified wrong step earns a hint (the "old rule").

"productive_struggle" / "high_risk_stall" are framing for ``risk < tau`` / ``risk >= tau``. They are not a validated classifier.
Nothing here measures learning.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .bkt import calibrate, raw_risk
from .config import PaceConfig, load_config
from .state import SessionState

PRODUCTIVE_STRUGGLE = "productive_struggle"
HIGH_RISK_STALL = "high_risk_stall"


@dataclass(frozen=True)
class Decision:
    speak: bool                     # should the tutor speak now
    reason: str                     # short identifier: wrong_risk_ge_tau, wrong_risk_lt_tau, wrong_before_window, wrong_after_window, right_step, no_observation
    profile: str
    tau: float
    risk: Optional[float]           # calibrated risk after the latest observation (None before any)
    n_obs: int
    in_window: bool                 # k_min <= n_obs <= k_max: the gate applies
    verified_wrong: bool            # latest observation was wrong
    framing: Optional[str]          # PRODUCTIVE_STRUGGLE / HIGH_RISK_STALL; None before any observation


def risk_of(state: SessionState, cfg: Optional[PaceConfig] = None) -> Optional[float]:
    cfg = cfg or load_config()
    if not state.observations:
        return None
    return calibrate(raw_risk(state.observations, cfg.params, cfg.horizon, cfg.mastery_run), cfg.platt)


def should_intervene(state: SessionState, cfg: Optional[PaceConfig] = None) -> Decision:
    """Decide whether to speak after the latest observation in ``state``."""
    cfg = cfg or load_config()
    tau = cfg.taus[state.profile]
    risk = risk_of(state, cfg)
    n = len(state.observations)
    if risk is None:
        return Decision(False, "no_observation", state.profile, tau, None, 0, False, False, None)
    wrong = state.observations[-1] == 0
    inside = cfg.k_min <= n <= cfg.k_max
    speak = wrong and (risk >= tau if inside else True)
    if wrong:
        reason = ("wrong_risk_ge_tau" if speak else "wrong_risk_lt_tau") if inside else (
            "wrong_before_window" if n < cfg.k_min else "wrong_after_window")
    else:
        reason = "right_step"
    framing = HIGH_RISK_STALL if risk >= tau else PRODUCTIVE_STRUGGLE
    return Decision(speak, reason, state.profile, tau, risk, n, inside, wrong, framing)


def immediate_baseline(state: SessionState, cfg: Optional[PaceConfig] = None) -> Decision:
    """Control condition: speak on every verified wrong step. Risk is still computed for logging."""
    cfg = cfg or load_config()
    tau = cfg.taus[state.profile]
    risk = risk_of(state, cfg)
    n = len(state.observations)
    if risk is None:
        return Decision(False, "no_observation", state.profile, tau, None, 0, False, False, None)
    wrong = state.observations[-1] == 0
    return Decision(wrong, "immediate_wrong_step" if wrong else "right_step", state.profile, tau, risk, n, False, wrong,
                    HIGH_RISK_STALL if risk >= tau else PRODUCTIVE_STRUGGLE)
