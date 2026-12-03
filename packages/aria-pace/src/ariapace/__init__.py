"""ariapace: a frozen BKT risk gate for tutor intervention timing.

    from ariapace import SessionState, should_intervene
    state = SessionState(profile="balanced")
    state.observe(correct=False)
    if should_intervene(state).speak: ...      # send a hint

Research software evaluated by log replay. It makes no claim about learning or classroom efficacy.
"""
from .config import DEFAULT_PROFILE, PROFILE_ORDER, PaceConfig, load_config
from .policy import HIGH_RISK_STALL, PRODUCTIVE_STRUGGLE, Decision, immediate_baseline, risk_of, should_intervene
from .state import SessionState

__all__ = ["SessionState", "Decision", "should_intervene", "immediate_baseline", "risk_of", "PaceConfig", "load_config",
           "PROFILE_ORDER", "DEFAULT_PROFILE", "PRODUCTIVE_STRUGGLE", "HIGH_RISK_STALL"]
__version__ = "0.1.0"
