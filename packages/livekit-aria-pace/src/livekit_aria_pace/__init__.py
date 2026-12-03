"""Turn-taking for voice math tutors, built on the frozen aria-pace policy. No claim about learning or classroom effectiveness."""
from .baseline import VadBaseline
from .cues import FINAL, HELP, HESITATION, MID_CALC, NEUTRAL, classify
from .detector import BASELINE_SILENCE_MS, AriaTurnDetector, TurnConfig, TurnDecision

__all__ = ["AriaTurnDetector", "TurnConfig", "TurnDecision", "VadBaseline", "classify", "HELP", "HESITATION", "MID_CALC", "FINAL", "NEUTRAL", "BASELINE_SILENCE_MS"]
__version__ = "0.1.0"
