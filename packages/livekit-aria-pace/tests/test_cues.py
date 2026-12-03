import pytest

from livekit_aria_pace import FINAL, HELP, HESITATION, MID_CALC, NEUTRAL, classify


@pytest.mark.parametrize("text,cue", [
    ("so x equals", MID_CALC), ("seven times", MID_CALC), ("two x equals...", MID_CALC), ("three sixths plus", MID_CALC),
    ("um", HESITATION), ("okay so forty seven times six um", HESITATION), ("let me think", HESITATION), ("hmm", HESITATION),
    ("I'm stuck", HELP), ("what's the next step", HELP), ("um I don't know how to start", HELP), ("can you explain that", HELP),
    ("so x equals four", FINAL), ("the answer is twelve", FINAL), ("is two eighty two right", FINAL), ("is it seven?", FINAL),
    ("forty times six is two forty", NEUTRAL), ("", NEUTRAL),
])
def test_cue(text: str, cue: str) -> None:
    assert classify(text) == cue


def test_negated_help_is_not_help() -> None:
    assert classify("I don't need a hint") != HELP
    assert classify("no hints please let me try") != HELP
    assert classify("I don't know what that means but let me try seven times") == MID_CALC
