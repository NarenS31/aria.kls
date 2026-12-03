from livekit_aria_pace import AriaTurnDetector, TurnConfig


def test_help_is_answered_faster_than_the_vad_baseline() -> None:
    d = AriaTurnDetector()
    assert d.decide("I'm stuck", 500).end_of_turn
    assert not d.decide("I'm stuck", 300).end_of_turn


def test_mid_calculation_holds_through_a_long_pause() -> None:
    d = AriaTurnDetector()
    x = d.decide("so x equals", 4000)
    assert not x.end_of_turn and x.remaining_ms == 4000 and x.cue == "mid_calculation"
    assert d.decide("so x equals", 8000).end_of_turn


def test_high_risk_stall_halves_patience() -> None:
    d = AriaTurnDetector()
    for ok in (False, False, False):
        d.observe_answer(ok)
    assert d.stalled
    assert d.required_silence_ms("um")[0] == 2500
    assert d.decide("um", 2500).framing == "high_risk_stall"
    d.reset()
    assert d.required_silence_ms("um")[0] == 5000 and not d.stalled


def test_productive_struggle_after_a_single_slip_keeps_full_patience() -> None:
    d = AriaTurnDetector()
    for ok in (True, True, False, True):
        d.observe_answer(ok)
    assert not d.stalled and d.required_silence_ms("um")[0] == 5000


def test_never_waits_beyond_the_cap() -> None:
    d = AriaTurnDetector(TurnConfig(mid_calc_ms=60000, max_hold_ms=15000))
    assert d.required_silence_ms("so x equals")[0] == 15000


def test_probability_ordering() -> None:
    d = AriaTurnDetector()
    assert d.end_of_turn_probability("I'm stuck") > d.end_of_turn_probability("seven times") and d.end_of_turn_probability("seven times") < 0.5
