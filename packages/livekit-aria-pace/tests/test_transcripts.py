from simulate import run
from transcripts import TRANSCRIPTS


def test_ten_multi_turn_transcripts() -> None:
    assert len(TRANSCRIPTS) == 10 and sum(len(t["turns"]) for t in TRANSCRIPTS) >= 14


def test_aria_barges_in_prematurely_far_less_than_a_1200ms_vad() -> None:
    vad, aria = run(TRANSCRIPTS, "vad"), run(TRANSCRIPTS, "aria")
    assert vad.segments_continuing == aria.segments_continuing > 25
    print(f"premature barge-ins: vad {vad.premature}/{vad.segments_continuing}, aria {aria.premature}/{aria.segments_continuing}")
    assert aria.premature < vad.premature
    assert aria.premature <= vad.premature / 2


def test_help_requests_are_answered_no_slower_than_vad() -> None:
    vad, aria = run(TRANSCRIPTS, "vad"), run(TRANSCRIPTS, "aria")
    assert aria.help_latencies and max(aria.help_latencies) <= 500 < min(vad.help_latencies)


def test_final_answers_are_not_answered_slower_on_average_outside_the_stall_case() -> None:
    rest = [t for t in TRANSCRIPTS if t["id"] != "stall-after-misses"]
    vad, aria = run(rest, "vad"), run(rest, "aria")
    assert sum(aria.final_latencies) / len(aria.final_latencies) <= sum(vad.final_latencies) / len(vad.final_latencies)


def test_the_stall_case_waits_longer_than_vad_by_design() -> None:
    only = [t for t in TRANSCRIPTS if t["id"] == "stall-after-misses"]
    assert run(only, "aria").final_latencies == [2500] and run(only, "vad").final_latencies == [1200]
