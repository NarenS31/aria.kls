import time

from transcripts import TRANSCRIPTS

from livekit_aria_pace import AriaTurnDetector


def test_decision_latency_is_far_under_15ms_on_cpu() -> None:
    d = AriaTurnDetector()
    for ok in (True, False, False, False, True, False):
        d.observe_answer(ok)
    texts = [s[0] for t in TRANSCRIPTS for turn in t["turns"] for s in turn["segs"]] * 20
    times = []
    for text in texts:
        t0 = time.perf_counter()
        d.decide(text, 1500)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    p99 = times[int(0.99 * (len(times) - 1))]
    print(f"decide(): p99 {p99:.3f} ms over {len(times)} calls")
    assert p99 < 15


def test_observe_answer_latency_includes_the_frozen_policy_and_stays_small() -> None:
    d = AriaTurnDetector()
    t0 = time.perf_counter()
    for i in range(9):
        d.observe_answer(i % 3 == 0)
    assert (time.perf_counter() - t0) * 1000 / 9 < 15
