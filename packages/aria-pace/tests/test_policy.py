import itertools
import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from ariapace import PROFILE_ORDER, SessionState, immediate_baseline, load_config, risk_of, should_intervene
from ariapace.bkt import raw_risk
from ariapace.config import FROZEN_PATH, parse_config


def run(bits: List[int], profile: str = "balanced") -> SessionState:
    st = SessionState(profile=profile)
    for b in bits:
        st.observe(bool(b))
    return st


def test_no_observation_is_quiet() -> None:
    d = should_intervene(SessionState())
    assert not d.speak and d.risk is None and d.framing is None and d.reason == "no_observation"


def test_right_step_never_speaks() -> None:
    for bits in itertools.product((0, 1), repeat=5):
        if bits[-1] == 1:
            assert not should_intervene(run(list(bits) + [])).speak


def test_attempts_1_and_2_keep_the_old_rule() -> None:
    for prof in PROFILE_ORDER:
        for bits in ([0], [1, 0], [0, 0]):
            d = should_intervene(run(bits, prof))
            assert d.speak and d.reason == "wrong_before_window" and not d.in_window


def test_after_attempt_9_old_rule_holds() -> None:
    for prof in PROFILE_ORDER:
        d = should_intervene(run([1, 0] * 5, prof))          # 10 observations, last wrong
        assert d.speak and d.reason == "wrong_after_window"


def test_inside_window_speaks_iff_risk_ge_tau() -> None:
    cfg = load_config()
    for prof in PROFILE_ORDER:
        for n in range(cfg.k_min, cfg.k_max + 1):
            for bits in itertools.product((0, 1), repeat=n):
                if bits[-1] == 1:
                    continue
                d = should_intervene(run(list(bits), prof))
                assert d.in_window
                assert d.speak == (d.risk is not None and d.risk >= cfg.taus[prof])


def test_quieter_profile_never_speaks_when_supportive_stays_quiet() -> None:
    for n in range(3, 10):
        for bits in itertools.product((0, 1), repeat=n):
            q, s = should_intervene(run(list(bits), "quiet")), should_intervene(run(list(bits), "supportive"))
            if q.speak:
                assert s.speak


def test_framing_matches_tau() -> None:
    d = should_intervene(run([0, 0, 0, 0]))
    assert d.framing == ("high_risk_stall" if d.risk is not None and d.risk >= d.tau else "productive_struggle")


def test_pause_ms_is_a_covariate_only() -> None:
    a, b = run([0, 1, 0, 0]), SessionState()
    for bit, pause in zip([0, 1, 0, 0], [10, 90000, None, 5]):
        b.observe(bool(bit), pause)
    assert should_intervene(a) == should_intervene(b)
    assert b.pause_ms == [10, 90000, None, 5]


def test_immediate_baseline_speaks_on_every_wrong_step() -> None:
    for bits in itertools.product((0, 1), repeat=6):
        d = immediate_baseline(run(list(bits)))
        assert d.speak == (bits[-1] == 0)
    assert immediate_baseline(SessionState()).reason == "no_observation"


def test_gate_never_speaks_more_than_baseline() -> None:
    for prof in PROFILE_ORDER:
        for bits in itertools.product((0, 1), repeat=7):
            st = run(list(bits), prof)
            assert not (should_intervene(st).speak and not immediate_baseline(st).speak)


def test_three_right_in_a_row_is_mastery() -> None:
    cfg = load_config()
    assert raw_risk([0, 1, 1, 1], cfg.params) == 0.0
    assert risk_of(run([0, 0, 1, 1, 1])) is not None


def test_bad_profile_rejected() -> None:
    with pytest.raises(ValueError):
        SessionState(profile="loud")


def test_tampered_frozen_file_refuses_to_load() -> None:
    doc: Dict[str, Any] = json.loads(FROZEN_PATH.read_text())
    doc["taus"]["quiet"] = 0.01
    with pytest.raises(RuntimeError):
        parse_config(doc)


def test_golden_vectors_match_current_policy() -> None:
    gold = json.loads((Path(__file__).resolve().parent.parent / "golden" / "pace_golden_v1.json").read_text())
    assert gold["config_sha256"] == json.loads(FROZEN_PATH.read_text())["content_sha256"]
    for case in gold["cases"]:
        for prof, want in case["profiles"].items():
            st = run(case["obs"], prof)
            d = should_intervene(st)
            assert d.risk is not None and abs(d.risk - want["risk"]) < gold["tolerance"]
            assert (d.speak, d.reason, d.framing) == (want["speak"], want["reason"], want["framing"])
            assert immediate_baseline(st).speak == want["immediate_speak"]
