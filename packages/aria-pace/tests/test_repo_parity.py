"""Parity with the research repo. Skipped when the package is tested on its own (outside the aria repository)."""
import itertools
import sys
from pathlib import Path
from typing import Any

import pytest

from ariapace import SessionState, load_config, risk_of, should_intervene

REPO = Path(__file__).resolve().parents[3]
if not (REPO / "agent" / "demo_pace.py").exists():
    pytest.skip("not inside the aria repository", allow_module_level=True)
sys.path.insert(0, str(REPO))
from agent import demo_pace as P  # type: ignore[import-not-found]  # noqa: E402


def test_config_equals_frozen_files() -> None:
    ref, cfg = P.load_config(), load_config()
    assert (cfg.k_min, cfg.k_max, cfg.taus, cfg.platt, cfg.params) == (ref.k_min, ref.k_max, ref.taus, ref.platt, ref.params)
    assert cfg.sources == ref.sources


def test_every_sequence_matches_demo_tracker() -> None:
    ref_cfg: Any = P.load_config()
    for prof in ("quiet", "balanced", "supportive"):
        for n in range(1, 9):
            for bits in itertools.product((0, 1), repeat=n):
                tr = P.PaceTracker(ref_cfg)
                dec = None
                for b in bits:
                    dec = tr.decide("correct" if b else "wrong", prof)
                st = SessionState(profile=prof)
                for b in bits:
                    st.observe(bool(b))
                mine = should_intervene(st)
                assert dec is not None and dec.risk is not None and mine.risk is not None
                assert abs(dec.risk - mine.risk) < 1e-12
                assert (dec.speak, dec.reason, dec.in_window) == (mine.speak, mine.reason, mine.in_window)


def test_risk_of_matches_for_long_sequences() -> None:
    ref_cfg: Any = P.load_config()
    bits = [0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1]
    st = SessionState()
    for b in bits:
        st.observe(bool(b))
    want = P.calibrate(P.raw_risk(bits, ref_cfg.params), ref_cfg.platt)
    got = risk_of(st)
    assert got is not None and abs(got - want) < 1e-12
