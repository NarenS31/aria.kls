import json
import xml.dom.minidom
from pathlib import Path
from typing import Any, Dict, Tuple

import pytest

HERE = Path(__file__).resolve().parent.parent
import sys  # noqa: E402

sys.path.insert(0, str(HERE))
import tutor_audit as T  # noqa: E402

pytestmark = pytest.mark.skipif(not (HERE.parent / "data" / "demo_problems.json").exists(), reason="needs the aria repository's problem bank")


def test_deterministic_and_no_keys_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    a, b = T.offline(), T.offline()
    a.pop("sympy_verified_bank_answers"), b.pop("sympy_verified_bank_answers")
    assert a == b and a["simulated_students"] is True and a["overall"]["n"] == 300


def test_treatment_never_speaks_more_than_baseline_on_any_transcript() -> None:
    import random
    bank = T.load_bank()
    rng = random.Random(1)
    for arche in T.ARCHETYPES:
        for _ in range(60):
            r = T.run_transcript(T.simulate_student(rng, arche, bank))
            assert r["treatment_hints"] <= r["baseline_hints"] and r["treatment_tokens"] <= r["baseline_tokens"]


def test_baseline_speaks_once_per_wrong_attempt() -> None:
    import random
    r = T.run_transcript(T.simulate_student(random.Random(3), "wheel_spinning", T.load_bank()))
    assert r["baseline_hints"] == r["wrong_attempts"]


def test_problem_pool_is_the_20_most_multi_step_bank_problems() -> None:
    bank = T.load_bank()
    assert len(bank) == 20 and all(len(p["moves"]) >= 1 for p in bank)
    assert [len(p["moves"]) for p in bank[:3]] == [3, 3, 3]


def test_aggregates_are_consistent_and_reduction_is_positive() -> None:
    res = T.offline()
    o = res["overall"]
    assert o["baseline_hints"] == sum(v["baseline_hints"] for v in res["by_archetype"].values())
    assert 0 < o["hint_reduction"] < 1 and 0 < o["seq_interruption_reduction"] < 1
    assert o["missed_help"] <= o["wheel_spinning"]
    assert res["by_archetype"]["occasional_slips"]["hint_reduction"] > res["by_archetype"]["wheel_spinning"]["hint_reduction"]


def test_outputs_are_honest_and_the_svg_is_valid(tmp_path: Path) -> None:
    assert T.main(["--out-dir", str(tmp_path), "--copy-svg-to", str(tmp_path / "site" / "audit-results.svg")]) == 0
    svg = (tmp_path / "audit-results.svg").read_text()
    xml.dom.minidom.parseString(svg)
    assert svg == (tmp_path / "site" / "audit-results.svg").read_text()
    for phrase in ("Simulated multi-step replay", "No classroom efficacy claims", "Not real students", "Validation reference"):
        assert phrase.lower() in svg.lower()
    md = (tmp_path / "audit_summary.md").read_text()
    assert "no classroom efficacy claims" in md.lower() and "simulated" in md.lower() and "43.9%" in md
    res = json.loads((tmp_path / "audit-results.json").read_text())
    assert str(res["overall"]["baseline_hints"]) in md.replace(",", "")


def test_live_mode_refuses_without_keys(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "TUTOR_AUDIT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert T.main(["--live-llm", "--out-dir", str(tmp_path)]) == 2


def test_live_mode_with_a_fake_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = []

    def fake(system: str, user: str) -> Tuple[str, int]:
        calls.append(user)
        guarded = "ARIA-PACE GUARDRAIL" in user
        return ("What did you get after the first step?", 9) if guarded else ("The answer is 17. Subtract and divide.", 21)

    res: Dict[str, Any] = T.live(fake, T.load_bank(), n_turns=5)
    assert res["n"] == 5 and len(calls) == 10 and res["simulated_student_turns"] is True
    assert res["mean_treatment_tokens"] < res["mean_baseline_tokens"] and res["treatment_leaks"] <= res["baseline_leaks"]
    text = T.summary_md(T.offline(), res)
    assert "Live LLM check" in text and "a prompt is a request the model can ignore" in text
