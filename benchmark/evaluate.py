#!/usr/bin/env python3
"""Reproduce the ARIA-Pace offline metrics: interruption reduction vs missed-help rate.

    python benchmark/evaluate.py                # verify: frozen-file hashes + pinned numbers; needs no raw data
    python benchmark/evaluate.py --reproduce    # replay the shipped policy on the VALIDATION split (needs the raw CSV)
    python benchmark/evaluate.py --write-expected   # maintainers only; refuses to overwrite a changed expected.json without --force

Metrics, per profile (quiet / balanced / supportive), all in verified-error opportunities on the primary scope:
    interruption reduction = 1 - interventions(policy) / interventions(always-help)
    missed-help rate       = share of wheel-spinning sequences (with a help opportunity) where the policy never spoke

What this does NOT do: it never evaluates the locked test split. The test numbers are read from the stored result file,
whose sha256 is pinned in expected.json; ``aria_pace.run_test`` (which refuses to run again once TEST_LOCK exists) is never called.
Raw ASSISTments data is not shipped. Download it yourself; its sha256 is checked before use.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
REF = HERE / "reference" if (HERE / "reference" / "frozen_val.json").exists() else REPO / "aria_pace" / "results"
EXPECTED = HERE / "expected.json"
PROFILES = ("quiet", "balanced", "supportive")
SOURCES = ("frozen_val.json", "frozen_v2.json", "baselines_val.json", "policy_val.json", "test_results.json")
TOL = 1e-9


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(policy: Dict[str, Any], always: Dict[str, Any]) -> Dict[str, Any]:
    """Headline numbers from two evaluate_fire-style dicts."""
    return {
        "interventions_per_student": policy["interventions_per_student"],
        "always_help_interventions_per_student": always["interventions_per_student"],
        "interruption_reduction": 1.0 - policy["interventions"] / always["interventions"],
        "missed_help_share": policy["missed_help_share"],
        "n_students": policy["n_students"], "n_y1_with_help_opportunity": policy["n_y1_with_help_opportunity"],
    }


def stored_validation() -> Dict[str, Any]:
    d = json.loads((REF / "policy_val.json").read_text())["main_leavers_dropped_primary_error"]
    return {p: summarize(d["methods"]["bkt"][p], d["zero_one"]["always_help"][p]) for p in PROFILES}


def stored_test() -> Dict[str, Any]:
    m = json.loads((REF / "test_results.json").read_text())["main"]["variants"]["frozen"]["methods"]
    return {p: summarize(m["bkt"][p], m["always_help"][p]) for p in PROFILES}


def verify_frozen() -> Dict[str, str]:
    want = (REF / "frozen_val.sha256").read_text().strip()
    got = sha(REF / "frozen_val.json")
    if got != want:
        sys.exit(f"frozen_val.json does not match frozen_val.sha256 ({got[:12]} != {want[:12]})")
    lock = json.loads((REF / "TEST_LOCK").read_text())
    if lock.get("status") != "completed" or lock.get("frozen_sha256") != want:
        sys.exit("TEST_LOCK is not a completed lock for this frozen_val.json")
    return {f: sha(REF / f) for f in SOURCES}


def close(a: Any, b: Any, path: str = "") -> List[str]:
    """Differences between two nested numeric structures."""
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{path}/{k}: missing" for k in set(a) ^ set(b)]
        for k in set(a) & set(b):
            out += close(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return [] if abs(a - b) <= TOL else [f"{path}: {a} != {b}"]
    return [] if a == b else [f"{path}: {a!r} != {b!r}"]


def reproduce_validation() -> Dict[str, Any]:
    """Replay the shipped (pooled-parameter, frozen-tau) policy on the VALIDATION split of the raw ASSISTments file."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "packages" / "aria-pace" / "src"))
    import numpy as np
    from aria_pace import policy as P
    from aria_pace.constants import EXPECTED_BYTES, EXPECTED_SHA256, RAW_CSV
    from aria_pace.loader import build_sequences, load_raw
    from aria_pace.split import make_split
    from ariapace import load_config
    from ariapace.bkt import calibrate, raw_risk

    if not RAW_CSV.exists():
        sys.exit(f"raw ASSISTments file not found at {RAW_CSV}; download skill_builder_data_corrected_collapsed.csv (see docs/aria_pace/DATA.md)")
    if RAW_CSV.stat().st_size != EXPECTED_BYTES or sha(RAW_CSV) != EXPECTED_SHA256:
        sys.exit("raw ASSISTments file fails its sha256 check; refusing to run")
    df, _ = load_raw(RAW_CSV)
    parts = make_split(df.user_id.unique())
    val_ids = set(parts["val"])
    seqs = [q for q in build_sequences(df) if q.user_id in val_ids]       # train and test students are dropped here
    assert all(q.user_id in val_ids for q in seqs)
    cfg = load_config()
    table = P.Table(seqs, include_leavers=False)
    err = table.err["primary"]
    S = P.score_matrix(table, lambda q, i: calibrate(raw_risk([int(x) for x in q.correct[:i]], cfg.params, cfg.horizon, cfg.mastery_run), cfg.platt))
    always = P.evaluate_fire(table, err, table.valid & err, None, None)
    out: Dict[str, Any] = {}
    for prof in PROFILES:
        fire = np.nan_to_num(S, nan=-1.0) >= cfg.taus[prof]
        out[prof] = summarize(P.evaluate_fire(table, err, fire, None, None), always)
    return out


def table(title: str, res: Dict[str, Any]) -> None:
    print(f"\n{title}")
    print(f"{'profile':<11}{'interrupt/student':>19}{'always-help':>13}{'reduction':>11}{'missed help':>13}")
    for p in PROFILES:
        r = res[p]
        print(f"{p:<11}{r['interventions_per_student']:>19.3f}{r['always_help_interventions_per_student']:>13.3f}"
              f"{r['interruption_reduction']:>10.1%}{r['missed_help_share']:>13.1%}")


def build_expected(reproduced: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "note": "Offline log replay on ASSISTments 2009-10 skill-builder. Not a measure of learning; no classroom claim.",
        "sources_sha256": verify_frozen(),
        "research_pipeline_validation": stored_validation(),
        "research_pipeline_test_one_time": stored_test(),
        "shipped_policy_validation_replay": reproduced,
    }


def main(argv: List[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reproduce", action="store_true", help="replay the shipped policy on the validation split (needs the raw CSV)")
    ap.add_argument("--write-expected", action="store_true", help="maintainers: write expected.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    hashes = verify_frozen()
    if a.write_expected:
        if EXPECTED.exists() and not a.force:
            sys.exit("expected.json exists; pass --force to overwrite")
        EXPECTED.write_text(json.dumps(build_expected(reproduce_validation()), indent=2, sort_keys=True) + "\n")
        print(f"wrote {EXPECTED}")
        return 0
    exp = json.loads(EXPECTED.read_text())
    bad = [f"{f}: sha256 differs from expected.json" for f in SOURCES if hashes[f] != exp["sources_sha256"][f]]
    bad += close(exp["research_pipeline_validation"], stored_validation(), "research_pipeline_validation")
    bad += close(exp["research_pipeline_test_one_time"], stored_test(), "research_pipeline_test_one_time")
    table("Research pipeline (per-skill BKT), validation", exp["research_pipeline_validation"])
    table("Research pipeline, locked test split: stored one-time result, hash-verified, not re-run", exp["research_pipeline_test_one_time"])
    if a.reproduce:
        got = reproduce_validation()
        table("Shipped policy (pooled BKT + frozen taus), validation replay, recomputed now", got)
        bad += close(exp["shipped_policy_validation_replay"], got, "shipped_policy_validation_replay")
    if bad:
        print("\nMISMATCH:\n  " + "\n  ".join(bad[:20]))
        return 1
    print("\nOK: frozen files, pinned hashes and numbers match" + (" and the replay reproduced." if a.reproduce else "."))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
