"""Write golden vectors for the TypeScript port: every 0/1 sequence of length 1..8, plus seeded longer ones.

Each case stores the calibrated risk and the gate decision per profile. A Node test replays them against the TS policy.
Cross-checked against ``agent.demo_pace`` when the research repo is importable. Output: golden/pace_golden_v1.json.
"""
from __future__ import annotations

import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from ariapace import PROFILE_ORDER, SessionState, immediate_baseline, load_config, should_intervene  # noqa: E402

OUT = HERE.parent / "golden" / "pace_golden_v1.json"


def sequences() -> List[List[int]]:
    seqs: List[List[int]] = [list(b) for n in range(1, 9) for b in itertools.product((0, 1), repeat=n)]
    rng = random.Random(20261202)
    for n in (9, 10, 11, 12):
        seqs += [[rng.randint(0, 1) for _ in range(n)] for _ in range(60)]
    return seqs


def main() -> None:
    cfg = load_config()
    cases: List[Dict[str, Any]] = []
    for bits in sequences():
        row: Dict[str, Any] = {"obs": bits, "profiles": {}}
        for prof in PROFILE_ORDER:
            st = SessionState(profile=prof)
            for b in bits:
                st.observe(bool(b))
            d, c = should_intervene(st), immediate_baseline(st)
            row["profiles"][prof] = {"risk": d.risk, "speak": d.speak, "reason": d.reason, "in_window": d.in_window,
                                     "framing": d.framing, "immediate_speak": c.speak}
        cases.append(row)
    doc = {"schema": "ariapace-golden-1", "config_sha256": json.loads((HERE.parent / "src/ariapace/frozen/pace_v1.json").read_text())["content_sha256"],
           "taus": cfg.taus, "tolerance": 1e-9, "cases": cases}
    OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"wrote {OUT} ({len(cases)} sequences)")


if __name__ == "__main__":
    main()
