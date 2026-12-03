"""Export the frozen parameters from the research repo into src/ariapace/frozen/pace_v1.json.

Reads through ``agent.demo_pace.load_config`` so the same sha256 checks (frozen_val.json, frozen_v2.json) run first.
Run from anywhere: ``python packages/aria-pace/scripts/export_frozen.py``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE.parent / "src"))

from agent import demo_pace  # type: ignore[import-not-found]  # noqa: E402
from ariapace.config import FROZEN_PATH, canonical_sha256  # noqa: E402


def main() -> None:
    cfg = demo_pace.load_config()
    payload = {
        "schema": "ariapace-frozen-1",
        "k_min": cfg.k_min, "k_max": cfg.k_max, "horizon": demo_pace.HORIZON, "mastery_run": demo_pace.MASTERY_RUN,
        "taus": dict(cfg.taus),
        "platt": {"intercept": cfg.platt[0], "slope": cfg.platt[1]},
        "params": dict(cfg.params),
        "sources": dict(cfg.sources),
    }
    payload["content_sha256"] = canonical_sha256(payload)
    FROZEN_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"wrote {FROZEN_PATH} ({payload['content_sha256'][:12]})")


if __name__ == "__main__":
    main()
