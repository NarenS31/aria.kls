"""Frozen ARIA-Pace parameters, bundled as JSON and integrity-checked on load.

The numbers are exported from the research repository's frozen files (``scripts/export_frozen.py``) and are never tuned here.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

PROFILE_ORDER: Tuple[str, ...] = ("quiet", "balanced", "supportive")
DEFAULT_PROFILE = "balanced"
FROZEN_PATH = Path(__file__).resolve().parent / "frozen" / "pace_v1.json"


def canonical_sha256(payload: Dict[str, Any]) -> str:
    """sha256 of the payload without its own ``content_sha256`` field, as sorted compact JSON."""
    body = {k: v for k, v in payload.items() if k != "content_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class PaceConfig:
    k_min: int                      # first attempt at which the gate applies
    k_max: int                      # last attempt at which the gate applies
    horizon: int                    # determination point, in opportunities
    mastery_run: int                # consecutive correct answers that count as mastery
    taus: Dict[str, float]          # profile -> threshold on calibrated risk
    platt: Tuple[float, float]      # (intercept, slope)
    params: Dict[str, float]        # pooled BKT: prior / learn / guess / slip
    sources: Dict[str, str]         # research-repo file -> sha256 it was exported from


def parse_config(payload: Dict[str, Any]) -> PaceConfig:
    want = payload.get("content_sha256")
    got = canonical_sha256(payload)
    if want != got:
        raise RuntimeError(f"ariapace: frozen parameters fail their integrity check ({str(got)[:12]} != {str(want)[:12]})")
    taus = {k: float(payload["taus"][k]) for k in PROFILE_ORDER}
    return PaceConfig(
        k_min=int(payload["k_min"]), k_max=int(payload["k_max"]), horizon=int(payload["horizon"]),
        mastery_run=int(payload["mastery_run"]), taus=taus,
        platt=(float(payload["platt"]["intercept"]), float(payload["platt"]["slope"])),
        params={k: float(payload["params"][k]) for k in ("prior", "learn", "guess", "slip")},
        sources=dict(payload["sources"]))


@lru_cache(maxsize=2)
def load_config(path: Optional[Path] = None) -> PaceConfig:
    p = path or FROZEN_PATH
    return parse_config(json.loads(p.read_text()))
