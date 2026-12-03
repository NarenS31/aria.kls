"""Pure-Python BKT risk: forward filter plus an exact "no mastery by the horizon" DP, then Platt calibration.

Port of ``agent/demo_pace.py`` (``raw_risk`` / ``calibrate``); tests check it against that file and against ``aria_pace``'s own BKT.
"""
from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

EPS = 1e-6


def raw_risk(obs: Sequence[int], par: Dict[str, float], horizon: int = 10, mastery_run: int = 3) -> float:
    """P(no mastery in opportunities len(obs)+1 .. horizon | obs). 0.0 once the last ``mastery_run`` answers are all right."""
    if not obs:
        raise ValueError("raw_risk needs at least one observation")
    run = 0
    for x in reversed(obs):
        if x != 1:
            break
        run += 1
    if run >= mastery_run:
        return 0.0
    pk = par["prior"]
    pk_post = pk
    for x in obs:
        e1 = (1 - par["slip"]) if x == 1 else par["slip"]
        e0 = par["guess"] if x == 1 else (1 - par["guess"])
        pk = pk * e1 / (pk * e1 + (1 - pk) * e0)
        pk_post = pk
        pk = pk + (1 - pk) * par["learn"]
    d: List[List[float]] = [[0.0] * mastery_run for _ in range(2)]      # d[latent known?][current correct run]
    d[1][run], d[0][run] = pk_post, 1 - pk_post
    for _ in range(len(obs) + 1, horizon + 1):
        nd: List[List[float]] = [[0.0] * mastery_run for _ in range(2)]
        for ls in (0, 1):
            for r in range(mastery_run):
                m = d[ls][r]
                if m == 0:
                    continue
                trans: Tuple[Tuple[int, float], ...] = ((1, 1.0 if ls == 1 else par["learn"]), (0, 0.0 if ls == 1 else 1 - par["learn"]))
                for ls2, pt in trans:
                    if pt == 0:
                        continue
                    pc = (1 - par["slip"]) if ls2 == 1 else par["guess"]
                    if r + 1 < mastery_run:
                        nd[ls2][r + 1] += m * pt * pc
                    nd[ls2][0] += m * pt * (1 - pc)
        d = nd
    return float(sum(sum(row) for row in d))


def calibrate(raw: float, platt: Tuple[float, float]) -> float:
    """Platt scaling with the frozen intercept and slope."""
    s = min(max(raw, EPS), 1 - EPS)
    z = platt[0] + platt[1] * math.log(s / (1 - s))
    return 1.0 / (1.0 + math.exp(-z))
