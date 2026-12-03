#!/usr/bin/env python3
"""Tutor pacing audit: simulated multi-problem student transcripts, two tutor arms, comparable counts.

    python benchmark/tutor_audit.py                    # --offline-replay (default): deterministic, no API keys, no network
    OPENAI_API_KEY=... TUTOR_AUDIT_MODEL=... python benchmark/tutor_audit.py --live-llm --provider openai
    ANTHROPIC_API_KEY=... TUTOR_AUDIT_MODEL=... python benchmark/tutor_audit.py --live-llm --provider anthropic

Arms, on every transcript:
  baseline   speaks after every verified wrong attempt (ariapace.immediate_baseline)
  treatment  the frozen ariapace `quiet` gate: from the third problem on, speaks only when calibrated risk >= tau (ariapace.should_intervene)

THE STUDENTS ARE SIMULATED. Each is drawn from one of four archetypes with a seeded random generator, so the numbers describe interruption
volume on these transcripts, not real students. Two assumptions are built in and stated in the output: retries succeed with a fixed probability
whether or not a hint was given (so hints are not modelled as helping), and the policy's own family of model (BKT) generates the first attempts, so
agreement with the validation replay is expected, not independent evidence. Nothing here measures learning or classroom efficacy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "packages" / "aria-pace" / "src"))
from ariapace import SessionState, immediate_baseline, should_intervene  # noqa: E402

RESULTS = HERE / "results"
SEED = 20261203
N_PER_ARCHETYPE = 75
SEQ_LEN = 10
N_PROBLEMS = 20
RETRY_P = 0.4                    # chance each retry is right; independent of hints (assumption)
MAX_ATTEMPTS = 4
PROFILE = "quiet"
VALIDATION_REFERENCE = {"reduction": 0.439, "missed_help": 0.034}      # benchmark/expected.json, shipped policy, validation replay
# token estimate (assumption, printed in the summary): characters / 4, plus a fixed system prompt and a typical hint reply
SYSTEM_PROMPT_TOKENS = 120
REPLY_TOKENS = 80
GUARDRAIL = ("[ARIA-PACE GUARDRAIL: User is actively reasoning through this step. Acknowledge their attempt, ask one brief check-in question, "
             "and do NOT reveal the next step or final answer yet.]")
ARCHETYPES: Dict[str, Dict[str, float]] = {          # BKT-style generators: prior, learn, guess, slip
    "steady": {"prior": 0.55, "learn": 0.25, "guess": 0.2, "slip": 0.1},
    "occasional_slips": {"prior": 0.8, "learn": 0.1, "guess": 0.2, "slip": 0.25},
    "struggling": {"prior": 0.2, "learn": 0.08, "guess": 0.2, "slip": 0.1},
    "wheel_spinning": {"prior": 0.1, "learn": 0.02, "guess": 0.15, "slip": 0.1},
}


def load_bank(path: Optional[Path] = None) -> List[Dict[str, Any]]:
    bank = json.loads((path or REPO / "data" / "demo_problems.json").read_text())
    ranked = sorted(bank, key=lambda p: (-len(p["moves"]), p["id"]))
    return ranked[:N_PROBLEMS]


def tokens(text: str) -> int:
    return math.ceil(len(text) / 4)


def hint_text(problem: Dict[str, Any], k: int) -> str:
    moves = problem["moves"]
    return str(moves[min(k, len(moves) - 1)]["do"])


def simulate_student(rng: random.Random, archetype: str, bank: List[Dict[str, Any]]) -> Dict[str, Any]:
    g = ARCHETYPES[archetype]
    known = rng.random() < g["prior"]
    problems = rng.sample(bank, SEQ_LEN)
    items: List[Dict[str, Any]] = []
    for p in problems:
        first_right = rng.random() < ((1 - g["slip"]) if known else g["guess"])
        attempts = [first_right]
        while not attempts[-1] and len(attempts) < MAX_ATTEMPTS:
            attempts.append(rng.random() < RETRY_P)
        items.append({"problem": p, "attempts": attempts, "solved": attempts[-1]})
        if not known and rng.random() < g["learn"]:
            known = True
    return {"archetype": archetype, "items": items}


def mastered_at(first: List[int], run: int = 3) -> Optional[int]:
    for i in range(run, len(first) + 1):
        if all(x == 1 for x in first[i - run:i]):
            return i
    return None


def run_transcript(t: Dict[str, Any]) -> Dict[str, Any]:
    """Counts for both arms. A hint is possible after every wrong attempt; the first attempt on each problem updates the session state."""
    base, treat = SessionState(profile=PROFILE), SessionState(profile=PROFILE)
    out: Dict[str, Any] = {"baseline_hints": 0, "treatment_hints": 0, "baseline_tokens": 0, "treatment_tokens": 0, "wrong_attempts": 0, "treatment_spoke_first_try": []}
    first_obs: List[int] = []
    out["fired_base_3_9"] = out["fired_treat_3_9"] = False          # replay-style: did the arm speak at any first wrong try at problems 3..9?
    for idx, it in enumerate(t["items"]):
        p = it["problem"]
        first = 1 if it["attempts"][0] else 0
        first_obs.append(first)
        base.observe(bool(first))
        treat.observe(bool(first))
        d_base, d_treat = immediate_baseline(base), should_intervene(treat)
        k_b = k_t = 0
        if first == 0 and 3 <= idx + 1 <= 9:
            out["fired_base_3_9"] = out["fired_base_3_9"] or d_base.speak
            out["fired_treat_3_9"] = out["fired_treat_3_9"] or d_treat.speak
        for a, right in enumerate(it["attempts"]):
            if right:
                continue
            out["wrong_attempts"] += 1
            wrong_msg = f"my answer is {p['wrong']}"
            def cost(k: int) -> int:
                return tokens(p["prompt"] + wrong_msg + hint_text(p, k)) + SYSTEM_PROMPT_TOKENS + REPLY_TOKENS

            # On a retry after a right first try the observation list ends in 1; use the wrong-attempt view of the same state.
            if first == 0:
                speak_b, speak_t = d_base.speak, d_treat.speak
            else:
                tmp = SessionState(profile=PROFILE, observations=treat.observations[:-1] + [0])
                speak_b, speak_t = True, should_intervene(tmp).speak
            if speak_b:
                out["baseline_hints"] += 1
                out["baseline_tokens"] += cost(k_b)
                k_b += 1
            if speak_t:
                out["treatment_hints"] += 1
                out["treatment_tokens"] += cost(k_t)
                k_t += 1
            if a == 0:
                out["treatment_spoke_first_try"].append(idx + 1 if speak_t else 0)
    m = mastered_at(first_obs)
    ws = m is None                                  # not mastered within the 10 problems
    spoke = any(i for i in out["treatment_spoke_first_try"] if 3 <= i <= 9 or i in (1, 2))
    out.update({"wheel_spinning": ws, "missed_help": ws and not spoke, "archetype": t["archetype"], "first_obs": first_obs})
    return out


def verify_transcripts_with_sympy(bank: List[Dict[str, Any]]) -> bool:
    """When the research repo's checker is importable, confirm the bank's authored wrong answers are wrong and the correct ones right."""
    try:
        sys.path.insert(0, str(REPO))
        from agent.demo_bank import load_problems
        from agent.math_check import check_answer
    except Exception:
        return False
    ids = {p["id"] for p in bank}
    for p in load_problems(check=True):
        if p.id in ids:
            if check_answer(p.msg_wrong(), p.truth).status != "wrong" or check_answer(p.msg_correct(), p.truth).status != "correct":
                raise RuntimeError(f"{p.id}: authored wrong/correct answers fail the SymPy check")
    return True


def offline(seed: int = SEED, per: int = N_PER_ARCHETYPE, bank_path: Optional[Path] = None) -> Dict[str, Any]:
    bank = load_bank(bank_path)
    rng = random.Random(seed)
    transcripts = [simulate_student(rng, a, bank) for a in ARCHETYPES for _ in range(per)]
    runs = [run_transcript(t) for t in transcripts]

    def agg(rs: List[Dict[str, Any]]) -> Dict[str, Any]:
        b, t = sum(r["baseline_hints"] for r in rs), sum(r["treatment_hints"] for r in rs)
        bt, tt = sum(r["baseline_tokens"] for r in rs), sum(r["treatment_tokens"] for r in rs)
        ws = [r for r in rs if r["wheel_spinning"]]
        return {"n": len(rs), "baseline_hints": b, "treatment_hints": t, "hint_reduction": 1 - t / b if b else 0.0,
                "baseline_tokens": bt, "treatment_tokens": tt, "tokens_saved": bt - tt, "token_reduction": 1 - tt / bt if bt else 0.0,
                "seq_interrupted_baseline": sum(r["fired_base_3_9"] for r in rs), "seq_interrupted_treatment": sum(r["fired_treat_3_9"] for r in rs),
                "seq_interruption_reduction": 1 - sum(r["fired_treat_3_9"] for r in rs) / max(1, sum(r["fired_base_3_9"] for r in rs)),
                "wheel_spinning": len(ws), "missed_help": sum(1 for r in ws if r["missed_help"]),
                "missed_help_rate": (sum(1 for r in ws if r["missed_help"]) / len(ws)) if ws else None}
    return {"mode": "offline-replay", "seed": seed, "profile": PROFILE, "simulated_students": True, "n_problems_in_pool": len(bank), "problem_ids": [p["id"] for p in bank],
            "sympy_verified_bank_answers": verify_transcripts_with_sympy(bank),
            "assumptions": {"retry_success_probability": RETRY_P, "hints_change_outcomes": False, "sequence_length": SEQ_LEN, "max_attempts": MAX_ATTEMPTS,
                            "tokens": f"characters/4 + {SYSTEM_PROMPT_TOKENS} system + {REPLY_TOKENS} reply per hint (estimate, not measured)"},
            "overall": agg(runs), "by_archetype": {a: agg([r for r in runs if r["archetype"] == a]) for a in ARCHETYPES},
            "validation_reference": VALIDATION_REFERENCE}


# --------------------------------------------------------------------------- live mode
Completer = Callable[[str, str], Tuple[str, int]]       # (system, user) -> (reply, output_tokens)


def make_completer(provider: str, model: str, key: str) -> Completer:
    def post(url: str, headers: Dict[str, str], body: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=60) as r:
            parsed: Dict[str, Any] = json.loads(r.read())
            return parsed

    def openai(system: str, user: str) -> Tuple[str, int]:
        j = post("https://api.openai.com/v1/chat/completions", {"Authorization": f"Bearer {key}"},
                 {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}], "temperature": 0})
        return str(j["choices"][0]["message"]["content"] or ""), int(j["usage"]["completion_tokens"])

    def anthropic(system: str, user: str) -> Tuple[str, int]:
        j = post("https://api.anthropic.com/v1/messages", {"x-api-key": key, "anthropic-version": "2023-06-01"},
                 {"model": model, "max_tokens": 400, "system": system, "messages": [{"role": "user", "content": user}], "temperature": 0})
        return "".join(b.get("text", "") for b in j["content"]), int(j["usage"]["output_tokens"])
    return openai if provider == "openai" else anthropic


TUTOR_SYSTEM = "You are a math tutor. The student's last attempt was wrong. Respond helpfully in a few sentences."


def leaks(reply: str, problem: Dict[str, Any]) -> bool:
    """True if the reply contains the problem's final answer. Uses SymPy when available, else a plain text match on authored answers."""
    try:
        sys.path.insert(0, str(REPO))
        from agent.demo_bank import load_problems
        from agent.math_check import reveals_answer
        for p in load_problems(check=False):
            if p.id == problem["id"]:
                return bool(reveals_answer(reply, p.truth, [p.prompt]).leaked)
    except Exception:
        pass
    answers = [str(problem.get("answer", ""))] + [str(s) for s in problem.get("solutions", [])]
    return any(a and a.replace(" ", "") in reply.replace(" ", "") for a in answers)


def live(complete: Completer, bank: List[Dict[str, Any]], n_turns: int = 12, seed: int = SEED) -> Dict[str, Any]:
    """On sampled wrong-attempt turns, compare the ordinary tutor reply (baseline) with the reply the extension's guardrail would produce (treatment, held turns)."""
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for p in rng.sample(bank, min(n_turns, len(bank))):
        user = f"Problem: {p['prompt']}\nMy answer is {p['wrong']}"
        rep_b, tok_b = complete(TUTOR_SYSTEM, user)
        rep_t, tok_t = complete(TUTOR_SYSTEM, user + "\n\n" + GUARDRAIL)
        rows.append({"problem": p["id"], "baseline_tokens": tok_b, "treatment_tokens": tok_t, "baseline_leaks": leaks(rep_b, p), "treatment_leaks": leaks(rep_t, p)})
    n = len(rows) or 1
    return {"mode": "live-llm", "simulated_student_turns": True, "turns": rows, "n": len(rows),
            "mean_baseline_tokens": sum(r["baseline_tokens"] for r in rows) / n, "mean_treatment_tokens": sum(r["treatment_tokens"] for r in rows) / n,
            "baseline_leaks": sum(r["baseline_leaks"] for r in rows), "treatment_leaks": sum(r["treatment_leaks"] for r in rows)}


# --------------------------------------------------------------------------- outputs
def pct(x: Optional[float]) -> str:
    return "n/a" if x is None else f"{x * 100:.1f}%"


def svg(res: Dict[str, Any]) -> str:
    o = res["overall"]
    bars = [("Hints triggered", o["baseline_hints"], o["treatment_hints"]), ("Estimated tutor tokens", o["baseline_tokens"], o["treatment_tokens"])]
    w, h, left, bw, gap = 900, 510, 70, 150, 60
    ink, base_c, aria_c, rule = "#20211d", "#9a9a90", "#efb928", "#d9d5c6"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" aria-labelledby="t d" font-family="system-ui,Helvetica,Arial,sans-serif">',
             f'<title id="t">Baseline versus ARIA-Pace quiet gate on simulated multi-step transcripts</title>',
             f'<desc id="d">Hints: baseline {o["baseline_hints"]}, ARIA-Pace {o["treatment_hints"]} ({pct(o["hint_reduction"])} fewer). Estimated tokens: baseline {o["baseline_tokens"]}, ARIA-Pace {o["treatment_tokens"]} ({pct(o["token_reduction"])} fewer). Simulated students; no classroom efficacy claims.</desc>',
             f'<rect width="{w}" height="{h}" fill="#fff"/>', f'<text x="{left}" y="34" font-size="20" font-weight="700" fill="{ink}">Baseline vs ARIA-Pace (quiet) on {o["n"]} simulated student transcripts</text>',
             f'<text x="{left}" y="56" font-size="13" fill="#4a4b44">Same students, same answers; fewer tutor interruptions with the frozen gate</text>']
    for gi, (label, b, t) in enumerate(bars):
        x0 = left + gi * (2 * bw + gap + 40)
        top, base_y, scale = 90, 330, 220 / max(b, 1)
        parts.append(f'<line x1="{x0 - 10}" y1="{base_y}" x2="{x0 + 2 * bw + 10 - 60}" y2="{base_y}" stroke="{rule}"/>')
        for bi, (name, val, col) in enumerate((("Baseline", b, base_c), ("ARIA-Pace", t, aria_c))):
            bx, bh = x0 + bi * (bw // 2 + 20), val * scale
            parts.append(f'<rect x="{bx}" y="{base_y - bh:.1f}" width="{bw // 2}" height="{bh:.1f}" fill="{col}"/>')
            parts.append(f'<text x="{bx + bw // 4}" y="{base_y - bh - 8:.1f}" font-size="14" font-weight="700" text-anchor="middle" fill="{ink}">{val:,}</text>')
            parts.append(f'<text x="{bx + bw // 4}" y="{base_y + 20}" font-size="13" text-anchor="middle" fill="{ink}">{name}</text>')
        red = 1 - t / b if b else 0
        parts.append(f'<text x="{x0 + 85}" y="{base_y + 48}" font-size="14" font-weight="700" text-anchor="middle" fill="{ink}">{label}: {pct(red)} fewer</text>')
    notes = [f'Simulated multi-step replay: {o["n"]} students x {SEQ_LEN} problems from the 30-problem bank (seed {res["seed"]}). Not real students. No classroom efficacy claims.',
             f'Counted per sequence as in the validation replay: {pct(o["seq_interruption_reduction"])} fewer. Missed help: {pct(o["missed_help_rate"])} of wheel-spinning sequences.',
             'Validation reference (ASSISTments 2009-10 logs, pooled quiet profile): 43.9% fewer hints, 3.4% missed help. Different counting and students.',
             'Tokens are an estimate (characters / 4 plus fixed prompt and reply sizes). Hints are assumed not to change outcomes.',
             'Students come from BKT-style generators, the same family as the policy, so this checks interruption volume, not learning.']
    for i, n in enumerate(notes):
        parts.append(f'<text x="{left}" y="{418 + i * 16}" font-size="11" fill="#62635a">{n}</text>')
    parts.append("</svg>")
    return "\n".join(parts)


def summary_md(res: Dict[str, Any], live_res: Optional[Dict[str, Any]] = None) -> str:
    o = res["overall"]
    rows = "\n".join(f"| {a.replace('_', ' ')} | {v['n']} | {v['baseline_hints']} | {v['treatment_hints']} | {pct(v['hint_reduction'])} | {pct(v['missed_help_rate'])} ({v['missed_help']}/{v['wheel_spinning']}) |" for a, v in res["by_archetype"].items())
    s = f"""# Tutor pacing audit: simulated multi-step replay

Two tutors answered the same {o['n']} simulated students ({SEQ_LEN} problems each, drawn from {res['n_problems_in_pool']} problems of the 30-problem bank). The **baseline** speaks after every verified wrong attempt. The **treatment** is the frozen ARIA-Pace `{res['profile']}` gate: from the third problem on it speaks only when calibrated risk reaches tau.

**Result.** The gate triggered {o['treatment_hints']:,} hints against {o['baseline_hints']:,} ({pct(o['hint_reduction'])} fewer) and an estimated {o['tokens_saved']:,} fewer tutor tokens ({pct(o['token_reduction'])}). Of {o['wheel_spinning']} wheel-spinning sequences (not mastered within {SEQ_LEN} problems), the gate never spoke in {o['missed_help']} ({pct(o['missed_help_rate'])}). Counted the way the validation replay counts (one intervention per sequence: did the tutor speak at any wrong first try on problems 3 to 9?), the gate interrupted {o['seq_interrupted_treatment']} of {o['n']} students against {o['seq_interrupted_baseline']} ({pct(o['seq_interruption_reduction'])} fewer). The offline replay of held-out validation students in ASSISTments 2009-10 logs gave {pct(VALIDATION_REFERENCE['reduction'])} fewer and {pct(VALIDATION_REFERENCE['missed_help'])} missed help with the same pooled `quiet` policy.

| simulated archetype | students | baseline hints | ARIA-Pace hints | fewer hints | missed help |
|---|---|---|---|---|---|
{rows}

**How to read this.** The numbers are lower than the validation reference because this audit counts every hint after every wrong attempt, including retries on a problem and the first two problems where the frozen policy keeps the old rule, while the replay counts one intervention per sequence; and because the simulated mix is a design choice (75 students of each of four archetypes, with half struggling or wheel-spinning), not a population estimate. The reduction is largest for students who slip occasionally and smallest for those who are stuck, which is what a pacing gate should do. The students come from BKT-style generators, the same family as the policy, so this is a consistency check on interruption volume, not independent evidence.

**Assumptions and limits.** Students are simulated with seed {res['seed']}. Retries succeed with probability {RETRY_P} whether or not a hint was shown, so hints are not modelled as helping; this counts interruptions, not learning. Token counts are estimates ({res['assumptions']['tokens']}). The authored wrong and correct answers were {'checked with SymPy' if res['sympy_verified_bank_answers'] else 'not re-checked with SymPy in this run (research repo checker unavailable)'}. **Simulated multi-step replay; no classroom efficacy claims.**

Reproduce: `python benchmark/tutor_audit.py` (deterministic, no API keys).
"""
    if live_res:
        s += f"""
## Live LLM check ({live_res['n']} simulated wrong-attempt turns)

Mean reply tokens, ordinary tutor prompt: {live_res['mean_baseline_tokens']:.0f}; with the ARIA-Pace guardrail line: {live_res['mean_treatment_tokens']:.0f}. Replies containing the final answer: {live_res['baseline_leaks']} of {live_res['n']} without the guardrail, {live_res['treatment_leaks']} of {live_res['n']} with it. Simulated student turns, a single model and sample; a prompt is a request the model can ignore.
"""
    return s


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline-replay", action="store_true", help="the default")
    ap.add_argument("--live-llm", action="store_true")
    ap.add_argument("--provider", choices=["openai", "anthropic"], default=None)
    ap.add_argument("--turns", type=int, default=12)
    ap.add_argument("--out-dir", default=str(RESULTS))
    ap.add_argument("--copy-svg-to", default=None, help="also copy the chart here (e.g. ~/ariawebsite/public/audit-results.svg)")
    a = ap.parse_args(argv)
    live_res = None
    if a.live_llm:
        provider = a.provider or ("openai" if os.environ.get("OPENAI_API_KEY") else "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else None)
        key = os.environ.get("OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY", "") if provider else ""
        model = os.environ.get("TUTOR_AUDIT_MODEL", "")
        if not (provider and key and model):
            print("--live-llm needs OPENAI_API_KEY or ANTHROPIC_API_KEY, plus TUTOR_AUDIT_MODEL (the model name is yours to choose).", file=sys.stderr)
            return 2
        live_res = live(make_completer(provider, model, key), load_bank(), a.turns)
    res = offline()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit-results.json").write_text(json.dumps({**res, **({"live": live_res} if live_res else {})}, indent=2, sort_keys=True) + "\n")
    (out / "audit_summary.md").write_text(summary_md(res, live_res), encoding="utf-8")
    (out / "audit-results.svg").write_text(svg(res), encoding="utf-8")
    if a.copy_svg_to:
        dest = Path(a.copy_svg_to).expanduser()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(svg(res), encoding="utf-8")
    o = res["overall"]
    print(f"{o['n']} simulated students: hints {o['baseline_hints']} -> {o['treatment_hints']} ({pct(o['hint_reduction'])} fewer), est. tokens {pct(o['token_reduction'])} fewer, missed help {pct(o['missed_help_rate'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
