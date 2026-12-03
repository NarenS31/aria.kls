#!/usr/bin/env python3
"""Inter-annotator agreement and ground-truth export for two independent raters (stdlib only).

    python benchmark/kappa.py rater1.jsonl rater2.jsonl [--items items.jsonl] --out-dir out/

Rater files are the exports of annotate.html (CSV or JSONL) with columns/keys item_id, label, confidence.
Writes: agreement.json (n, raw agreement, Cohen's kappa, seeded 95% bootstrap interval, per-category agreement, confusion),
adjudication.csv (the disagreements, with an empty final_label column), ground_truth.jsonl (agreed items; with --items, text is included;
adjudicated labels are merged with --adjudicated adjudication.csv).
Refuses mismatched item sets, unknown labels and two identical sheets (a copied sheet would give kappa = 1).
Same kappa and bootstrap as scripts/annotation_kappa.py (unweighted, 2000 resamples, seed 20261022).
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

CATEGORIES = ["PLANNING", "FLOW", "CONFUSED", "RUSHING", "FRUSTRATED", "STUCK", "INSIGHT"]
N_BOOT = 2000
BOOT_SEED = 20261022


def read_labels(path: Path, categories: List[str]) -> Dict[str, Dict[str, object]]:
    text = path.read_text(encoding="utf-8")
    rows = ([json.loads(x) for x in text.splitlines() if x.strip()] if path.suffix == ".jsonl"
            else list(csv.DictReader(text.splitlines())))
    out: Dict[str, Dict[str, object]] = {}
    for r in rows:
        iid, lab = str(r["item_id"]).strip(), str(r["label"]).strip().upper()
        if iid in out:
            sys.exit(f"{path.name}: duplicate item {iid}")
        if lab not in categories:
            sys.exit(f"{path.name}: item {iid} has label {lab!r}, not one of {categories}")
        out[iid] = {"label": lab, "confidence": r.get("confidence")}
    return out


def cohen_kappa(a: List[str], b: List[str], labels: Optional[List[str]] = None) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    labels = labels or sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum((ca[lab] / n) * (cb[lab] / n) for lab in labels)
    return float("nan") if pe >= 1 else (po - pe) / (1 - pe)


def boot_ci(a: List[str], b: List[str], labels: List[str], seed: int = BOOT_SEED, n_boot: int = N_BOOT) -> List[float]:
    rng, n, vals = random.Random(seed), len(a), []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx], labels)
        if k == k:
            vals.append(k)
    vals.sort()
    return [vals[int(0.025 * (len(vals) - 1))], vals[int(0.975 * (len(vals) - 1))]] if vals else [float("nan")] * 2


def agreement(r1: Dict[str, Dict[str, object]], r2: Dict[str, Dict[str, object]], categories: List[str]) -> Dict[str, object]:
    if set(r1) != set(r2):
        sys.exit(f"raters labelled different items ({len(set(r1) ^ set(r2))} differ)")
    ids = sorted(r1)
    a, b = [str(r1[i]["label"]) for i in ids], [str(r2[i]["label"]) for i in ids]
    if len(ids) > 1 and r1 == r2:
        sys.exit("the two rater sheets are identical; a copied sheet would give kappa = 1")
    per = {c: {"rater1_n": a.count(c), "rater2_n": b.count(c),
               "both_n": sum(x == y == c for x, y in zip(a, b))} for c in categories}
    conf = {c: {d: sum(x == c and y == d for x, y in zip(a, b)) for d in categories} for c in categories}
    return {"n": len(ids), "raw_agreement": sum(x == y for x, y in zip(a, b)) / len(ids) if ids else float("nan"),
            "kappa": cohen_kappa(a, b, categories), "kappa_ci95": boot_ci(a, b, categories) if ids else [float("nan")] * 2,
            "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED}, "categories": categories, "per_category": per, "confusion_rater1_rows_rater2_cols": conf}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rater1", type=Path)
    ap.add_argument("rater2", type=Path)
    ap.add_argument("--items", type=Path, help="items.jsonl with item_id/text, to include text in ground_truth.jsonl")
    ap.add_argument("--adjudicated", type=Path, help="adjudication.csv with final_label filled in")
    ap.add_argument("--categories", default=",".join(CATEGORIES))
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    a = ap.parse_args(argv)
    cats = [c.strip().upper() for c in a.categories.split(",") if c.strip()]
    r1, r2 = read_labels(a.rater1, cats), read_labels(a.rater2, cats)
    res = agreement(r1, r2, cats)
    texts: Dict[str, str] = {}
    if a.items:
        for line in a.items.read_text(encoding="utf-8").splitlines():
            if line.strip():
                o = json.loads(line)
                texts[str(o.get("item_id", o.get("id")))] = o.get("text", "")
    final: Dict[str, str] = {}
    if a.adjudicated:
        for r in csv.DictReader(a.adjudicated.read_text(encoding="utf-8").splitlines()):
            if r.get("final_label", "").strip():
                lab = r["final_label"].strip().upper()
                if lab not in cats:
                    sys.exit(f"adjudicated label {lab!r} is not a category")
                final[r["item_id"]] = lab
    a.out_dir.mkdir(parents=True, exist_ok=True)
    (a.out_dir / "agreement.json").write_text(json.dumps(res, indent=2) + "\n")
    disagree = [i for i in sorted(r1) if r1[i]["label"] != r2[i]["label"]]
    with (a.out_dir / "adjudication.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "text", "rater1_label", "rater2_label", "final_label"])
        for i in disagree:
            w.writerow([i, texts.get(i, ""), r1[i]["label"], r2[i]["label"], final.get(i, "")])
    n_gt = 0
    with (a.out_dir / "ground_truth.jsonl").open("w", encoding="utf-8") as f:
        for i in sorted(r1):
            lab, how = (r1[i]["label"], "agreed") if r1[i]["label"] == r2[i]["label"] else (final.get(i), "adjudicated")
            if lab is None:
                continue
            f.write(json.dumps({"item_id": i, "text": texts.get(i), "label": lab, "status": how,
                                "rater1": r1[i]["label"], "rater2": r2[i]["label"]}) + "\n")
            n_gt += 1
    print(f"n={res['n']} agreement={res['raw_agreement']:.3f} kappa={res['kappa']:.3f} ci95={res['kappa_ci95']}  "
          f"disagreements={len(disagree)} ground_truth={n_gt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
