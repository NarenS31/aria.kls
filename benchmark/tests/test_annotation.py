import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from typing import List, Optional, Tuple

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import kappa as K  # noqa: E402

CATS = K.CATEGORIES


def labels(seed: int, n: int = 60, flip: float = 0.3, base: Optional[List[str]] = None) -> Tuple[List[str], List[str]]:
    rng = random.Random(seed)
    base = base or [rng.choice(CATS) for _ in range(n)]
    return base, [c if rng.random() > flip else rng.choice(CATS) for c in base]


def test_kappa_by_hand() -> None:
    a = ["FLOW", "FLOW", "STUCK", "STUCK"]
    b = ["FLOW", "STUCK", "STUCK", "STUCK"]
    # po = .75, pe = .5*.25 + .5*.75 = .5 -> kappa = .5
    assert K.cohen_kappa(a, b, ["FLOW", "STUCK"]) == pytest.approx(0.5)
    assert K.cohen_kappa(a, a, ["FLOW", "STUCK"]) == pytest.approx(1.0)


def test_matches_existing_script_when_available() -> None:
    legacy = HERE.parent / "scripts" / "annotation_kappa.py"
    if not legacy.exists():
        pytest.skip("not inside the aria repository")
    sys.path.insert(0, str(legacy.parent))
    import annotation_kappa as L
    a, b = labels(1)
    assert K.cohen_kappa(a, b, CATS) == L.cohen_kappa(a, b, CATS)
    assert K.boot_ci(a, b, CATS) == L.boot_ci(a, b, CATS)


def test_cli_writes_ground_truth_and_refuses_copies(tmp_path: Path) -> None:
    a, b = labels(2, n=30)
    for name, ls in (("r1", a), ("r2", b)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps({"item_id": f"I{i}", "label": l, "confidence": 3}) + "\n" for i, l in enumerate(ls)))
    (tmp_path / "items.jsonl").write_text("".join(json.dumps({"item_id": f"I{i}", "text": f"msg {i}"}) + "\n" for i in range(30)))
    assert K.main([str(tmp_path / "r1.jsonl"), str(tmp_path / "r2.jsonl"), "--items", str(tmp_path / "items.jsonl"), "--out-dir", str(tmp_path / "o")]) == 0
    gt = [json.loads(x) for x in (tmp_path / "o" / "ground_truth.jsonl").read_text().splitlines()]
    n_dis = sum(x != y for x, y in zip(a, b))
    assert len(gt) == 30 - n_dis and all(g["status"] == "agreed" for g in gt) and gt[0]["text"].startswith("msg")
    assert json.loads((tmp_path / "o" / "agreement.json").read_text())["n"] == 30
    with pytest.raises(SystemExit):
        K.main([str(tmp_path / "r1.jsonl"), str(tmp_path / "r1.jsonl"), "--out-dir", str(tmp_path / "o2")])


def test_adjudication_merges(tmp_path: Path) -> None:
    for name, ls in (("r1", ["FLOW", "STUCK"]), ("r2", ["FLOW", "CONFUSED"])):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps({"item_id": f"I{i}", "label": l}) + "\n" for i, l in enumerate(ls)))
    (tmp_path / "adj.csv").write_text("item_id,text,rater1_label,rater2_label,final_label\nI1,,STUCK,CONFUSED,stuck\n")
    K.main([str(tmp_path / "r1.jsonl"), str(tmp_path / "r2.jsonl"), "--adjudicated", str(tmp_path / "adj.csv"), "--out-dir", str(tmp_path / "o")])
    gt = [json.loads(x) for x in (tmp_path / "o" / "ground_truth.jsonl").read_text().splitlines()]
    assert [(g["label"], g["status"]) for g in gt] == [("FLOW", "agreed"), ("STUCK", "adjudicated")]


def test_unknown_label_rejected(tmp_path: Path) -> None:
    (tmp_path / "r.jsonl").write_text(json.dumps({"item_id": "a", "label": "HAPPY"}) + "\n")
    with pytest.raises(SystemExit):
        K.read_labels(tmp_path / "r.jsonl", CATS)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_html_kappa_core_equals_python(tmp_path: Path) -> None:
    html = (HERE / "annotate.html").read_text()
    core = re.search(r"KAPPA-CORE-START.*?\n(.*?)// ---- KAPPA-CORE-END", html, re.S)
    assert core
    a, b = labels(3, n=80, flip=0.4)
    js = core.group(1) + f"\nconst a={json.dumps(a)},b={json.dumps(b)};console.log(JSON.stringify({{k:cohenKappa(a,b,{json.dumps(CATS)}),ci:bootCI(a,b,{json.dumps(CATS)},2000,20261022)}}));"
    out = json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout)
    assert out["k"] == pytest.approx(K.cohen_kappa(a, b, CATS), abs=1e-12)
    py_ci = K.boot_ci(a, b, CATS)
    assert all(abs(x - y) < 0.08 for x, y in zip(out["ci"], py_ci))      # different PRNG: close, not identical
