import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent


def test_verify_mode_passes_without_raw_data() -> None:
    r = subprocess.run([sys.executable, str(HERE / "evaluate.py")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "not re-run" in r.stdout


def test_tampered_expected_is_caught(tmp_path: Path) -> None:
    src = HERE / "evaluate.py"
    exp = json.loads((HERE / "expected.json").read_text())
    exp["research_pipeline_test_one_time"]["quiet"]["missed_help_share"] += 0.01
    (tmp_path / "reference").symlink_to(HERE / "reference")
    (tmp_path / "evaluate.py").write_text(src.read_text())
    (tmp_path / "expected.json").write_text(json.dumps(exp))
    r = subprocess.run([sys.executable, str(tmp_path / "evaluate.py")], capture_output=True, text=True)
    assert r.returncode == 1 and "MISMATCH" in r.stdout


def test_never_touches_the_locked_test_split() -> None:
    text = (HERE / "evaluate.py").read_text()
    assert "import run_test" not in text and "run_test.main" not in text and "run_test(" not in text
    assert 'parts["test"]' not in text and "stage5" not in text
    assert 'parts["val"]' in text
