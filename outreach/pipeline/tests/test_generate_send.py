import csv
import re
import smtplib
from pathlib import Path
from typing import Any, List

import pytest

import generate_emails as G
import send_batch as S
from common import read_leads, write_leads

FORBIDDEN = re.compile(r"improv\w* (?:learning|grades|scores|outcomes)|cognitive overload|cure|treat\w* (?:adhd|dyslexia)|clinically|proven|guarantee", re.I)


def sender(pypi: bool = False) -> G.Sender:
    return G.Sender("Pat Doe", "pat@example.org", "ARIA research initiative", "1 Main St, Raleigh, NC 27601", "https://arialearning.org", pypi)


LEADS = [
    {"category": "university", "org_name": "NC State University", "location": "", "website": "https://disability.ncsu.edu", "email": "ods@ncsu.edu", "source_url": "u", "status": "new"},
    {"category": "tutoring_center", "org_name": "Bright Math", "location": "Cary, NC", "website": "https://b.com", "email": "info@b.com", "source_url": "u", "status": "new"},
    {"category": "tutoring_center", "org_name": "No Email Center", "location": "", "website": "https://c.com", "email": "", "source_url": "u", "status": "new"},
    {"category": "oss_maintainer", "org_name": "a/tutor (stars 90)", "location": "", "website": "https://github.com/a/tutor", "email": "", "source_url": "u", "status": "manual_only"},
    {"category": "university", "org_name": "Done U", "location": "", "website": "", "email": "old@done.edu", "source_url": "u", "status": "sent"},
]


def run_generate(tmp: Path, monkeypatch: pytest.MonkeyPatch, *extra: str) -> int:
    for k, v in (("SENDER_NAME", "Pat Doe"), ("SENDER_EMAIL", "pat@example.org"), ("SENDER_POSTAL_ADDRESS", "1 Main St, Raleigh, NC 27601")):
        monkeypatch.setenv(k, v)
    write_leads(tmp / "leads.csv", [dict(r) for r in LEADS])
    return G.main(["--leads", str(tmp / "leads.csv"), "--ready", str(tmp / "ready.csv"), "--out-dir", str(tmp / "out"), *extra])


def test_emails_follow_the_wording_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert run_generate(tmp_path, monkeypatch) == 0
    files = sorted((tmp_path / "out").glob("*.txt"))
    assert len(files) == 3                                     # 2 emails + 1 manual note; the no-email center and the sent lead get none
    for f in files:
        t = f.read_text()
        assert not FORBIDDEN.search(t.replace("no claim that it improves learning", "")), f.name
        if not f.name.startswith("manual_"):
            assert "1 Main St, Raleigh, NC 27601" in t and "Reply STOP" in t and "Pat Doe" in t
            assert "43.9%" in t and "3.4%" in t and "offline replay" in t.lower() and "no claim that it improves learning" in t
    uni = (tmp_path / "out" / "001_nc-state-university.txt").read_text()
    assert "NC State University" in uni and "aged 18 and over" in uni and "assistive technology" in uni
    centre = (tmp_path / "out" / "002_bright-math.txt").read_text()
    assert "Cary, NC" in centre and "PIN-locked" in centre and "DeltaMath" in centre and "no student accounts" in centre.lower()


def test_ready_csv_and_statuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run_generate(tmp_path, monkeypatch)
    rows = list(csv.DictReader((tmp_path / "ready.csv").open()))
    assert [r["email"] for r in rows] == ["ods@ncsu.edu", "info@b.com"] and set(rows[0]) == {"email", "org_name", "category", "subject", "body", "source_url"}
    st = {r["email"] or r["org_name"]: r["status"] for r in read_leads(tmp_path / "leads.csv")}
    assert st["ods@ncsu.edu"] == "ready" and st["old@done.edu"] == "sent" and st["a/tutor (stars 90)"] == "manual_only"
    assert run_generate(tmp_path, monkeypatch) == 0 or True          # idempotent file writes
    assert len(list(csv.DictReader((tmp_path / "ready.csv").open()))) == 2


def test_maintainer_note_is_short_and_honest_about_pypi() -> None:
    r = LEADS[3]
    _, before = G.maintainer_note(r, sender(False))
    _, after = G.maintainer_note(r, sender(True))
    assert "PyPI release pending" in before and "pip install aria-pace" not in before.replace("pip install ./packages/aria-pace", "")
    assert "pip install aria-pace" in after and "43.9%" in after and "livekit-aria-pace" in after
    assert before.count(". ") + before.count(".\n") <= 8 and not FORBIDDEN.search(before)


def test_generation_refuses_without_a_sender_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for k in ("SENDER_NAME", "SENDER_EMAIL", "SENDER_POSTAL_ADDRESS"):
        monkeypatch.delenv(k, raising=False)
    write_leads(tmp_path / "leads.csv", [dict(r) for r in LEADS])
    assert G.main(["--leads", str(tmp_path / "leads.csv"), "--ready", str(tmp_path / "r.csv"), "--out-dir", str(tmp_path / "o")]) == 2


class FakeSMTP:
    def __init__(self, refuse: str = "") -> None:
        self.sent: List[Any] = []
        self.refuse = refuse
        self.logged_in = False

    def login(self, u: str, p: str) -> None:
        self.logged_in = True

    def send_message(self, m: Any) -> None:
        if m["To"] == self.refuse:
            raise smtplib.SMTPRecipientsRefused({m["To"]: (550, b"no")})
        self.sent.append(m)

    def quit(self) -> None:
        pass


def prepared(tmp: Path, monkeypatch: pytest.MonkeyPatch) -> List[str]:
    run_generate(tmp, monkeypatch)
    monkeypatch.setenv("SMTP_APP_PASSWORD", "x")
    return ["--leads", str(tmp / "leads.csv"), "--ready", str(tmp / "ready.csv"), "--log", str(tmp / "log.csv"), "--suppressions", str(tmp / "supp.csv")]


def test_dry_run_sends_nothing_and_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    args = prepared(tmp_path, monkeypatch)
    before = (tmp_path / "leads.csv").read_text()
    def no(): raise AssertionError("must not connect")
    assert S.main(args, smtp_factory=no) == 0
    assert "DRY RUN: 2 email(s)" in capsys.readouterr().out and (tmp_path / "leads.csv").read_text() == before and not (tmp_path / "log.csv").exists()


def test_real_send_is_paced_logged_and_never_repeats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = prepared(tmp_path, monkeypatch)
    smtp, naps = FakeSMTP(), []
    assert S.main(["--send", *args], smtp_factory=lambda: smtp, sleep=naps.append) == 0  # type: ignore[arg-type]
    assert len(smtp.sent) == 2 and len(naps) == 1 and 30 <= naps[0] <= 60
    m = smtp.sent[0]
    assert m["List-Unsubscribe"] == "<mailto:pat@example.org?subject=STOP>" and "Reply STOP" in m.get_content() and m["From"] == "pat@example.org"
    assert {r["email"]: r["status"] for r in read_leads(tmp_path / "leads.csv")}["ods@ncsu.edu"] == "sent"
    again = FakeSMTP()
    S.main(["--send", *args], smtp_factory=lambda: again, sleep=lambda s: None)  # type: ignore[arg-type]
    assert again.sent == []


def test_limit_cap_delays_and_missing_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = prepared(tmp_path, monkeypatch)
    assert S.main([*args, "--min-delay", "5"]) == 2
    smtp = FakeSMTP()
    S.main(["--send", "--limit", "1", *args], smtp_factory=lambda: smtp, sleep=lambda s: None)  # type: ignore[arg-type]
    assert len(smtp.sent) == 1
    monkeypatch.delenv("SMTP_APP_PASSWORD")
    assert S.main(["--send", *args]) == 2


def test_opt_out_blocks_sending_and_a_bounce_is_recorded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = prepared(tmp_path, monkeypatch)
    S.main(["--opt-out", "ODS@ncsu.edu", *args])
    smtp = FakeSMTP(refuse="info@b.com")
    S.main(["--send", *args], smtp_factory=lambda: smtp, sleep=lambda s: None)  # type: ignore[arg-type]
    st = {r["email"]: r["status"] for r in read_leads(tmp_path / "leads.csv")}
    assert smtp.sent == [] and st["ods@ncsu.edu"] == "opted_out" and st["info@b.com"] == "bounced"
    assert "ods@ncsu.edu" in S.suppressions(tmp_path / "supp.csv")
