#!/usr/bin/env python3
"""Rate-limited, human-paced sender. DRY RUN unless you pass --send.

    python outreach/pipeline/send_batch.py                  # dry run: shows who would be emailed, sends nothing
    python outreach/pipeline/send_batch.py --send --limit 25
    python outreach/pipeline/send_batch.py --opt-out someone@school.edu

Real sending needs SMTP_USER and SMTP_APP_PASSWORD (a Gmail app password; SMTP_HOST defaults to smtp.gmail.com) and SENDER_EMAIL / SENDER_POSTAL_ADDRESS.
Safeguards: nobody is ever emailed twice (status in leads.csv plus an append-only send_log.csv), a suppression list is checked first, 30 to 60 seconds
(randomised) between sends, at most 50 per run, each email already carries the sender identity, postal address and a STOP line, a List-Unsubscribe header is added,
and a refused address is marked bounced. Replies saying stop: run --opt-out.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import random
import smtplib
import ssl
import sys
import time
from email.message import EmailMessage
from email.utils import formatdate, make_msgid
from pathlib import Path
from typing import Callable, Dict, List, Optional

from common import DATA, read_leads, write_leads

HARD_CAP = 50
LOG_COLS = ["when_utc", "email", "org_name", "result"]


def suppressions(path: Path) -> set:
    if not path.exists():
        return set()
    return {line.split(",")[0].strip().lower() for line in path.read_text(encoding="utf-8").splitlines()[1:] if line.strip()}


def add_suppression(email: str, leads_path: Path, supp_path: Path) -> None:
    email = email.strip().lower()
    if email not in suppressions(supp_path):
        new = not supp_path.exists()
        with supp_path.open("a", encoding="utf-8") as f:
            if new:
                f.write("email,added_utc\n")
            f.write(f"{email},{dt.datetime.now(dt.timezone.utc).isoformat()}\n")
    leads = read_leads(leads_path)
    for r in leads:
        if r["email"].lower() == email:
            r["status"] = "opted_out"
    write_leads(leads_path, leads)


def log(path: Path, email: str, org: str, result: str) -> None:
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(LOG_COLS)
        w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(), email, org, result])


def build_message(row: Dict[str, str], sender_email: str) -> EmailMessage:
    m = EmailMessage()
    m["From"], m["To"], m["Subject"] = sender_email, row["email"], row["subject"]
    m["Reply-To"] = sender_email
    m["Date"], m["Message-ID"] = formatdate(localtime=False), make_msgid(domain=sender_email.rsplit("@", 1)[-1])
    m["List-Unsubscribe"] = f"<mailto:{sender_email}?subject=STOP>"
    m["Auto-Submitted"] = "no"
    m.set_content(row["body"])
    return m


def select(ready: List[Dict[str, str]], leads: List[Dict[str, str]], supp: set, sent_log: set, limit: int) -> List[Dict[str, str]]:
    """Rows still eligible: lead status `ready`, not suppressed, not in the send log."""
    status = {r["email"].lower(): r["status"] for r in leads}
    out: List[Dict[str, str]] = []
    for r in ready:
        e = r["email"].lower()
        if status.get(e) != "ready" or e in supp or e in sent_log:
            continue
        out.append(r)
        if len(out) >= limit:
            break
    return out


def main(argv: Optional[List[str]] = None, smtp_factory: Optional[Callable[[], smtplib.SMTP]] = None, sleep: Callable[[float], None] = time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--send", action="store_true", help="actually send (default is a dry run)")
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--min-delay", type=float, default=30)
    ap.add_argument("--max-delay", type=float, default=60)
    ap.add_argument("--leads", default=str(DATA / "leads.csv"))
    ap.add_argument("--ready", default=str(DATA / "ready_to_send.csv"))
    ap.add_argument("--log", default=str(DATA / "send_log.csv"))
    ap.add_argument("--suppressions", default=str(DATA / "suppressions.csv"))
    ap.add_argument("--opt-out", metavar="EMAIL")
    a = ap.parse_args(argv)
    leads_p, supp_p, log_p = Path(a.leads), Path(a.suppressions), Path(a.log)
    if a.opt_out:
        add_suppression(a.opt_out, leads_p, supp_p)
        print(f"{a.opt_out} will never be emailed again.")
        return 0
    limit = max(0, min(a.limit, HARD_CAP))
    if a.limit > HARD_CAP:
        print(f"--limit capped at {HARD_CAP} per run.", file=sys.stderr)
    if a.min_delay < 30 or a.max_delay < a.min_delay:
        print("Delays must satisfy 30 <= min-delay <= max-delay.", file=sys.stderr)
        return 2
    ready = list(csv.DictReader(Path(a.ready).open(newline="", encoding="utf-8"))) if Path(a.ready).exists() else []
    leads = read_leads(leads_p)
    sent_log = {r["email"].lower() for r in csv.DictReader(log_p.open(newline="", encoding="utf-8"))} if log_p.exists() else set()
    todo = select(ready, leads, suppressions(supp_p), sent_log, limit)
    if not a.send:
        print(f"DRY RUN: {len(todo)} email(s) would be sent (limit {limit}). Nothing was sent and no status changed.")
        for r in todo:
            print(f"  -> {r['email']:40}  {r['org_name'][:40]:40}  {r['subject'][:60]}")
        return 0
    sender, postal = os.environ.get("SENDER_EMAIL", ""), os.environ.get("SENDER_POSTAL_ADDRESS", "")
    user, pw = os.environ.get("SMTP_USER", sender), os.environ.get("SMTP_APP_PASSWORD", "")
    if not (sender and postal and pw):
        print("Real sending needs SENDER_EMAIL, SENDER_POSTAL_ADDRESS and SMTP_APP_PASSWORD.", file=sys.stderr)
        return 2
    if postal not in (todo[0]["body"] if todo else postal):
        print("The generated emails do not contain your postal address; regenerate them with generate_emails.py.", file=sys.stderr)
        return 2
    smtp = smtp_factory() if smtp_factory else smtplib.SMTP_SSL(os.environ.get("SMTP_HOST", "smtp.gmail.com"), int(os.environ.get("SMTP_PORT", "465")), context=ssl.create_default_context())
    sent = 0
    try:
        smtp.login(user, pw)
        for i, r in enumerate(todo):
            status = None
            try:
                smtp.send_message(build_message(r, sender))
                status = "sent"
            except smtplib.SMTPRecipientsRefused:
                status = "bounced"
            for lead in leads:
                if lead["email"].lower() == r["email"].lower():
                    lead["status"] = status or lead["status"]
            write_leads(leads_p, leads)                 # saved after every email: an interrupted run never re-sends
            log(log_p, r["email"], r["org_name"], status or "error")
            sent += status == "sent"
            print(f"  {status}: {r['email']}")
            if i < len(todo) - 1:
                sleep(random.uniform(a.min_delay, a.max_delay))
    except KeyboardInterrupt:
        print("Interrupted; progress is saved.")
    except smtplib.SMTPAuthenticationError:
        print("SMTP login failed. Use a Gmail app password (2-step verification on).", file=sys.stderr)
        return 1
    finally:
        try:
            smtp.quit()
        except Exception:
            pass
    print(f"Done: {sent} sent.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
