#!/usr/bin/env python3
"""Turn leads.csv into individual plain-text emails and a mail-merge file. Nothing is sent here.

    SENDER_NAME="..." SENDER_EMAIL="..." SENDER_ORG="..." SENDER_POSTAL_ADDRESS="..." python outreach/pipeline/generate_emails.py

Writes outreach/generated_emails/<n>_<slug>.txt, outreach/data/ready_to_send.csv (email, org_name, category, subject, body, source_url; load in
YAMM / GMass / Thunderbird) and marks those leads `ready`. Leads with no email (and all GitHub repos) get a short note for MANUAL contact only,
in generated_emails/manual_*.txt.

Wording rules (enforced by tests): no claim about learning, grades or any clinical group; the 43.9% / 3.4% numbers are always labelled offline replay.
Every email carries who you are, a physical postal address (CAN-SPAM) and a one-line way to opt out.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from common import DATA, HERE, read_leads, write_leads

OUT_DIR = HERE.parent / "generated_emails"
FACT = ("In an offline replay of held-out ASSISTments logs, the timing policy behind it gave 43.9% fewer hints than answering every wrong first try, "
        "while 3.4% of struggling sequences never got help. That is replay of old data, not a learning result, and we make no claim that it improves learning.")


class Sender:
    def __init__(self, name: str, email: str, org: str, postal: str, site: str, pypi_live: bool) -> None:
        self.name, self.email, self.org, self.postal, self.site, self.pypi_live = name, email, org, postal, site.rstrip("/"), pypi_live

    @staticmethod
    def from_env(pypi_live: bool = False) -> "Sender":
        g = os.environ.get
        return Sender(g("SENDER_NAME", ""), g("SENDER_EMAIL", ""), g("SENDER_ORG", "ARIA research initiative"), g("SENDER_POSTAL_ADDRESS", ""), g("SITE_URL", "https://arialearning.org"), pypi_live)

    def missing(self) -> List[str]:
        return [k for k, v in (("SENDER_NAME", self.name), ("SENDER_EMAIL", self.email), ("SENDER_POSTAL_ADDRESS", self.postal)) if not v.strip()]


def footer(s: Sender, org: str) -> str:
    return (f"\n--\n{s.name}, {s.org}\n{s.postal}\n"
            f"You are getting this one-time note because {org} publishes this address. Reply STOP and I will never email you again.")


def _pick(seed: str, options: List[str]) -> str:
    return options[int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(options)]


def university(r: Dict[str, str], s: Sender) -> Tuple[str, str]:
    org = r["org_name"]
    opener = _pick(r["email"], [f"I am writing to the accessibility and tutoring contact at {org}.", f"I found this address on {org}'s public accessibility and tutoring pages."])
    body = f"""Hello,

{opener} We built ARIA Pace, a free Chrome extension for students aged 18 and over who use AI tutors (ChatGPT, Claude, Khan Academy) for math and STEM work. While a student is still working a step, it asks the AI to acknowledge their attempt and ask one question instead of handing over the next step; it steps aside when they stall or ask for help, and students set how long a pause counts as stalling.

It needs no account, collects no student data, makes no network requests, and runs entirely in the browser ({s.site}). {FACT}

Would you consider listing it on your assistive technology or study-tools page, or telling me what would make it usable for your students? I am glad to answer questions or adjust it.

Thank you,
{s.name}
{footer(s, org)}
"""
    return f"A free, on-device pacing tool for AI math tutors, for {org}", body


def center(r: Dict[str, str], s: Sender) -> Tuple[str, str]:
    org = r["org_name"]
    where = f" in {r['location']}" if r["location"] else ""
    body = f"""Hello,

I am writing to {org}{where}. We built a free Chrome extension with a PIN-locked Tutoring Center mode: on your lab or homework-help computers it keeps ChatGPT, Claude and Khan Academy's tutor chat from giving away the next step while a student is still working, and it stays out of DeltaMath answers (there it only shows a pacing readout).

There are no student accounts and no data collected: it makes no network requests and runs in the browser. The PIN stops casual changes (it is not tamper-proof). {FACT}

I would be happy to set it up on your computers for free, about ten minutes, or send a one-page overview first. More at {s.site}.

Thank you,
{s.name}
{footer(s, org)}
"""
    return f"Free anti-spoiler setting for AI homework help at {org}", body


def maintainer_note(r: Dict[str, str], s: Sender) -> Tuple[str, str]:
    install = "pip install aria-pace" if s.pypi_live else "install from source: pip install ./packages/aria-pace (PyPI release pending)"
    body = f"""Hi, I saw {r['org_name']} and thought a small timing library might be relevant to it. `aria-pace` is a zero-dependency Python policy for when a tutor should speak after a wrong first try ({install}); on a replay of held-out validation students it gave 43.9% fewer hints than speaking on every wrong try, with 3.4% of struggling sequences never helped (offline replay, no learning claim). We also wrote `livekit-aria-pace`, a turn-taking plugin for LiveKit Agents and Pipecat that holds back barge-ins during mental math. Code, benchmark and a no-install demo: {s.site}. If it is not useful here, ignore this; I will not follow up.

{s.name}, {s.org}
"""
    return "(post by hand in an issue or discussion only where relevant)", body


def build(r: Dict[str, str], s: Sender) -> Tuple[str, str]:
    return {"university": university, "tutoring_center": center}.get(r["category"], center)(r, s)


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:40] or "lead"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--leads", default=str(DATA / "leads.csv"))
    ap.add_argument("--ready", default=str(DATA / "ready_to_send.csv"))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--pypi-live", action="store_true", help="say 'pip install aria-pace' (only once it is published)")
    ap.add_argument("--allow-missing-sender", action="store_true", help="preview only; the sender refuses such files")
    a = ap.parse_args(argv)
    s = Sender.from_env(a.pypi_live)
    if s.missing() and not a.allow_missing_sender:
        print("Set these first (every email must say who you are and give a postal address): " + ", ".join(s.missing()), file=sys.stderr)
        return 2
    leads = read_leads(Path(a.leads))
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    suppressed = _suppressed()
    rows: List[Dict[str, str]] = []
    n = manual = 0
    for r in leads:
        if r["status"] == "manual_only" or (not r["email"] and r["category"] == "oss_maintainer"):
            subj, body = maintainer_note(r, s)
            (out / f"manual_{slug(r['org_name'])}.txt").write_text(f"{subj}\nURL: {r['website']}\n\n{body}", encoding="utf-8")
            manual += 1
            continue
        if r["status"] != "new" or not r["email"] or r["email"].lower() in suppressed:
            continue
        subj, body = build(r, s)
        n += 1
        (out / f"{n:03d}_{slug(r['org_name'])}.txt").write_text(f"To: {r['email']}\nSubject: {subj}\n\n{body}", encoding="utf-8")
        rows.append({"email": r["email"], "org_name": r["org_name"], "category": r["category"], "subject": subj, "body": body, "source_url": r["source_url"]})
        r["status"] = "ready"
    ready = Path(a.ready)
    existing: List[Dict[str, str]] = []
    if ready.exists():
        with ready.open(newline="", encoding="utf-8") as f:
            existing = list(csv.DictReader(f))
    have = {x["email"].lower() for x in existing}
    with ready.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["email", "org_name", "category", "subject", "body", "source_url"])
        w.writeheader()
        w.writerows(existing + [x for x in rows if x["email"].lower() not in have])
    write_leads(Path(a.leads), leads)
    print(f"{n} emails generated ({manual} manual-contact notes) -> {out} and {ready}")
    return 0


def _suppressed() -> set:
    p = DATA / "suppressions.csv"
    if not p.exists():
        return set()
    return {line.split(",")[0].strip().lower() for line in p.read_text(encoding="utf-8").splitlines()[1:] if line.strip()}


if __name__ == "__main__":
    sys.exit(main())
