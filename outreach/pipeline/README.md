# Lead discovery and outreach pipeline

Standard library only. Nothing is sent unless you pass `--send`.

```bash
# 1. Discover public contacts (about 10 to 30 minutes; polite crawler, honours robots.txt). Writes outreach/data/leads.csv
python outreach/pipeline/discover_leads.py                       # or: --tracks A --max-universities 20

# 2. Inspect, delete rows you do not want, then generate the emails (needs your identity: every email must carry a postal address)
column -s, -t < outreach/data/leads.csv | less -S
SENDER_NAME="..." SENDER_EMAIL="you@gmail.com" SENDER_POSTAL_ADDRESS="street, city, state zip" python outreach/pipeline/generate_emails.py

# 3. Dry run, read the files in outreach/generated_emails/, then send a small batch (Gmail app password, 2-step verification on)
python outreach/pipeline/send_batch.py                           # dry run, sends nothing
SENDER_EMAIL=... SENDER_POSTAL_ADDRESS=... SMTP_APP_PASSWORD=... python outreach/pipeline/send_batch.py --send --limit 25
python outreach/pipeline/send_batch.py --opt-out someone@school.edu   # when anyone replies STOP
```

`outreach/data/ready_to_send.csv` (columns `email, org_name, category, subject, body, source_url`) loads into YAMM, GMass or Thunderbird if you prefer to send from there; those tools do their own pacing. Add `--pypi-live` to `generate_emails.py` only once `aria-pace` is on PyPI.

## What each track does

| track | source | what is kept |
|---|---|---|
| A universities | 169 seed schools (`universities.py`); `disability.`, `accessibility.`, `ods.`, `tutoring.`, `asc.` subdomains, common page names, and links on the home page | only addresses at the school's own domain whose name suggests a relevant office (disability, accessibility, tutoring, learning, math, ODS...) |
| B tutoring centers | OpenStreetMap Overpass, bounding boxes for Charlotte, Waxhaw, Ballantyne, Matthews, Raleigh, Cary, Chapel Hill, Durham; then each center's `/`, `/contact`, `/contact-us` | publicly posted addresses; centers without one stay in the file with an empty email |
| C open-source repos | GitHub repository search (`GITHUB_TOKEN` optional) | repo URL and stars only, **never an email**, status `manual_only` |

## Rules this pipeline enforces

- **No GitHub emails.** GitHub's Terms forbid using its data to send unsolicited email. For track C you get short notes in `generated_emails/manual_*.txt` to post by hand, in an issue or discussion, only where the project is relevant.
- **robots.txt is honoured**, one request per host per second, a clear User-Agent (set `OUTREACH_CONTACT_EMAIL` so site owners can reach you), no logins.
- **CAN-SPAM basics:** real From address, your postal address, a STOP line in every email, a `List-Unsubscribe` header, opt-outs honoured permanently (`suppressions.csv`). Rules differ outside the US (for example in the EU and Canada); do not send to those addresses without checking.
- **One email per address, ever:** status in `leads.csv` plus an append-only `send_log.csv`; a failed send is logged too and is not retried automatically (delete its line from `send_log.csv` to retry).
- **Human pace:** 30 to 60 seconds between sends, 25 per run by default, 50 at most.
- Status values: `new` > `ready` > `sent`; also `opted_out`, `bounced`, `manual_only`.

## Expect

Public pages often list a phone number or a form instead of an address. A first run over all three tracks is more likely to yield on the order of 100 to 200 relevant addresses than 300; run it again later and with `GITHUB_TOKEN` set, and add schools to `universities.py`. Review `leads.csv` by hand before generating: the crawler cannot tell a director from a front desk.

## Tests

```bash
pip install pytest && pytest outreach/pipeline/tests
```

Mock HTML fixtures cover malformed pages, obfuscated addresses, dead sites, odd API responses, wording rules, the opt-out and never-twice guarantees, delays and the send cap. The crawl itself was smoke-tested live on a handful of sites; data files and generated emails are git-ignored because they contain scraped addresses.
