#!/usr/bin/env python3
"""Discover public contact points. Writes/merges outreach/data/leads.csv. Standard library only.

    python outreach/pipeline/discover_leads.py                      # all three tracks
    python outreach/pipeline/discover_leads.py --tracks A --max-universities 10

Track A  universities: accessibility / tutoring pages on each school's own domain. Only addresses at the school's own domain are kept.
Track B  independent tutoring centers: OpenStreetMap (Overpass) listings in NC cities, then each center's own / and /contact pages.
Track C  open-source tutor and voice-agent repos: GitHub search. URLs and star counts only, NO email addresses, status manual_only (GitHub's
         Terms forbid using its data to send unsolicited email; contact maintainers by hand, in an issue or discussion where it is relevant).

Polite by design: honours robots.txt, one request per host per second, identifies itself, caps page size, never logs in.
"""
from __future__ import annotations

import argparse
import re
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, List, Optional, Tuple

from common import DATA, USER_AGENT, Fetcher, PoliteFetcher, extract_emails, find_links, merge_leads, read_leads, write_leads
from universities import SEED

SUBDOMAINS = ("disability", "accessibility", "ods", "tutoring", "asc")
# Only offices that plausibly care: accessibility, disability, tutoring, learning or math support. Financial aid, news, individual staff etc. are dropped.
RELEVANT_LOCAL = re.compile(r"disab|access|accommod|^ods|^dro|^sas|^ssd|^sds|^das|^daas|tutor|^asc\b|^asc[-_.]?|learning|academic|math|stem|success|assistive|atc|study|support", re.I)
PATH_PROBES = ("/accessibility", "/disability", "/disability-services", "/tutoring", "/academic-success", "/contact")
KEYWORDS = ("disab", "accessib", "assistive", "tutor", "learning center", "academic success", "math lab", "math center", "study")
CITY_BOXES: Dict[str, Tuple[float, float, float, float, str]] = {   # south, west, north, east; approximate boxes, not official boundaries
    "Charlotte": (35.00, -80.95, 35.40, -80.65, "NC"), "Waxhaw": (34.88, -80.78, 34.96, -80.70, "NC"), "Ballantyne": (35.02, -80.89, 35.08, -80.80, "NC"),
    "Matthews": (35.08, -80.75, 35.14, -80.68, "NC"), "Raleigh": (35.70, -78.78, 35.90, -78.50, "NC"), "Cary": (35.72, -78.90, 35.82, -78.70, "NC"),
    "Chapel Hill": (35.88, -79.12, 35.97, -78.98, "NC"), "Durham": (35.90, -78.99, 36.10, -78.80, "NC"),
}
NAME_RE = "tutor|learning cent|math|SAT|ACT prep|test prep|kumon|mathnasium|sylvan|huntington|academic"
GITHUB_QUERIES = ["ai tutor", "socratic tutor", "math tutor llm", "livekit agents", "pipecat"]


def row(category: str, org: str, location: str, website: str, email: str, source: str, status: str = "new") -> Dict[str, str]:
    return {"category": category, "org_name": org, "location": location, "website": website, "email": email, "source_url": source, "status": status}


# ------------------------------------------------------------------ Track A
def crawl_university(name: str, domain: str, fetch: Fetcher) -> List[Dict[str, str]]:
    pages: List[Tuple[str, str]] = []
    for sub in SUBDOMAINS:
        r = fetch(f"https://{sub}.{domain}/")
        if r:
            pages.append(r)
    for path in PATH_PROBES:                      # common page names, for sites whose home page links are not crawlable
        r = fetch(f"https://www.{domain}{path}")
        if r:
            pages.append(r)
    for home in (f"https://www.{domain}/", f"https://{domain}/"):
        r = fetch(home)
        if r:
            pages.append(r)
            for link in find_links(r[1], r[0], KEYWORDS, same_site=True, limit=4):
                p = fetch(link)
                if p:
                    pages.append(p)
            break
    rows: List[Dict[str, str]] = []
    for url, text in pages:
        host = urllib.parse.urlsplit(url).netloc
        for e in extract_emails(text, domain_suffix=domain):
            if not RELEVANT_LOCAL.search(e.split("@")[0]):
                continue
            rows.append(row("university", name, "", f"https://{host}", e, url))
    return rows


def discover_universities(fetch: Fetcher, limit: Optional[int] = None, workers: int = 6) -> List[Dict[str, str]]:
    seeds = SEED[:limit] if limit else SEED
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda s: _safe(crawl_university, s[0], s[1], fetch), seeds))
    return [r for rs in results for r in rs]


def _safe(fn: Callable[..., List[Dict[str, str]]], *a: Any) -> List[Dict[str, str]]:
    try:
        return fn(*a)
    except Exception as e:                      # one broken site must never stop a run
        print(f"  skipped {a[0]}: {type(e).__name__}", file=sys.stderr)
        return []


# ------------------------------------------------------------------ Track B
def overpass_query(box: Tuple[float, float, float, float]) -> str:
    s, w, n, e = box
    bb = f"({s},{w},{n},{e})"
    return (f'[out:json][timeout:60];(nwr["amenity"="prep_school"]{bb};'
            f'nwr["name"~"{NAME_RE}",i]["amenity"~"school|prep_school|language_school|college"]{bb};'
            f'nwr["name"~"{NAME_RE}",i]["office"]{bb};nwr["name"~"{NAME_RE}",i]["shop"]{bb};);out tags center;')


def parse_overpass(data: Any, city: str, state: str) -> List[Dict[str, str]]:
    """Centers from an Overpass JSON response. Tolerates missing or odd fields."""
    out: List[Dict[str, str]] = []
    elements = data.get("elements", []) if isinstance(data, dict) else []
    for el in elements if isinstance(elements, list) else []:
        tags = el.get("tags") if isinstance(el, dict) else None
        if not isinstance(tags, dict) or not tags.get("name"):
            continue
        site = str(tags.get("website") or tags.get("contact:website") or "").strip()
        if site and not site.startswith(("http://", "https://")):
            site = "https://" + site
        email = str(tags.get("email") or tags.get("contact:email") or "").strip().lower()
        loc = ", ".join(x for x in (str(tags.get("addr:city") or city), str(tags.get("addr:state") or state)) if x)
        out.append(row("tutoring_center", str(tags["name"]).strip(), loc, site, extract_emails(email)[0] if extract_emails(email) else "", f"https://www.openstreetmap.org/{el.get('type','node')}/{el.get('id','')}"))
    return out


def crawl_center(r: Dict[str, str], fetch: Fetcher) -> List[Dict[str, str]]:
    """Add the emails found on the center's own home and contact pages. Keeps the center even when no email is found (status new, email empty)."""
    site = r["website"]
    emails = [r["email"]] if r["email"] else []
    if site:
        base = site.rstrip("/")
        for path in ("/", "/contact", "/contact-us"):
            page = fetch(base + path)
            if page:
                emails += [e for e in extract_emails(page[1]) if e not in emails]
            if len(emails) >= 3:
                break
    if not emails:
        return [r]
    return [{**r, "email": e} for e in emails[:3]]


def discover_centers(fetch: Fetcher, cities: List[str], http_post: Optional[Callable[[str, str], Any]] = None) -> List[Dict[str, str]]:
    post = http_post or _overpass_post
    found: List[Dict[str, str]] = []
    for city in cities:
        if city not in CITY_BOXES:
            print(f"  unknown city {city!r}; known: {', '.join(CITY_BOXES)}", file=sys.stderr)
            continue
        *box, state = CITY_BOXES[city]
        try:
            data = post("https://overpass-api.de/api/interpreter", overpass_query(tuple(box)))  # type: ignore[arg-type]
        except Exception as e:
            print(f"  Overpass failed for {city}: {type(e).__name__}", file=sys.stderr)
            continue
        found += parse_overpass(data, city, state)
        time.sleep(2)                          # Overpass fair use
    rows: List[Dict[str, str]] = []
    for r in found:
        rows += _safe(lambda x, f: crawl_center(x, f), r, fetch)
    return rows


OVERPASS_UA = "ARIA-outreach-bot/1.0 " + os.environ.get("OUTREACH_CONTACT_EMAIL", "")   # Overpass answers 406 to a User-Agent containing parentheses


def _overpass_post(url: str, query: str) -> Any:
    last: Optional[Exception] = None
    for attempt in range(3):
        req = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(), headers={"User-Agent": OVERPASS_UA.strip(), "Accept": "*/*"})
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (429, 502, 503, 504):
                break
            time.sleep(10 * (attempt + 1))
    raise last or OSError("overpass failed")


# ------------------------------------------------------------------ Track C
def parse_github(data: Any) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    items = data.get("items", []) if isinstance(data, dict) else []
    for it in items if isinstance(items, list) else []:
        if not isinstance(it, dict) or not it.get("html_url") or it.get("archived") or it.get("fork") or "awesome" in str(it.get("full_name", "")).lower():
            continue
        out.append(row("oss_maintainer", f"{it.get('full_name', '')} (stars {it.get('stargazers_count', 0)})", "", str(it["html_url"]), "", str(it["html_url"]), "manual_only"))
    return out


def discover_oss(get_json: Optional[Callable[[str, Dict[str, str]], Any]] = None, token: Optional[str] = None, min_stars: int = 20, sleep: float = 7.0) -> List[Dict[str, str]]:
    get = get_json or _get_json
    headers = {"Accept": "application/vnd.github+json", "User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    since = (dt.date.today() - dt.timedelta(days=365)).isoformat()
    rows: List[Dict[str, str]] = []
    for q in GITHUB_QUERIES:
        url = "https://api.github.com/search/repositories?" + urllib.parse.urlencode({"q": f'"{q}" in:name,description stars:>={min_stars} pushed:>{since}', "sort": "stars", "per_page": 30})
        try:
            rows += parse_github(get(url, headers))
        except Exception as e:
            print(f"  GitHub search stopped at {q!r}: {type(e).__name__} (rate limit? set GITHUB_TOKEN)", file=sys.stderr)
            break
        time.sleep(0 if token else sleep)
    return rows


def _get_json(url: str, headers: Dict[str, str]) -> Any:
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


# ------------------------------------------------------------------ main
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracks", default="A,B,C")
    ap.add_argument("--out", default=str(DATA / "leads.csv"))
    ap.add_argument("--max-universities", type=int, default=None)
    ap.add_argument("--cities", default=",".join(CITY_BOXES))
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args(argv)
    from pathlib import Path
    out = Path(a.out)
    fetch = PoliteFetcher()
    tracks = {t.strip().upper() for t in a.tracks.split(",")}
    new: List[Dict[str, str]] = []
    if "A" in tracks:
        print("Track A: universities ...")
        new += discover_universities(fetch, a.max_universities, a.workers)
    if "B" in tracks:
        print("Track B: tutoring centers ...")
        new += discover_centers(fetch, [c.strip() for c in a.cities.split(",") if c.strip()])
    if "C" in tracks:
        print("Track C: open-source repos (URLs only) ...")
        new += discover_oss(token=os.environ.get("GITHUB_TOKEN"))
    before = read_leads(out)
    merged = merge_leads(before, new)
    write_leads(out, merged)
    by: Dict[str, int] = {}
    for r in merged:
        by[r["category"]] = by.get(r["category"], 0) + 1
    print(f"{len(merged)} leads ({len(merged) - len(before)} new) in {out}: {by}; with an email: {sum(1 for r in merged if r['email'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
