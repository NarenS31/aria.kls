"""Shared helpers: polite fetching, robots.txt, email and link extraction, lead CSV I/O. Standard library only; every parser tolerates malformed input."""
from __future__ import annotations

import csv
import html as htmllib
import os
import re
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
COLUMNS = ["category", "org_name", "location", "website", "email", "source_url", "status"]
STATUSES = {"new", "ready", "sent", "opted_out", "bounced", "error", "manual_only"}
CONTACT = os.environ.get("OUTREACH_CONTACT_EMAIL", "")
USER_AGENT = "ARIA-outreach-research-bot/1.0 (one polite crawler; honours robots.txt" + (f"; contact {CONTACT})" if CONTACT else ")")
MAX_BYTES = 600_000
TIMEOUT = 8
HOST_DELAY = 1.0

# ---------------------------------------------------------------- fetching
FetchResult = Optional[Tuple[str, str]]          # (final_url, text) or None
Fetcher = Callable[[str], FetchResult]


class PoliteFetcher:
    """GET with robots.txt checks, a per-host delay, a size cap, text/html only. Never raises; returns None on any problem."""

    def __init__(self, delay: float = HOST_DELAY) -> None:
        self.delay = delay
        self._robots: Dict[str, Optional[urllib.robotparser.RobotFileParser]] = {}
        self._last: Dict[str, float] = {}
        self._lock = threading.Lock()

    def _allowed(self, url: str) -> bool:
        p = urllib.parse.urlsplit(url)
        base = f"{p.scheme}://{p.netloc}"
        with self._lock:
            known = base in self._robots
        if not known:
            parser = urllib.robotparser.RobotFileParser()
            rp: Optional[urllib.robotparser.RobotFileParser] = parser
            try:
                req = urllib.request.Request(base + "/robots.txt", headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                    parser.parse(r.read(200_000).decode("utf-8", "replace").splitlines())
            except urllib.error.HTTPError as e:
                if e.code in (401, 403):
                    rp = None           # explicit denial: treat as disallowed
                else:
                    parser.parse([])    # no robots.txt: allowed
            except Exception:
                rp = None               # cannot tell: be conservative
            with self._lock:
                self._robots[base] = rp
        rp2 = self._robots[base]
        return rp2 is not None and rp2.can_fetch(USER_AGENT, url)

    def __call__(self, url: str) -> FetchResult:
        try:
            if urllib.parse.urlsplit(url).scheme not in ("http", "https") or not self._allowed(url):
                return None
            host = urllib.parse.urlsplit(url).netloc
            with self._lock:
                wait = self._last.get(host, 0) + self.delay - time.time()
                self._last[host] = time.time() + max(0, wait)
            if wait > 0:
                time.sleep(wait)
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "text/html"})
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                if "html" not in (r.headers.get("Content-Type") or "").lower():
                    return None
                raw = r.read(MAX_BYTES)
                charset = r.headers.get_content_charset() or "utf-8"
                return r.geturl(), raw.decode(charset, "replace")
        except Exception:
            return None


# ---------------------------------------------------------------- extraction
_EMAIL = re.compile(r"[A-Za-z0-9._%+\-]{1,64}@[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63})*\.[A-Za-z]{2,24}")
_OBFUSC = [(re.compile(r"\s*[\[\(\{]\s*at\s*[\]\)\}]\s*", re.I), "@"), (re.compile(r"\s*[\[\(\{]\s*dot\s*[\]\)\}]\s*", re.I), ".")]
_JUNK_DOMAINS = ("example.com", "example.org", "domain.com", "email.com", "sentry.io", "wixpress.com", "sentry-next.wixpress.com", "yourdomain.com", "test.com")
_JUNK_SUFFIX = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".css", ".js", ".woff", ".woff2")
_NOREPLY = re.compile(r"^(?:no-?reply|donotreply|do-not-reply|mailer-daemon|postmaster|abuse|privacy|webmaster|root|unsubscribe)@", re.I)


def extract_emails(html: str, domain_suffix: Optional[str] = None) -> List[str]:
    """Emails visible in a page (text, mailto: links, [at]/[dot] obfuscation). Lowercased, de-duplicated, junk removed.
    With domain_suffix, only addresses at that domain or a subdomain are kept (used for universities)."""
    if not isinstance(html, str) or not html:
        return []
    text = htmllib.unescape(urllib.parse.unquote(html))
    text = re.sub(r"\\?u003[ce]", " ", text, flags=re.I)        # JSON-escaped < and > glued onto addresses
    for pat, rep in _OBFUSC:
        text = pat.sub(rep, text)
    found: List[str] = []
    for m in _EMAIL.finditer(text):
        e = m.group(0).strip(".").lower()
        dom = e.rsplit("@", 1)[-1]
        if e.endswith(_JUNK_SUFFIX) or any(dom == j or dom.endswith("." + j) for j in _JUNK_DOMAINS) or _NOREPLY.match(e) or ".." in e or len(e) > 120:
            continue
        if domain_suffix and not (dom == domain_suffix or dom.endswith("." + domain_suffix)):
            continue
        if e not in found:
            found.append(e)
    return found


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: List[Tuple[str, str]] = []
        self._href: Optional[str] = None
        self._text: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        if tag == "a":
            self._href = dict(attrs).get("href") or ""
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._href is not None:
            self.links.append((self._href, " ".join("".join(self._text).split())))
            self._href = None


def find_links(html: str, base: str, keywords: Iterable[str], same_site: bool = True, limit: int = 4) -> List[str]:
    """Absolute URLs of links whose text or path contains a keyword. Survives broken HTML."""
    p = _Links()
    try:
        p.feed(html or "")
        p.close()
    except Exception:
        pass
    host = urllib.parse.urlsplit(base).netloc.lower()
    kws = [k.lower() for k in keywords]
    out: List[str] = []
    for href, text in p.links:
        if not href or href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        try:
            url = urllib.parse.urljoin(base, href).split("#")[0]
            u = urllib.parse.urlsplit(url)
        except ValueError:
            continue
        if u.scheme not in ("http", "https"):
            continue
        h = u.netloc.lower()
        if same_site and h != host and not h.endswith("." + host.removeprefix("www.")):
            continue
        blob = (text + " " + u.path).lower()
        if any(k in blob for k in kws) and url not in out:
            out.append(url)
        if len(out) >= limit:
            break
    return out


# ---------------------------------------------------------------- lead CSV
def lead_key(row: Dict[str, str]) -> str:
    return (row.get("email") or "").strip().lower() or (row.get("website") or row.get("source_url") or "").strip().lower().rstrip("/")


def read_leads(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{c: (r.get(c) or "").strip() for c in COLUMNS} for r in csv.DictReader(f)]


def write_leads(path: Path, rows: List[Dict[str, str]]) -> None:
    """Atomic write: a crash mid-write never leaves a half-written (or empty) leads file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(fd, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def merge_leads(existing: List[Dict[str, str]], new: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """De-duplicate by email (or website). An existing row always wins, so statuses (sent, opted_out ...) are never reset."""
    seen: Dict[str, Dict[str, str]] = {}
    for r in existing + new:
        k = lead_key(r)
        if not k:
            continue
        if k not in seen:
            seen[k] = {c: r.get(c, "") for c in COLUMNS}
            seen[k]["status"] = seen[k]["status"] or "new"
    return list(seen.values())
