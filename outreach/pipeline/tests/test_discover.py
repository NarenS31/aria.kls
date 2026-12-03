import json
from typing import Dict, Optional, Tuple

from conftest import fixture

import discover_leads as D
from common import COLUMNS, extract_emails, find_links, merge_leads, read_leads, write_leads


def fake(pages: Dict[str, str]):
    def fetch(url: str) -> Optional[Tuple[str, str]]:
        return (url, pages[url]) if url in pages else None
    return fetch


def test_extracts_visible_mailto_and_obfuscated_emails_but_not_junk() -> None:
    got = extract_emails(fixture("uni_ods.html"))
    assert "ods@example.edu" in got and "jane.doe@gmail.com" in got and "disability@example.edu" in got
    assert not any("noreply" in e or e.endswith(".png") or "sentry" in e for e in got)
    got2 = extract_emails(fixture("center_contact.html"))
    assert "director@brightmath.com" in got2 and "office@brightmath.com" in got2 and "x@y.z" not in got2


def test_domain_filter_keeps_only_the_schools_own_addresses() -> None:
    got = extract_emails(fixture("uni_ods.html"), domain_suffix="example.edu")
    assert "jane.doe@gmail.com" not in got and "ods@example.edu" in got


def test_malformed_input_never_crashes() -> None:
    for junk in (fixture("malformed.html"), "", "\x00" * 1000, "@" * 5000, "<a href='" * 500, None, 12345):
        extract_emails(junk)  # type: ignore[arg-type]
        find_links(junk, "https://example.edu/", ["tutor"])  # type: ignore[arg-type]


def test_university_rows_are_limited_to_relevant_offices_and_json_escapes_are_cleaned() -> None:
    page = r"Contact finaid@example.edu, dukenews@example.edu, jcooley@example.edu, ods@example.edu, tutoring@example.edu and \u003eprivacy@example.edu"
    rows = D.crawl_university("Example U", "example.edu", fake({"https://www.example.edu/": page}))
    assert sorted(r["email"] for r in rows) == ["ods@example.edu", "tutoring@example.edu"]
    assert extract_emails("x u003eaccess@example.edu") == ["access@example.edu"]


def test_find_links_resolves_filters_and_limits() -> None:
    links = find_links(fixture("uni_home.html"), "https://www.example.edu/", D.KEYWORDS)
    assert "https://www.example.edu/academics/tutoring-center" in links
    assert "https://disability.example.edu/" in links           # subdomain of the same site
    assert all(not l.startswith(("mailto", "tel")) for l in links)
    assert find_links(fixture("uni_home.html"), "https://www.example.edu/", D.KEYWORDS, limit=1).__len__() == 1


def test_university_crawl_follows_links_and_keeps_only_own_domain() -> None:
    pages = {"https://www.example.edu/": fixture("uni_home.html"), "https://disability.example.edu/": fixture("uni_ods.html"),
             "https://www.example.edu/academics/tutoring-center": fixture("malformed.html")}
    rows = D.crawl_university("Example U", "example.edu", fake(pages))
    emails = {r["email"] for r in rows}
    assert {"ods@example.edu", "disability@example.edu"} <= emails and "jane.doe@gmail.com" not in emails
    assert all(r["category"] == "university" and r["status"] == "new" and set(r) == set(COLUMNS) for r in rows)


def test_a_dead_site_gives_no_rows_not_an_exception() -> None:
    assert D.crawl_university("Nowhere U", "nowhere.invalid", fake({})) == []
    def boom(url: str):
        raise RuntimeError("down")
    assert D.discover_universities(boom, limit=3, workers=2) == []


def test_overpass_parsing_is_tolerant() -> None:
    data = {"elements": [{"type": "node", "id": 1, "tags": {"name": "Bright Math", "website": "brightmath.com", "addr:city": "Cary", "email": "Info@BrightMath.com"}},
                         {"type": "way", "id": 2, "tags": {"amenity": "prep_school"}}, {"type": "node", "id": 3}, "junk", None]}
    rows = D.parse_overpass(data, "Raleigh", "NC")
    assert len(rows) == 1 and rows[0]["website"] == "https://brightmath.com" and rows[0]["email"] == "info@brightmath.com" and rows[0]["location"] == "Cary, NC"
    for bad in (None, [], {"elements": "x"}, {"elements": [1, 2]}, "text"):
        assert D.parse_overpass(bad, "X", "NC") == []


def test_center_crawl_adds_contact_page_emails_and_keeps_centers_without_any() -> None:
    r = D.row("tutoring_center", "Bright Math", "Cary, NC", "https://brightmath.com", "", "osm")
    rows = D.crawl_center(r, fake({"https://brightmath.com/contact": fixture("center_contact.html")}))
    assert {x["email"] for x in rows} == {"director@brightmath.com", "office@brightmath.com"}
    assert D.crawl_center(r, fake({})) == [r]


def test_overpass_failure_is_survivable() -> None:
    def boom(url: str, q: str):
        raise OSError("timeout")
    assert D.discover_centers(fake({}), ["Cary", "Atlantis"], http_post=boom) == []
    assert "Charlotte" in D.CITY_BOXES and "nwr" in D.overpass_query((1, 2, 3, 4))


def test_github_rows_never_contain_an_email_and_are_manual_only() -> None:
    data = {"items": [{"full_name": "a/tutor", "html_url": "https://github.com/a/tutor", "stargazers_count": 90, "owner": {"email": "x@y.com"}},
                      {"full_name": "b/old", "html_url": "https://github.com/b/old", "archived": True}, {"nope": 1}, "junk"]}
    rows = D.parse_github(data)
    assert len(rows) == 1 and rows[0]["email"] == "" and rows[0]["status"] == "manual_only" and "stars 90" in rows[0]["org_name"]
    assert D.parse_github(None) == [] and D.parse_github({"items": 5}) == []


def test_github_rate_limit_stops_cleanly() -> None:
    calls = []
    def get(url, headers):
        calls.append(url)
        if len(calls) == 2:
            raise OSError("403")
        return {"items": [{"full_name": "a/b", "html_url": "https://github.com/a/b", "stargazers_count": 30}]}
    rows = D.discover_oss(get_json=get, sleep=0)
    assert len(rows) == 1 and len(calls) == 2


def test_merge_dedupes_and_never_resets_a_status(tmp_path) -> None:
    old = [D.row("university", "U", "", "https://u.edu", "a@u.edu", "s", "sent")]
    new = [D.row("university", "U", "", "https://u.edu", "A@u.edu", "s2"), D.row("university", "V", "", "https://v.edu", "b@v.edu", "s3"), D.row("x", "no key", "", "", "", "")]
    merged = merge_leads(old, new)
    assert [r["email"] for r in merged] == ["a@u.edu", "b@v.edu"] and merged[0]["status"] == "sent" and merged[1]["status"] == "new"
    p = tmp_path / "leads.csv"
    write_leads(p, merged)
    assert read_leads(p) == merged and not list(tmp_path.glob("*.tmp"))
    assert read_leads(tmp_path / "missing.csv") == []


def test_seed_list_size() -> None:
    from universities import SEED
    assert len(SEED) >= 150 and len({d for _, d in SEED}) == len(SEED)
    assert {"ncsu.edu", "unc.edu", "charlotte.edu", "duke.edu", "wfu.edu", "davidson.edu", "appstate.edu", "ecu.edu", "gatech.edu", "virginia.edu", "vt.edu", "clemson.edu"} <= {d for _, d in SEED[:12]}
