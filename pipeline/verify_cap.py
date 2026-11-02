"""
verify_cap.py — Check our computed cap sheets against a published one.

Same role as verify_onoff.py: our numbers are derived independently (contract
grid from Basketball-Reference, every rule from cba.py), so an outside cap sheet
is a gold standard we can measure ourselves against. Spotrac publishes one.

This is a TEST HARNESS, not a data source. Nothing it fetches is written to
site/data — it exists to print deltas and tell us where our rules are wrong. It
already earned its keep twice: it found the $19.4M Bradley Beal row we were
classifying as active salary, and it sized the cap-hold gap we don't yet model.

Run it occasionally — after a rules change, or when the offseason has moved —
not on the nightly schedule. It honours the 5s crawl delay in Spotrac's
robots.txt, so a full 30-team pass takes ~2.5 minutes.

Usage:
    python verify_cap.py                    # cached pages if present
    python verify_cap.py --refresh          # re-pull all 30
    python verify_cap.py --teams BOS,PHX    # spot-check
"""

from __future__ import annotations

import argparse
import html
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

import cba as cba_rules
from cap_sheet import RosterStatus, build_cap_sheet

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
SPOTRAC_CACHE = CACHE_DIR / "spotrac"

CRAWL_DELAY = 5.0   # robots.txt: User-agent: *, Crawl-delay: 5

_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

# Spotrac addresses teams by full slug; our sheets use stats-endpoint abbrevs.
SPOTRAC_SLUG = {
    "ATL": "atlanta-hawks", "BOS": "boston-celtics", "BKN": "brooklyn-nets",
    "CHA": "charlotte-hornets", "CHI": "chicago-bulls", "CLE": "cleveland-cavaliers",
    "DAL": "dallas-mavericks", "DEN": "denver-nuggets", "DET": "detroit-pistons",
    "GSW": "golden-state-warriors", "HOU": "houston-rockets", "IND": "indiana-pacers",
    # "la-clippers", not "los-angeles-clippers" — the same post-rebrand naming
    # the NBA itself uses, which build_site already handles for team slugs.
    "LAC": "la-clippers", "LAL": "los-angeles-lakers", "MEM": "memphis-grizzlies",
    "MIA": "miami-heat", "MIL": "milwaukee-bucks", "MIN": "minnesota-timberwolves",
    "NOP": "new-orleans-pelicans", "NYK": "new-york-knicks", "OKC": "oklahoma-city-thunder",
    "ORL": "orlando-magic", "PHI": "philadelphia-76ers", "PHX": "phoenix-suns",
    "POR": "portland-trail-blazers", "SAC": "sacramento-kings", "SAS": "san-antonio-spurs",
    "TOR": "toronto-raptors", "UTA": "utah-jazz", "WAS": "washington-wizards",
}


def _clean(fragment: str) -> str:
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", fragment)).split())


def _money(text: str) -> int | None:
    m = re.search(r"-?\$[\d,]+", text)
    if not m:
        return None
    return int(m.group(0).replace("$", "").replace(",", "").lstrip("-")) * (
        -1 if m.group(0).startswith("-") else 1)


_last_fetch = 0.0


def fetch(team: str, year: int, refresh: bool = False) -> str:
    """Cached page, or a fresh one after waiting out the crawl delay.

    The delay lives here rather than in the caller's loop so it applies to real
    requests only: a run that reads 28 pages from cache and fetches 2 should
    wait twice, not 30 times, and — more importantly — never zero times just
    because --refresh wasn't passed.
    """
    global _last_fetch

    SPOTRAC_CACHE.mkdir(parents=True, exist_ok=True)
    path = SPOTRAC_CACHE / f"{team}_{year}.html"
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8", errors="replace")

    if (wait := CRAWL_DELAY - (time.monotonic() - _last_fetch)) > 0:
        time.sleep(wait)

    url = f"https://www.spotrac.com/nba/{SPOTRAC_SLUG[team]}/cap/_/year/{year}"
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=60) as resp:
        page = resp.read().decode("utf-8", errors="replace")
    _last_fetch = time.monotonic()
    path.write_text(page, encoding="utf-8")
    return page


def parse_reference(page: str) -> dict:
    """The published figures we want to be measured against."""
    out: dict[str, int | None] = {"active": None, "cap_hold": None,
                                  "total": None, "dead": 0}

    # "Cap Totals" summary block: label in the first cell, dollars in the second.
    i = page.find("Cap Totals")
    if i >= 0:
        m = re.search(r'<table[^>]*id="table"[^>]*>', page[i:])
        if m:
            start = i + m.start()
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>",
                                  page[start:page.find("</table>", start)], re.S):
                cells = [_clean(c) for c in
                         re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
                if len(cells) < 2:
                    continue
                key = {"Active Roster": "active", "Cap Hold": "cap_hold",
                       "Total Allocations": "total"}.get(cells[0])
                if key:
                    out[key] = _money(cells[1])

    # Dead money is its own table, and only present for teams that carry any.
    j = page.find("Dead Money Cap")
    if j >= 0:
        m = re.search(r"<table[^>]*>", page[j:])
        if m:
            start = j + m.start()
            total = 0
            for row in re.findall(r"<tr[^>]*>(.*?)</tr>",
                                  page[start:page.find("</table>", start)], re.S):
                cells = [_clean(c) for c in
                         re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)]
                amounts = [_money(c) for c in cells if _money(c) is not None]
                if amounts:
                    total += amounts[0]
            out["dead"] = total

    out["hard_capped"] = "hard-capped" in page
    return out


def compare(contracts: pd.DataFrame, season_key: str, teams: list[str],
            year: int, refresh: bool) -> pd.DataFrame:
    # Published option/free-agent status if it's been pulled; the note-based
    # fallback otherwise. Loaded once rather than per team.
    status = RosterStatus.load(season_key)
    if not status:
        print("  note: no Hoops Rumors data cached — falling back to note parsing")

    rows, failed = [], []
    for team in teams:
        try:
            ref = parse_reference(fetch(team, year, refresh))
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            # One unreachable team shouldn't cost us the other 29 comparisons —
            # this is a diagnostic, and a partial diff is still a useful diff.
            failed.append((team, exc))
            continue
        ours = build_cap_sheet(contracts, season_key, team, status)
        t = ours["totals"]
        rows.append({
            "team":        team,
            "our_active":  t["active"],
            "ref_active":  ref["active"],
            "active_d":    None if ref["active"] is None else t["active"] - ref["active"],
            "our_dead":    t["dead"],
            "ref_dead":    ref["dead"],
            "dead_d":      t["dead"] - (ref["dead"] or 0),
            "ref_holds":   ref["cap_hold"],
        })
    for team, why in failed:
        print(f"  WARNING: {team} unreachable — {why}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--teams", default="")
    args = ap.parse_args()

    year = int(args.season.split("-")[0])
    teams = ([t.strip().upper() for t in args.teams.split(",") if t.strip()]
             or sorted(SPOTRAC_SLUG))

    contracts = pd.read_pickle(CACHE_DIR / "contracts.pkl")
    df = compare(contracts, args.season, teams, year, args.refresh)

    pd.set_option("display.width", 200)
    print(df.to_string(index=False))

    dead_ok = (df.dead_d == 0).sum()
    print(f"\ndead money exact on {dead_ok}/{len(df)} teams")
    if (bad := df[df.dead_d != 0]).shape[0]:
        print("  mismatched:", ", ".join(bad.team))

    d = df.active_d.dropna()
    if len(d):
        print(f"active roster delta: median {d.median():,.0f}  "
              f"min {d.min():,.0f}  max {d.max():,.0f}")
        print(f"  within $1M on {(d.abs() <= 1_000_000).sum()}/{len(d)} teams")

    h = df.ref_holds.dropna()
    if len(h):
        print(f"\ncap holds we do not model: total ${h.sum():,.0f} across "
              f"{len(h)} teams (max ${h.max():,.0f})")


if __name__ == "__main__":
    main()
