"""
contracts.py — Pull NBA contract/salary data for the team-building pages.

The only module besides ingest.py that talks to the network, and the only one
that talks to something other than nba_api: `nba_api` carries no money at all,
so salary has to come from outside the stats API.

Source: Basketball-Reference's payroll pages (`/contracts/{TEAM}.html`), one per
franchise. Why these and not the obvious alternatives:

  * Spotrac is the reference dataset, but it 403s a plain request and its
    developer API is NFL-only — NBA contracts aren't sold through it.
  * ESPN's /nba/salaries pages parse cleanly on the first hit and then start
    answering 202-with-empty-body (Akamai). They also carry one number per
    player per season — no future years, options or guarantees — which is
    exactly the part a trade machine needs.
  * HoopsHype renders its table client-side now; the served HTML is zero-width
    placeholder characters.

Basketball-Reference serves static HTML, allows /contracts/ in robots.txt
(Crawl-delay: 3, honoured below), and each page carries the whole structure:
six future years per player, player/team option flags, non-guaranteed years,
remaining guaranteed money, and a free-text note per player recording the
signing and any option exercised. 30 pages at 3s apart is ~2 minutes.

The salary numbers are Basketball-Reference's, not ours; the site's attribution
footer should say so before anything built on this ships.

Cached as a tidy long frame — one row per player-season — because every
consumer (payroll table, trade machine, cap-space chart) wants to filter by
season, and the six wide y1..y6 columns are a presentation detail of the source
page rather than a shape worth keeping.
"""

from __future__ import annotations

import html
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

BASE = "https://www.basketball-reference.com"

# robots.txt says Crawl-delay: 3 for User-agent: *. Honour it — the whole pull is
# 31 requests, so there is nothing to gain by going faster and an IP ban to lose.
CRAWL_DELAY = 3.0

_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

# Basketball-Reference's franchise abbreviations. Three of them disagree with the
# stats-endpoint abbreviations the rest of the pipeline keys on, so the map below
# translates; build_common._ABBR_FIX covers BRK/PHO already but not CHO.
BBREF_TEAMS = ["ATL", "BOS", "BRK", "CHO", "CHI", "CLE", "DAL", "DEN", "DET", "GSW",
               "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NOP", "NYK",
               "OKC", "ORL", "PHI", "PHO", "POR", "SAC", "SAS", "TOR", "UTA", "WAS"]

TEAM_ABBR = {"BRK": "BKN", "PHO": "PHX", "CHO": "CHA"}


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": _UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _table(page: str, table_id: str) -> str:
    """Slice out one <table> by id. Basketball-Reference wraps most secondary
    tables in an HTML comment to defer rendering, so a real parser would need the
    comment stripped first; a bounded slice sidesteps that and keeps this module
    dependency-free (no bs4/lxml in requirements.txt)."""
    start = page.find(f'id="{table_id}"')
    if start < 0:
        return ""
    return page[start:page.find("</table>", start)]


def _rows(table: str) -> list[str]:
    return re.findall(r"<tr[^>]*>(.*?)</tr>", table, re.S)


def _text(fragment: str) -> str:
    return html.unescape(re.sub("<[^>]+>", "", fragment)).strip()


def _parse_team(page: str, bbref_team: str) -> tuple[list[dict], str | None]:
    """One team page → (long per-player-season rows, cap season key).

    Cell markup carries four separate facts, all of which matter downstream:
      csk="58456566"   the salary as a raw integer (no $ / comma parsing)
      class=salary-pl  that year is a player option
      class=salary-tm  that year is a team option
      <em>…</em>       that year is not fully guaranteed
    """
    table = _table(page, "contracts")
    if not table:
        return [], None

    rows = _rows(table)
    if len(rows) < 2:
        return [], None

    # The header row names the seasons the y1..y6 columns stand for, so the
    # season keys come from the page rather than being computed from today's
    # date — which would be wrong every October and every July.
    seasons: dict[str, str] = {}
    for m in re.finditer(r'data-stat="(y\d)"[^>]*>(.*?)</th>', rows[1], re.S):
        label = _text(m.group(2))
        if re.fullmatch(r"\d{4}-\d{2}", label):
            seasons[m.group(1)] = label

    notes = _parse_notes(page)
    out: list[dict] = []

    for row in rows[2:]:
        name_m = re.search(r'data-stat="player"[^>]*>(.*?)</t[dh]>', row, re.S)
        if not name_m:
            continue
        player = _text(name_m.group(1))
        if not player or player in ("Player", "Team Totals"):
            continue

        # The player cell links to /players/x/xxxxxxNN.html. That id is the only
        # stable key the source offers — names collide and change spelling — so
        # keep it as the join key for the nba_api crosswalk.
        pid_m = re.search(r"/players/\w/(\w+)\.html", name_m.group(1))
        age_m = re.search(r'data-stat="age_today"[^>]*>(.*?)</t[dh]>', row, re.S)
        gtd_m = re.search(r'data-stat="remain_gtd"[^>]*>(.*?)</t[dh]>', row, re.S)

        common = {
            "team":      TEAM_ABBR.get(bbref_team, bbref_team),
            "bbref_id":  pid_m.group(1) if pid_m else None,
            "player":    player,
            "age":       int(_text(age_m.group(1))) if age_m and _text(age_m.group(1)).isdigit() else None,
            "remain_gtd": _money(gtd_m.group(1)) if gtd_m else None,
            "note":      notes.get(player),
        }

        for cell in re.findall(r'<td[^>]*data-stat="y\d"[^>]*>.*?</td>', row, re.S):
            col = re.search(r'data-stat="(y\d)"', cell).group(1)
            csk = re.search(r'csk="(\d+)"', cell)
            if col not in seasons or not csk:
                continue
            klass = re.search(r'class="([^"]*)"', cell)
            klass = klass.group(1) if klass else ""
            out.append({
                **common,
                "season":     seasons[col],
                "salary":     int(csk.group(1)),
                "option":     "player" if "salary-pl" in klass else "team" if "salary-tm" in klass else None,
                "guaranteed": "<em>" not in cell,
            })

    return out, seasons.get("y1")


def _parse_notes(page: str) -> dict[str, str]:
    """player → the page's free-text note.

    Worth carrying verbatim: it's where the source records the things the salary
    grid can't express — "2029-30 is a player option", "2025-26 is partially
    guaranteed", trade dates, "Option exercised October 30, 2025". A trade
    machine that ignores partial guarantees gets waiver math wrong.
    """
    table = _table(page, "payroll-notes")
    notes: dict[str, str] = {}
    for row in _rows(table):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)
        if len(cells) >= 2:
            name = _text(cells[0])
            if name and name != "Player":
                notes[name] = _text(cells[1])
    return notes


def _money(fragment: str) -> int | None:
    digits = re.sub(r"[^\d]", "", _text(fragment))
    return int(digits) if digits else None


def refresh_cap_history() -> pd.DataFrame:
    """Season → salary cap, back to 1984-85.

    Kept alongside the contracts because raw dollars aren't comparable across the
    site's 30 seasons — the cap has gone from $23M to $165M since 1996-97, so any
    cross-era view has to normalize salary as a share of that year's cap.
    """
    page = _get(f"{BASE}/contracts/salary-cap-history.html")
    rows = []
    for row in _rows(_table(page, "salary_cap_history")):
        cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)
        if len(cells) < 2:
            continue
        season, cap = _text(cells[0]), _money(cells[1])
        if re.fullmatch(r"\d{4}-\d{2}", season) and cap:
            rows.append({"season": season, "cap": cap})
    df = pd.DataFrame(rows)
    df.to_pickle(CACHE_DIR / "salary_cap_history.pkl")
    print(f"  refreshed salary_cap_history.pkl: {len(df)} seasons "
          f"({df['season'].iloc[0]}–{df['season'].iloc[-1]})")
    return df


def refresh_contracts() -> pd.DataFrame:
    """Pull all 30 team payroll pages into one long frame.

    Not season-parameterized: the source only publishes contracts as they stand
    right now (six years forward from the upcoming season). Historical payrolls
    are a separate problem and a separate source — see the module docstring.
    """
    frames, cap_season, failed = [], None, []

    for i, team in enumerate(BBREF_TEAMS):
        if i:
            time.sleep(CRAWL_DELAY)
        try:
            rows, season = _parse_team(_get(f"{BASE}/contracts/{team}.html"), team)
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            failed.append((team, exc))
            continue
        if not rows:
            failed.append((team, "no contract rows parsed"))
            continue
        cap_season = cap_season or season
        frames.append(pd.DataFrame(rows))

    if failed:
        # Loud, but not fatal: a partial pull is still worth caching here (unlike
        # ingest.py's per-team feeds, a missing team is one team's payroll, not a
        # silent hole in a league-wide model).
        for team, why in failed:
            print(f"  WARNING: {team} failed — {why}")

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df.to_pickle(CACHE_DIR / "contracts.pkl")
    print(f"  refreshed contracts.pkl: {len(df)} player-seasons, "
          f"{df['player'].nunique()} players, {df['team'].nunique()}/30 teams, "
          f"first season {cap_season}")
    return df


# The contract pages only ever show the upcoming league year forward, so a
# player whose deal just expired vanishes from them entirely — and his prior
# salary is exactly what a cap hold is a multiple of. The Internet Archive has
# the same pages as they stood mid-season, when that year *was* the first
# column, which turns a permanent blind spot into a one-time backfill.
#
# Verified end to end: the archived Cleveland page gives James Harden a 2025-26
# salary of $39,182,693, and 120% of that is $47,019,232 — his published 2026-27
# cap hold, to the dollar.
#
# Only needed once. From here the nightly pull is its own archive: this season's
# first column is next season's prior salary, so `snapshot_prior_salaries` keeps
# the chain going without ever touching the Archive again.
# Prior-season columns. `note` is the reason this isn't just a salary lookup:
# a cap hold's multiplier depends on how the team holds the player's rights, and
# for an expired contract the archived note is the only record of the signing
# and trade history that determines it. See bird_rights.py.
_PRIOR_COLS = ["team", "bbref_id", "player", "season", "salary", "option",
               "guaranteed", "note"]

WAYBACK = "https://web.archive.org/web"

# Mid-April: late enough that in-season signings and trades have settled, early
# enough to be inside the league year. Wayback redirects to the nearest capture.
_BOOTSTRAP_STAMP = "20260416"


# The Archive throttles far harder than Basketball-Reference does — a 3s cadence
# gets ~20 teams in before it starts refusing connections outright. Back off and
# retry rather than going faster; this runs once.
_ARCHIVE_DELAY = 10.0
_ARCHIVE_BACKOFF = (15, 45, 90)


ARCHIVE_CACHE = CACHE_DIR / "archive"


def _get_archived(url: str, cache_key: str | None = None) -> str:
    """Fetch through the Archive's throttle, keeping the raw page on disk.

    Caching the HTML rather than only the parsed result is the whole point: the
    first version of this stored just team/player/salary, and adding one more
    column later meant re-fetching all 30 pages through a rate limiter that
    takes half an hour and several retries to satisfy. Pages are immutable
    snapshots, so once captured they never need fetching again — a schema change
    becomes a re-parse.
    """
    if cache_key:
        ARCHIVE_CACHE.mkdir(parents=True, exist_ok=True)
        path = ARCHIVE_CACHE / f"{cache_key}.html"
        if path.exists():
            return path.read_text(encoding="utf-8", errors="replace")

    last: Exception | None = None
    for wait in (0, *_ARCHIVE_BACKOFF):
        if wait:
            time.sleep(wait)
        try:
            page = _get(url)
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            last = exc
            continue
        if cache_key:
            (ARCHIVE_CACHE / f"{cache_key}.html").write_text(page, encoding="utf-8")
        return page
    raise last  # type: ignore[misc]


def refresh_prior_salaries(stamp: str = _BOOTSTRAP_STAMP) -> pd.DataFrame:
    """One-time backfill of the *previous* league year from the Internet Archive.

    Reuses the live parser unchanged — the archived markup is the same page, so
    the salary/option/guarantee extraction is identical and only the first column
    differs. Rows are kept for the archived page's own first season only; the
    later columns are the same forward-looking projection we already have.
    """
    # Resume rather than restart: the throttle means a full sweep may take more
    # than one run, and re-fetching teams we already have just spends the budget
    # that the missing ones need.
    existing = _find_prior_cache()
    frames = [existing] if existing is not None else []
    have = set(existing.team.unique()) if existing is not None else set()
    season = existing.season.iloc[0] if existing is not None and len(existing) else None
    failed = []

    todo = [t for t in BBREF_TEAMS if TEAM_ABBR.get(t, t) not in have]
    if have:
        print(f"  resuming — {len(have)}/30 teams already cached, fetching {len(todo)}")

    for i, team in enumerate(todo):
        if i:
            time.sleep(_ARCHIVE_DELAY)
        url = f"{WAYBACK}/{stamp}/{BASE}/contracts/{team}.html"
        try:
            rows, first = _parse_team(_get_archived(url, f"{team}_{stamp}"), team)
        except (urllib.error.URLError, urllib.error.HTTPError) as exc:
            failed.append((team, exc))
            continue
        if not rows:
            failed.append((team, "no contract rows in the archived page"))
            continue
        season = season or first
        frames.append(pd.DataFrame([r for r in rows if r["season"] == first])
                      [_PRIOR_COLS])

    for team, why in failed:
        print(f"  WARNING: {team} archive fetch failed — {why}")

    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if not df.empty:
        df = df.reindex(columns=_PRIOR_COLS).drop_duplicates(["team", "player"])
        df.to_pickle(CACHE_DIR / f"prior_salaries_{season}.pkl")
        print(f"  refreshed prior_salaries_{season}.pkl: {len(df)} players, "
              f"{df['team'].nunique()}/30 teams")
    return df


def snapshot_prior_salaries(contracts: pd.DataFrame, season: str) -> pd.DataFrame:
    """Freeze this season's salaries so next season can read them as 'prior'.

    The going-forward replacement for the Archive backfill: run it once per
    league year against a fresh pull and the bootstrap never has to happen again.
    """
    df = (contracts[contracts.season == season]
          .reindex(columns=_PRIOR_COLS).reset_index(drop=True))
    df.to_pickle(CACHE_DIR / f"prior_salaries_{season}.pkl")
    print(f"  wrote prior_salaries_{season}.pkl: {len(df)} players")
    return df


def _find_prior_cache() -> pd.DataFrame | None:
    """Whatever prior-salary cache already exists, for resuming a throttled pull."""
    files = sorted(CACHE_DIR.glob("prior_salaries_*.pkl"))
    return pd.read_pickle(files[-1]) if files else None


def load_prior_salaries(season: str) -> pd.DataFrame | None:
    path = CACHE_DIR / f"prior_salaries_{season}.pkl"
    return pd.read_pickle(path) if path.exists() else None


def load_contracts(refresh: bool = False) -> pd.DataFrame | None:
    out = CACHE_DIR / "contracts.pkl"
    if refresh or not out.exists():
        return refresh_contracts()
    return pd.read_pickle(out)


def load_cap_history(refresh: bool = False) -> pd.DataFrame | None:
    out = CACHE_DIR / "salary_cap_history.pkl"
    if refresh or not out.exists():
        return refresh_cap_history()
    return pd.read_pickle(out)


if __name__ == "__main__":
    refresh_cap_history()
    refresh_contracts()


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# BASE          str    basketball-reference.com origin.
# CRAWL_DELAY   float  seconds between requests — robots.txt's Crawl-delay.
# BBREF_TEAMS   list   the 30 franchise codes as basketball-reference spells them.
# TEAM_ABBR    dict   bbref abbr -> stats-endpoint abbr (BRK/PHO/CHO differ).
# contracts.pkl        long frame: team, bbref_id, player, age, season, salary,
#                      option ('player'|'team'|None), guaranteed (bool),
#                      remain_gtd, note.
# salary_cap_history.pkl  season -> cap, 1984-85 onward.
