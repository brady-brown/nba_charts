"""
hoopsrumors.py — Roster-status facts that the contract grid can only guess at.

Basketball-Reference tells you a contract year *is* an option. It cannot tell
you whether anyone picked it up, and that difference decides whether a player is
roster salary or a cap hold — a $42M question for James Harden alone. Inferring
it from note text got 414 of 416 rows right and needed a hand-written override
for the two it didn't, because the two failing cases are genuinely identical in
the data: Harden and Draymond Green both carry a stale player-option flag, and
only one of them is still a free agent.

Hoops Rumors publishes the answer outright. Two trackers do nearly all the work:

  player/team option decisions — every option with its exact dollar figure and
      an explicit verdict ("Opted out", "Declined", "Exercised")
  free agents by team          — who is *still* unsigned, which is what actually
      separates Harden (listed, Cleveland) from Green (absent — he opted out and
      then re-signed for what the option would have paid)

Together they identify 43.5% of league-wide cap-hold dollars by name; the flat
minimum-salary rule covers another 40.4%, so 83.9% of the hold ledger is
accounted for without guessing. The rest is stale holds on players nobody has
renounced in years (Evan Turner, Ian Mahinmi), which no current-season tracker
will ever list.

This identifies holds. It does not price them — that still needs prior salary
and a rights class. See bird_rights.py.

Access: robots.txt allows everything but /wp-admin/ and query strings, at
Crawl-delay: 1. Pages are resolved through the site's sitemap rather than by
hard-coded URL, because the month lives in the path and a tracker written in
April is indistinguishable from one written in May until you look.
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
PAGE_CACHE = CACHE_DIR / "hoopsrumors"

BASE = "https://www.hoopsrumors.com"
CRAWL_DELAY = 1.0        # robots.txt: User-agent: *, Crawl-delay: 1

_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36")

# Slug -> what it gives us. The year is part of the slug, so these move each
# season; `slug_for` builds them from the season key.
_SLUGS = {
    "player_options": "nba-player-option-decisions-for-{season}",
    "team_options":   "nba-team-option-decisions-for-{season}",
    "free_agents":    "{year}-nba-free-agents-by-team",
    "non_guaranteed": "{season}-non-guaranteed-contracts-by-team",
}

_DECISION = re.compile(
    r"^(?P<player>.+?)\s*\(\$(?P<amount>[\d,]+)\)\s*:?\s*"
    r"(?P<decision>Opted in|Opted out|Exercised|Declined)\b", re.I)

# "Opted out" and "Declined" both mean the option year never became salary.
_RELEASES = {"opted out", "declined"}

_last_fetch = 0.0


def slug_for(kind: str, season_key: str) -> str:
    """('free_agents', '2026-27') -> '2026-nba-free-agents-by-team'."""
    year = season_key.split("-")[0]
    return _SLUGS[kind].format(season=season_key, year=year)


def _get(url: str) -> str:
    global _last_fetch
    if (wait := CRAWL_DELAY - (time.monotonic() - _last_fetch)) > 0:
        time.sleep(wait)
    req = urllib.request.Request(url, headers={
        "User-Agent": _UA,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    })
    with urllib.request.urlopen(req, timeout=60) as resp:
        page = resp.read().decode("utf-8", errors="replace")
    _last_fetch = time.monotonic()
    return page


_sitemap_memo: dict[int, list[str]] = {}


def _sitemap_urls(years: tuple[int, ...]) -> list[str]:
    """Post URLs for the given years, fetched at most once per process.

    Three trackers resolved back to back would otherwise pull the same three
    sitemaps three times over.
    """
    urls: list[str] = []
    for year in years:
        if year not in _sitemap_memo:
            try:
                xml = _get(f"{BASE}/sitemap-posttype-post.{year}.xml")
            except (urllib.error.URLError, urllib.error.HTTPError):
                _sitemap_memo[year] = []
                continue
            _sitemap_memo[year] = re.findall(r"<loc>([^<]*)</loc>", xml)
        urls += _sitemap_memo[year]
    return urls


def _candidate_years(season_key: str) -> tuple[int, ...]:
    """Sitemap years worth searching for a tracker about `season_key`.

    Publication date has little to do with the season a tracker covers. The
    2026 free agent list went up in August *2025*, a full league year ahead of
    the class it describes, while the option decisions were written in the
    spring of 2026 as they happened. Searching the season's own year plus the
    one on either side catches both without hard-coding a month.
    """
    start = int(season_key.split("-")[0])
    return (start - 1, start, start + 1)


def resolve(slug: str, season_key: str) -> str | None:
    """Full URL for a slug, found via the sitemap.

    The publication month is in the path (/2026/04/...), so guessing it wrongly
    404s — and the month a tracker was first written isn't predictable. Looking
    it up costs one sitemap fetch per year and never goes stale.
    """
    for url in _sitemap_urls(_candidate_years(season_key)):
        if url.rsplit("/", 1)[-1] == f"{slug}.html":
            return url
    return None


def fetch(slug: str, season_key: str, refresh: bool = False) -> str | None:
    """Cached tracker page. Written to disk so a parser change is a re-parse."""
    PAGE_CACHE.mkdir(parents=True, exist_ok=True)
    path = PAGE_CACHE / f"{slug}.html"
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8", errors="replace")

    url = resolve(slug, season_key)
    if url is None:
        print(f"  WARNING: no sitemap entry for {slug}")
        return None
    page = _get(url)
    path.write_text(page, encoding="utf-8")
    return page


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def _body(page: str) -> str:
    i = page.find("entry-content")
    return page[i:page.find("</article>", i)] if i >= 0 else page


def _text(fragment: str) -> str:
    return " ".join(html.unescape(re.sub("<[^>]+>", " ", fragment)).split())


def _sections(body: str) -> list[tuple[str, str]]:
    """Split an article into (heading, html) pairs.

    Both trackers group by team, but not at the same heading level — the free
    agent list uses <h2> and the option lists <h4> — so this matches any of
    them rather than pinning a level that would silently return nothing.
    """
    parts = re.split(r"<h[1-6][^>]*>(.*?)</h[1-6]>", body, flags=re.S)
    out = []
    for i in range(1, len(parts) - 1, 2):
        out.append((_text(parts[i]), parts[i + 1]))
    return out


def _team_lookup() -> dict[str, str]:
    """Full team name -> abbreviation, for reading the headings."""
    from build_common import build_team_map

    out = {}
    for abbr, meta in build_team_map().items():
        out[meta["name"].lower()] = abbr
    # nba_api calls them "LA Clippers"; prose usually doesn't.
    out.setdefault("los angeles clippers", "LAC")
    return out


def option_decisions(season_key: str, refresh: bool = False) -> pd.DataFrame:
    """Every 2026-27 option and what was done with it.

    Columns: team, player, amount, kind ('player'|'team'), decision, released.
    `released` is the one downstream actually branches on — an option that was
    declined or opted out of never becomes salary, so the player is a cap hold.
    """
    teams = _team_lookup()
    rows = []

    for kind in ("player_options", "team_options"):
        page = fetch(slug_for(kind, season_key), season_key, refresh=refresh)
        if page is None:
            continue
        for heading, chunk in _sections(_body(page)):
            team = teams.get(heading.lower())
            if team is None:
                continue
            for li in re.findall(r"<li[^>]*>(.*?)</li>", chunk, re.S):
                m = _DECISION.match(_text(li))
                if not m:
                    continue
                decision = m.group("decision").lower()
                rows.append({
                    "team":     team,
                    "player":   m.group("player").strip(),
                    "amount":   int(m.group("amount").replace(",", "")),
                    "kind":     "player" if kind == "player_options" else "team",
                    "decision": decision,
                    "released": decision in _RELEASES,
                })

    return pd.DataFrame(rows)


def free_agents(season_key: str, refresh: bool = False) -> pd.DataFrame:
    """Players still unsigned, by team — the cap-hold population.

    Being on this list is what distinguishes a declined option that left the
    player a free agent from one where he re-signed. The tracker is maintained
    through the offseason, so a player who signs drops off it.

    Columns: team, player, restricted, two_way.
    """
    page = fetch(slug_for("free_agents", season_key), season_key, refresh=refresh)
    if page is None:
        return pd.DataFrame()

    teams = _team_lookup()
    rows = []
    for heading, chunk in _sections(_body(page)):
        team = teams.get(heading.lower())
        if team is None:
            continue
        for li in re.findall(r"<li[^>]*>(.*?)</li>", chunk, re.S):
            entry = _text(li)
            if not entry:
                continue
            # Trailing parentheticals are status tags, not part of the name.
            name = re.sub(r"\s*\(.*", "", entry).strip()
            if not name:
                continue
            rows.append({
                "team":       team,
                "player":     name,
                "restricted": "RFA" in entry,
                "two_way":    "two-way" in entry.lower(),
            })
    return pd.DataFrame(rows)


def non_guaranteed(season_key: str, refresh: bool = False) -> pd.DataFrame:
    """Players without fully guaranteed salaries, by team.

    The column that matters is `exhibit_10`. An Exhibit 10 is a one-year
    minimum camp deal that converts to a two-way or gets waived before the
    season; it does not count toward team salary, but Basketball-Reference
    lists it like any other contract. Those rows were the single largest
    remaining error in our active payroll — Boston's entire $2,715,526 gap was
    Tucker DeVries and Milos Uzan, both on Exhibit 10s at the rookie minimum.

    The tracker marks them with a trailing asterisk, which is the only place
    that distinction is published in machine-readable form.

    Columns: team, player, exhibit_10, partially_guaranteed.
    """
    page = fetch(slug_for("non_guaranteed", season_key), season_key, refresh=refresh)
    if page is None:
        return pd.DataFrame()

    teams = _team_lookup()
    rows = []
    for heading, chunk in _sections(_body(page)):
        team = teams.get(heading.lower())
        if team is None:
            continue
        for li in re.findall(r"<li[^>]*>(.*?)</li>", chunk, re.S):
            entry = _text(li)
            if not entry or entry.lower().startswith("none"):
                continue
            rows.append({
                "team":       team,
                "player":     re.sub(r"\s*[*(].*", "", entry).strip(),
                "exhibit_10": "*" in entry,
                "partially_guaranteed": "partial" in entry.lower(),
            })
    return pd.DataFrame(rows)


def refresh_all(season_key: str) -> dict[str, pd.DataFrame]:
    """Pull both trackers and cache the parsed frames."""
    out = {
        "option_decisions": option_decisions(season_key, refresh=True),
        "free_agents":      free_agents(season_key, refresh=True),
        "non_guaranteed":   non_guaranteed(season_key, refresh=True),
    }
    for name, df in out.items():
        if df.empty:
            print(f"  WARNING: {name} parsed empty")
            continue
        df.to_pickle(CACHE_DIR / f"hr_{name}_{season_key}.pkl")
        print(f"  hr_{name}_{season_key}.pkl: {len(df)} rows, "
              f"{df['team'].nunique()} teams")
    return out


def load(name: str, season_key: str) -> pd.DataFrame | None:
    path = CACHE_DIR / f"hr_{name}_{season_key}.pkl"
    return pd.read_pickle(path) if path.exists() else None


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    args = ap.parse_args()

    data = refresh_all(args.season)
    od = data["option_decisions"]
    if not od.empty:
        print("\ndecisions by type:")
        print(od.groupby(["kind", "decision"]).size().to_string())
        print("\nlargest options released (these become cap holds):")
        rel = od[od.released].sort_values("amount", ascending=False).head(8)
        print(rel[["team", "player", "amount", "kind"]].to_string(index=False))


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# _SLUGS       dict  tracker key -> slug template, formatted per season.
# _DECISION    regex "Name ($1,234,567): Opted out" -> player/amount/decision.
# _RELEASES    set   decisions meaning the option year never became salary.
# option_decisions()  team, player, amount, kind, decision, released.
# free_agents()       team, player, restricted, two_way — the hold population.
