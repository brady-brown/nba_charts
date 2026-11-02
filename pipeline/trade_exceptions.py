"""
trade_exceptions.py — Derive traded player exceptions instead of copying them.

A TPE is the one cap-sheet component that is genuinely *computed* rather than
reported: when a team over the cap sends out more salary than it takes back, it
banks the difference as an exception it can use for a year. That makes it the
one gap we can close from rules and public facts alone, without a vendor.

The inputs are a trade log and a salary table, and both are already ours:

  Hoops Rumors' trade posts group each deal under its date and list one line per
  team ("Hornets acquire Xavier Tillman Sr. and cash ($3.5MM)"), linking every
  traded player to his Basketball-Reference page. That link carries the bbref id,
  which is the same key contracts.py stores — so teams and players join exactly,
  with no name normalization anywhere.

  Salaries come from the prior-season snapshot for in-season trades and the
  current grid for offseason ones.

MEASURED against a published list of 61 live exceptions: 9 reproduced exactly,
7 produced that aren't on it, 52 missed. So this is NOT a ledger — read the
numbers before trusting it as one.

What it does get is exact. Every clean case lands to the dollar:

    Xavier Tillman Sr.  $2,546,675   Josh Minott   $2,378,870
    Kobe Bufkin         $4,503,720

which confirms the rule and the plumbing. The gap is entirely in trade
structures this deliberately refuses to guess at:

  * three-plus-team deals (10 of 88) — the log records who *received* each
    player and never who sent him, which is a sound inference with two teams and
    a disastrous one with three, where players move between the other two clubs
    without touching this one. Counting those invented $90M exceptions.
  * deals where salary came back — whether any residue banks as an exception
    depends on the team's cap position that day and how the deal was papered,
    neither of which this data settles. Most of the missed volume is here, and
    it's the biggest names: LaMelo Ball $40.8M, Jaren Jackson Jr. $28.9M.
  * sign-and-trades, which size the exception differently. Walker Kessler is the
    tell — we derive $30.2M from his new contract; the real exception is
    $15.05M, so he is a true exception at a wrong amount rather than a phantom.

Treat the output as a high-confidence partial list. It is worth having as a
cross-check and as a floor under "this team has an exception available", but a
complete ledger needs either the missing rules or a licensed source.
"""

from __future__ import annotations

import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

import hoopsrumors as hr

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"

# A TPE expires one year to the day after the trade that created it.
TPE_LIFETIME = timedelta(days=365)

_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July",
     "August", "September", "October", "November", "December"], start=1)}

_DATE = re.compile(r"^(%s)\s+(\d{1,2})(?:,\s*(\d{4}))?$" % "|".join(_MONTHS))

# "<strong>Hornets</strong> acquire ..." — the acquiring team leads every line.
_ACQUIRER = re.compile(r"<strong>\s*(?:<[^>]+>)*\s*([A-Za-z76 ]+?)\s*(?:</[^>]+>)*\s*</strong>\s*(?:will\s+)?acquires?\b",
                       re.I)

# Every traded player is linked to Basketball-Reference; the id is the join key.
_PLAYER = re.compile(r"basketball-reference\.com/players/\w/(\w+)\.htm")


def _nickname_map() -> dict[str, str]:
    """'Hornets' / 'Trail Blazers' -> abbreviation.

    The trade log calls teams by nickname alone, so the full-name lookup used
    elsewhere doesn't apply. Built from the same source to avoid a second
    hand-maintained team table.
    """
    from build_common import build_team_map

    out: dict[str, str] = {}
    for abbr, meta in build_team_map().items():
        name = meta["name"]
        # "Portland Trail Blazers" -> "Trail Blazers"; "Miami Heat" -> "Heat".
        parts = name.split()
        out[parts[-1]] = abbr
        if len(parts) > 2:
            out[" ".join(parts[-2:])] = abbr
    return out


def parse_trades(slug: str, season_key: str, default_year: int) -> list[dict]:
    """Every trade in one log: {date, acquired: {team: [bbref_id, ...]}}.

    Dates head each deal as a bare "February 5" with the year implied by the
    article, so `default_year` supplies it — and a log spanning a calendar
    boundary rolls back to the previous year for the autumn months, since a
    season's "October" precedes its "February".
    """
    page = hr.fetch(slug, season_key)
    if page is None:
        return []
    body = hr._body(page)

    trades: list[dict] = []
    current: date | None = None

    for tag, chunk in re.findall(r"<(p|ul)[^>]*>(.*?)</\1>", body, re.S):
        text = hr._text(chunk)
        if tag == "p":
            if m := _DATE.match(text):
                month = _MONTHS[m.group(1)]
                year = int(m.group(3)) if m.group(3) else default_year
                if m.group(3) is None and month >= 9:
                    year -= 1
                current = date(year, month, int(m.group(2)))
            continue

        acquired: dict[str, list[str]] = {}
        for li in re.findall(r"<li[^>]*>(.*?)</li>", chunk, re.S):
            if hr._text(li).startswith("Note:"):
                continue
            team_m = _ACQUIRER.search(li)
            if not team_m:
                continue
            players = _PLAYER.findall(li)
            acquired.setdefault(team_m.group(1).strip(), []).extend(players)

        if len(acquired) >= 2:
            trades.append({"date": current, "acquired": acquired})

    return trades


def derive(trades: list[dict], salaries: dict[str, int],
           over_cap_only: set[str] | None = None) -> pd.DataFrame:
    """Exceptions a set of trades would generate.

    For each team in each deal, outgoing salary is whatever the *other* teams
    acquired. A team taking back nothing banks one exception per player it sent
    out, which is how they're published; a team taking back less than it sent
    banks the difference as a single exception.
    """
    nick = _nickname_map()
    rows = []

    for trade in trades:
        acquired = trade["acquired"]

        # Two-team deals only. The log records who *received* each player, never
        # who sent him, so "the other side got it" is a sound reading of "we sent
        # it" with two teams and a wrong one with three — in a three-way, players
        # move between the other two clubs without ever touching this one, and
        # counting those as outgoing invents exceptions in the tens of millions.
        # 47 of 57 deals are two-team, so this keeps most of the signal.
        if len(acquired) != 2:
            continue

        for team, incoming_ids in acquired.items():
            abbr = nick.get(team)
            if abbr is None or (over_cap_only is not None and abbr not in over_cap_only):
                continue

            other = next(t for t in acquired if t != team)
            outgoing_ids = acquired[other]

            # Only the clean case: nothing came back. A team that takes salary
            # back is salary-matching, and whether any residue becomes an
            # exception depends on its cap position and how the deal was
            # structured — neither of which this data settles. Every published
            # exception we could check is of this clean form anyway.
            if incoming_ids or not outgoing_ids:
                continue

            expires = trade["date"] + TPE_LIFETIME if trade["date"] else None
            for pid in outgoing_ids:
                if salaries.get(pid):
                    rows.append({"team": abbr, "bbref_id": pid,
                                 "amount": salaries[pid],
                                 "created": trade["date"], "expires": expires})

    return pd.DataFrame(rows)


def salary_lookup(df: pd.DataFrame | None) -> dict[str, int]:
    """bbref_id -> salary, for one season only.

    Deliberately not merged across seasons. An exception is sized on what the
    player was earning *when he was traded*, and a player who is dealt in
    February and signs a bigger deal that summer has two very different figures
    on file. Taking the larger got Josh Minott's exception wrong by $2.1M.
    """
    out: dict[str, int] = {}
    if df is None or df.empty:
        return out
    for r in df.itertuples():
        if r.bbref_id:
            out.setdefault(r.bbref_id, int(r.salary))
    return out


def build(season_key: str = "2026-27") -> pd.DataFrame:
    """Derive every live exception from the logs that can still be in force.

    Each log is paired with the salaries in effect when those trades happened —
    in-season deals against that season's salaries, offseason deals against the
    league year they open. An exception lives a year, so the previous offseason
    still matters.
    """
    from contracts import load_prior_salaries

    start = int(season_key.split("-")[0])
    prior_key = f"{start - 1}-{str(start)[2:]}"

    contracts = pd.read_pickle(CACHE_DIR / "contracts.pkl")
    current = salary_lookup(contracts[contracts.season == season_key])
    prior = salary_lookup(load_prior_salaries(prior_key))

    logs = [
        (f"{start}-nba-offseason-trades", current),      # this summer
        (f"{prior_key}-in-season-nba-trades", prior),    # last season
        (f"{start - 1}-nba-offseason-trades", prior),    # last summer
    ]

    frames, n_trades = [], 0
    for slug, salaries in logs:
        trades = parse_trades(slug, season_key, start)
        n_trades += len(trades)
        frames.append(derive(trades, salaries))

    df = pd.concat([f for f in frames if not f.empty], ignore_index=True) \
        if any(not f.empty for f in frames) else pd.DataFrame()

    if not df.empty:
        # An exception that has run its year is gone.
        today = date.today()
        df = df[df.expires.isna() | (df.expires >= today)]
        df = df.sort_values("amount", ascending=False).reset_index(drop=True)
        df.to_pickle(CACHE_DIR / f"trade_exceptions_{season_key}.pkl")

    print(f"  parsed {n_trades} trades -> {len(df)} live candidate exceptions")
    return df


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    args = ap.parse_args()

    df = build(args.season)
    if not df.empty:
        contracts = pd.read_pickle(CACHE_DIR / "contracts.pkl")
        names = dict(zip(contracts.bbref_id, contracts.player))
        df["player"] = df.bbref_id.map(names)
        print()
        print(df.head(20).to_string(index=False))


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# TPE_LIFETIME  timedelta  one year; how long an exception stays usable.
# _ACQUIRER     regex      "<strong>Hornets</strong> acquire" -> team nickname.
# _PLAYER       regex      the bbref id out of a basketball-reference link.
# parse_trades()           log slug -> [{date, acquired: {team: [bbref_id]}}].
# derive()                 trades + salaries -> candidate exceptions.
