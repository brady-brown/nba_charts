"""
cap_sheet.py — Turn the contract table into a real team cap sheet.

Basketball-Reference publishes a team's payroll as one flat list of players and
dollar figures. A cap sheet is not that: the same column mixes active salary
with dead money owed to players who are no longer on the roster, and the pieces
have to be separated before any of it means anything. Phoenix's 2026-27 payroll
reads $215.8M as published; $23.2M of that is Bradley Beal, Nassir Little and
E.J. Liddell, none of whom play there.

The split is recoverable because the source annotates every player with a note
recording how he arrived, and waived players keep theirs. Splitting on it
reproduces Phoenix's published dead money to the dollar.

What this module does NOT model is listed in `KNOWN_GAPS` and attached to every
sheet it builds. That list is the point: a cap sheet that quietly omits cap
holds looks identical to one that has none, and the difference between those two
is a $26M error on some teams. Downstream pages are expected to surface it.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

import cba as cba_rules
from contracts import TEAM_ABBR


# Dead money is a row whose note says *this* team waived him — which is not the
# same as the note merely saying "Waived". Two shapes appear, and only one is
# about the team whose page we're on:
#
#   "Waived August 27, 2024."          — unattributed; always the current team
#   "Waived by PHO July 16, 2025."     — attributed; dead money only if PHO is us
#
# Both live cases matter. Bradley Beal is carried by Phoenix as "Waived by PHO"
# (Basketball-Reference spells them PHO), and he is $19.4M of their dead money.
# Micah Potter is carried by Portland as "Claimed by POR ... Waived by IND" — he
# is on the active roster, and counting him as dead would move a real player's
# salary to the wrong side of the sheet. Matching bare "Waived" gets Potter
# wrong; excluding every "Waived by" gets Beal wrong. Compare the abbreviation.
_WAIVED = re.compile(r"\bWaived\b(?:\s+by\s+([A-Z]{3}))?")

# A retired player's remaining money is dead too, and the note says so instead of
# "Waived". Cleveland still carries Ricky Rubio at $424,672 — which is their
# entire published dead-money figure, so missing this marker missed all of it.
_RETIRED = re.compile(r"\bRetired\b")

# An option year nobody has picked up doesn't belong in active salary: until it's
# exercised the player is an impending free agent, and what occupies the cap is
# his hold, not the option amount. Basketball-Reference lists the option figure
# regardless, which was the single largest source of over-count on the sheet —
# Harden at $42.3M for Cleveland, Kuminga at $24.3M for Atlanta.
#
# This used to be inferred from note text, which got 414 of 416 rows right and
# needed a hand-written override for the rest. It's now read from Hoops Rumors'
# option-decision trackers, which state the outcome outright. The fallback below
# is only reached when that data hasn't been pulled.
_EXERCISED = re.compile(r"[Oo]ption exercised|[Ee]xercised\s+(?:his\s+)?(?:player\s+|team\s+)?option",
                        re.I)


def _norm(name: str) -> str:
    """Match names across sources: accents and suffixes disagree constantly
    ('Bogdan Bogdanovic' vs 'Bogdan Bogdanović')."""
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    name = re.sub(r"\s+(jr|sr|ii|iii|iv|v)\.?$", "", name.lower().strip().rstrip("."))
    return re.sub(r"[^a-z]", "", name)

# What a team still owes a waived player is usually NOT his contract figure, and
# nothing in the contract grid can tell you the difference. The dominant reason
# turns out not to be buyouts at all but **partial guarantees**: a team waives a
# player before his salary fully guarantees and owes only the guaranteed slice.
# DeRozan's $25.74MM was guaranteed for $10MM; Valanciunas's $10MM for $2MM.
#
# The other mechanism is a negotiated giveback. Caldwell-Pope surrendered exactly
# $3,876,529 to Memphis — precisely what he then earned on his minimum deal with
# Philadelphia — which is set-off achieved by agreement rather than by rule.
#
# Basketball-Reference also drops recently waived players from the grid outright.
# DeRozan, Valanciunas, Jones and Thomas have no contract row at all, so they are
# added to the sheet; Caldwell-Pope and Isaac do have rows and are adjusted.
#
# Every figure below is cited to public reporting, independently of the Spotrac
# comparison that first surfaced the discrepancy — the comparison is a test
# oracle and deliberately never a source. Two are quoted to the exact dollar.
_HR = "https://www.hoopsrumors.com"

DEAD_MONEY_OVERRIDES = {
    #  (season, team, player): (amount owed, why it differs, citation)
    ("2026-27", "MEM", "Kentavious Caldwell-Pope"): (
        17_744_971, "buyout giveback of $3,876,529 — the exact value of the "
                    "minimum deal he signed with PHI",
        f"{_HR}/2026/07/caldwell-pope-to-sign-with-sixers-after-grizzlies-buyout.html"),
    ("2026-27", "ORL", "Jonathan Isaac"): (
        8_000_000,  "$8MM guaranteed of a $14.5MM salary; ORL re-signed him at "
                    "the veteran minimum after he cleared waivers",
        f"{_HR}/2026/07/magic-to-re-sign-jonathan-isaac.html"),
    ("2026-27", "SAC", "DeMar DeRozan"): (
        10_000_000, "$25.74MM salary guaranteed for $10MM only; SAC may yet "
                    "stretch it across three seasons, which would change the hit",
        f"{_HR}/2026/07/kings-to-waive-demar-derozan.html"),
    ("2026-27", "DEN", "Jonas Valanciunas"): (
        2_000_000,  "$10MM salary guaranteed for $2MM; signed a two-year deal "
                    "with Zalgiris Kaunas",
        f"{_HR}/2026/07/nuggets-waiving-jonas-valanciunas.html"),
    ("2026-27", "CHI", "Kam Jones"): (
        1_075_459,  "partial guarantee CHI stayed liable for when he cleared "
                    "waivers unclaimed",
        f"{_HR}/2026/06/bulls-to-guarantee-leonard-miller-waive-kam-jones.html"),
    ("2026-27", "MIL", "Cameron Thomas"): (
        844_607,    "reported as a dead-money cap hit of this exact amount on "
                    "waiver clearance",
        f"{_HR}/2026/03/bucks-waiving-cam-thomas.html"),
}

# Things the sheet is knowingly missing. Carried on every sheet rather than
# documented once here, so a consumer can't render a total without also having
# the caveats in hand.
KNOWN_GAPS = (
    "cap_holds",          # unsigned free agents still on the books — up to $26M/team
    "trade_exceptions",   # TPEs from prior trades; not derivable without trade history
    "unlikely_incentives",
    "trade_bonuses",
)


def _is_dead(note: str | None, team: str) -> bool:
    """Whether this row is dead money on `team`'s books."""
    if not note:
        return False
    if _RETIRED.search(note):
        return True
    m = _WAIVED.search(note)
    if not m:
        return False
    waived_by = m.group(1)
    if waived_by is None:
        return True     # unattributed — the page's own team did it
    return TEAM_ABBR.get(waived_by, waived_by) == team


def _is_unexercised_option(option: str | None, note: str | None) -> bool:
    """Fallback for when the option-decision data isn't loaded — infers from the
    note. Kept because a cap sheet should still build without a network pull,
    but it is strictly worse than `RosterStatus` and is not the normal path."""
    return bool(option) and not _EXERCISED.search(note or "")


class RosterStatus:
    """Who actually opted in, and who is actually still a free agent.

    Two published facts, and both are needed. An option being declined does not
    make the player a cap hold — Draymond Green opted out of $27,678,571 and
    immediately re-signed for the same money, so he is roster salary. James
    Harden's row is identical in every field the contract grid carries, and he
    is a $47M hold. The free agent list is what separates them: Harden appears
    on it, Green doesn't.
    """

    def __init__(self, option_decisions, free_agents, non_guaranteed=None):
        self.released = {
            (r.team, _norm(r.player))
            for r in option_decisions.itertuples() if r.released
        } if option_decisions is not None and len(option_decisions) else set()
        self.free_agents = {
            (r.team, _norm(r.player)) for r in free_agents.itertuples()
        } if free_agents is not None and len(free_agents) else set()
        # Exhibit 10s are one-year minimum camp deals that convert or get waived
        # before the season. They do not count toward team salary, but the
        # contract grid lists them like any other signing.
        self.exhibit_10 = {
            (r.team, _norm(r.player))
            for r in non_guaranteed.itertuples() if r.exhibit_10
        } if non_guaranteed is not None and len(non_guaranteed) else set()

    def __bool__(self) -> bool:
        return bool(self.released or self.free_agents or self.exhibit_10)

    def is_exhibit_10(self, team: str, player: str) -> bool:
        return (team, _norm(player)) in self.exhibit_10

    def is_cap_hold(self, team: str, player: str) -> bool:
        """Released his option AND is still unsigned.

        Note the free agent list tracks *reported* agreements, so it drops a
        player the day a signing is reported, while an official cap sheet keeps
        his hold until the contract is filed. De'Anthony Melton is the live
        example — agreed to a two-year deal on July 1 that Spotrac still carries
        as a $3.45M hold. That's a real lead/lag between two correct sources, not
        an error; Hoops Rumors' roster-count tracker splits "Official" from
        "Reported" and would resolve it if the gap ever matters at scale.
        """
        key = (team, _norm(player))
        return key in self.released and key in self.free_agents

    @classmethod
    def load(cls, season_key: str) -> "RosterStatus":
        import hoopsrumors
        return cls(hoopsrumors.load("option_decisions", season_key),
                   hoopsrumors.load("free_agents", season_key),
                   hoopsrumors.load("non_guaranteed", season_key))


def classify(row, season_key: str, status: RosterStatus | None = None) -> str:
    """Which side of the cap sheet one contract row belongs on."""
    if _is_dead(row.note, row.team):
        return "dead"
    if status:
        if status.is_exhibit_10(row.team, row.player):
            return "exhibit_10"
        return "cap_hold" if status.is_cap_hold(row.team, row.player) else "active"
    if _is_unexercised_option(row.option, row.note):
        return "cap_hold"
    return "active"


def build_cap_sheet(contracts: pd.DataFrame, season_key: str, team: str,
                    status: RosterStatus | None = None) -> dict:
    """One team's cap sheet for one league year.

    Returns raw dollars throughout — rounding is a presentation decision and the
    apron comparisons are exact-dollar tests, so nothing is rounded here.
    """
    cba = cba_rules.season(season_key)
    rows = contracts[(contracts.team == team) & (contracts.season == season_key)]

    kind = (rows.apply(classify, axis=1, season_key=season_key, status=status)
            if len(rows) else rows.assign(k="").k)
    active = rows[kind == "active"]
    dead = rows[kind == "dead"]
    pending = rows[kind == "cap_hold"]
    camp = rows[kind == "exhibit_10"]

    active_total = int(active.salary.sum())
    dead_rows, dead_total = _apply_dead_overrides(dead, season_key, team)

    # Empty-spot charges apply below 12, and only active players count toward
    # that — a waived player occupies cap space but not a roster spot.
    #
    # They also only apply to a team that would otherwise be under the cap. The
    # charge exists to stop a team manufacturing room by carrying nobody; a team
    # already over the cap has no room to manufacture, and adding it there would
    # push their apron math up by a charge the league never assesses. Golden
    # State is the live case — 11 players, and $42M over the cap.
    committed = active_total + dead_total
    charge = (cba_rules.incomplete_roster_charge(cba, len(active))
              if committed < cba.cap else 0)

    # Everything we can actually account for. Deliberately *not* called "team
    # salary": the real figure includes cap holds, which we don't have, so this
    # is a floor on it rather than the thing itself.
    accounted = committed + charge
    tier = cba_rules.apron_tier(cba, accounted)

    return {
        "team":    team,
        "season":  season_key,
        "active":  _player_rows(active),
        "dead":    dead_rows,
        # Players we can *identify* as cap holds but cannot price: the hold is a
        # multiple of the player's PRIOR salary, which a forward-looking contract
        # table doesn't carry. Their option figure is deliberately not summed
        # into anything — it is not what they occupy. Carried so a page can say
        # "and N free agents we haven't valued" instead of silently dropping them.
        "cap_holds_identified": _player_rows(pending),
        # Carried, but excluded from every total — an Exhibit 10 occupies a camp
        # invite, not cap space.
        "exhibit_10": _player_rows(camp),
        "totals": {
            "active":            active_total,
            "dead":              dead_total,
            "roster_charge":     charge,
            "accounted":         accounted,
        },
        "n_active":  len(active),
        "tier":      tier,
        "space": {
            "cap":     cba.cap - accounted,
            "tax":     cba.tax - accounted,
            "apron1":  cba.apron1 - accounted,
            "apron2":  cba.apron2 - accounted,
        },
        # A sheet missing cap holds understates team salary, so every threshold
        # above is a best case. Say so in the data, not just in the docs.
        "accounted_is_lower_bound": True,
        "known_gaps": list(KNOWN_GAPS),
    }


def _apply_dead_overrides(dead: pd.DataFrame, season_key: str,
                          team: str) -> tuple[list[dict], int]:
    """Dead-money rows with set-off/buyout applied and missing players added.

    Returns rows rather than a bare total so a page can show *why* a figure
    differs from the contract — "$8,000,000 (buyout)" reads very differently
    from an unexplained number that doesn't match the player's deal.
    """
    rows = _player_rows(dead)
    seen = {r["player"] for r in rows}

    for r in rows:
        override = DEAD_MONEY_OVERRIDES.get((season_key, team, r["player"]))
        if override:
            r["salary"], r["dead_money_reason"], r["source"] = override

    for (season, tm, player), (amount, reason, source) in DEAD_MONEY_OVERRIDES.items():
        if season == season_key and tm == team and player not in seen:
            rows.append({
                "player": player, "bbref_id": None, "age": None,
                "salary": amount, "option": None, "guaranteed": True,
                "dead_money_reason": reason, "source": source,
            })

    rows.sort(key=lambda r: -r["salary"])
    return rows, sum(r["salary"] for r in rows)


def _player_rows(df: pd.DataFrame) -> list[dict]:
    out = []
    for r in df.sort_values("salary", ascending=False).itertuples(index=False):
        out.append({
            "player":     r.player,
            "bbref_id":   r.bbref_id,
            "age":        r.age,
            "salary":     int(r.salary),
            "option":     r.option,
            "guaranteed": bool(r.guaranteed),
        })
    return out


def build_all(contracts: pd.DataFrame, season_key: str,
              status: RosterStatus | None = None) -> dict[str, dict]:
    """Cap sheets for every team present in the contract table."""
    status = RosterStatus.load(season_key) if status is None else status
    return {t: build_cap_sheet(contracts, season_key, t, status)
            for t in sorted(contracts.team.unique())}


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2026-27")
    args = ap.parse_args()

    df = pd.read_pickle(Path(__file__).resolve().parent.parent / "cache" / "contracts.pkl")
    sheets = build_all(df, args.season)

    cba = cba_rules.season(args.season)
    print(f"{args.season}  cap ${cba.cap:,}  tax ${cba.tax:,}  "
          f"apron1 ${cba.apron1:,}  apron2 ${cba.apron2:,}\n")
    print(f"{'tm':<4} {'active':>14} {'dead':>12} {'chg':>9} "
          f"{'accounted':>14} {'tier':<13} {'to apron1':>13}")
    for t, s in sorted(sheets.items(), key=lambda kv: -kv[1]["totals"]["accounted"]):
        tot = s["totals"]
        print(f"{t:<4} {tot['active']:>14,} {tot['dead']:>12,} "
              f"{tot['roster_charge']:>9,} {tot['accounted']:>14,} "
              f"{s['tier']:<13} {s['space']['apron1']:>13,}")


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# _WAIVED     regex  matches "Waived", capturing the waiving team when the note
#                    names one; dead money only when that team is this one.
# KNOWN_GAPS  tuple  cap-sheet components not modelled, attached to every sheet.
# accounted   int    active + dead + roster charge. A LOWER BOUND on team
#                    salary, since cap holds are missing.
# tier        str    under_cap / over_cap / tax / first_apron / second_apron.
