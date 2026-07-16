"""
points_resp.py — "Points Responsible": of the points a team scores while a
player is on the floor, the share he personally scored or assisted.

    resp% = (points he SCORED + FG value of baskets he ASSISTED)
            ----------------------------------------------------
            (team points scored while he was on the floor)

A player can't assist his own make, so scored/assisted never double-count for
one player. They DO overlap across players (scorer and assister both get the
bucket), so a team's column sums past 100% — that's intended: it measures
involvement, not a partition.

THE ASSIST PROBLEM
------------------
playbyplayv3 has no assist/steal/block id columns, and PlayByPlayV2 — which had
PLAYER2_ID = assister — is dead (the NBA API returns empty JSON for it now). The
assister exists only as text: "Podziemski 27' 3PT Pullup Jump Shot (3 PTS)
(Melton 1 AST)".

So we resolve it against the five players we KNOW are on the floor from the stint
engine, which makes it a 5-way match instead of a league-wide one:

  1. Name match, handling the two formats the feed actually uses —
     suffixes  ("Payton II"  -> Gary Payton II)
     abbreviated first names ("St. Curry" -> Stephen Curry, NOT Seth Curry)
  2. If two on-court teammates still match (OKC really does have Jalen Williams
     AND Jaylin Williams), fall back to the running per-player assist tally the
     description carries: "... 4 AST)" is that player's 4th assist of the game.

Anything still ambiguous is left unattributed and counted, so the coverage number
is honest rather than silently wrong.

CONSISTENCY
-----------
Numerator and denominator are computed over the SAME garbage-time-filtered
stints as RAPM/on-off. Mixing an unfiltered numerator with a filtered
denominator would quietly inflate bench players — the same trap that made the
1-man lineups disagree with on/off before the filters were matched.
"""

from __future__ import annotations

import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nba_rapm import filter_garbage_time
from nba_stints import _clock_to_elapsed, get_pbp

from lineups import GARBAGE_MARGIN, GARBAGE_TIME_REMAINING, MIN_STINT_POSS

# "(Melton 1 AST)" / "(Payton II 3 AST)" / "(St. Curry 2 AST)".
# [^()]+? so it can't swallow the preceding "(3 PTS)" group.
_AST_RE = re.compile(r"\(([^()]+?)\s+(\d+)\s+AST\)")


def _norm(s: str) -> str:
    """Lowercase, strip accents — 'Dončić' and 'Doncic' must match."""
    s = unicodedata.normalize("NFKD", str(s))
    return "".join(c for c in s if not unicodedata.combining(c)).lower().strip()


def _matches(desc_name: str, full_name: str) -> bool:
    """Does this PBP assist name refer to this player?

    The feed writes the assister as everything-after-the-first-name, abbreviating
    the first name only when it needs to disambiguate:
        "Horford"    -> Al Horford          (plain)
        "Payton II"  -> Gary Payton II      (suffix, so last token is "II")
        "St. Curry"  -> Stephen Curry       (and must NOT match Seth Curry)
    """
    d, f = _norm(desc_name), _norm(full_name)
    if not d or not f:
        return False
    if f.endswith(d):
        return True
    parts = desc_name.split()
    if len(parts) >= 2 and parts[0].endswith("."):
        pre = _norm(parts[0].rstrip("."))          # "St." -> "st"
        rest = _norm(" ".join(parts[1:]))          # "Curry"
        # The abbreviated first name is the whole point: it's what separates
        # Stephen ("St.") from Seth ("Se."), so require the prefix to match too.
        if f.endswith(rest) and f.startswith(pre):
            return True
    return False


def compute_points_resp(stints_df: pd.DataFrame, name_lookup: dict,
                        *, garbage_time: bool = True, min_pts: float = 200.0):
    """Return (records, coverage) where records = [{id, resp, scored, assisted,
    on_pts}] and coverage describes how many assists we could attribute."""
    if garbage_time:
        stints_df = filter_garbage_time(
            stints_df, margin=GARBAGE_MARGIN, time_remaining=GARBAGE_TIME_REMAINING)
    tot = stints_df["home_poss"] + stints_df["away_poss"]
    stints_df = stints_df[tot >= MIN_STINT_POSS]

    # ── Denominator: team points scored while each player was on the floor ──
    on_pts: dict = defaultdict(float)
    for side in ("home", "away"):
        for lineup, pts in zip(stints_df[f"{side}_lineup"], stints_df[f"{side}_pts"]):
            for p in lineup:
                on_pts[p] += float(pts)

    # Per-game interval index so each scoring event lands in a kept stint.
    by_game: dict = defaultdict(list)
    for r in stints_df.itertuples(index=False):
        by_game[str(r.game_id)].append(
            (float(r.t_start), float(r.t_end), r.home_team_id, r.away_team_id,
             r.home_lineup, r.away_lineup))
    for g in by_game.values():
        g.sort()

    scored: dict = defaultdict(float)
    assisted: dict = defaultdict(float)
    ast_seen: dict = defaultdict(int)      # per-game running tally, for tie-breaks
    n_ast = n_hit = n_tie = 0

    for gid, ivs in by_game.items():
        try:
            pbp = get_pbp(gid)
        except Exception:
            continue
        if pbp is None or pbp.empty:
            continue
        starts = [iv[0] for iv in ivs]
        ast_seen.clear()

        for row in pbp.sort_values("actionNumber").itertuples(index=False):
            atype = str(row.actionType)
            if atype not in ("Made Shot", "Free Throw"):
                continue
            desc = str(getattr(row, "description", "") or "")
            if atype == "Free Throw" and "MISS" in desc.upper():
                continue
            elapsed = _clock_to_elapsed(row.period, row.clock)
            if elapsed is None:
                continue

            k = np.searchsorted(starts, elapsed, side="right") - 1
            if k < 0:
                continue
            t0, t1, hid, aid, hl, al = ivs[k]
            if not (t0 <= elapsed <= t1):
                continue                    # garbage time, or between stints

            try:
                tid = int(row.teamId); pid = int(row.personId)
            except (TypeError, ValueError):
                continue
            on_court = hl if tid == hid else (al if tid == aid else None)
            if on_court is None:
                continue

            pts = float(row.shotValue) if atype == "Made Shot" and row.shotValue else 1.0
            scored[pid] += pts

            if atype != "Made Shot":
                continue
            m = _AST_RE.search(desc)
            if not m:
                continue
            n_ast += 1
            desc_name, tally = m.group(1).strip(), int(m.group(2))

            # Only the four teammates on the floor with him can have assisted.
            cands = [p for p in on_court
                     if p != pid and _matches(desc_name, name_lookup.get(p, ""))]
            if len(cands) == 1:
                who = cands[0]
            elif len(cands) > 1:
                # Same surname on the floor together (Jalen vs Jaylin Williams).
                # The description's running tally is that player's Nth assist.
                n_tie += 1
                who = next((p for p in cands if ast_seen[p] + 1 == tally), None)
                if who is None:
                    continue
            else:
                continue
            ast_seen[who] += 1
            assisted[who] += pts
            n_hit += 1

    records = []
    for pid, denom in on_pts.items():
        if denom < min_pts:
            continue
        num = scored.get(pid, 0.0) + assisted.get(pid, 0.0)
        records.append({
            "id": int(pid),
            "resp": round(100.0 * num / denom, 1),
            "scored_sh": round(100.0 * scored.get(pid, 0.0) / denom, 1),
            "ast_sh": round(100.0 * assisted.get(pid, 0.0) / denom, 1),
            "on_pts": int(round(denom)),
        })
    records.sort(key=lambda r: -r["resp"])
    coverage = {"assists_seen": n_ast, "attributed": n_hit,
                "pct": round(100.0 * n_hit / n_ast, 2) if n_ast else None,
                "surname_ties": n_tie}
    return records, coverage


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# on_pts    dict  player_id -> team points scored while he was on the floor.
# scored    dict  player_id -> points he personally scored.
# assisted  dict  player_id -> FG value of baskets he set up.
# ast_seen  dict  player_id -> running assist tally within the current game;
#                 the tie-breaker when two on-court teammates share a surname.
# by_game   dict  game_id -> sorted (t_start, t_end, home_id, away_id, hl, al).
# coverage  dict  how many assists we saw vs. actually attributed (honesty check).
