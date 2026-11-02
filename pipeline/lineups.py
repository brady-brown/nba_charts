"""
lineups.py — N-man lineup combination stats from stints.

Feeds the Lineups page. For every stint the 5 players on the floor are expanded
into all their k-player sub-combinations (k = 1,2,3,4,5) and that stint's points
and possessions are attributed to each. A "1-man lineup" is therefore exactly
that player's on-court team rating.

Two deliberate differences from Hog Charts:

1. **4-man units are included.** Their build_lineups skipped combinations(4)
   with no stated reason (ARCHITECTURE_REVIEW D3 flags it as an open question).
   We're greenfield, so there's no cost to having them.

2. **AST/TOV/REB/STL/BLK per-100 come from the same stints.** PBP V3 exposes no
   assist/steal/block id columns, so nba_stints parses them from the description
   text ("... (Melton 1 AST)", "Dunn STEAL (1 STL)"). Validated against official
   box scores over 25 games: STL/TOV/BLK 100% exact, AST 98%, REB 96% (misses
   are off-by-one from events landing outside an interval boundary).

Because these combos come from the SAME stints nba_rapm consumes, a 1-man row
here agrees with that player's on/off by construction. Hog Charts runs two
independent stint engines and their Lineups and on/off disagree by design (G2).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nba_lineup import _flat_stints          # reuse the canonical stint restacker
from nba_rapm import filter_garbage_time

SIZES = (1, 2, 3, 4, 5)

# Box counting stats carried through from the stints (see nba_lineup._BOX_STATS).
BOX_STATS = ("ast", "reb", "tov", "stl", "blk")

# These MUST match nba_rapm.compute_rapm's defaults. Sharing the stint engine is
# not enough to make a 1-man lineup agree with that player's on/off — the same
# *filters* have to run too. Verified: without garbage-time filtering only 32% of
# players agreed within 0.1; with it, they line up (bench players play most of
# their minutes in garbage time, so they were the ones drifting).
GARBAGE_MARGIN = 20.0
GARBAGE_TIME_REMAINING = 300.0
MIN_STINT_POSS = 0.5

# Minimum possessions for a combo to be published, per size. Small samples make
# per-100 ratings meaningless; thresholds scale with how many games the scope has.
MIN_POSS_FULL = {1: 500, 2: 400, 3: 300, 4: 200, 5: 100}   # 82-game scopes
MIN_POSS_SHORT = {1: 100, 2: 75, 3: 50, 4: 40, 5: 25}      # playoffs
# Games (most-played team) a scope needs before those thresholds apply in full.
# Every finished season and playoff run clears it (a finalist plays 16+), so
# scaling only bites in the opening weeks — where a 500-possession cut on a
# 2-game sample would publish nothing at all.
FULL_THRESH_GAMES = 16


def scaled_min_poss(base: dict, stints_df: pd.DataFrame) -> dict:
    """`base` shrunk in proportion to games played, floored at 1 possession."""
    games = pd.concat([
        stints_df[["game_id", side]].set_axis(["game_id", "team_id"], axis=1)
        for side in ("home_team_id", "away_team_id")]).drop_duplicates()
    max_gp = games.groupby("team_id").size().max()
    scale = min(1.0, max_gp / FULL_THRESH_GAMES) if pd.notna(max_gp) else 1.0
    return {k: max(1, round(v * scale)) for k, v in base.items()}


def _label(pids, name_lookup) -> str:
    """Compact lineup label: sorted last names (matches Hog Charts' convention)."""
    return ", ".join(sorted(
        str(name_lookup.get(p, p)).split()[-1] for p in pids
    ))


def _presence(team_stints: pd.DataFrame, roster: list[int]) -> np.ndarray:
    """(stints x roster) bool matrix — was this player on the floor for this stint?"""
    pos = {p: i for i, p in enumerate(roster)}
    M = np.zeros((len(team_stints), len(roster)), dtype=bool)
    for s_i, lu in enumerate(team_stints["lineup"].values):
        for p in lu:
            j = pos.get(p)
            if j is not None:
                M[s_i, j] = True
    return M


def compute_combo_stats(stints_df: pd.DataFrame, name_lookup: dict,
                        *, sizes=SIZES, min_poss: dict | None = None,
                        garbage_time: bool = True) -> dict:
    """Aggregate every k-man combination's on-court ratings.

    Applies the same garbage-time and short-stint filters as
    nba_rapm.compute_rapm, so a 1-man row equals that player's on/off.

    Returns {team_id: {size_str: [record, ...]}} sorted by NetRtg desc, where a
    record is {Combo, Mins, Poss, NetRtg, ORtg, DRtg, Pace}.
    """
    min_poss = min_poss or MIN_POSS_FULL

    if garbage_time:
        before = len(stints_df)
        stints_df = filter_garbage_time(
            stints_df, margin=GARBAGE_MARGIN, time_remaining=GARBAGE_TIME_REMAINING)
        print(f"    dropped {before - len(stints_df):,} garbage-time stints")
    total = stints_df["home_poss"] + stints_df["away_poss"]
    stints_df = stints_df[total >= MIN_STINT_POSS]

    flat = _flat_stints(stints_df)

    box = [s for s in BOX_STATS if f"{s}_for" in flat.columns]
    n_box = len(box)

    # (team_id, size, combo) -> [pts_for, poss_for, pts_ag, poss_ag, minutes, *box]
    acc: dict = defaultdict(lambda: [0.0] * (5 + n_box))

    box_cols = [flat[f"{s}_for"].values for s in box]
    for i, (team_id, lineup, pf, pof, pa, poa, mins) in enumerate(zip(
        flat["team_id"].values, flat["lineup"].values,
        flat["pts_for"].values, flat["poss_for"].values,
        flat["pts_against"].values, flat["poss_against"].values,
        flat["minutes"].values,
    )):
        players = tuple(sorted(lineup))
        if len(players) != 5:
            continue                       # guard: only true 5v5 stints
        bvals = [c[i] for c in box_cols]
        for k in sizes:
            for combo in combinations(players, k):
                a = acc[(int(team_id), k, combo)]
                a[0] += pf; a[1] += pof; a[2] += pa; a[3] += poa; a[4] += mins
                for j, bv in enumerate(bvals):
                    a[5 + j] += bv

    # Keep only combos that clear the sample threshold, then compute their OFF
    # splits. Doing it in this order matters: there are ~280k possible combos but
    # only ~25k publishable ones, so the expensive per-combo mask runs 10x less.
    kept: dict = defaultdict(list)
    for (team_id, k, combo), vals in acc.items():
        pf, pof, pa, poa, mins = vals[:5]
        total_poss = pof + poa
        if total_poss < min_poss.get(k, 0) or mins <= 0 or pof <= 0 or poa <= 0:
            continue
        kept[team_id].append((k, combo, vals))

    out: dict = defaultdict(lambda: defaultdict(list))
    for team_id, rows in kept.items():
        team_stints = flat[flat["team_id"] == team_id]
        roster = sorted({p for _, combo, _ in rows for p in combo})
        rpos = {p: i for i, p in enumerate(roster)}
        M = _presence(team_stints, roster)
        t_pf = team_stints["pts_for"].values
        t_pof = team_stints["poss_for"].values
        t_pa = team_stints["pts_against"].values
        t_poa = team_stints["poss_against"].values
        t_min = team_stints["minutes"].values

        for k, combo, vals in rows:
            pf, pof, pa, poa, mins = vals[:5]
            total_poss = pof + poa
            ortg = pf / pof * 100
            drtg = pa / poa * 100

            # OFF = possessions where NONE of this unit's players were on the
            # floor. For a 1-man row that's exactly the player's on/off split;
            # for bigger units it answers "how does the team look without them".
            cols = [rpos[p] for p in combo]
            off_mask = ~M[:, cols].any(axis=1)
            o_pof, o_poa = t_pof[off_mask].sum(), t_poa[off_mask].sum()
            if o_pof > 0 and o_poa > 0:
                off_o = t_pf[off_mask].sum() / o_pof * 100
                off_d = t_pa[off_mask].sum() / o_poa * 100
                off_net = off_o - off_d
            else:
                off_o = off_d = off_net = None

            rec = {
                "p":      list(combo),                 # player ids -> faces + links
                "Combo":  _label(combo, name_lookup),  # last-name label for search
                "Mins":   round(mins, 1),
                "Poss":   round(total_poss, 1),
                "NetRtg": round(ortg - drtg, 1),
                "ORtg":   round(ortg, 1),
                "DRtg":   round(drtg, 1),
                # Pace is possessions per 48 min for ONE team. total_poss counts
                # both ends of the floor, so halve it — else pace reads ~200.
                "Pace":   round((total_poss / 2) / mins * 48, 1),
                # --- team without this unit ---
                "OffNetRtg": round(off_net, 1) if off_net is not None else None,
                "OffORtg":   round(off_o, 1) if off_o is not None else None,
                "OffDRtg":   round(off_d, 1) if off_d is not None else None,
                "OffPoss":   round(float(o_pof + o_poa), 1),
                "OffMins":   round(float(t_min[off_mask].sum()), 1),
                # On minus Off — the unit's swing. For 1-man this equals ON_OFF.
                "Diff":      round((ortg - drtg) - off_net, 1) if off_net is not None else None,
            }
            for j, s in enumerate(box):
                denom = poa if s in ("stl", "blk") else pof
                rec[f"{s.upper()}_100"] = round(vals[5 + j] / denom * 100, 1) if denom > 0 else None
            out[team_id][str(k)].append(rec)

    for team_id in out:
        for k in out[team_id]:
            out[team_id][k].sort(key=lambda r: -r["NetRtg"])
    return {t: dict(v) for t, v in out.items()}


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# stints_df    DataFrame  raw stints from nba_stints.build_stints.
# flat         DataFrame  one row per team-perspective stint (_flat_stints).
# acc          dict   (team_id, size, combo) -> [pts_for, poss_for, pts_ag, poss_ag, mins].
# players      tuple  the 5 player ids on the floor for a stint, sorted.
# total_poss   float  combined offensive + defensive possessions (the sample size).
# MIN_POSS_*   dict   size -> minimum possessions to publish a combo.
