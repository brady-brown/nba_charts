"""
onoff.py — Per-team stint + shot payload that lets the BROWSER compute any
on/off split live.

Why this exists
---------------
The Lineups page can only show combinations we precomputed above a possession
threshold. That can't answer "what about THESE four guys together?" or "how do
opponents shoot at the rim with and without him?" — the space of combinations is
too large to precompute (~280k per team per scope) and most are tiny samples.

So instead of shipping answers, ship the evidence: every stint (who was on, what
happened) and every shot tagged with the stint it occurred in. ~150KB per team.
The client then computes any combination instantly, including the opponent's shot
profile by zone, with no threshold at all.

Payload shape (per team, per scope)
-----------------------------------
    roster : [{id, n}]                      index-addressable
    stints : flat ints, 10 per stint —
             [p0,p1,p2,p3,p4, pts_for, poss_for*10, pts_ag, poss_ag*10, secs]
             pN are roster indices of OUR five on the floor.
             Possessions are stored ×10 as ints (they're fractional — 0.44*FTA).
    shots  : flat ints, 4 per shot —
             [stint_idx, zone_idx, made, off]   off=1 when WE took it, 0 when the
             opponent did (i.e. our defense was on the floor for it).

Everything is filtered identically to nba_rapm (garbage time, min stint poss), so
a 1-man split computed in the browser equals that player's on/off elsewhere.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nba_rapm import filter_garbage_time
from nba_stints import _clock_to_elapsed

from lineups import GARBAGE_MARGIN, GARBAGE_TIME_REMAINING, MIN_STINT_POSS
from zones import ZONE_INDEX, classify


def _shot_elapsed(df: pd.DataFrame) -> np.ndarray:
    """shotchartdetail gives PERIOD + MINUTES/SECONDS_REMAINING; convert to
    seconds-elapsed on the same clock the stints use, via the same helper."""
    return np.array([
        _clock_to_elapsed(int(p), f"PT{int(m)}M{int(s)}.00S")
        for p, m, s in zip(df["PERIOD"], df["MINUTES_REMAINING"], df["SECONDS_REMAINING"])
    ], dtype=float)


def build_payloads(stints_df: pd.DataFrame, shots_df: pd.DataFrame | None,
                   name_lookup: dict, team_map_by_id: dict,
                   *, garbage_time: bool = True) -> dict:
    """{team_id: payload} — stints + stint-tagged shots, ready to serialize."""
    if garbage_time:
        stints_df = filter_garbage_time(
            stints_df, margin=GARBAGE_MARGIN, time_remaining=GARBAGE_TIME_REMAINING)
    total = stints_df["home_poss"] + stints_df["away_poss"]
    stints_df = stints_df[total >= MIN_STINT_POSS].reset_index(drop=True)

    # Prepare shots once: zone + elapsed, keyed by game for the interval lookup.
    shots_by_game: dict = {}
    if shots_df is not None and not shots_df.empty:
        sh = shots_df.dropna(subset=["LOC_X", "LOC_Y"]).copy()
        sh["zone"] = classify(sh["LOC_X"].values, sh["LOC_Y"].values)
        sh = sh[~sh["zone"].isin(["Heave", "Unknown"])]
        sh["elapsed"] = _shot_elapsed(sh)
        sh = sh.dropna(subset=["elapsed"])
        sh["zi"] = sh["zone"].map(ZONE_INDEX).astype(int)
        # GAME_ID arrives zero-padded in one feed and not the other; normalize.
        sh["gid"] = sh["GAME_ID"].astype(str).str.lstrip("0")
        for gid, g in sh.groupby("gid"):
            shots_by_game[gid] = g

    out: dict = {}
    for side, opp in (("home", "away"), ("away", "home")):
        for team_id, tg in stints_df.groupby(f"{side}_team_id"):
            name = team_map_by_id.get(team_id)
            if not name:
                continue
            entry = out.setdefault(int(team_id), {
                "team": name, "team_id": int(team_id),
                "_pids": [], "stints": [], "shots": [],
                "_index": {},          # (game_id, t_start) -> stint index
            })
            pids = entry["_pids"]
            pos = {p: i for i, p in enumerate(pids)}

            for row in tg.itertuples(index=False):
                lineup = sorted(getattr(row, f"{side}_lineup"))
                if len(lineup) != 5:
                    continue
                idxs = []
                for p in lineup:
                    if p not in pos:
                        pos[p] = len(pids); pids.append(p)
                    idxs.append(pos[p])
                si = len(entry["stints"]) // 10
                entry["_index"][(str(row.game_id).lstrip("0"),
                                 float(row.t_start), float(row.t_end))] = si
                entry["stints"] += [
                    *idxs,
                    int(round(getattr(row, f"{side}_pts"))),
                    int(round(getattr(row, f"{side}_poss") * 10)),
                    int(round(getattr(row, f"{opp}_pts"))),
                    int(round(getattr(row, f"{opp}_poss") * 10)),
                    int(round(row.t_end - row.t_start)),
                ]

    # Tag every shot with the stint it happened in, from BOTH teams' perspective:
    # our own shots (off=1) and the opponent's (off=0, i.e. our defense was out
    # there). The latter is what answers "how do opponents shoot with X on".
    for team_id, entry in out.items():
        intervals = sorted(entry["_index"].items(), key=lambda kv: (kv[0][0], kv[0][1]))
        by_game: dict = {}
        for (gid, t0, t1), si in intervals:
            by_game.setdefault(gid, []).append((t0, t1, si))
        for gid, iv in by_game.items():
            iv.sort()
            starts = [x[0] for x in iv]
            g = shots_by_game.get(gid)
            if g is None:
                continue
            for r in g.itertuples(index=False):
                k = np.searchsorted(starts, r.elapsed, side="right") - 1
                if k < 0:
                    continue
                t0, t1, si = iv[k]
                if not (t0 <= r.elapsed <= t1):
                    continue
                entry["shots"] += [si, int(r.zi), int(r.SHOT_MADE_FLAG),
                                   1 if int(r.TEAM_ID) == team_id else 0]

    # Finalize: roster objects, drop internals.
    for team_id, entry in out.items():
        entry["roster"] = [{"id": int(p), "n": str(name_lookup.get(p, p))}
                           for p in entry["_pids"]]
        del entry["_pids"], entry["_index"]
    return out


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# stints_df   DataFrame  raw stints, garbage-time filtered to match nba_rapm.
# shots_by_game dict   game_id (unpadded) -> that game's shots with zone+elapsed.
# entry       dict   one team's payload being accumulated.
# pos         dict   player_id -> roster index (compact stint encoding).
# si          int    stint index (into the flat `stints` array / 10).
# iv          list   (t_start, t_end, stint_idx) per game, sorted for bisect.
