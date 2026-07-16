"""
shots.py — Shot-chart artifacts: zone aggregates + per-team raw coordinates.

Feeds the Shot Charts page. Two deliberate departures from Hog Charts, both
straight out of ARCHITECTURE_REVIEW:

* **B3 — no fat shots-meta.json.** Theirs is 1.2MB and the page only reads
  `slug`/`gp`/`season` out of it (its own comment says the zone stats inside are
  stale). We emit a slim `shots-index.json` (~10KB) plus per-team files, so the
  dropdown costs nothing and zone data always comes from the file being viewed.
* **G4 — zone geometry lives in zones.py only**, mirrored by js/zone-chart.js.

Per-team payload keeps the compact encoding: a flat int array of
[game_index, x, y, made, player_index] quintuples, with names/games listed once.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from build_common import slugify
from zones import ZONE_INDEX, ZONE_NAMES, baselines, classify, zone_records

MIN_PLAYER_FGA = 30      # below this a player's zone chart is noise


def prepare(shots: pd.DataFrame) -> pd.DataFrame:
    """Attach zones and drop unusable rows (heaves, bad coords)."""
    df = shots.copy()
    df = df.dropna(subset=["LOC_X", "LOC_Y"])
    df["zone"] = classify(df["LOC_X"].values, df["LOC_Y"].values)
    df = df[~df["zone"].isin(["Heave", "Unknown"])]
    df["made"] = df["SHOT_MADE_FLAG"].astype(float)
    return df


def league_baselines(df: pd.DataFrame) -> list:
    return baselines(df["made"].values, df["zone"].values)


def build_team_payloads(df: pd.DataFrame, team_map_by_id: dict) -> dict:
    """{team_id: payload} — one per-team file's worth of shot data."""
    # Sequential per-team game index keeps the flat array small (0,1,2… not game ids).
    out = {}
    for team_id, g in df.groupby("TEAM_ID"):
        name = team_map_by_id.get(team_id)
        if not name:
            continue

        games = (g[["GAME_ID", "GAME_DATE"]].drop_duplicates()
                 .sort_values("GAME_DATE").reset_index(drop=True))
        game_pos = {gid: i for i, gid in enumerate(games["GAME_ID"])}

        players = sorted(g["PLAYER_NAME"].dropna().unique().tolist())
        player_pos = {p: i for i, p in enumerate(players)}
        # Parallel id list so the page can show headshots (cdn.nba.com is keyed
        # by player id, and the flat shot array only carries the name index).
        name_to_id = (g.dropna(subset=["PLAYER_NAME"])
                       .drop_duplicates("PLAYER_NAME")
                       .set_index("PLAYER_NAME")["PLAYER_ID"].to_dict())
        player_ids = [int(name_to_id.get(p, 0)) for p in players]

        gi = g["GAME_ID"].map(game_pos).fillna(-1).astype(int).values
        pi = g["PLAYER_NAME"].map(player_pos).fillna(-1).astype(int).values
        flat = np.column_stack([
            gi,
            g["LOC_X"].astype(int).values,
            g["LOC_Y"].astype(int).values,
            g["made"].astype(int).values,
            pi,
        ]).ravel().tolist()

        out[team_id] = {
            "team": name,
            "team_id": int(team_id),
            "slug": slugify(name),
            "gp": int(len(games)),
            "games": [{"id": str(r.GAME_ID), "date": str(r.GAME_DATE)}
                      for r in games.itertuples()],
            "players": players,
            "player_ids": player_ids,
            "shots": flat,
            # Team zone totals, so the default view needs no client-side math.
            "team_zones": zone_records(g["made"].values, g["zone"].values),
            # Per-player zone totals (>= MIN_PLAYER_FGA attempts).
            "player_zones": {
                p: zone_records(pg["made"].values, pg["zone"].values)
                for p, pg in g.groupby("PLAYER_NAME") if len(pg) >= MIN_PLAYER_FGA
            },
            "territory": _territory(g),
        }
    return out


def _territory(g: pd.DataFrame) -> list[dict]:
    """Top scorer in each zone: [{z, n, pts}] — who owns which patch of floor."""
    three = g["zone"].isin({"3PT - Right", "3PT - Right Center", "3PT - Center",
                            "3PT - Left Center", "3PT - Left"})
    pts = g["made"].values * np.where(three.values, 3, 2)
    tmp = g.assign(_pts=pts).dropna(subset=["PLAYER_NAME"])
    out = []
    for zone, zg in tmp.groupby("zone"):
        if zone not in ZONE_INDEX:
            continue
        by_player = zg.groupby("PLAYER_NAME")["_pts"].sum()
        if by_player.empty or by_player.max() <= 0:
            continue
        out.append({"z": ZONE_INDEX[zone], "n": by_player.idxmax(),
                    "pts": int(by_player.max())})
    return out


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# shots        DataFrame  raw shotchartdetail rows (LOC_X/LOC_Y in tenths of a foot).
# df           DataFrame  shots with a `zone` label and float `made`, heaves dropped.
# game_pos     dict   GAME_ID -> sequential per-team game index (compact encoding).
# player_pos   dict   player name -> index into the team's `players` list.
# flat         list   [game_index, x, y, made, player_index] quintuples, raveled.
# MIN_PLAYER_FGA int  attempts a player needs before we publish his zone chart.
