"""
team_stats.py — Per-team box, shooting, four-factor and adjusted-efficiency
stats for one scope. Feeds the Team Stats page (site/net-ratings.html).

Mirrors the current Hog Charts architecture: the page reads one
team-stats-{scope}.json per scope, and **each scope re-solves its own
opponent-adjusted ratings** (via net_ratings.compute_net_ratings) so the
Regular Season / Playoffs / All toggle reflects only that scope's games —
rather than pasting season-long ratings onto a playoff-only box table.

Everything here derives from a single team game log (ingest.load_team_games),
so no extra API calls are needed per scope.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from build_common import rnd
from net_ratings import compute_net_ratings


def _pair_with_opponent(df: pd.DataFrame) -> pd.DataFrame:
    """Attach each team-game's opponent counting stats as *_opp columns."""
    cols = ["GAME_ID", "TEAM_ID", "PTS", "FGM", "FGA", "FG3M", "FG3A",
            "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV_", "PF"]
    g = df[cols].copy()
    m = g.merge(g, on="GAME_ID", suffixes=("", "_opp"))
    m = m[m["TEAM_ID"] != m["TEAM_ID_opp"]]
    return df.merge(m[[c for c in m.columns if c.endswith("_opp")] + ["GAME_ID", "TEAM_ID"]],
                    on=["GAME_ID", "TEAM_ID"], how="left")


def compute_team_stats(team_games: pd.DataFrame, team_map: dict,
                       *, alpha: float = 50.0, adjust: bool = True) -> list[dict]:
    """Return one record per team: identity, record, ratings, box rates,
    shooting splits and four factors — the full Team Stats row.

    adjust : run the ridge SOS opponent adjustment. OFF for the regular season —
             every team plays a near-identical schedule (we measured the SOS
             spread at ±0.8 per 100), so adjusting shuffles teams by noise for no
             signal. ON for the playoffs, where who you face genuinely differs.
    """
    df = team_games.copy()
    df["TOV_"] = df["TOV"] if "TOV" in df.columns else df["TO"]

    # Ratings for THIS scope's games only (adjusted, or raw per-100 if not).
    nr = compute_net_ratings(df, alpha=alpha, adjust=adjust).set_index("team_id")

    df = _pair_with_opponent(df)
    df["POSS"] = df["FGA"] + 0.44 * df["FTA"] + df["TOV_"] - df["OREB"]
    df["POSS_opp"] = df["FGA_opp"] + 0.44 * df["FTA_opp"] + df["TOV__opp"] - df["OREB_opp"]

    out = []
    for tid, g in df.groupby("TEAM_ID"):
        n = len(g)
        s = g.sum(numeric_only=True)
        poss, poss_opp = s["POSS"], s["POSS_opp"]
        r = nr.loc[tid] if tid in nr.index else None
        tm = team_map.get(g["TEAM_ABBREVIATION"].iloc[0], {})

        def per_game(col):
            return rnd(s[col] / n, 1)

        rec = {
            "team":     tm.get("name", g["TEAM_NAME"].iloc[0]),
            "team_id":  int(tid),
            "conf":     tm.get("conf"),
            "record":   f"{int((g['WL'] == 'W').sum())}–{int((g['WL'] == 'L').sum())}",
            "games":    n,
            # --- adjusted efficiency (re-solved for this scope) ---
            "rank":       int(r["rank"])     if r is not None else None,
            "net_eff":    r["net_eff"]       if r is not None else None,
            "off_eff":    r["off_eff"]       if r is not None else None,
            "def_eff":    r["def_eff"]       if r is not None else None,
            "off_rank":   int(r["off_rank"]) if r is not None else None,
            "def_rank":   int(r["def_rank"]) if r is not None else None,
            "sos":        r["sos"]           if r is not None else None,
            "home_court": r["home_court"]    if r is not None else None,
            "pace":       r["pace"]          if r is not None else None,
            # --- box per game ---
            "ppg": per_game("PTS"), "rpg": per_game("REB"), "apg": per_game("AST"),
            "spg": per_game("STL"), "bpg": per_game("BLK"), "tpg": per_game("TOV_"),
            # --- shooting ---
            "fg":   rnd(s["FGM"] / s["FGA"], 3),
            "fg3":  rnd(s["FG3M"] / s["FG3A"], 3),
            "ft":   rnd(s["FTM"] / s["FTA"], 3),
            "efg":  rnd((s["FGM"] + 0.5 * s["FG3M"]) / s["FGA"], 3),
            "ts":   rnd(s["PTS"] / (2 * (s["FGA"] + 0.44 * s["FTA"])), 3),
            "par3": rnd(s["FG3A"] / s["FGA"], 3),
            "ftr":  rnd(s["FTA"] / s["FGA"], 3),
            # --- opponent shooting ---
            "opp_efg":  rnd((s["FGM_opp"] + 0.5 * s["FG3M_opp"]) / s["FGA_opp"], 3),
            "opp_fg3":  rnd(s["FG3M_opp"] / s["FG3A_opp"], 3),
            "opp_par3": rnd(s["FG3A_opp"] / s["FGA_opp"], 3),
            "opp_ftr":  rnd(s["FTA_opp"] / s["FGA_opp"], 3),
            # --- four factors ---
            "tovp":     rnd(100 * s["TOV_"] / poss, 1),
            "opp_tovp": rnd(100 * s["TOV__opp"] / poss_opp, 1),
            "orbp":     rnd(100 * s["OREB"] / (s["OREB"] + s["DREB_opp"]), 1),
            "drbp":     rnd(100 * s["DREB"] / (s["DREB"] + s["OREB_opp"]), 1),
            "astp":     rnd(100 * s["AST"] / s["FGM"], 1),
            "ast_to":   rnd(s["AST"] / s["TOV_"], 2),
            # --- raw efficiency (unadjusted, for contrast with off_eff/def_eff) ---
            "ppp":      rnd(100 * s["PTS"] / poss, 1),
            "opp_ppp":  rnd(100 * s["PTS_opp"] / poss_opp, 1),
        }
        out.append(rec)

    out.sort(key=lambda x: (x["rank"] is None, x["rank"]))
    return out


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# team_games  DataFrame  LeagueGameFinder team game log for ONE scope.
# nr          DataFrame  compute_net_ratings output, indexed by team_id.
# df          DataFrame  game log widened with *_opp opponent columns + POSS.
# s           Series     per-team column sums across that team's games.
# poss        float      team's total offensive possessions in the scope.
# poss_opp    float      opponent possessions faced (defensive possessions).
