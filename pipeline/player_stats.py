"""
player_stats.py — Per-player box, shooting, advanced and bio stats for one scope.
Feeds the Player Stats & RAPM page (site/player-stats.html).

Mirrors the current Hog Charts architecture: one player-stats-{scope}.json per
scope with short keys (~40% smaller payload than full column names), and RAPM
kept OUT of this file — the page lazily merges player-impact.json by player id
(their ensureImpact pattern), so the big table paints without waiting on it.

Combining scopes ('all' = Regular Season + Playoffs):
  * Counting/shooting come from Base **Totals**, which sum exactly.
  * Advanced rates (USG%, AST%, REB%, ORtg…) can't be summed, so they're
    minutes-weighted across the season types. Documented approximation; exact
    for the single-season_type scopes, which is what most users look at.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from build_common import rnd

# Advanced rate columns that get minutes-weighted when scopes are combined.
# NOTE: TM_TOV_PCT is deliberately NOT used — it's the *team's* turnover rate
# while the player is on court, not the player's own. Individual TOV% is derived
# exactly from Base totals below instead.
_ADV_COLS = {
    "usg":   "USG_PCT",
    "astp":  "AST_PCT",
    "orbp":  "OREB_PCT",
    "drbp":  "DREB_PCT",
    "trbp":  "REB_PCT",
    "ortg":  "OFF_RATING",
    "drtg":  "DEF_RATING",
    "netrtg": "NET_RATING",
}
# Advanced keys the API returns as 0-1 fractions; scaled to percentages here.
_PCT_ADV = {"usg", "astp", "orbp", "drbp", "trbp"}


def _combine_base(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Sum Base totals across season types (exact)."""
    if len(frames) == 1:
        return frames[0].copy()
    num = ["GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "PF",
           "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB"]
    df = pd.concat(frames, ignore_index=True)
    agg = {c: "sum" for c in num if c in df.columns}
    keep = df.groupby("PLAYER_ID").agg(agg).reset_index()
    ident = (df.sort_values("GP", ascending=False)
               .drop_duplicates("PLAYER_ID")[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID",
                                              "TEAM_ABBREVIATION"]])
    return keep.merge(ident, on="PLAYER_ID", how="left")


def _combine_adv(frames: list[pd.DataFrame], base_frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Minutes-weight advanced rates across season types."""
    if len(frames) == 1:
        return frames[0].copy()
    # Attach each season type's minutes as the weight.
    parts = []
    for adv, base in zip(frames, base_frames):
        m = base[["PLAYER_ID", "MIN"]].rename(columns={"MIN": "_w"})
        parts.append(adv.merge(m, on="PLAYER_ID", how="left"))
    df = pd.concat(parts, ignore_index=True)
    df["_w"] = df["_w"].fillna(0.0)

    cols = [c for c in _ADV_COLS.values() if c in df.columns]

    def wavg(g):
        w = g["_w"].values
        out = {}
        for c in cols:
            v = g[c].values.astype(float)
            ok = np.isfinite(v) & (w > 0)
            out[c] = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
        return pd.Series(out)

    return df.groupby("PLAYER_ID").apply(wavg, include_groups=False).reset_index()


def team_defense_aggregates(scope_games: pd.DataFrame | None) -> dict[int, dict]:
    """Per-team season totals needed for STL%/BLK%: the team's own minutes and
    its opponents' possessions / 2-point attempts.

    Keyed by TEAM_ID. Aggregated over whatever games are passed in, so the 'all'
    scope combines Regular Season + Playoffs by passing both game logs.
    STL% and BLK% use the Basketball-Reference formulas, which measure a player's
    events against how much the *opponent* did while he was available to defend.
    """
    if scope_games is None or scope_games.empty:
        return {}
    df = scope_games.copy()
    tov = "TOV" if "TOV" in df.columns else "TO"
    cols = ["GAME_ID", "TEAM_ID", "MIN", "FGA", "FG3A", "FTA", "OREB", tov]
    g = df[cols].rename(columns={tov: "TOV"})
    # Pair each team-game with its opponent's box to read opponent possessions.
    m = g.merge(g, on="GAME_ID", suffixes=("", "_opp"))
    m = m[m["TEAM_ID"] != m["TEAM_ID_opp"]]
    m["OPP_POSS"] = (m["FGA_opp"] + 0.44 * m["FTA_opp"] + m["TOV_opp"] - m["OREB_opp"])
    m["OPP_FG2A"] = m["FGA_opp"] - m["FG3A_opp"]
    agg = m.groupby("TEAM_ID").agg(tm_mp=("MIN", "sum"),
                                   opp_poss=("OPP_POSS", "sum"),
                                   opp_fg2a=("OPP_FG2A", "sum"))
    return {int(tid): row._asdict() for tid, row in
            zip(agg.index, agg.itertuples(index=False))}


def _roster_map(rosters: pd.DataFrame | None) -> dict[int, dict]:
    if rosters is None or rosters.empty:
        return {}
    out = {}
    for _, r in rosters.iterrows():
        try:
            pid = int(r.get("PLAYER_ID"))
        except (TypeError, ValueError):
            continue
        exp = str(r.get("EXP", "")).strip()
        out[pid] = {
            "pos": r.get("POSITION") or None,
            "jn":  str(r.get("NUM")).strip() if r.get("NUM") is not None else None,
            "exp": "Rookie" if exp in ("R", "0") else (f"{exp} yrs" if exp and exp != "nan" else None),
        }
    return out


def compute_player_stats(feeds_by_type: list[dict], team_map: dict,
                         rosters: pd.DataFrame | None = None,
                         team_def: dict[int, dict] | None = None,
                         *, min_gp: int = 5, min_mpg: float = 8.0) -> list[dict]:
    """Return player-stats records for one scope.

    feeds_by_type : list of {'base','adv','bio'} dicts — one per season_type in
                    the scope (1 for reg/playoffs, 2 for 'all').
    team_def      : per-team defensive totals from team_defense_aggregates(),
                    used to derive STL%/BLK% (the Advanced feed omits them).
    """
    team_def = team_def or {}
    base = _combine_base([f["base"] for f in feeds_by_type])
    adv  = _combine_adv([f["adv"] for f in feeds_by_type], [f["base"] for f in feeds_by_type])
    bio  = pd.concat([f["bio"] for f in feeds_by_type], ignore_index=True) \
             .drop_duplicates("PLAYER_ID")

    df = base.merge(adv, on="PLAYER_ID", how="left", suffixes=("", "_adv"))
    # Base ALSO has an AGE column, so a naive merge yields AGE_x/AGE_y and any
    # plain "AGE" lookup silently returns nothing. Rename bio's to _AGE up front.
    bio_cols = bio[["PLAYER_ID", "PLAYER_HEIGHT", "PLAYER_WEIGHT", "AGE",
                    "COLLEGE", "COUNTRY", "DRAFT_YEAR", "DRAFT_NUMBER"]].rename(
                        columns={"AGE": "_AGE"})
    df = df.merge(bio_cols, on="PLAYER_ID", how="left")

    # Opening week: nobody has min_gp games yet, so a fixed cut would empty the
    # whole table. Scale it to half the most games anyone has played — this only
    # bites below 10 GP, so every completed season/playoff run is unaffected.
    max_gp = df["GP"].max()
    min_gp = min(min_gp, max(1, int(max_gp) // 2 if pd.notna(max_gp) else 1))
    df = df[df["GP"] >= min_gp].copy()
    df["_mpg"] = df["MIN"] / df["GP"]
    df = df[df["_mpg"] >= min_mpg]

    rmap = _roster_map(rosters)
    records = []
    for _, r in df.iterrows():
        gp = float(r["GP"])
        fga, fta, fg3a = float(r["FGA"]), float(r["FTA"]), float(r["FG3A"])
        pid = int(r["PLAYER_ID"])
        tm = team_map.get(r["TEAM_ABBREVIATION"], {})
        ros = rmap.get(pid, {})

        def pg(col):
            return rnd(float(r[col]) / gp, 1) if col in r and pd.notna(r[col]) else None

        def safe(num, den, d=3):
            return rnd(num / den, d) if den else None

        # STL% / BLK% (Basketball-Reference): the player's steals/blocks scaled to
        # a full team's floor time, over the opponent's possessions / 2PA. The
        # Advanced feed omits both, so they're derived from team_def totals here.
        stl, blk, mp = float(r["STL"]), float(r["BLK"]), float(r["MIN"])
        td = team_def.get(int(r["TEAM_ID"]))
        stlp = blkp = None
        if td and mp > 0:
            floor5 = td["tm_mp"] / 5.0
            stlp = rnd(100 * stl * floor5 / (mp * td["opp_poss"]), 1) if td["opp_poss"] else None
            blkp = rnd(100 * blk * floor5 / (mp * td["opp_fg2a"]), 1) if td["opp_fg2a"] else None

        rec = {
            # identity
            "id": pid, "n": r["PLAYER_NAME"],
            "tid": tm.get("id"), "t": tm.get("name", r["TEAM_ABBREVIATION"]),
            "conf": tm.get("conf"), "pos": ros.get("pos"),
            # counting
            "gp": int(gp), "mpg": rnd(r["_mpg"], 1),
            "ppg": pg("PTS"), "rpg": pg("REB"), "apg": pg("AST"),
            "spg": pg("STL"), "bpg": pg("BLK"), "tpg": pg("TOV"),
            "fgmpg": pg("FGM"), "fgapg": pg("FGA"),
            "fg3m": pg("FG3M"), "fg3a": pg("FG3A"),
            "ftmpg": pg("FTM"), "ftapg": pg("FTA"),
            # shooting (exact from totals)
            "fg":  safe(float(r["FGM"]), fga),
            "fg3": safe(float(r["FG3M"]), fg3a),
            "ft":  safe(float(r["FTM"]), fta),
            "efg": safe(float(r["FGM"]) + 0.5 * float(r["FG3M"]), fga),
            "ts":  safe(float(r["PTS"]), 2 * (fga + 0.44 * fta)),
            "par3": safe(fg3a, fga),
            "ftr":  safe(fta, fga),
            # Individual turnover rate: TOV per 100 possessions the player used.
            "tovp": safe(100 * float(r["TOV"]), fga + 0.44 * fta + float(r["TOV"]), 1),
            "stlp": stlp, "blkp": blkp,
            # bio
            "ht": r.get("PLAYER_HEIGHT") or None,
            "wt": f"{r['PLAYER_WEIGHT']} lbs" if pd.notna(r.get("PLAYER_WEIGHT")) else None,
            "age": int(r["_AGE"]) if pd.notna(r.get("_AGE")) else None,
            "college": r.get("COLLEGE") or None,
            "country": r.get("COUNTRY") or None,
            "draft": (None if str(r.get("DRAFT_NUMBER")) in ("Undrafted", "nan", "None")
                      else f"{r.get('DRAFT_YEAR')} #{r.get('DRAFT_NUMBER')}"),
            "exp": ros.get("exp"), "jn": ros.get("jn"),
        }
        # advanced rates
        for key, col in _ADV_COLS.items():
            v = r.get(col)
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                rec[key] = None
            else:
                rec[key] = rnd(float(v) * 100, 1) if key in _PCT_ADV else rnd(float(v), 1)
        records.append(rec)

    records.sort(key=lambda x: -(x["ppg"] or 0))
    return records


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# feeds_by_type  list  one {'base','adv','bio'} dict per season_type in the scope.
# base           DataFrame  Base *totals*, summed across season types (exact).
# adv            DataFrame  Advanced rates, minutes-weighted across season types.
# bio            DataFrame  height/weight/age/college/draft, deduped by player.
# team_def       dict   team_id -> {tm_mp, opp_poss, opp_fg2a} for STL%/BLK%.
# rmap           dict   player_id -> {pos, jn, exp} from the team rosters.
# _ADV_COLS      dict   short json key -> nba_api Advanced column name.
# _PCT_ADV       set    advanced keys the API returns as 0-1 (scaled to % here).
