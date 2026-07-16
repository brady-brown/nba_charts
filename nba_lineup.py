# nba_lineup.py
"""
Lineup-level analytics derived from 5v5 stint data.

  compute_lineup_stats       — per-5-man net rating, pace, synergy vs component RAPM
  compute_wowy               — pairwise With-Or-Without-You chemistry scores
  compute_stabilized_lineups — Bayesian lineup net rating (prior = sum of component RAPM)
"""

from collections import defaultdict

import numpy as np
import pandas as pd


# ── Internal helpers ──────────────────────────────────────────────────────────


# Box counting stats nba_stints emits per stint. Carried through the restack
# when present so the Lineups page can show per-100 rates; older stint frames
# built before these existed simply won't have them, hence the presence check.
_BOX_STATS = ("ast", "reb", "tov", "stl", "blk")


def _flat_stints(stints_df: pd.DataFrame) -> pd.DataFrame:
    """
    Restack stints so each row represents one team's on-court perspective.
    Output columns:
      team_id, opp_team_id, lineup, opp_lineup,
      pts_for, poss_for, pts_against, poss_against,
      t_start, t_end, game_id, minutes, _key
      [, ast_for, reb_for, tov_for, stl_for, blk_for  — when the stints carry them]
    """
    box = [s for s in _BOX_STATS if f"home_{s}" in stints_df.columns]

    halves = []
    for side, opp in [("home", "away"), ("away", "home")]:
        cols = [
            f"{side}_team_id", f"{opp}_team_id",
            f"{side}_lineup",  f"{opp}_lineup",
            f"{side}_pts",     f"{side}_poss",
            f"{opp}_pts",      f"{opp}_poss",
            "t_start", "t_end", "game_id",
        ] + [f"{side}_{s}" for s in box]
        sub = stints_df[cols].copy()
        sub.columns = [
            "team_id", "opp_team_id",
            "lineup", "opp_lineup",
            "pts_for", "poss_for",
            "pts_against", "poss_against",
            "t_start", "t_end", "game_id",
        ] + [f"{s}_for" for s in box]
        halves.append(sub)
    flat = pd.concat(halves, ignore_index=True)
    flat["minutes"] = (flat["t_end"] - flat["t_start"]) / 60.0
    flat["_key"] = flat["lineup"].apply(lambda lu: tuple(sorted(lu)))
    return flat


def _primary_teams(flat: pd.DataFrame) -> tuple[dict, dict]:
    """
    Return (primary_team, team_roster) dicts.
    primary_team : {player_id: team_id} — team with most on-court possessions
    team_roster  : {team_id: [player_id, ...]}
    """
    player_team_poss: dict = defaultdict(lambda: defaultdict(float))
    for row in flat.itertuples(index=False):
        poss = float(row.poss_for) + float(row.poss_against)
        for pid in row.lineup:
            player_team_poss[pid][int(row.team_id)] += poss

    primary_team = {
        pid: max(tp, key=tp.get) for pid, tp in player_team_poss.items()
    }
    team_roster: dict[int, list] = defaultdict(list)
    for pid, tid in primary_team.items():
        team_roster[tid].append(pid)

    return primary_team, team_roster


# ── Public API ────────────────────────────────────────────────────────────────


def compute_lineup_stats(
    stints_df: pd.DataFrame,
    player_rapm: dict | None = None,
    name_lookup: dict | None = None,
    min_poss: float = 20.0,
) -> pd.DataFrame:
    """
    Aggregate net rating, pace, and synergy for every 5-man lineup.

    Parameters
    ----------
    stints_df    : stint DataFrame from nba_stints.build_stints
    player_rapm  : {player_id: rapm_value} — if supplied, adds expected_net
                   (sum of component player RAPM) and synergy (actual − expected)
    name_lookup  : {player_id: name}
    min_poss     : minimum combined possessions to include a lineup

    Returns
    -------
    DataFrame sorted by net_rtg with one row per (team, 5-man lineup).
    Columns: team_id, players, n_stints, poss, minutes, pace, ortg, drtg,
             net_rtg, [expected_net, synergy,] lineup
    """
    name_lookup = name_lookup or {}
    flat = _flat_stints(stints_df)

    rows = []
    for (team_id, lu_key), grp in flat.groupby(["team_id", "_key"]):
        minutes   = grp["minutes"].sum()
        pts_for   = grp["pts_for"].sum()
        pts_ag    = grp["pts_against"].sum()
        poss_for  = grp["poss_for"].sum()
        poss_ag   = grp["poss_against"].sum()
        total_poss = poss_for + poss_ag

        if total_poss < min_poss or minutes <= 0:
            continue

        ortg    = pts_for / poss_for  * 100 if poss_for > 0 else np.nan
        drtg    = pts_ag  / poss_ag   * 100 if poss_ag  > 0 else np.nan
        net_rtg = (ortg - drtg) if not (np.isnan(ortg) or np.isnan(drtg)) else np.nan
        pace    = total_poss / minutes * 48

        lineup = grp["lineup"].iloc[0]
        row: dict = {
            "team_id":  int(team_id),
            "lineup":   lineup,
            "n_stints": len(grp),
            "poss":     round(total_poss, 1),
            "minutes":  round(minutes, 1),
            "pace":     round(pace, 1),
            "ortg":     round(ortg, 1)    if not np.isnan(ortg)    else np.nan,
            "drtg":     round(drtg, 1)    if not np.isnan(drtg)    else np.nan,
            "net_rtg":  round(net_rtg, 1) if not np.isnan(net_rtg) else np.nan,
        }

        if player_rapm is not None:
            expected = sum(player_rapm.get(p, 0.0) for p in lineup)
            row["expected_net"] = round(expected, 2)
            row["synergy"] = (
                round(net_rtg - expected, 2) if not np.isnan(net_rtg) else np.nan
            )

        rows.append(row)

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    def fmt(lu: frozenset) -> str:
        return ", ".join(
            sorted(name_lookup.get(p, str(p)).split()[-1] for p in lu)
        )
    df.insert(1, "players", df["lineup"].apply(fmt))

    cols = ["team_id", "players", "n_stints", "poss", "minutes",
            "pace", "ortg", "drtg", "net_rtg"]
    if "synergy" in df.columns:
        cols += ["expected_net", "synergy"]
    cols.append("lineup")
    return (
        df[[c for c in cols if c in df.columns]]
        .sort_values("net_rtg", ascending=False)
        .reset_index(drop=True)
    )


def compute_wowy(
    stints_df: pd.DataFrame,
    name_lookup: dict | None = None,
    min_shared_poss: float = 50.0,
    top_n: int | None = None,
) -> pd.DataFrame:
    """
    Pairwise With-Or-Without-You analysis for every same-team player pair.

    For each pair (A, B), stints are split into four buckets and the team's
    net rating is computed in each:
      both_on  — A and B are both in the lineup
      a_only   — A on, B off
      b_only   — B on, A off
      neither  — neither on court

    Chemistry = both_on_net − a_only_net − b_only_net + neither_net

    A positive chemistry score means the pair produces more *together* than
    their individual contributions imply.  Uses vectorised NumPy per team.

    Parameters
    ----------
    min_shared_poss : min possessions in the both_on bucket to include a pair
    top_n           : if set, return only the top_n pairs by absolute chemistry
    """
    name_lookup = name_lookup or {}
    flat = _flat_stints(stints_df)
    _, team_roster = _primary_teams(flat)

    def bucket_rtg(
        mask: np.ndarray,
        pts_for: np.ndarray,
        poss_for: np.ndarray,
        pts_ag: np.ndarray,
        poss_ag: np.ndarray,
    ) -> tuple[float, float]:
        pf  = float(pts_for[mask].sum())
        po  = float(poss_for[mask].sum())
        pa  = float(pts_ag[mask].sum())
        pd_ = float(poss_ag[mask].sum())
        if po <= 0 or pd_ <= 0:
            return np.nan, po + pd_
        return pf / po * 100 - pa / pd_ * 100, po + pd_

    all_rows: list[dict] = []

    for tid, roster in team_roster.items():
        if len(roster) < 2:
            continue

        team_stints = flat[flat["team_id"] == tid]
        if team_stints.empty:
            continue

        S, R = len(team_stints), len(roster)
        lineups  = team_stints["lineup"].tolist()
        pts_for  = team_stints["pts_for"].values.astype(float)
        poss_for = team_stints["poss_for"].values.astype(float)
        pts_ag   = team_stints["pts_against"].values.astype(float)
        poss_ag  = team_stints["poss_against"].values.astype(float)

        # Binary presence matrix (S × R)
        M = np.zeros((S, R), dtype=bool)
        for s_i, lu in enumerate(lineups):
            for r_i, pid in enumerate(roster):
                if pid in lu:
                    M[s_i, r_i] = True

        for i in range(R):
            for j in range(i + 1, R):
                both    =  M[:, i] &  M[:, j]
                a_only  =  M[:, i] & ~M[:, j]
                b_only  = ~M[:, i] &  M[:, j]
                neither = ~M[:, i] & ~M[:, j]

                both_net, both_poss = bucket_rtg(both,    pts_for, poss_for, pts_ag, poss_ag)
                a_net,    _         = bucket_rtg(a_only,  pts_for, poss_for, pts_ag, poss_ag)
                b_net,    _         = bucket_rtg(b_only,  pts_for, poss_for, pts_ag, poss_ag)
                nei_net,  _         = bucket_rtg(neither, pts_for, poss_for, pts_ag, poss_ag)

                if both_poss < min_shared_poss:
                    continue

                if any(np.isnan(x) for x in [both_net, a_net, b_net, nei_net]):
                    chemistry = np.nan
                else:
                    chemistry = both_net - a_net - b_net + nei_net

                a, b = roster[i], roster[j]
                all_rows.append({
                    "name_a":       name_lookup.get(a, str(a)),
                    "name_b":       name_lookup.get(b, str(b)),
                    "both_on_net":  round(both_net, 1) if not np.isnan(both_net) else np.nan,
                    "a_only_net":   round(a_net, 1)    if not np.isnan(a_net)    else np.nan,
                    "b_only_net":   round(b_net, 1)    if not np.isnan(b_net)    else np.nan,
                    "neither_net":  round(nei_net, 1)  if not np.isnan(nei_net)  else np.nan,
                    "chemistry":    round(chemistry, 2) if not np.isnan(chemistry) else np.nan,
                    "both_on_poss": round(both_poss, 1),
                    "player_a": a,
                    "player_b": b,
                })

    df = pd.DataFrame(all_rows)
    if df.empty:
        return df
    df = df.sort_values("chemistry", ascending=False).reset_index(drop=True)
    if top_n is not None:
        df = df.head(top_n)
    return df


def compute_stabilized_lineups(
    stints_df: pd.DataFrame,
    player_rapm: dict,
    name_lookup: dict | None = None,
    prior_strength: float = 500.0,
    min_poss: float = 10.0,
) -> pd.DataFrame:
    """
    Bayesian-stabilized lineup net rating (L-RAPM-style).

    Raw lineup net ratings are extremely noisy at typical sample sizes
    (~25-40 possessions per lineup).  This function shrinks each lineup's
    raw net rating toward the sum of its component players' RAPM values:

        stabilized_net = (n × raw_net + τ × prior_mean) / (n + τ)

    where τ = prior_strength (equivalent possessions of weight on the prior).
    A lineup that has seen 500 possessions gets equal weight to the prior;
    with fewer possessions it leans on the prior; with more it trusts its data.

    Parameters
    ----------
    player_rapm    : {player_id: rapm_value} — from nba_rapm.compute_rapm
    prior_strength : prior weight in possessions (default 500).
                     Higher = more shrinkage toward component RAPM sum.
    min_poss       : minimum possessions to include (default 10)
    """
    lu_df = compute_lineup_stats(
        stints_df, player_rapm=player_rapm,
        name_lookup=name_lookup, min_poss=min_poss,
    )
    if lu_df.empty:
        return lu_df

    n     = lu_df["poss"]
    raw   = lu_df["net_rtg"]
    prior = lu_df["expected_net"]

    lu_df["stabilized_net"] = (
        (n * raw + prior_strength * prior) / (n + prior_strength)
    ).round(2)

    cols = ["team_id", "players", "n_stints", "poss", "minutes",
            "pace", "ortg", "drtg", "net_rtg", "expected_net",
            "synergy", "stabilized_net", "lineup"]
    lu_df = lu_df[[c for c in cols if c in lu_df.columns]]
    return lu_df.sort_values("stabilized_net", ascending=False).reset_index(drop=True)
