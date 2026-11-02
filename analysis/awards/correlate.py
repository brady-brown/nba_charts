"""How strongly does each end-of-season stat track award-team selection?

Everything is measured on *within-season z-scores*. Raw stats are not
comparable across 1996-97 and 2025-26 -- pace, three-point volume and league
efficiency all moved a long way -- and voters never compare across eras anyway;
they rank this season's field. Z-scoring within season makes "how far above
this year's league is he" the unit, which is the thing voters actually see.

Two numbers per stat:

  r    point-biserial correlation between the z-score and selected (0/1).
  AUC  P(a selected player out-ranks a non-selected one) on that stat alone.
       0.50 is coin-flip, 1.00 is a perfect separator, below 0.50 means the
       stat runs *against* selection. Rank-based, so outliers cannot move it.

Both are computed inside a candidate pool, because on the full league almost
any counting stat scores well simply by separating rotation players from
end-of-bench players -- a question voters are never asked.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

AWARDS = ("all_nba", "all_defense", "all_rookie")

# Grouped so the output reads as "which *kind* of production matters", not as
# one long list of 40 collinear columns.
STAT_GROUPS: dict[str, list[str]] = {
    "Scoring volume": ["ppg", "pts_total", "fgapg", "fgmpg", "fg3a", "fg3m",
                       "ftapg", "ftmpg", "usg"],
    "Efficiency": ["ts", "efg", "fg", "fg3", "ft", "ftr", "par3"],
    "Playmaking": ["apg", "astp", "ast_to", "tpg", "tovp"],
    "Rebounding": ["rpg", "orbp", "drbp", "trbp"],
    "Defense (box)": ["spg", "bpg", "stocks", "stlp", "blkp"],
    "Impact": ["rapm", "orapm", "drapm", "onoff", "non", "noff",
               "ortg", "drtg", "netrtg", "resp", "resp_sc", "resp_ast"],
    "Team context": ["team_w", "team_winpct", "team_net", "team_off",
                     "team_def", "team_rank", "team_pace"],
    "Availability": ["gp", "mpg", "min_total", "poss", "age"],
}
ALL_STATS = [c for g in STAT_GROUPS.values() for c in g]
GROUP_OF = {c: g for g, cols in STAT_GROUPS.items() for c in cols}

POOLS = {
    # A rotation player, defined without reference to the award: the ~200-250
    # players a season who play starter-ish minutes.
    "all_nba": lambda d: d["min_total"] >= 1000,
    "all_defense": lambda d: d["min_total"] >= 1000,
    # Rookies are their own field -- they are only ever compared to each other.
    "all_rookie": lambda d: d["is_rookie"] & (d["min_total"] >= 250),
}


def zscore_within_season(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Z-score each column against its own season's pool."""
    g = df.groupby("season")[cols]
    return (df[cols] - g.transform("mean")) / g.transform("std").replace(0, np.nan)


def auc(flag: np.ndarray, x: np.ndarray) -> float:
    """Rank-based AUC (Mann-Whitney U / n1n0), NaN-safe, ties at 0.5."""
    ok = ~np.isnan(x)
    flag, x = flag[ok], x[ok]
    n1, n0 = flag.sum(), (~flag).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    ranks = stats.rankdata(x)
    return (ranks[flag].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def pool_for(df: pd.DataFrame, award: str) -> pd.DataFrame:
    return df[POOLS[award](df)].copy()


def stat_table(df: pd.DataFrame, award: str, stats_cols: list[str] | None = None,
               tier: bool = True) -> pd.DataFrame:
    """One row per stat: separation power for `award` inside its pool."""
    cols = stats_cols or ALL_STATS
    pool = pool_for(df, award)
    z = zscore_within_season(pool, cols)
    flag = (pool[award] > 0).to_numpy()
    # 3 = first team ... 1 = third team, 0 = unselected. Only defined for
    # all_nba's three teams; the other two awards top out at 2.
    n_teams = int(df[award].max())
    rank_score = np.where(flag, n_teams + 1 - pool[award].to_numpy(), 0)

    rows = []
    for c in cols:
        x = z[c].to_numpy(dtype=float)
        ok = ~np.isnan(x)
        if ok.sum() < 100 or flag[ok].sum() < 10:
            continue
        r = np.corrcoef(x[ok], flag[ok].astype(float))[0, 1]
        row = {"group": GROUP_OF.get(c, ""), "stat": c, "n": int(ok.sum()),
               "n_selected": int(flag[ok].sum()), "r": r,
               "auc": auc(flag, x)}
        if tier:
            row["rho_tier"] = stats.spearmanr(x[ok], rank_score[ok]).statistic
        rows.append(row)
    return (pd.DataFrame(rows)
            .assign(sep=lambda d: (d["auc"] - 0.5).abs())
            .sort_values("sep", ascending=False)
            .drop(columns="sep")
            .reset_index(drop=True))


def gap_table(df: pd.DataFrame, award: str, cols: list[str]) -> pd.DataFrame:
    """Raw medians for selected vs not, alongside the z-score gap."""
    pool = pool_for(df, award)
    z = zscore_within_season(pool, cols)
    flag = pool[award] > 0
    return pd.DataFrame({
        "stat": cols,
        "selected": [pool.loc[flag, c].median() for c in cols],
        "rest": [pool.loc[~flag, c].median() for c in cols],
        "z_gap": [z.loc[flag, c].mean() - z.loc[~flag, c].mean() for c in cols],
    }).set_index("stat")
