"""Rim protection as adjusted plus-minus: two ridge regressions, built like RAPM.

One row per (stint, defending side). Columns: the five defenders and the five
offensive players, so a big isn't blamed for facing rim-attacking lineups, nor
credited for facing jump-shooting ones.

  DETER   y = opponent rim FGA / opponent FGA in the stint, weight = opponent FGA
          defender coef = change in the share of opponent shots taken at the rim
  CONTEST y = opponent rim FGM / rim FGA in the stint, weight = rim FGA
          defender coef = change in opponent rim FG%
  RIM_PTS derived: change in opponent rim points per 100 opponent FGA,
          linearised at the fitted span's league rim share s and rim FG% f:
              200 * (DETER * f + s * CONTEST)

Coefficients are in percentage points. Negative = opponents take fewer rim
shots / make fewer of them with him on the floor.

Same stint engine and filters as RAPM (garbage time, MIN_STINT_POSS); y is
centered within season. A rim shot is zone "Restricted Area" from zones.py.
Shots are matched to the stint whose [t_start, t_end] holds their clock time,
as onoff.py does.

Data facts:
  * Before 2010-11 most rim attempts were logged at (0,0) with no location; they
    still classify as Restricted Area.
  * Shot feeds are missing whole teams in 2019-20 (NYK) and 2020-21 (BKN, MIN):
    stints in those teams' games carry no shots on that side and drop out of
    both models (they still count in RAPM).

The site fits one regular season at a time (build_site.build_impact);
analysis/rapm_box/rim_apm.py fits pooled multi-season windows with the same code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from career_rapm import MIN_STINT_POSS, filter_garbage_time_fast, fit_ridge
from nba_stints import _period_len, _period_offset
from zones import classify

# 3-fold CV (find_alpha) over logspace(1.5, 4, 6) on single seasons 2003-04,
# 2015-16 and 2024-25 picked 1000 in 5 of 6 fits (2024-25 DETER: 316, RMSE
# 0.24458 vs 0.24464). The 8-season windows in analysis/ also CV to 1000.
ALPHA_DETER = 1000.0
ALPHA_CONTEST = 1000.0


# ── shot tagging ──────────────────────────────────────────────────────────────

def shot_elapsed(df: pd.DataFrame) -> np.ndarray:
    """Seconds since tip-off, on the stints' clock (nba_stints' period helpers)."""
    per = df["PERIOD"].astype(int).to_numpy()
    off = {p: _period_offset(p) for p in np.unique(per)}
    ln = {p: _period_len(p) for p in np.unique(per)}
    rem = df["MINUTES_REMAINING"].to_numpy() * 60 + df["SECONDS_REMAINING"].to_numpy()
    return np.array([off[p] for p in per]) + np.array([ln[p] for p in per]) - rem


def tag_shots(stints: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """Per stint: each side's FGA, rim FGA and rim FGM (shots TAKEN by that side)."""
    sh = shots.dropna(subset=["LOC_X", "LOC_Y"])
    zone = classify(sh["LOC_X"].to_numpy(), sh["LOC_Y"].to_numpy())
    keep = ~np.isin(zone, ["Heave", "Unknown"])
    sh, zone = sh[keep], zone[keep]
    rim = zone == "Restricted Area"
    t = shot_elapsed(sh)
    gid = sh["GAME_ID"].astype(str).str.zfill(10).to_numpy()

    st = stints.reset_index(drop=True)
    games = pd.Index(np.unique(np.concatenate([st["game_id"].to_numpy(), gid])))
    sk = games.get_indexer(st["game_id"].to_numpy()) * 1e5 + st["t_start"].to_numpy()
    order = np.argsort(sk, kind="mergesort")
    pos = np.searchsorted(sk[order], games.get_indexer(gid) * 1e5 + t, side="right") - 1
    ok = pos >= 0
    idx = np.full(len(pos), -1)
    idx[ok] = order[pos[ok]]
    safe = np.maximum(idx, 0)
    ok &= (st["game_id"].to_numpy()[safe] == gid) & (t <= st["t_end"].to_numpy()[safe])
    idx, rim_ok, made = idx[ok], rim[ok], sh["SHOT_MADE_FLAG"].to_numpy()[ok]
    home = sh["TEAM_ID"].to_numpy()[ok] == st["home_team_id"].to_numpy()[idx]

    out = pd.DataFrame(index=st.index)
    n = len(st)
    for side, m in (("home", home), ("away", ~home)):
        out[f"{side}_fga"] = np.bincount(idx[m], minlength=n)
        out[f"{side}_rim_fga"] = np.bincount(idx[m & rim_ok], minlength=n)
        out[f"{side}_rim_fgm"] = np.bincount(idx[m & rim_ok], weights=made[m & rim_ok], minlength=n)
    teams = set(sh["TEAM_ID"])
    out["has_shots_home"] = st["home_team_id"].isin(teams)
    out["has_shots_away"] = st["away_team_id"].isin(teams)
    return pd.concat([st, out], axis=1)


def filter_stints(stints: pd.DataFrame) -> pd.DataFrame:
    """RAPM's filters: garbage time out, then stints under MIN_STINT_POSS."""
    st = filter_garbage_time_fast(stints)
    return st[(st["home_poss"] + st["away_poss"]) >= MIN_STINT_POSS]


# ── design ────────────────────────────────────────────────────────────────────

def defense_rows(st: pd.DataFrame) -> pd.DataFrame:
    """One row per (stint, defending side): defenders, attackers, what the attackers shot."""
    season = st["season"].to_numpy() if "season" in st else np.zeros(len(st), dtype=int)
    parts = []
    for d, o in (("home", "away"), ("away", "home")):
        ok = st[f"has_shots_{o}"].to_numpy()
        parts.append(pd.DataFrame({
            "season": season[ok],
            "def_team": st[f"{d}_team_id"].to_numpy()[ok],
            "def": st[f"{d}_lineup"].to_numpy()[ok],
            "off": st[f"{o}_lineup"].to_numpy()[ok],
            "fga": st[f"{o}_fga"].to_numpy()[ok],
            "rim_fga": st[f"{o}_rim_fga"].to_numpy()[ok],
            "rim_fgm": st[f"{o}_rim_fgm"].to_numpy()[ok],
        }))
    return pd.concat(parts, ignore_index=True)


def design(rows: pd.DataFrame, y: np.ndarray, w: np.ndarray):
    """Sparse X with defender columns [0, n) and offense columns [n, 2n);
    y centered within season by its weighted mean."""
    players = np.array(sorted({p for lu in rows["def"] for p in lu} | {p for lu in rows["off"] for p in lu}))
    col = {p: i for i, p in enumerate(players)}
    n, m = len(players), len(rows)
    ri, ci = [], []
    for r, (dl, ol) in enumerate(zip(rows["def"], rows["off"])):
        for p in dl:
            ri.append(r); ci.append(col[p])
        for p in ol:
            ri.append(r); ci.append(n + col[p])
    X = sp.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(m, 2 * n))
    yc = y.copy()
    for s in np.unique(rows["season"]):
        k = rows["season"].to_numpy() == s
        yc[k] -= np.average(y[k], weights=w[k])
    return X, yc, players


def model_inputs(rows: pd.DataFrame, which: str):
    if which == "deter":
        r = rows[rows["fga"] > 0]
        return r, (r["rim_fga"] / r["fga"]).to_numpy(float), r["fga"].to_numpy(float)
    r = rows[rows["rim_fga"] > 0]
    return r, (r["rim_fgm"] / r["rim_fga"]).to_numpy(float), r["rim_fga"].to_numpy(float)


def find_alpha(rows: pd.DataFrame, which: str, alphas, folds: int = 3) -> pd.DataFrame:
    """K-fold CV over stint-rows: weighted RMSE per alpha."""
    from sklearn.model_selection import KFold
    r, y, w = model_inputs(rows, which)
    X, yc, _ = design(r, y, w)
    out = []
    for a in alphas:
        errs = []
        for tr, te in KFold(folds, shuffle=True, random_state=0).split(yc):
            coef = fit_ridge(X[tr], yc[tr], w[tr], a)
            errs.append(np.sqrt(np.average((X[te] @ coef - yc[te]) ** 2, weights=w[te])))
        out.append({"model": which, "alpha": a, "cv_rmse": float(np.mean(errs))})
    return pd.DataFrame(out)


def fit(rows: pd.DataFrame, a_det: float = ALPHA_DETER,
        a_con: float = ALPHA_CONTEST) -> pd.DataFrame:
    """Both rim models on the given rows -> one row per defender."""
    res = {}
    for which, a in (("deter", a_det), ("contest", a_con)):
        r, y, w = model_inputs(rows, which)
        X, yc, players = design(r, y, w)
        coef = fit_ridge(X, yc, w, a)
        res[which] = pd.Series(coef[:len(players)] * 100, index=players)
    lg_s = rows["rim_fga"].sum() / rows["fga"].sum()
    lg_f = rows["rim_fgm"].sum() / rows["rim_fga"].sum()
    dl = pd.DataFrame({"p": [p for lu in rows["def"] for p in lu],
                       "rim_fga": np.repeat(rows["rim_fga"].to_numpy(), 5),
                       "fga": np.repeat(rows["fga"].to_numpy(), 5)})
    faced = dl.groupby("p")[["fga", "rim_fga"]].sum()
    df = pd.DataFrame({"RIM_DETER": res["deter"], "RIM_CONTEST": res["contest"]})
    df["RIM_PTS"] = 200 * (df["RIM_DETER"] / 100 * lg_f + lg_s * df["RIM_CONTEST"] / 100)
    df = df.join(faced.rename(columns={"fga": "OPP_FGA_ON", "rim_fga": "OPP_RIM_FGA_ON"}))
    df.index.name = "PLAYER_ID"
    df = df.reset_index().assign(LG_RIM_SHARE=lg_s, LG_RIM_FG=lg_f)
    return df.dropna(subset=["OPP_FGA_ON"])


def compute_season(stints: pd.DataFrame, shots: pd.DataFrame) -> pd.DataFrame:
    """One regular season, start to finish: filter, tag, fit."""
    return fit(defense_rows(tag_shots(filter_stints(stints), shots)))
