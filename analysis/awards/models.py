"""Multivariate view: what does a stat add once the others are known?

The univariate table cannot answer that. Points, shot attempts, free throws,
minutes and usage all move together, so on its own nearly every volume column
looks like a strong predictor of All-NBA -- they are all measuring "is he a
featured player on a good team".

Two tools here:

  fit()          L2 logistic regression on within-season z-scores, giving one
                 standardized coefficient per stat -- the pull that stat has
                 *holding the rest fixed*. Honest AUC comes from leave-one-
                 season-out CV, so a season never scores itself.
  marginal()     drop-one: refit without a stat and report how much the CV AUC
                 falls. A stat can carry a large coefficient and still be
                 nearly free to drop when a correlated column stands in for it.

Selection is a top-K choice within a season (15 All-NBA spots, 10 All-Defense),
not an independent coin flip per player, so the z-scoring is what makes plain
logistic regression a reasonable stand-in for a rank-ordered choice model: it
puts every player on the scale voters judge them on, their standing in that
year's field.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from correlate import auc, pool_for, zscore_within_season

# Curated per award: readable, and light enough on collinearity that the
# coefficients mean something. Everything here is a rate or a season total the
# voters can see on a stat page -- plus the impact columns the site computes.
FEATURES = {
    "all_nba": ["ppg", "ts", "usg", "apg", "rpg", "stocks", "tpg", "mpg", "gp",
                "team_w", "rapm", "drapm", "fg3m", "ftapg", "age"],
    "all_defense": ["spg", "bpg", "drbp", "drapm", "drtg", "mpg", "gp",
                    "team_def", "team_w", "ppg", "rapm", "age"],
    "all_rookie": ["ppg", "ts", "usg", "apg", "rpg", "stocks", "tpg", "mpg",
                   "gp", "team_w", "rapm", "fg3m", "age"],
}


def design(df: pd.DataFrame, award: str, features: list[str] | None = None):
    """Pool -> (z-scored X, selected flag, season labels), NaNs dropped."""
    cols = features or FEATURES[award]
    pool = pool_for(df, award)
    z = zscore_within_season(pool, cols)
    keep = z.notna().all(axis=1)
    return z[keep], (pool.loc[keep, award] > 0).to_numpy(), pool.loc[keep, "season"].to_numpy(), pool[keep]


def _cv_auc(X: pd.DataFrame, y: np.ndarray, seasons: np.ndarray, C: float) -> tuple[float, np.ndarray]:
    """Leave-one-season-out CV; returns (AUC, out-of-fold probabilities)."""
    oof = np.zeros(len(y))
    for s in np.unique(seasons):
        test = seasons == s
        model = LogisticRegression(C=C, max_iter=2000)
        model.fit(X[~test], y[~test])
        oof[test] = model.predict_proba(X[test])[:, 1]
    return auc(y, oof), oof


def fit(df: pd.DataFrame, award: str, features: list[str] | None = None,
        C: float = 1.0) -> dict:
    X, y, seasons, pool = design(df, award, features)
    cv, oof = _cv_auc(X, y, seasons, C)
    model = LogisticRegression(C=C, max_iter=2000).fit(X, y)
    coefs = (pd.Series(model.coef_[0], index=X.columns, name="coef")
             .sort_values(key=np.abs, ascending=False))
    return {"award": award, "n": len(y), "n_selected": int(y.sum()),
            "cv_auc": cv, "coefs": coefs, "oof": oof, "X": X, "y": y,
            "seasons": seasons, "pool": pool}


def marginal(df: pd.DataFrame, award: str, features: list[str] | None = None,
             C: float = 1.0) -> pd.DataFrame:
    """Drop-one CV-AUC loss per feature, next to its standardized coefficient."""
    cols = list(features or FEATURES[award])
    base = fit(df, award, cols, C)
    rows = []
    for c in cols:
        X, y, seasons, _ = design(df, award, [x for x in cols if x != c])
        drop, _ = _cv_auc(X, y, seasons, C)
        rows.append({"stat": c, "coef": base["coefs"][c],
                     "auc_loss": base["cv_auc"] - drop})
    return (pd.DataFrame(rows).sort_values("auc_loss", ascending=False)
            .reset_index(drop=True)), base["cv_auc"]


def top_n_hits(res: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Per season, take as many top-ranked players as the award actually named
    and count how many the model got right -- the metric a voter would use."""
    pool = res["pool"].copy()
    pool["p"] = res["oof"]
    rows = []
    for season, g in pool.groupby("season"):
        k = int((g[res["award"]] > 0).sum())
        picked = g.nlargest(k, "p")
        rows.append({"season": season, "k": k,
                     "hits": int((picked[res["award"]] > 0).sum())})
    out = pd.DataFrame(rows)
    out["pct"] = out["hits"] / out["k"]
    return out


# Dropping one stat rarely costs anything: pull `ppg` out and usage, free
# throws and minutes cover for it. Dropping a whole family is the question with
# an answer -- can the voters' choice be reconstructed without knowing anything
# about, say, team quality?
FAMILIES = {
    "Scoring": ["ppg", "usg", "ftapg", "fg3m"],
    "Efficiency": ["ts"],
    "Playmaking": ["apg", "tpg"],
    "Rebounding": ["rpg", "drbp"],
    "Box defense": ["stocks", "spg", "bpg"],
    "Impact (RAPM/on-off)": ["rapm", "drapm", "drtg"],
    "Team quality": ["team_w", "team_def"],
    "Availability": ["gp", "mpg"],
    "Age": ["age"],
}


def marginal_families(df: pd.DataFrame, award: str, C: float = 1.0) -> tuple[pd.DataFrame, float]:
    """Refit with a whole family of stats removed; report the CV-AUC cost."""
    cols = list(FEATURES[award])
    base = fit(df, award, cols, C)["cv_auc"]
    rows = []
    for name, fam in FAMILIES.items():
        kept = [c for c in cols if c not in fam]
        dropped = [c for c in cols if c in fam]
        if not dropped or not kept:
            continue
        X, y, seasons, _ = design(df, award, kept)
        rows.append({"family": name, "dropped": ", ".join(dropped),
                     "auc_loss": base - _cv_auc(X, y, seasons, C)[0]})
    return (pd.DataFrame(rows).sort_values("auc_loss", ascending=False)
            .reset_index(drop=True)), base


def era_coefs(df: pd.DataFrame, award: str, splits: list[tuple[str, str, str]],
              C: float = 1.0) -> pd.DataFrame:
    """Standardized coefficients refit inside each era window.

    Z-scoring happens inside the window, so an era's coefficients describe how
    that era's voters weighted a stat relative to that era's field -- league-wide
    drift in the stat itself is already divided out.
    """
    out = {}
    for label, lo, hi in splits:
        window = df[df["season"].between(lo, hi)]
        out[label] = fit(window, award, C=C)["coefs"]
    return pd.DataFrame(out).loc[FEATURES[award]]


def window(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    """Rows for seasons between `lo` and `hi` inclusive, e.g. "2014-15"."""
    seasons = sorted(df["season"].unique())
    if lo not in seasons or hi not in seasons:
        raise ValueError(f"seasons must be within {seasons[0]}..{seasons[-1]} "
                         f'and formatted like "2014-15"; got {lo!r}..{hi!r}')
    if lo > hi:
        raise ValueError(f"empty range: {lo} is after {hi}")
    return df[df["season"].between(lo, hi)]


def window_fit(df: pd.DataFrame, award: str, lo: str, hi: str,
               features: list[str] | None = None, C: float = 1.0) -> dict:
    """fit() over one season range, with a stability warning attached.

    Coefficients are refit inside the window and the z-scores are recomputed
    inside it too, so the result reads as "how did voters in *these* seasons
    weight each stat, relative to *these* seasons' field".

    Narrow windows are the trap: All-Defense names only ten players a year, so
    a three-season window fits a dozen-odd coefficients to ~30 positives and
    the individual weights will swing hard on one selection. `warning` is set
    when there are fewer than ten selections per feature.
    """
    w = window(df, lo, hi)
    res = fit(w, award, features, C)
    res["range"] = (lo, hi)
    res["n_seasons"] = w["season"].nunique()
    per_feature = res["n_selected"] / len(res["coefs"])
    res["warning"] = (
        None if per_feature >= 10 else
        f"{res['n_selected']} selections for {len(res['coefs'])} features "
        f"({per_feature:.1f} per feature) — coefficients are unstable at this "
        f"width; widen the range or trim `features`."
    )
    return res


def compare_windows(df: pd.DataFrame, award: str,
                    ranges: dict[str, tuple[str, str]],
                    features: list[str] | None = None,
                    C: float = 1.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coefficients side by side for several named season ranges.

    Returns (coefficients, fit summary). Column order follows `ranges`.
    """
    coefs, meta = {}, []
    for name, (lo, hi) in ranges.items():
        res = window_fit(df, award, lo, hi, features, C)
        coefs[name] = res["coefs"]
        meta.append({"range": name, "seasons": f"{lo} – {hi}",
                     "pool": res["n"], "selected": res["n_selected"],
                     "CV AUC": round(res["cv_auc"], 4),
                     "warning": res["warning"] or ""})
    order = features or FEATURES[award]
    return pd.DataFrame(coefs).loc[order], pd.DataFrame(meta)
