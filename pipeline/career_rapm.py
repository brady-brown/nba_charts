"""
career_rapm.py — pooled multi-season RAPM, one coefficient per player-career.

The site's RAPM is refit per season, so a player gets 30 unrelated numbers and
none of them is "how good was he, overall". This module pools every cached
season into a single ridge and solves for one ORAPM/DRAPM per *player*, which
is the number you want when the question is "best of the 21st century".

Two things make pooling across 1996-97..2025-26 different from the per-season fit:

  1. SPARSITY. 1.01M stints x 2 rows x 5,704 columns is ~46 GB dense, so
     nba_rapm._build_design_matrix (dense float32) cannot be reused. The design
     matrix here is scipy CSR — 10 nonzeros per row, ~170 MB — and the solve is
     lsqr rather than Cholesky.

  2. ERA CENTERING. League ORTG drifts ~10 points across 30 years. nba_rapm
     centers y by one global weighted mean, which is right for one season and
     wrong for thirty: it would hand every 2020s player a free head start and
     tax every 1990s player. Here y is demeaned *within season*, so a
     coefficient reads as "points per 100 above the league average of the
     seasons this player actually played in."

Everything else — the stint engine, the garbage-time filter, min_stint_poss —
is identical to nba_rapm.compute_rapm, per the one-stint-engine invariant.

Usage:
    python pipeline/career_rapm.py                      # fit + leaderboard
    python pipeline/career_rapm.py --alpha auto         # tune by CV (slow)
    python pipeline/career_rapm.py --include-playoffs
    python pipeline/career_rapm.py --reuse              # re-rank a cached fit
"""

from __future__ import annotations

import argparse
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PIPELINE_DIR))

from build_common import CACHE_DIR  # noqa: E402

# Must match nba_rapm.compute_rapm's defaults — see the invariant in CLAUDE.md.
GARBAGE_MARGIN = 20.0
GARBAGE_TIME_REMAINING = 300.0
MIN_STINT_POSS = 0.5
REGULATION_END = 4 * 720

# Eligibility (the question this module was written to answer).
MIN_SEASONS = 3
POSS_PERCENTILE = 50.0
FIRST_21C_SEASON = 2000          # "played in the 21st century" = a 2000-01+ season

# Possessions a season needs before it counts toward MIN_SEASONS. The stint
# engine occasionally attributes a handful of possessions to a player in a
# season they never played (Derrick White shows 4 possessions in 2012-13, five
# years before he was drafted), and real one-game seasons exist too (Nene, 11
# possessions in 2005-06, torn ACL). Neither is "a season of data".
MIN_SEASON_POSS = 500.0

# Chosen by 5-fold CV over logspace(3, 6, 13) on the pooled system (see
# cache/career_rapm_alpha_cv.csv). The surface is very flat — RMSE moves 0.004
# between alpha=1e3 and alpha=1e4 — so this is "CV doesn't object" rather than
# a sharp optimum, which is why split_half_stability exists.
DEFAULT_ALPHA = 3162.3

PEAK_WINDOW = 3                  # seasons per peak window

# Separately CV-tuned on window-sized data, and deliberately NOT derived from
# DEFAULT_ALPHA. Scaling alpha by window possession volume is the intuitive
# move (the ridge data term grows with total weight, so a 3-season window
# "should" need ~1/10th the penalty) and it is wrong: 5-fold CV on both
# 2015-16..2017-18 and 1997-98..1999-00 independently picked 1930.7, ~6x the
# volume-scaled value. Adding data per player improves signal-to-noise per
# coefficient at roughly the rate it grows the data term, so the two effects
# largely cancel and the optimum barely moves (1931 for 3 seasons vs 3162 for
# 30). Fixed across every window, which is also what keeps peaks comparable.
PEAK_ALPHA = 1930.7

# Winner's-curse correction for peak selection.
#
# A player's peak is the max over their windows, so a 21-window career gets 21
# chances at a lucky window and a 1-window career (Wembanyama) gets one. This
# is not a small effect: selecting each player's peak window on a random half
# of the games and re-reading that same window on the other half shows the
# selected value is inflated by 0.11 + 0.72*ln(N) points/100.
#
# Halving the data roughly doubles the noise variance, and the expected max of
# N draws scales with the noise SD, so the full-data inflation is the half-data
# figure over sqrt(2). Only relative penalty matters for ranking, so the
# intercept (which every player pays equally) is dropped and the N=1 player is
# the reference. Reproduce with peak_selection_bias().
PEAK_SELECTION_SLOPE = 0.507

FIT_PKL_PEAK = CACHE_DIR / "career_rapm_windows.pkl"

FIT_PKL = CACHE_DIR / "career_rapm_pooled.pkl"

_SEASON_TYPES = {"reg": "regular_season", "playoffs": "playoffs"}


# ── Loading ───────────────────────────────────────────────────────────────────


def available_seasons(season_type: str = "regular_season") -> list[str]:
    """Season keys with a cached stint pkl, oldest first. The cache is the
    source of truth here, not DEFAULT_SEASONS — that list drives the site's
    season dropdown and lags the backfill."""
    pat = re.compile(rf"stints_(\d{{4}}-\d{{2}})_{season_type}\.pkl$")
    keys = [m.group(1) for f in CACHE_DIR.glob(f"stints_*_{season_type}.pkl")
            if (m := pat.search(f.name))]
    return sorted(keys)


def start_year(season_key: str) -> int:
    """'2005-06' -> 2005."""
    return int(season_key[:4])


def resolve_names(player_ids, pbp_names: dict) -> list[str]:
    """Full names for the leaderboard.

    The play-by-play name lookup abbreviates in older seasons ("K. Garnett")
    and spells out in newer ones, and load_pooled_stints lets the newest season
    win — so every player who retired before the format changed would print
    abbreviated, which is most of this leaderboard. nba_api's static player
    table is a bundled JSON (no network) covering all 5,103 historical players,
    so prefer it and keep the PBP name only as a fallback.
    """
    try:
        from nba_api.stats.static import players as _static_players
        static = {p["id"]: p["full_name"] for p in _static_players.get_players()}
    except Exception as e:                                    # pragma: no cover
        print(f"  [warn] static player table unavailable ({e}); using PBP names")
        static = {}
    return [static.get(pid) or pbp_names.get(pid, str(pid)) for pid in player_ids]


def load_pooled_stints(seasons: list[str], season_types: list[str]):
    """Concatenate cached stints across seasons, tagging each row with its
    season. Returns (stints_df, name_lookup)."""
    frames, names = [], {}
    for season in seasons:
        for st in season_types:
            sp_path = CACHE_DIR / f"stints_{season}_{st}.pkl"
            np_path = CACHE_DIR / f"stint_names_{season}_{st}.pkl"
            if not sp_path.exists():
                print(f"  [skip] {sp_path.name} missing")
                continue
            df = pd.read_pickle(sp_path)
            if df.empty:
                continue
            df = df.copy()
            df["season"] = season
            frames.append(df)
            if np_path.exists():
                with open(np_path, "rb") as f:
                    # Later seasons win, so we report a player's current name.
                    names.update(pickle.load(f))
            print(f"  {season} {st}: {len(df):,} stints")

    if not frames:
        raise RuntimeError("no cached stints found — run the ingest phase first")
    return pd.concat(frames, ignore_index=True), names


# ── Filters ───────────────────────────────────────────────────────────────────


def filter_garbage_time_fast(stints_df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized twin of nba_rapm.filter_garbage_time.

    Same rule — a stint is garbage when the margin *at its start* is >= 20 and
    <= 5:00 remains in regulation, overtime never dropped — but done with
    groupby-cumsum instead of a Python loop over 37k games, which matters at
    1M stints. tests/ has an equivalence check against the original.
    """
    df = stints_df.sort_values(["game_id", "t_start"], kind="mergesort").copy()
    g = df.groupby("game_id", sort=False)
    # Score *before* this stint = inclusive cumsum minus this stint's own points.
    home_score = g["home_pts"].cumsum() - df["home_pts"]
    away_score = g["away_pts"].cumsum() - df["away_pts"]
    lead = (home_score - away_score).abs()
    secs_left = REGULATION_END - df["t_start"]
    is_garbage = (lead >= GARBAGE_MARGIN) & (secs_left <= GARBAGE_TIME_REMAINING) & (secs_left >= 0)
    return df[~is_garbage].reset_index(drop=True)


# ── Design matrix ─────────────────────────────────────────────────────────────


def build_sparse_design(stints_df: pd.DataFrame):
    """Build the pooled weighted-ridge system as CSR.

    Each stint contributes two rows (once per team on offense). Columns are
    [offense_0..offense_n, defense_0..defense_n] — same layout as
    nba_rapm._build_design_matrix, so the coefficient unpacking matches.

    y is demeaned within season (see module docstring). Returns
    (X, y_centered, w, players, season_means).
    """
    home_lu = stints_df["home_lineup"].to_numpy()
    away_lu = stints_df["away_lineup"].to_numpy()

    players = sorted({pid for lu in home_lu for pid in lu}
                     | {pid for lu in away_lu for pid in lu})
    n_players = len(players)
    p_idx = {pid: i for i, pid in enumerate(players)}

    n_stints = len(stints_df)
    n_rows = n_stints * 2

    # 10 nonzeros per row: 5 offensive players + 5 defensive players.
    cols = np.empty(n_rows * 10, dtype=np.int32)
    home_idx = np.fromiter((p_idx[pid] for lu in home_lu for pid in lu),
                           dtype=np.int32, count=n_stints * 5).reshape(n_stints, 5)
    away_idx = np.fromiter((p_idx[pid] for lu in away_lu for pid in lu),
                           dtype=np.int32, count=n_stints * 5).reshape(n_stints, 5)

    blocks = cols.reshape(n_rows, 10)
    blocks[0::2, :5] = home_idx                  # home on offense
    blocks[0::2, 5:] = away_idx + n_players      # away defending
    blocks[1::2, :5] = away_idx                  # away on offense
    blocks[1::2, 5:] = home_idx + n_players      # home defending

    indptr = np.arange(n_rows + 1, dtype=np.int64) * 10
    data = np.ones(n_rows * 10, dtype=np.float32)
    X = sp.csr_matrix((data, cols, indptr), shape=(n_rows, n_players * 2))

    home_poss = np.maximum(stints_df["home_poss"].to_numpy(dtype=np.float64), 0.01)
    away_poss = np.maximum(stints_df["away_poss"].to_numpy(dtype=np.float64), 0.01)

    y = np.empty(n_rows, dtype=np.float64)
    w = np.empty(n_rows, dtype=np.float64)
    y[0::2] = stints_df["home_pts"].to_numpy(dtype=np.float64) / home_poss * 100
    y[1::2] = stints_df["away_pts"].to_numpy(dtype=np.float64) / away_poss * 100
    w[0::2] = home_poss
    w[1::2] = away_poss

    # ── Era centering: subtract each season's possession-weighted mean ORTG ──
    season_row = np.repeat(stints_df["season"].to_numpy(), 2)
    season_means = {}
    y_centered = y.copy()
    for season in pd.unique(season_row):
        m = season_row == season
        mean = float(np.average(y[m], weights=w[m]))
        season_means[season] = round(mean, 2)
        y_centered[m] = y[m] - mean

    return X, y_centered, w, players, season_means


def fit_ridge(X, y, w, alpha: float) -> np.ndarray:
    """Weighted ridge on a sparse system. lsqr handles 2M x 5.7k fine; the
    dense solvers nba_rapm relies on do not."""
    model = Ridge(alpha=alpha, fit_intercept=False, solver="lsqr", max_iter=10_000)
    model.fit(X, y, sample_weight=w)
    return model.coef_


def find_best_alpha(X, y, w, alphas, cv: int = 3, random_state: int = 0):
    """Pick alpha by K-fold CV, split at the stint level so a stint's offensive
    and defensive rows never straddle the train/test boundary."""
    n_stints = X.shape[0] // 2
    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    rows = []
    for alpha in alphas:
        fold_rmses = []
        for train_st, test_st in kf.split(np.arange(n_stints)):
            tr = np.concatenate([train_st * 2, train_st * 2 + 1])
            te = np.concatenate([test_st * 2, test_st * 2 + 1])
            coef = fit_ridge(X[tr], y[tr], w[tr], alpha)
            err = X[te] @ coef - y[te]
            fold_rmses.append(float(np.sqrt(np.average(err ** 2, weights=w[te]))))
        rmse = float(np.mean(fold_rmses))
        rows.append({"alpha": float(alpha), "cv_rmse": rmse})
        print(f"    alpha={alpha:>9.1f}   CV weighted RMSE={rmse:.4f}")
    scores = pd.DataFrame(rows)
    best = float(scores.loc[scores["cv_rmse"].idxmin(), "alpha"])
    print(f"    best alpha: {best:.1f}")
    return best, scores


def split_half_stability(stints_df: pd.DataFrame, alpha: float,
                         qualified_ids=None, seed: int = 0) -> dict:
    """How reproducible is the ranking?

    The CV surface is flat enough that "CV picked it" says little about whether
    the *ordering* is signal. So: split games (not stints) into two random
    halves, fit the pooled model independently on each, and correlate the two
    sets of player coefficients. Splitting by game keeps both halves spread
    across all 30 seasons, so each player is estimated from the same eras twice
    and the only difference is sampling noise.

    Correlation here is an honest reliability ceiling for the full-data fit:
    each half has half the possessions, so the full fit is meaningfully more
    stable than these numbers, but a weak split-half correlation would mean the
    leaderboard ordering is mostly noise.
    """
    rng = np.random.default_rng(seed)
    games = stints_df["game_id"].unique()
    side = dict(zip(games, rng.integers(0, 2, len(games))))
    mask = stints_df["game_id"].map(side).to_numpy().astype(bool)

    fits = []
    for half in (mask, ~mask):
        sub = stints_df[half].reset_index(drop=True)
        X, y, w, players, _ = build_sparse_design(sub)
        coef = fit_ridge(X, y, w, alpha)
        n = len(players)
        fits.append(pd.DataFrame({
            "PLAYER_ID": players,
            "ORAPM": coef[:n],
            "DRAPM": -coef[n:],
            "RAPM": coef[:n] - coef[n:],
        }))

    m = fits[0].merge(fits[1], on="PLAYER_ID", suffixes=("_a", "_b"))
    if qualified_ids is not None:
        m = m[m["PLAYER_ID"].isin(set(qualified_ids))]
    out = {"n": len(m)}
    for c in ("ORAPM", "DRAPM", "RAPM"):
        out[f"r_{c}"] = round(float(m[f"{c}_a"].corr(m[f"{c}_b"])), 3)
        out[f"rho_{c}"] = round(float(m[f"{c}_a"].corr(m[f"{c}_b"], method="spearman")), 3)
    return out


# ── Per-player career accounting ──────────────────────────────────────────────


def career_table(stints_df: pd.DataFrame) -> pd.DataFrame:
    """Possessions and seasons played per player, from the same filtered stints
    the ridge was fit on. POSS matches nba_rapm's convention: a stint's combined
    (home + away) possessions credited to all 10 players on the floor."""
    total = stints_df["home_poss"].to_numpy() + stints_df["away_poss"].to_numpy()
    seasons = stints_df["season"].to_numpy()

    pid_col, season_col, poss_col = [], [], []
    for lineups in (stints_df["home_lineup"].to_numpy(), stints_df["away_lineup"].to_numpy()):
        for i, lu in enumerate(lineups):
            for pid in lu:
                pid_col.append(pid)
                season_col.append(seasons[i])
                poss_col.append(total[i])

    long = pd.DataFrame({"PLAYER_ID": pid_col, "season": season_col, "POSS": poss_col})
    per_season = long.groupby(["PLAYER_ID", "season"], sort=False)["POSS"].sum().reset_index()

    out = per_season.groupby("PLAYER_ID").agg(
        POSS=("POSS", "sum"),
        SEASONS=("season", "nunique"),
        FIRST_SEASON=("season", "min"),
        LAST_SEASON=("season", "max"),
    ).reset_index()
    return out, per_season


# ── Three-year peak ───────────────────────────────────────────────────────────


def season_windows(seasons: list[str], k: int = PEAK_WINDOW) -> list[tuple[str, ...]]:
    """Every run of k consecutive seasons. 30 seasons -> 28 three-year windows."""
    return [tuple(seasons[i:i + k]) for i in range(len(seasons) - k + 1)]


def fit_all_windows(stints_df: pd.DataFrame, per_season: pd.DataFrame,
                    seasons: list[str], *, k: int = PEAK_WINDOW,
                    alpha: float = PEAK_ALPHA,
                    min_season_poss: float = MIN_SEASON_POSS) -> pd.DataFrame:
    """Fit an independent pooled RAPM inside each k-season window.

    This is the honest way to get a 3-year peak: each window is its own ridge,
    solved from only that window's stints, so teammates and opponents are
    adjusted for using the players who were actually on the floor at the time.
    Averaging a player's three single-season coefficients would not do that —
    it would just average three noisier estimates.

    One fixed alpha across every window (see PEAK_ALPHA) — varying it would
    change the coefficient scale window to window and make the peaks
    incomparable, which is the whole point of the exercise.

    Returns one row per (player, window) with the player's possessions in that
    window and the smallest per-season possession count inside it.
    """
    season_poss = per_season.set_index(["PLAYER_ID", "season"])["POSS"]

    rows = []
    for win in season_windows(seasons, k):
        sub = stints_df[stints_df["season"].isin(win)].reset_index(drop=True)
        if sub.empty:
            continue
        X, y, w, players, _ = build_sparse_design(sub)
        coef = fit_ridge(X, y, w, alpha)
        n = len(players)

        # Possessions in this window, and the weakest of the k seasons — a
        # player who missed one season of the window has a peak built on 2.
        poss = np.array([sum(float(season_poss.get((pid, s), 0.0)) for s in win)
                         for pid in players])
        floor = np.array([min(float(season_poss.get((pid, s), 0.0)) for s in win)
                          for pid in players])

        rows.append(pd.DataFrame({
            "PLAYER_ID": players,
            "WINDOW": f"{win[0]}..{win[-1]}",
            "ORAPM": coef[:n].round(2),
            "DRAPM": (-coef[n:]).round(2),
            "RAPM": (coef[:n] - coef[n:]).round(2),
            "WIN_POSS": poss.round(1),
            "MIN_SEASON_POSS": floor.round(1),
        }))
        print(f"    {win[0]}..{win[-1]}  {len(sub):>7,} stints  {n:>4} players")

    out = pd.concat(rows, ignore_index=True)
    return out[out["MIN_SEASON_POSS"] >= min_season_poss].reset_index(drop=True)


def pick_peaks(windows_df: pd.DataFrame) -> pd.DataFrame:
    """Each player's best window by RAPM, plus how many windows they had.

    N_WINDOWS is carried through deliberately: taking a max over more draws
    inflates the winner, so a 20-season career gets more chances at a high
    peak than a 6-season one. It is the number you need to judge how much of
    a peak is selection.
    """
    idx = windows_df.groupby("PLAYER_ID")["RAPM"].idxmax()
    peaks = windows_df.loc[idx].copy()
    counts = windows_df.groupby("PLAYER_ID").size().rename("N_WINDOWS")
    return peaks.merge(counts, on="PLAYER_ID", how="left").reset_index(drop=True)


def peak_selection_bias(stints_df: pd.DataFrame, seasons: list[str], *,
                        k: int = PEAK_WINDOW, alpha: float = PEAK_ALPHA,
                        qualified_ids=None, seed: int = 0) -> dict:
    """Measure the winner's curse in peak selection, and refit its slope.

    Split games into halves, fit all windows on each half independently, then
    for every player pick their best window *using half A* and re-read that
    same window's value *from half B*. A is contaminated by the selection; B is
    not, because B had no say in which window was chosen. The gap between them
    is the inflation, and regressing it on ln(N_WINDOWS) gives the slope that
    PEAK_SELECTION_SLOPE is derived from.

    Also reports how often the two halves even agree on *which* window was the
    peak — which is the number that says whether "his peak was 2006-09" is a
    claim the data supports.
    """
    rng = np.random.default_rng(seed)
    games = stints_df["game_id"].unique()
    side = dict(zip(games, rng.integers(0, 2, len(games))))
    mask = stints_df["game_id"].map(side).to_numpy().astype(bool)

    halves = []
    for h in (mask, ~mask):
        sub = stints_df[h].reset_index(drop=True)
        _, ps = career_table(sub)
        w = fit_all_windows(sub, ps, seasons, k=k, alpha=alpha,
                            min_season_poss=MIN_SEASON_POSS / 2)
        halves.append(w[["PLAYER_ID", "WINDOW", "RAPM"]])

    m = halves[0].merge(halves[1], on=["PLAYER_ID", "WINDOW"], suffixes=("_a", "_b"))
    if qualified_ids is not None:
        m = m[m["PLAYER_ID"].isin(set(qualified_ids))]

    sel = m.loc[m.groupby("PLAYER_ID")["RAPM_a"].idxmax()].set_index("PLAYER_ID")
    alt = m.loc[m.groupby("PLAYER_ID")["RAPM_b"].idxmax()].set_index("PLAYER_ID")
    n_win = m.groupby("PLAYER_ID").size()

    infl = sel["RAPM_a"] - sel["RAPM_b"]
    slope, intercept = np.polyfit(np.log(n_win.loc[sel.index].values.astype(float)),
                                  infl.values, 1)
    return {
        "n": len(sel),
        "inflation_half": round(float(infl.mean()), 2),
        "slope_half": round(float(slope), 3),
        "slope_full": round(float(slope) / np.sqrt(2), 3),
        "r_peak": round(float(sel["RAPM_a"].corr(sel["RAPM_b"])), 3),
        "same_window_pct": round(100 * float((sel["WINDOW"] == alt["WINDOW"]).mean()), 1),
    }


# ── Eligibility ───────────────────────────────────────────────────────────────


def apply_eligibility(df: pd.DataFrame, *, min_seasons: int = MIN_SEASONS,
                      percentile: float = POSS_PERCENTILE,
                      min_season_poss: float = 0.0,
                      per_season: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Filter to the population the leaderboard is about.

    Three gates, applied in the order they were specified:
      1. played at least one season in the 21st century (2000-01 or later)
      2. at least `min_seasons` seasons of data
      3. career possessions at or above the `percentile`-th percentile *of the
         cohort surviving gates 1-2* — the threshold is a noise floor, so it is
         measured against the players actually in contention, not against the
         thousands of cup-of-coffee careers in the raw pool.
    """
    info = {"pool": len(df)}

    if min_season_poss > 0 and per_season is not None:
        # Recount seasons — and re-derive the career span — from seasons that
        # clear the floor, so a phantom 4-possession row can't extend a career.
        kept = per_season[per_season["POSS"] >= min_season_poss]
        agg = kept.groupby("PLAYER_ID").agg(
            SEASONS=("season", "nunique"),
            FIRST_SEASON=("season", "min"),
            LAST_SEASON=("season", "max"),
        )
        df = df.drop(columns=["SEASONS", "FIRST_SEASON", "LAST_SEASON"])
        df = df.merge(agg, on="PLAYER_ID", how="inner")

    modern = df[df["LAST_SEASON"].map(start_year) >= FIRST_21C_SEASON]
    info["played_21c"] = len(modern)

    seasoned = modern[modern["SEASONS"] >= min_seasons]
    info["ge_min_seasons"] = len(seasoned)

    threshold = float(np.percentile(seasoned["POSS"], percentile))
    qualified = seasoned[seasoned["POSS"] >= threshold]
    info["poss_threshold"] = round(threshold, 1)
    info["qualified"] = len(qualified)

    return qualified.copy(), info


# ── Driver ────────────────────────────────────────────────────────────────────


def run(alpha, season_types: list[str], min_seasons: int, percentile: float,
        min_season_poss: float, cv: int, reuse: bool) -> pd.DataFrame:
    t0 = time.monotonic()

    if reuse and FIT_PKL.exists():
        print(f"Reusing cached fit {FIT_PKL.name}")
        full = pd.read_pickle(FIT_PKL)
        per_season = pd.read_pickle(CACHE_DIR / "career_rapm_per_season.pkl")
    else:
        seasons = available_seasons(_SEASON_TYPES["reg"])
        print(f"Seasons on disk: {seasons[0]} .. {seasons[-1]} ({len(seasons)})")

        print("\n[1/5] loading stints")
        stints, names = load_pooled_stints(seasons, season_types)
        print(f"  pooled: {len(stints):,} stints")

        print("\n[2/5] filtering")
        before = len(stints)
        stints = filter_garbage_time_fast(stints)
        print(f"  dropped {before - len(stints):,} garbage-time stints")
        keep = (stints["home_poss"] + stints["away_poss"]) >= MIN_STINT_POSS
        stints = stints[keep].reset_index(drop=True)
        print(f"  {len(stints):,} stints remain (min_poss={MIN_STINT_POSS})")

        print("\n[3/5] building sparse design matrix")
        X, y, w, players, season_means = build_sparse_design(stints)
        n_players = len(players)
        print(f"  X: {X.shape[0]:,} x {X.shape[1]:,}  "
              f"({X.nnz:,} nonzeros, {X.data.nbytes / 1e6:.0f} MB)  "
              f"{n_players:,} players")
        print(f"  league ORTG {season_means[min(season_means)]} ({min(season_means)}) "
              f"-> {season_means[max(season_means)]} ({max(season_means)}); "
              f"demeaned within season")

        print("\n[4/5] fitting ridge")
        if alpha == "auto":
            alpha, _ = find_best_alpha(X, y, w, np.logspace(2.5, 4.5, 6), cv=cv)
        alpha = float(alpha)
        coef = fit_ridge(X, y, w, alpha)
        print(f"  fit complete (alpha={alpha:.1f})")

        print("\n[5/5] assembling careers")
        careers, per_season = career_table(stints)
        full = pd.DataFrame({
            "PLAYER_ID": players,
            "PLAYER_NAME": resolve_names(players, names),
            "ORAPM": coef[:n_players].round(2),
            "DRAPM": (-coef[n_players:]).round(2),
        })
        full["RAPM"] = (full["ORAPM"] + full["DRAPM"]).round(2)
        full = full.merge(careers, on="PLAYER_ID", how="left")
        full.attrs["alpha"] = alpha
        full.attrs["season_means"] = season_means
        full.to_pickle(FIT_PKL)
        per_season.to_pickle(CACHE_DIR / "career_rapm_per_season.pkl")
        print(f"  wrote {FIT_PKL.name}")

    # Career value: RAPM over replacement, in wins, same calibration as nba_rapm.
    full["VORP"] = ((full["RAPM"] + 2.0) * full["POSS"] / 100.0 / 26.0).round(1)

    qualified, info = apply_eligibility(
        full, min_seasons=min_seasons, percentile=percentile,
        min_season_poss=min_season_poss, per_season=per_season)

    print(f"\nEligibility: {info['pool']:,} players in pool -> "
          f"{info['played_21c']:,} played 2000-01+ -> "
          f"{info['ge_min_seasons']:,} with >={min_seasons} seasons -> "
          f"{info['qualified']:,} above the {percentile:g}th pct possession bar "
          f"({info['poss_threshold']:,.0f} poss)")

    ranked = qualified.sort_values("RAPM", ascending=False).reset_index(drop=True)
    ranked.index += 1
    out_csv = CACHE_DIR / "career_rapm_leaderboard.csv"
    ranked.to_csv(out_csv, index_label="RANK")
    print(f"Wrote {out_csv}")
    print(f"Total {(time.monotonic() - t0) / 60:.1f} min\n")
    return ranked


def run_peak(alpha, season_types: list[str], percentile: float,
             min_season_poss: float, k: int, reuse: bool) -> pd.DataFrame:
    """Three-year-peak leaderboard: each player's best k-season window."""
    t0 = time.monotonic()
    seasons = available_seasons(_SEASON_TYPES["reg"])

    if reuse and FIT_PKL_PEAK.exists():
        print(f"Reusing cached window fits {FIT_PKL_PEAK.name}")
        windows_df = pd.read_pickle(FIT_PKL_PEAK)
        careers = pd.read_pickle(CACHE_DIR / "career_rapm_careers.pkl")
        per_season = pd.read_pickle(CACHE_DIR / "career_rapm_per_season.pkl")
    else:
        print(f"Seasons on disk: {seasons[0]} .. {seasons[-1]} ({len(seasons)})")
        print("\n[1/4] loading stints")
        stints, names = load_pooled_stints(seasons, season_types)
        stints = filter_garbage_time_fast(stints)
        stints = stints[(stints["home_poss"] + stints["away_poss"]) >= MIN_STINT_POSS]
        stints = stints.reset_index(drop=True)
        print(f"  {len(stints):,} stints after filtering")

        print("\n[2/4] career accounting")
        careers, per_season = career_table(stints)
        careers["PLAYER_NAME"] = resolve_names(careers["PLAYER_ID"], names)
        careers.to_pickle(CACHE_DIR / "career_rapm_careers.pkl")
        per_season.to_pickle(CACHE_DIR / "career_rapm_per_season.pkl")

        print(f"\n[3/4] fitting {len(season_windows(seasons, k))} {k}-season windows")
        windows_df = fit_all_windows(stints, per_season, seasons, k=k,
                                     alpha=float(alpha),
                                     min_season_poss=min_season_poss)
        windows_df.to_pickle(FIT_PKL_PEAK)
        print(f"  wrote {FIT_PKL_PEAK.name} ({len(windows_df):,} player-windows)")

    print("\n[4/4] selecting peaks")
    peaks = pick_peaks(windows_df)
    # RAPM is the raw peak; RAPM_ADJ discounts it for how many chances the
    # player had to draw a lucky window (see PEAK_SELECTION_SLOPE).
    peaks["RAPM_ADJ"] = (peaks["RAPM"]
                         - PEAK_SELECTION_SLOPE * np.log(peaks["N_WINDOWS"])).round(2)
    peaks = peaks.merge(
        careers[["PLAYER_ID", "PLAYER_NAME", "POSS", "SEASONS", "FIRST_SEASON", "LAST_SEASON"]],
        on="PLAYER_ID", how="left").rename(columns={"POSS": "CAREER_POSS"})

    # Same 21st-century gate as the career version: the *player* must have
    # appeared in 2000-01 or later, but their peak window may sit earlier.
    kept = per_season[per_season["POSS"] >= min_season_poss]
    last = kept.groupby("PLAYER_ID")["season"].max()
    peaks["LAST_SEASON"] = peaks["PLAYER_ID"].map(last)
    pool = len(peaks)
    peaks = peaks[peaks["LAST_SEASON"].notna()]
    modern = peaks[peaks["LAST_SEASON"].map(start_year) >= FIRST_21C_SEASON]

    threshold = float(np.percentile(modern["WIN_POSS"], percentile))
    qualified = modern[modern["WIN_POSS"] >= threshold].copy()

    print(f"\nEligibility: {pool:,} players with a complete {k}-season window -> "
          f"{len(modern):,} played 2000-01+ -> {len(qualified):,} above the "
          f"{percentile:g}th pct window-possession bar ({threshold:,.0f} poss)")

    ranked = qualified.sort_values("RAPM", ascending=False).reset_index(drop=True)
    ranked.index += 1
    out_csv = CACHE_DIR / "career_rapm_peak_leaderboard.csv"
    ranked.to_csv(out_csv, index_label="RANK")
    print(f"Wrote {out_csv}")
    print(f"Total {(time.monotonic() - t0) / 60:.1f} min\n")
    return ranked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--alpha", default=None,
                    help='ridge alpha, or "auto" for CV. Defaults to '
                         f'{DEFAULT_ALPHA} (career) / {PEAK_ALPHA} (peak)')
    ap.add_argument("--include-playoffs", action="store_true",
                    help="pool playoff stints in as well as regular season")
    ap.add_argument("--min-seasons", type=int, default=MIN_SEASONS)
    ap.add_argument("--percentile", type=float, default=POSS_PERCENTILE)
    ap.add_argument("--min-season-poss", type=float, default=MIN_SEASON_POSS,
                    help="possessions a season needs to count toward --min-seasons")
    ap.add_argument("--cv", type=int, default=3)
    ap.add_argument("--top", type=int, default=50)
    ap.add_argument("--reuse", action="store_true",
                    help="re-rank the cached fit instead of refitting")
    ap.add_argument("--mode", choices=("career", "peak"), default="career",
                    help="career: one coefficient per career. "
                         "peak: best k-season window (--window)")
    ap.add_argument("--window", type=int, default=PEAK_WINDOW,
                    help="seasons per window in --mode peak")
    args = ap.parse_args()

    types = [_SEASON_TYPES["reg"]]
    if args.include_playoffs:
        types.append(_SEASON_TYPES["playoffs"])

    default_alpha = PEAK_ALPHA if args.mode == "peak" else DEFAULT_ALPHA
    alpha = args.alpha if args.alpha is not None else default_alpha
    alpha = "auto" if alpha == "auto" else float(alpha)

    if args.mode == "peak":
        ranked = run_peak(alpha, types, args.percentile, args.min_season_poss,
                          args.window, args.reuse)
        cols = ["PLAYER_NAME", "WINDOW", "ORAPM", "DRAPM", "RAPM", "RAPM_ADJ",
                "WIN_POSS", "N_WINDOWS", "SEASONS"]
    else:
        ranked = run(alpha, types, args.min_seasons, args.percentile,
                     args.min_season_poss, args.cv, args.reuse)
        cols = ["PLAYER_NAME", "ORAPM", "DRAPM", "RAPM", "VORP", "POSS",
                "SEASONS", "FIRST_SEASON", "LAST_SEASON"]

    if args.top:
        print(ranked.head(args.top)[cols].to_string())


if __name__ == "__main__":
    main()
