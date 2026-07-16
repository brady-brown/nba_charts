# nba_rapm.py
"""
Compute split RAPM (Regularized Adjusted Plus-Minus) for NBA players.

Model: weighted ridge regression with separate offensive and defensive columns
per player. Each stint contributes two rows (once per team on offense).
Target: ORTG (points per 100 possessions).
Result: ORAPM, DRAPM, RAPM — all in points per 100 possessions above/below average.
Final output also includes per-game and per-100-possession box stats.

Ported from the WNBA version (wnba/data/rapm.py); the only league-specific
differences live upstream in nba_stints.py (league_id, quarter length, V3
play-by-play). The ridge math here is league-agnostic.
"""

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from nba_stints import build_stints, get_player_stats

# ── Box stat helpers ──────────────────────────────────────────────────────────

_PG_COLS = ["GP", "MIN", "PTS", "REB", "AST", "STL", "BLK", "TOV", "FG_PCT", "FG3_PCT"]
_P100_COLS = ["PTS", "REB", "AST", "STL", "BLK", "TOV"]


def _combine_stats(dfs: list[pd.DataFrame], stat_cols: list[str]) -> pd.DataFrame:
    """
    Merge stats across multiple seasons.
    Numeric columns are GP-weighted averages; GP itself is summed.
    """
    keep = ["PLAYER_ID", "PLAYER_NAME", "GP"] + [c for c in stat_cols if c != "GP"]
    combined = pd.concat([df[keep] for df in dfs if not df.empty], ignore_index=True)

    out_rows = []
    for pid, grp in combined.groupby("PLAYER_ID", sort=False):
        total_gp = grp["GP"].sum()
        row: dict = {
            "PLAYER_ID": pid,
            "PLAYER_NAME": grp["PLAYER_NAME"].iloc[0],
            "GP": total_gp,
        }
        for col in stat_cols:
            if col == "GP":
                continue
            row[col] = (grp[col] * grp["GP"]).sum() / total_gp if total_gp > 0 else 0.0
        out_rows.append(row)

    return pd.DataFrame(out_rows)


def _fetch_box_stats(seasons, season_type: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pull and combine per-game + per-100 stats across all requested seasons."""
    if isinstance(seasons, str):
        seasons = [seasons]

    pg_frames, p100_frames = [], []
    for season in seasons:
        pg, p100 = get_player_stats(season, season_type=season_type)
        pg_frames.append(pg)
        p100_frames.append(p100)

    pg_combined = _combine_stats(pg_frames, _PG_COLS)
    p100_combined = _combine_stats(p100_frames, _P100_COLS)

    # Most recent season's team abbreviation per player
    team_lookup = pd.concat(pg_frames, ignore_index=True)[
        ["PLAYER_ID", "TEAM_ABBREVIATION"]
    ].drop_duplicates("PLAYER_ID", keep="last")
    pg_combined = pg_combined.merge(team_lookup, on="PLAYER_ID", how="left")

    # Rename to avoid column clashes when merging
    pg_combined = pg_combined.rename(columns={c: f"{c}_PG" for c in _PG_COLS})
    p100_combined = p100_combined.rename(columns={c: f"{c}_100" for c in _P100_COLS})

    return pg_combined, p100_combined


# ── Garbage time filter ───────────────────────────────────────────────────────


def filter_garbage_time(
    stints_df: pd.DataFrame,
    margin: float = 20.0,
    time_remaining: float = 300.0,
) -> pd.DataFrame:
    """
    Drop stints that occur during garbage time.

    A stint is garbage time when the *score margin at its start* meets or
    exceeds ``margin`` points AND ``time_remaining`` seconds (or fewer) are
    left in regulation.  Overtime stints are never dropped.

    Parameters
    ----------
    stints_df      : stint DataFrame (as returned by build_stints)
    margin         : absolute point-difference threshold (default 20)
    time_remaining : seconds-left-in-regulation threshold (default 300 = 5 min)
    """
    REGULATION_END = 4 * 720  # 2880 s

    filtered = []
    for _, game in stints_df.groupby("game_id", sort=False):
        game = game.sort_values("t_start").copy()
        # Running score margin at the *start* of each stint (shift cumsum by 1)
        home_score = game["home_pts"].cumsum().shift(1, fill_value=0.0)
        away_score = game["away_pts"].cumsum().shift(1, fill_value=0.0)
        lead = (home_score - away_score).abs()
        secs_left = REGULATION_END - game["t_start"]
        is_garbage = (lead >= margin) & (secs_left <= time_remaining) & (secs_left >= 0)
        filtered.append(game[~is_garbage])

    return pd.concat(filtered, ignore_index=True)


# ── Raw on/off splits ───────────────────────────────────────────────────────


def _compute_on_off(stints_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate the raw on-court / off-court splits that the ridge is fit on.

    For each player we accumulate the team-offense and opponent-offense
    points and possessions both while the player is ON the court and while
    their team plays without them (OFF). Off-court is computed relative to
    each player's primary team — the team they logged the most on-court
    possessions with — so mid-season trades are handled only approximately.

    Returns a DataFrame keyed by PLAYER_ID with columns:
      ON_ORTG, ON_DRTG, ON_NET, OFF_ORTG, OFF_DRTG, OFF_NET, ON_OFF,
      ON_POSS_O, ON_POSS_D, OFF_POSS_O, OFF_POSS_D
    """
    # Primary team = team with the most on-court possessions for each player.
    player_team_poss: dict = defaultdict(lambda: defaultdict(float))
    for s in stints_df.itertuples(index=False):
        stint_poss = float(s.home_poss) + float(s.away_poss)
        for pid in s.home_lineup:
            player_team_poss[pid][s.home_team_id] += stint_poss
        for pid in s.away_lineup:
            player_team_poss[pid][s.away_team_id] += stint_poss
    primary_team = {
        pid: max(tp, key=tp.get) for pid, tp in player_team_poss.items()
    }
    team_roster: dict = defaultdict(set)
    for pid, t in primary_team.items():
        team_roster[t].add(pid)

    on_o_pts: dict = defaultdict(float); on_o_poss: dict = defaultdict(float)
    on_d_pts: dict = defaultdict(float); on_d_poss: dict = defaultdict(float)
    off_o_pts: dict = defaultdict(float); off_o_poss: dict = defaultdict(float)
    off_d_pts: dict = defaultdict(float); off_d_poss: dict = defaultdict(float)

    for s in stints_df.itertuples(index=False):
        hp, ap = float(s.home_poss), float(s.away_poss)
        hpts, apts = float(s.home_pts), float(s.away_pts)
        h_lu, a_lu = s.home_lineup, s.away_lineup

        # On-court: each player gets their own team's offense and the
        # opponent's offense (their defense).
        for pid in h_lu:
            on_o_pts[pid] += hpts; on_o_poss[pid] += hp
            on_d_pts[pid] += apts; on_d_poss[pid] += ap
        for pid in a_lu:
            on_o_pts[pid] += apts; on_o_poss[pid] += ap
            on_d_pts[pid] += hpts; on_d_poss[pid] += hp

        # Off-court: rostered teammates not in the lineup for this stint.
        for pid in team_roster[s.home_team_id] - h_lu:
            off_o_pts[pid] += hpts; off_o_poss[pid] += hp
            off_d_pts[pid] += apts; off_d_poss[pid] += ap
        for pid in team_roster[s.away_team_id] - a_lu:
            off_o_pts[pid] += apts; off_o_poss[pid] += ap
            off_d_pts[pid] += hpts; off_d_poss[pid] += hp

    def rtg(pts: float, poss: float) -> float:
        return pts / poss * 100 if poss > 0 else np.nan

    rows = []
    for pid in primary_team:
        on_ortg = rtg(on_o_pts[pid], on_o_poss[pid])
        on_drtg = rtg(on_d_pts[pid], on_d_poss[pid])
        off_ortg = rtg(off_o_pts[pid], off_o_poss[pid])
        off_drtg = rtg(off_d_pts[pid], off_d_poss[pid])
        on_net = on_ortg - on_drtg
        off_net = off_ortg - off_drtg
        rows.append({
            "PLAYER_ID": pid,
            "ON_ORTG": on_ortg,
            "ON_DRTG": on_drtg,
            "ON_NET": on_net,
            "OFF_ORTG": off_ortg,
            "OFF_DRTG": off_drtg,
            "OFF_NET": off_net,
            "ON_OFF": on_net - off_net,
            "ON_POSS_O": on_o_poss[pid],
            "ON_POSS_D": on_d_poss[pid],
            "OFF_POSS_O": off_o_poss[pid],
            "OFF_POSS_D": off_d_poss[pid],
        })

    out = pd.DataFrame(rows)
    rtg_cols = ["ON_ORTG", "ON_DRTG", "ON_NET", "OFF_ORTG", "OFF_DRTG",
                "OFF_NET", "ON_OFF"]
    poss_cols = ["ON_POSS_O", "ON_POSS_D", "OFF_POSS_O", "OFF_POSS_D"]
    out[rtg_cols] = out[rtg_cols].round(1)
    out[poss_cols] = out[poss_cols].round(1)
    return out


# ── Luck adjustment ───────────────────────────────────────────────────────────


def luck_adjust_on_off(
    on_off_df: pd.DataFrame,
    stints_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply empirical-Bayes (James-Stein) shrinkage to raw on/off splits.

    Short on/off samples swing wildly because shooting outcomes are noisy.
    This estimates the per-player noise variance from their possession counts
    and the cross-stint ORTG distribution, infers the true-signal variance
    across all players, then shrinks each player's ON_OFF toward the league
    mean proportionally:

        ON_OFF_LUCK_ADJ = μ + k × (ON_OFF − μ)
        k = signal_var / (signal_var + noise_var_i)

    k is stored as ON_OFF_SHRINKAGE (0 = full shrink to mean, 1 = trust data).

    Can be called directly on any DataFrame that contains the columns
    ON_OFF, ON_POSS_O, ON_POSS_D, OFF_POSS_O, OFF_POSS_D.

    Parameters
    ----------
    on_off_df  : per-player on/off DataFrame (e.g. from compute_rapm output)
    stints_df  : the underlying stint data — used to estimate shot variance
    """
    df = on_off_df.copy()
    required = ["ON_OFF", "ON_POSS_O", "ON_POSS_D", "OFF_POSS_O", "OFF_POSS_D"]
    if not all(c in df.columns for c in required):
        raise ValueError(f"on_off_df must contain: {required}")

    valid = df["ON_OFF"].dropna()
    if len(valid) < 5:
        df["ON_OFF_LUCK_ADJ"] = df["ON_OFF"]
        df["ON_OFF_SHRINKAGE"] = 1.0
        return df

    # Estimate σ²_X = Var(pts per possession) from stint data.
    #
    # A per-stint ORTG is 100 * X̄ where X̄ is mean pts/poss over n possessions.
    # So Var(stint ORTG) ≈ σ²_X * 10000 / avg_poss_per_stint.
    # Solving: σ²_X = Var(stint ORTG) * avg_poss_per_stint / 10000.
    h_ortg = (stints_df["home_pts"].values
              / np.maximum(stints_df["home_poss"].values, 0.01) * 100)
    a_ortg = (stints_df["away_pts"].values
              / np.maximum(stints_df["away_poss"].values, 0.01) * 100)
    sigma2_stint = float(np.var(np.concatenate([h_ortg, a_ortg])))
    avg_stint_poss = float(
        (stints_df["home_poss"].mean() + stints_df["away_poss"].mean()) / 2.0
    )
    sigma2_ppp = sigma2_stint * avg_stint_poss / 10_000.0  # ≈ 0.9–1.2 for NBA

    # ON_OFF = (ON_ORTG − ON_DRTG) − (OFF_ORTG − OFF_DRTG): four independent
    # rating terms.  Var(ORTG over n poss) = σ²_X * 10000 / n.
    eps = 1.0
    noise_var = sigma2_ppp * 10_000.0 * (
        1.0 / df["ON_POSS_O"].clip(lower=eps)
        + 1.0 / df["ON_POSS_D"].clip(lower=eps)
        + 1.0 / df["OFF_POSS_O"].clip(lower=eps)
        + 1.0 / df["OFF_POSS_D"].clip(lower=eps)
    )

    mu = float(valid.mean())
    obs_var = float(valid.var())
    signal_var = max(obs_var - float(noise_var.mean()), 0.5)

    k = signal_var / (signal_var + noise_var)
    df["ON_OFF_LUCK_ADJ"] = (mu + k * (df["ON_OFF"] - mu)).round(1)
    df["ON_OFF_SHRINKAGE"] = k.round(3)
    return df


# ── Design matrix ─────────────────────────────────────────────────────────────


def _build_design_matrix(stints_df: pd.DataFrame):
    """
    Build the weighted-ridge design matrix from stints.

    Each stint contributes two rows (one per offensive team). The first
    n_players columns are offensive indicators, the second n_players are
    defensive. Target y is the stint ORTG; weight w is possessions.

    Returns (X, y, w, all_players, p_idx).
    """
    all_players = sorted(
        {
            pid
            for lineup in stints_df["home_lineup"].tolist()
            + stints_df["away_lineup"].tolist()
            for pid in lineup
        }
    )
    n_players = len(all_players)
    p_idx = {pid: i for i, pid in enumerate(all_players)}

    n_rows = len(stints_df) * 2
    n_cols = n_players * 2

    X = np.zeros((n_rows, n_cols), dtype=np.float32)
    y = np.zeros(n_rows, dtype=np.float32)
    w = np.zeros(n_rows, dtype=np.float32)

    for i, stint in enumerate(stints_df.itertuples(index=False)):
        home_poss = max(float(stint.home_poss), 0.01)
        away_poss = max(float(stint.away_poss), 0.01)
        home_ortg = float(stint.home_pts) / home_poss * 100
        away_ortg = float(stint.away_pts) / away_poss * 100

        r_home = i * 2
        r_away = i * 2 + 1

        for pid in stint.home_lineup:
            X[r_home, p_idx[pid]] = 1.0
            X[r_away, n_players + p_idx[pid]] = 1.0
        for pid in stint.away_lineup:
            X[r_away, p_idx[pid]] = 1.0
            X[r_home, n_players + p_idx[pid]] = 1.0

        y[r_home], w[r_home] = home_ortg, home_poss
        y[r_away], w[r_away] = away_ortg, away_poss

    return X, y, w, all_players, p_idx


def _fit_weighted_ridge(X, y, w, alpha: float):
    """Weighted ridge: center y by its weighted mean, scale rows by √w, fit."""
    y_mean = np.average(y, weights=w)
    sqrt_w = np.sqrt(w)
    model = Ridge(alpha=alpha, fit_intercept=False, max_iter=10_000)
    model.fit(X * sqrt_w[:, np.newaxis], (y - y_mean) * sqrt_w)
    return model.coef_, y_mean


# ── Alpha tuning ──────────────────────────────────────────────────────────────


def find_best_alpha(
    stints_df: pd.DataFrame,
    alphas=None,
    cv: int = 5,
    min_stint_poss: float = 0.5,
    random_state: int = 0,
    verbose: bool = True,
) -> tuple[float, pd.DataFrame]:
    """
    Pick the ridge alpha that best predicts held-out stints via K-fold CV.

    Folds are split at the *stint* level (both rows of a stint stay together)
    so the offensive/defensive halves of a possession can't leak across the
    train/test boundary. For each alpha we fit weighted ridge on the training
    stints and score possession-weighted RMSE of predicted vs actual ORTG on
    the held-out stints, averaged over folds.

    Parameters
    ----------
    stints_df      : stint DataFrame (as returned by build_stints)
    alphas         : iterable of alphas to try; default is a log grid
                     from 100 to ~31,600
    cv             : number of folds
    min_stint_poss : drop stints below this many combined possessions first
    random_state   : seed for the fold shuffle

    Returns
    -------
    best_alpha : the alpha with the lowest mean CV RMSE
    scores     : DataFrame with columns [alpha, cv_rmse] for every alpha tried
    """
    if alphas is None:
        alphas = np.logspace(2, 4.5, 12)
    alphas = [float(a) for a in alphas]

    total_poss = stints_df["home_poss"] + stints_df["away_poss"]
    stints_df = stints_df[total_poss >= min_stint_poss]
    n_stints = len(stints_df)
    if n_stints < cv:
        raise ValueError(f"Need at least {cv} stints to run {cv}-fold CV.")

    X, y, w, _, _ = _build_design_matrix(stints_df)

    kf = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    stint_idx = np.arange(n_stints)

    if verbose:
        print(f"Tuning alpha over {len(alphas)} values, {cv}-fold CV "
              f"on {n_stints:,} stints ...")

    rows = []
    for alpha in alphas:
        fold_rmses = []
        for train_st, test_st in kf.split(stint_idx):
            train_rows = np.concatenate([train_st * 2, train_st * 2 + 1])
            test_rows = np.concatenate([test_st * 2, test_st * 2 + 1])

            coef, y_mean = _fit_weighted_ridge(
                X[train_rows], y[train_rows], w[train_rows], alpha
            )
            pred = X[test_rows] @ coef + y_mean
            err = pred - y[test_rows]
            rmse = float(np.sqrt(np.average(err ** 2, weights=w[test_rows])))
            fold_rmses.append(rmse)

        mean_rmse = float(np.mean(fold_rmses))
        rows.append({"alpha": alpha, "cv_rmse": mean_rmse})
        if verbose:
            print(f"  alpha={alpha:>10.1f}   CV weighted RMSE={mean_rmse:.4f}")

    scores = pd.DataFrame(rows)
    best_alpha = float(scores.loc[scores["cv_rmse"].idxmin(), "alpha"])
    if verbose:
        print(f"Best alpha: {best_alpha:.1f}")
    return best_alpha, scores


# ── Main function ─────────────────────────────────────────────────────────────


def compute_rapm(
    seasons,
    season_type: str = "Regular Season",
    ridge_alpha: float | str = 4000.0,
    min_stint_poss: float = 0.5,
    stints_df: pd.DataFrame | None = None,
    name_lookup: dict | None = None,
    cv: int = 5,
    garbage_time: bool = True,
    garbage_margin: float = 20.0,
    garbage_time_remaining: float = 300.0,
) -> pd.DataFrame:
    """
    Compute split ORAPM / DRAPM / RAPM for all players in the given season(s),
    then join per-game and per-100 box stats.

    Parameters
    ----------
    seasons          : str or list of str, e.g. "2024-25" or ["2023-24", "2024-25"]
    season_type      : "Regular Season" | "Playoffs"
    ridge_alpha      : L2 regularization strength (higher = more shrinkage).
                       Pass "auto" to pick it by cross-validation via
                       find_best_alpha.
    min_stint_poss   : drop stints with fewer combined possessions than this
    stints_df        : pre-built stint DataFrame (skip data fetch if provided)
    name_lookup      : dict of PERSON_ID → name (returned by build_stints)
    cv               : number of folds used when ridge_alpha="auto"

    Returns
    -------
    DataFrame sorted by RAPM descending with columns:
      PLAYER_NAME, ORAPM, DRAPM, RAPM, POSS,
      ON_ORTG, ON_DRTG, ON_NET, OFF_ORTG, OFF_DRTG, OFF_NET, ON_OFF,
      ON_POSS_O, ON_POSS_D, OFF_POSS_O, OFF_POSS_D,
      GP_PG, MIN_PG, PTS_PG, REB_PG, AST_PG, STL_PG, BLK_PG, TOV_PG,
      FG_PCT_PG, FG3_PCT_PG,
      PTS_100, REB_100, AST_100, STL_100, BLK_100, TOV_100

    The ON_* / OFF_* / ON_OFF columns are the raw, un-regularized on/off
    splits aggregated from the stints — the same data the ridge is fit on,
    before adjustment. ORAPM/DRAPM/RAPM are the regularized, opponent- and
    teammate-adjusted versions of those splits.
    """
    if stints_df is None:
        print(f"Fetching stints for: {seasons}")
        stints_df, name_lookup = build_stints(seasons, season_type=season_type)

    if stints_df.empty:
        raise ValueError("No stint data — check season IDs and API connectivity.")

    if name_lookup is None:
        name_lookup = {}

    # Drop garbage-time stints
    if garbage_time:
        before = len(stints_df)
        stints_df = filter_garbage_time(
            stints_df, margin=garbage_margin, time_remaining=garbage_time_remaining
        )
        print(
            f"Dropped {before - len(stints_df):,} garbage-time stints "
            f"(margin≥{garbage_margin:.0f}, ≤{garbage_time_remaining/60:.0f} min left)"
        )

    # Drop very-short stints (noise)
    total_poss = stints_df["home_poss"] + stints_df["away_poss"]
    stints_df = stints_df[total_poss >= min_stint_poss].copy()
    print(
        f"Using {len(stints_df):,} stints after filtering (min_poss={min_stint_poss})"
    )

    # ── Pick alpha by cross-validation if requested ──────────────────────────
    if isinstance(ridge_alpha, str):
        if ridge_alpha != "auto":
            raise ValueError("ridge_alpha must be a number or \"auto\".")
        ridge_alpha, _ = find_best_alpha(
            stints_df, cv=cv, min_stint_poss=min_stint_poss
        )

    # ── Build design matrix ──────────────────────────────────────────────────
    X, y, w, all_players, p_idx = _build_design_matrix(stints_df)
    n_players = len(all_players)
    print(
        f"Design matrix: {X.shape[0]:,} rows × {X.shape[1]:,} cols "
        f"({n_players} players)"
    )

    # ── Weighted ridge regression ────────────────────────────────────────────
    print(f"Fitting ridge regression (alpha={ridge_alpha}) ...")
    coef, _ = _fit_weighted_ridge(X, y, w, ridge_alpha)
    o_coef = coef[:n_players]
    d_coef = coef[n_players:]

    # ── Possession totals per player ─────────────────────────────────────────
    player_poss = {pid: 0.0 for pid in all_players}
    for stint in stints_df.itertuples(index=False):
        stint_poss = float(stint.home_poss) + float(stint.away_poss)
        for pid in stint.home_lineup | stint.away_lineup:
            player_poss[pid] += stint_poss

    # ── RAPM results ─────────────────────────────────────────────────────────
    results = pd.DataFrame(
        {
            "PLAYER_ID": all_players,
            "PLAYER_NAME": [name_lookup.get(pid, str(pid)) for pid in all_players],
            "ORAPM": o_coef.round(2),
            "DRAPM": (-d_coef).round(2),
            "POSS": [round(player_poss[pid], 1) for pid in all_players],
        }
    )
    results["RAPM"] = (results["ORAPM"] + results["DRAPM"]).round(2)

    # ── Join raw on/off splits + luck-adjusted version ────────────────────────
    on_off_df = luck_adjust_on_off(_compute_on_off(stints_df), stints_df)
    results = results.merge(on_off_df, on="PLAYER_ID", how="left")

    # ── Join box stats ────────────────────────────────────────────────────────
    print("Fetching box stats ...")
    try:
        pg_df, p100_df = _fetch_box_stats(seasons, season_type)
        results = results.merge(
            pg_df.drop(columns=["PLAYER_NAME"]), on="PLAYER_ID", how="left"
        )
        results = results.merge(
            p100_df.drop(columns=["PLAYER_NAME"]), on="PLAYER_ID", how="left"
        )

        # Round box stat columns
        pg_num = [f"{c}_PG" for c in _PG_COLS if c not in ("GP", "FG_PCT", "FG3_PCT")]
        p100_num = [f"{c}_100" for c in _P100_COLS]
        for col in pg_num + p100_num:
            if col in results.columns:
                results[col] = results[col].round(1)
        if "GP_PG" in results.columns:
            results["GP_PG"] = results["GP_PG"].round(0).astype("Int64")
        for pct_col in ("FG_PCT_PG", "FG3_PCT_PG"):
            if pct_col in results.columns:
                results[pct_col] = (results[pct_col] * 100).round(1)

    except Exception as e:
        print(f"  [warn] box stats unavailable: {e}")
    results["STOCKS_100"] = results["STL_100"] + results["BLK_100"]

    # ── VORP ─────────────────────────────────────────────────────────────────
    # Value Over Replacement Player: how many wins above a replacement-level
    # player (≈ G-League / end-of-bench, ~−2 pts/100) the player contributed.
    # 1 win ≈ 26 pts of team net-point differential (historical calibration).
    REPLACEMENT_LEVEL = -2.0
    POINTS_PER_WIN = 26.0
    results["VORP"] = (
        (results["RAPM"] - REPLACEMENT_LEVEL) * results["POSS"] / 100.0 / POINTS_PER_WIN
    ).round(2)

    col_order = [
        "PLAYER_NAME",
        "TEAM_ABBREVIATION",
        "ORAPM",
        "DRAPM",
        "RAPM",
        "VORP",
        "POSS",
        "ON_ORTG",
        "ON_DRTG",
        "ON_NET",
        "OFF_ORTG",
        "OFF_DRTG",
        "OFF_NET",
        "ON_OFF",
        "ON_OFF_LUCK_ADJ",
        "ON_OFF_SHRINKAGE",
        "ON_POSS_O",
        "ON_POSS_D",
        "OFF_POSS_O",
        "OFF_POSS_D",
        "GP_PG",
        "MIN_PG",
        "PTS_PG",
        "REB_PG",
        "AST_PG",
        "STL_PG",
        "BLK_PG",
        "TOV_PG",
        "FG_PCT_PG",
        "FG3_PCT_PG",
        "PTS_100",
        "REB_100",
        "AST_100",
        "STL_100",
        "BLK_100",
        "TOV_100",
        "STOCKS_100",
        "PLAYER_ID",
    ]
    results = results[[c for c in col_order if c in results.columns]]

    return results.sort_values("RAPM", ascending=False).reset_index(drop=True)


# ── Bayesian RAPM ─────────────────────────────────────────────────────────────


def add_bayesian_rapm(
    rapm_df: pd.DataFrame,
    prior_poss: float = 4000.0,
) -> pd.DataFrame:
    """
    Augment a compute_rapm output with box-score-informed Bayesian RAPM.

    Standard RAPM shrinks all players toward zero, which treats every
    thin-sample fringe player as "average."  This function learns a mapping
    from box stats → RAPM (using players with above-median possessions as
    training data) and uses that prediction as a smarter per-player prior:

        Bayesian_RAPM_i = α_i × RAPM_i + (1 − α_i) × box_prediction_i
        α_i = POSS_i / (POSS_i + prior_poss)

    Low-volume players are pulled toward what their per-100 box stats imply;
    high-volume starters keep almost all of their stints-based RAPM.

    Adds columns: BOX_ORAPM, BOX_DRAPM, ORAPM_BAY, DRAPM_BAY, RAPM_BAY.

    Parameters
    ----------
    prior_poss : possessions at which equal weight is given to RAPM and the
                 box-score prediction (default 4000 ≈ ~20 min/game for a season)
    """
    from sklearn.linear_model import Ridge as SkRidge

    feature_cols = [c for c in
                    ["PTS_100", "AST_100", "STL_100", "BLK_100", "TOV_100", "REB_100"]
                    if c in rapm_df.columns]

    df = rapm_df.copy()
    df["BOX_ORAPM"] = np.nan
    df["BOX_DRAPM"] = np.nan

    if not feature_cols:
        print("[warn] No per-100 box stat columns found; falling back to standard RAPM.")
        df[["ORAPM_BAY", "DRAPM_BAY", "RAPM_BAY"]] = df[["ORAPM", "DRAPM", "RAPM"]]
        return df

    # Train on well-sampled players (above-median possessions) to keep the
    # regression stable and avoid high-leverage end-of-bench outliers.
    train_mask = (df["POSS"] >= df["POSS"].median()) & df[feature_cols + ["ORAPM", "DRAPM"]].notna().all(axis=1)
    train = df[train_mask]
    if len(train) < 20:
        print("[warn] Too few training players for box prior; falling back to standard RAPM.")
        df[["ORAPM_BAY", "DRAPM_BAY", "RAPM_BAY"]] = df[["ORAPM", "DRAPM", "RAPM"]]
        return df

    X_tr = train[feature_cols].values
    mu_f = X_tr.mean(axis=0)
    sig_f = X_tr.std(axis=0) + 1e-8
    X_tr_s = (X_tr - mu_f) / sig_f

    o_model = SkRidge(alpha=5.0).fit(X_tr_s, train["ORAPM"].values)
    d_model = SkRidge(alpha=5.0).fit(X_tr_s, train["DRAPM"].values)

    # Predict for every player with box stats.
    valid_idx = df.dropna(subset=feature_cols).index
    X_all_s = (df.loc[valid_idx, feature_cols].values - mu_f) / sig_f
    df.loc[valid_idx, "BOX_ORAPM"] = o_model.predict(X_all_s).round(2)
    df.loc[valid_idx, "BOX_DRAPM"] = d_model.predict(X_all_s).round(2)

    # Bayesian blend.
    alpha = df["POSS"] / (df["POSS"] + prior_poss)
    df["ORAPM_BAY"] = (alpha * df["ORAPM"] + (1 - alpha) * df["BOX_ORAPM"].fillna(0.0)).round(2)
    df["DRAPM_BAY"] = (alpha * df["DRAPM"] + (1 - alpha) * df["BOX_DRAPM"].fillna(0.0)).round(2)
    df["RAPM_BAY"]  = (df["ORAPM_BAY"] + df["DRAPM_BAY"]).round(2)

    df.attrs["ridge_alpha"] = ridge_alpha
    return df


if __name__ == "__main__":
    df = compute_rapm("2025-26", season_type="Regular Season", ridge_alpha="auto")
    print(df.head(25).to_string())
