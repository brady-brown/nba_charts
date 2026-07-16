"""
net_ratings.py — Opponent-adjusted team efficiency via ridge regression.

The "proper ridge SOS model". Raw offensive/defensive ratings reward a team for
playing weak opponents; this solves for each team's true offensive and defensive
strength simultaneously, adjusting for the quality of every opponent faced and
for home-court advantage.

MODEL
-----
Each game contributes two *offensive observations* — one per team. For an
offensive observation, the points scored per 100 possessions is modeled as:

    ORtg_obs = b0 + off[team] + def[opponent] + h * home

solved by possession-weighted ridge regression (the penalty shrinks thin-sample
teams toward league average and keeps the fit stable early in the season).

After fitting, coefficients are centered so off/def land on the real points-per-
100 scale:

    adj_ORtg[t] = league_avg + (off[t] - mean off)     higher = better offense
    adj_DRtg[t] = league_avg + (def[t] - mean def)      lower  = better defense
    NetRtg[t]   = adj_ORtg[t] - adj_DRtg[t]
    home_court  = h   (full home margin advantage, points per 100)

Possessions per team-game use the standard estimate:
    POSS = FGA + 0.44*FTA + TOV - OREB
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


def _possessions(df: pd.DataFrame) -> pd.Series:
    return df["FGA"] + 0.44 * df["FTA"] + df["TOV_"] - df["OREB"]


def compute_net_ratings(team_games: pd.DataFrame, *, alpha: float = 50.0,
                        form_games: int = 10, adjust: bool = True) -> pd.DataFrame:
    """Return a per-team efficiency table from a team game log.

    Parameters
    ----------
    team_games : DataFrame from ingest.load_team_games (LeagueGameFinder shape).
    alpha      : ridge penalty (higher = more shrinkage toward league average).
    form_games : window (most recent N games) for the raw-net "form" column.
    adjust     : run the opponent/home ridge adjustment. When False, off/def are
                 simply the team's raw points scored/allowed per 100 — the right
                 call for an NBA regular season, where the schedule is close to
                 identical for everyone and "adjusting" mostly injects noise.
                 SOS is still reported either way so you can see the spread.
    """
    df = team_games.copy()
    # LeagueGameFinder uses TOV; box_scores pkl uses TO — normalize to TOV_.
    df["TOV_"] = df["TOV"] if "TOV" in df.columns else df["TO"]
    df["POSS"] = _possessions(df)
    df["HOME"] = df["MATCHUP"].str.contains("vs.", regex=False).astype(int)

    # Pair the two rows of each game to attach the opponent + points allowed.
    g = df[["GAME_ID", "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "POSS"]].copy()
    merged = g.merge(g, on="GAME_ID", suffixes=("", "_opp"))
    merged = merged[merged["TEAM_ID"] != merged["TEAM_ID_opp"]]
    df = df.merge(
        merged[["GAME_ID", "TEAM_ID", "TEAM_ID_opp", "PTS_opp", "POSS_opp"]],
        on=["GAME_ID", "TEAM_ID"], how="left",
    )

    teams = sorted(df["TEAM_ID"].unique())
    tidx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    # Design matrix: [off one-hot | def one-hot | home]; target = ORtg this game.
    rows = len(df)
    X = np.zeros((rows, 2 * n + 1))
    for r, (_, row) in enumerate(df.iterrows()):
        X[r, tidx[row["TEAM_ID"]]] = 1.0           # offense
        X[r, n + tidx[row["TEAM_ID_opp"]]] = 1.0   # opponent defense
        X[r, 2 * n] = row["HOME"]
    y = 100.0 * df["PTS"] / df["POSS"]
    w = df["POSS"].values

    league_avg = float(np.average(y, weights=w))

    if adjust:
        model = Ridge(alpha=alpha, fit_intercept=True)
        model.fit(X, y, sample_weight=w)
        off = model.coef_[:n]
        deff = model.coef_[n:2 * n]
        home = float(model.coef_[2 * n])
        adj_o = league_avg + (off - off.mean())
        adj_d = league_avg + (deff - deff.mean())
    else:
        # Raw per-100: points scored / allowed over the team's own possessions.
        adj_o = np.zeros(n)
        adj_d = np.zeros(n)
        for t in teams:
            i = tidx[t]
            tg = df[df["TEAM_ID"] == t]
            adj_o[i] = 100.0 * tg["PTS"].sum() / tg["POSS"].sum()
            adj_d[i] = 100.0 * tg["PTS_opp"].sum() / tg["POSS_opp"].sum()
        # Still report the league's home-court margin — it's descriptive, not an
        # adjustment applied to anyone's rating.
        home = float(Ridge(alpha=alpha, fit_intercept=True)
                     .fit(X, y, sample_weight=w).coef_[2 * n])
    net = adj_o - adj_d

    # Per-team aggregates: record, games, pace, SOS, recent form.
    out = []
    df_sorted = df.sort_values("GAME_DATE")
    for t in teams:
        i = tidx[t]
        tg = df_sorted[df_sorted["TEAM_ID"] == t]
        wins = int((tg["WL"] == "W").sum())
        losses = int((tg["WL"] == "L").sum())
        pace = float(tg["POSS"].mean())
        # SOS = avg adjusted NetRtg of opponents faced.
        opp_nets = [net[tidx[o]] for o in tg["TEAM_ID_opp"]]
        sos = float(np.mean(opp_nets)) if opp_nets else 0.0
        # Form = recent raw net rating (last form_games) minus season raw net.
        raw_net_all = (100 * tg["PTS"] / tg["POSS"]) - (100 * tg["PTS_opp"] / tg["POSS_opp"])
        season_raw = float(raw_net_all.mean())
        recent = raw_net_all.tail(form_games)
        form = float(recent.mean() - season_raw) if len(recent) else 0.0
        out.append({
            "team_id": int(t),
            "abbr": tg["TEAM_ABBREVIATION"].iloc[0],
            "team_name": tg["TEAM_NAME"].iloc[0],
            "games": wins + losses,
            "wins": wins, "losses": losses,
            "off_eff": round(adj_o[i], 1),
            "def_eff": round(adj_d[i], 1),
            "net_eff": round(net[i], 1),
            "pace": round(pace, 1),
            "sos": round(sos, 1),
            "home_court": round(home, 1),
            "form": round(form, 1),
        })

    res = pd.DataFrame(out)
    res["rank"] = res["net_eff"].rank(ascending=False, method="min").astype(int)
    res["off_rank"] = res["off_eff"].rank(ascending=False, method="min").astype(int)
    res["def_rank"] = res["def_eff"].rank(ascending=True, method="min").astype(int)
    res = res.sort_values("rank").reset_index(drop=True)
    res.attrs["league_avg"] = round(league_avg, 1)
    res.attrs["home_court"] = round(home, 1)
    res.attrs["alpha"] = alpha
    res.attrs["adjusted"] = adjust
    return res


if __name__ == "__main__":
    import sys
    from ingest import load_team_games
    season = sys.argv[1] if len(sys.argv) > 1 else "2024-25"
    games = load_team_games(season)
    nr = compute_net_ratings(games)
    print(f"league_avg={nr.attrs['league_avg']}  home_court={nr.attrs['home_court']}")
    print(nr[["rank", "abbr", "wins", "losses", "off_eff", "def_eff",
              "net_eff", "pace", "sos", "form"]].head(12).to_string(index=False))
