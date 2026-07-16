"""
verify_onoff.py — Validate our PBP-derived on/off against nba.com's official numbers.

Our on/off comes from parsing play-by-play into stints (nba_stints -> nba_rapm),
never from nba.com. nba.com publishes its own on/off via TeamPlayerOnOffDetails,
which makes it an independent gold standard we can check ourselves against.

A spot check on 2 teams showed a systematic ~1pt gap on ON_NET that garbage-time
filtering does NOT explain. This runs all 30 teams to size that bias properly and
to diagnose whether it's additive, multiplicative, or possession-driven.

Usage:
    python verify_onoff.py                # cached official data if present
    python verify_onoff.py --refresh      # re-pull all 30 teams
"""

from __future__ import annotations

import argparse
import socket
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingest import CACHE_DIR, load_stints
from nba_rapm import _compute_on_off, filter_garbage_time


def fetch_official_onoff(season: str, season_type: str = "Regular Season",
                         refresh: bool = False, timeout: int = 60) -> pd.DataFrame:
    """nba.com's own on/off for all 30 teams: one row per (player, ON/OFF)."""
    cache = CACHE_DIR / f"official_onoff_{season}_{season_type.lower().replace(' ','_')}.pkl"
    if cache.exists() and not refresh:
        return pd.read_pickle(cache)

    from nba_api.stats.endpoints import teamplayeronoffdetails
    from nba_api.stats.static import teams as _static_teams

    socket.setdefaulttimeout(timeout)
    frames = []
    for t in _static_teams.get_teams():
        for attempt in range(3):
            try:
                dfs = teamplayeronoffdetails.TeamPlayerOnOffDetails(
                    team_id=t["id"], season=season, season_type_all_star=season_type,
                    measure_type_detailed_defense="Advanced", timeout=timeout,
                ).get_data_frames()
                on, off = dfs[1].copy(), dfs[2].copy()
                on["court"], off["court"] = "ON", "OFF"
                frames += [on, off]
                print(f"    {t['abbreviation']}: {len(on)} players")
                break
            except Exception as e:
                if attempt == 2:
                    print(f"    [warn] {t['abbreviation']} failed: {e}")
                else:
                    time.sleep(2 * (attempt + 1))
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df.to_pickle(cache)
    print(f"  cached {cache.name}: {len(df)} rows")
    return df


def build_comparison(season: str, official: pd.DataFrame, garbage: bool) -> pd.DataFrame:
    """Join our stint-derived on/off to nba.com's, one row per player."""
    stints, _ = load_stints(season, "Regular Season")
    if garbage:
        stints = filter_garbage_time(stints, margin=20.0, time_remaining=300.0)
    ours = _compute_on_off(stints).set_index("PLAYER_ID")

    on = official[official["court"] == "ON"].set_index("VS_PLAYER_ID")
    off = official[official["court"] == "OFF"].set_index("VS_PLAYER_ID")
    common = ours.index.intersection(on.index).intersection(off.index)

    # TeamPlayerOnOffDetails is PER TEAM, so a traded player has one row per team
    # while our on/off is season-wide across every team he played for. Comparing
    # those is apples-to-oranges (it inflates our possessions by total/team-minutes
    # and was the source of every large "disagreement" in the first run). Flag them
    # so the report can isolate clean single-team players.
    multi_team = {pid for pid in common if isinstance(on.loc[pid], pd.DataFrame)}

    rows = []
    for pid in common:
        o_on, o_off = on.loc[pid], off.loc[pid]
        if isinstance(o_on, pd.DataFrame):
            o_on = o_on.sort_values("MIN", ascending=False).iloc[0]
        if isinstance(o_off, pd.DataFrame):
            o_off = o_off.sort_values("MIN", ascending=False).iloc[0]
        rows.append({
            "player":     o_on["VS_PLAYER_NAME"],
            "team":       o_on["TEAM_ABBREVIATION"],
            "traded":     pid in multi_team,
            "min":        float(o_on["MIN"]),
            "nba_on":     float(o_on["NET_RATING"]),
            "nba_off":    float(o_off["NET_RATING"]),
            "nba_onoff":  float(o_on["NET_RATING"]) - float(o_off["NET_RATING"]),
            "nba_on_poss": float(o_on["POSS"]) if "POSS" in o_on else np.nan,
            "our_on":     float(ours.loc[pid, "ON_NET"]),
            "our_off":    float(ours.loc[pid, "OFF_NET"]),
            "our_onoff":  float(ours.loc[pid, "ON_OFF"]),
            "our_on_poss": float(ours.loc[pid, "ON_POSS_O"]),
        })
    d = pd.DataFrame(rows)
    for m in ("on", "off", "onoff"):
        d[f"d_{m}"] = d[f"our_{m}"] - d[f"nba_{m}"]
    return d


def report(d: pd.DataFrame, label: str, min_minutes: float = 500,
           single_team_only: bool = True):
    q = d[d["min"] >= min_minutes]
    if single_team_only:
        q = q[~q["traded"]]
    print(f"\n=== {label}  (n={len(q)}, >= {min_minutes:.0f} min"
          f"{', single-team only' if single_team_only else ', all'}) ===")
    for m in ("on", "off", "onoff"):
        diff = q[f"d_{m}"]
        print(f"  {m.upper():<6} corr {q[f'our_{m}'].corr(q[f'nba_{m}']):.4f} | "
              f"bias {diff.mean():+.3f} | mean|diff| {diff.abs().mean():.3f} | "
              f"median|diff| {diff.abs().median():.3f} | "
              f"within1 {(diff.abs() < 1).mean():.2f}")

    # Is the ON gap additive (constant) or multiplicative (scales with rating)?
    if len(q) > 10:
        sl, ic = np.polyfit(q["nba_on"], q["our_on"], 1)
        print(f"  our_on ≈ {sl:.4f} * nba_on {ic:+.3f}   "
              f"(slope 1 + intercept 0 = identical)")

    # Possession denominators — the prime suspect for a systematic per-100 gap.
    if q["nba_on_poss"].notna().any():
        pr = q["our_on_poss"] / q["nba_on_poss"]
        print(f"  our_poss / nba_poss: mean {pr.mean():.4f} | median {pr.median():.4f} "
              f"| std {pr.std():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", default="2025-26")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    print(f"Fetching nba.com official on/off for {args.season}…")
    official = fetch_official_onoff(args.season, refresh=args.refresh)
    if official.empty:
        print("no official data"); return

    for garbage, label in [(False, "UNFILTERED (nba.com's rules)"),
                           (True,  "GARBAGE-TIME FILTERED (ours)")]:
        d = build_comparison(args.season, official, garbage)
        report(d, label, single_team_only=True)
        if not garbage:
            # Show the contaminated view too, so the traded-player artifact is
            # visible rather than quietly filtered away.
            report(d, label + " — incl. traded (apples-to-oranges)",
                   single_team_only=False)
            clean = d[(d["min"] >= 500) & (~d["traded"])]
            worst = clean.reindex(clean["d_on"].abs().sort_values(ascending=False).index)
            print("\n  largest ON_NET disagreements (single-team, >=500 min):")
            print(worst.head(6)[["player", "team", "min", "nba_on", "our_on", "d_on",
                                 "our_on_poss", "nba_on_poss"]].round(2).to_string(index=False))
            n_traded = int((d["min"] >= 500).__and__(d["traded"]).sum())
            print(f"\n  traded players excluded from the clean read: {n_traded}")


if __name__ == "__main__":
    main()
