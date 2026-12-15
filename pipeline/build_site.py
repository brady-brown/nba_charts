"""
build_site.py — Export NBA artifacts to the static JSON the site fetches.

NBA fork of the Hog Charts build_site.py, following its current architecture
(see cbb_analytics/OFFICIAL/ARCHITECTURE_REVIEW.md):
  * one shared build_common (season/slugify/NaN-safe write_json) — no drift
  * per-scope data files, each scope re-solving its own adjusted ratings
  * per-team JSON splitting for anything big (~20KB per fetch, not 10MB)
  * build stamp = latest game date, so a run with no new games rewrites
    byte-identical JSON → no git diff → no deploy

Stage 1 (upstream, hits nba_api and caches .pkl): nba_stints / nba_rapm /
ingest.py. Stage 2 is this script: read caches, shape, write JSON.

Outputs, per season:
    seasons.json                    season keys for the dropdown (root)
    {season}/team-stats{,-playoffs,-all}.json   Team Stats page
    {season}/player-impact.json                 RAPM (merged into Player Stats)

Usage:
    python nba_charts/pipeline/build_site.py
    python nba_charts/pipeline/build_site.py --season 2025-26 --refresh
"""

from __future__ import annotations

import argparse
import re

import pandas as pd

from build_common import (ADJUST_SCOPES, CACHE_DIR, DATA_DIR, DEFAULT_SEASONS, ONOFF_SCOPES, SCOPES,
                          build_team_map, rnd, scope_filename, season_compact,
                          season_team_map, slugify, write_json)
from lineups import SIZES as SIZES_PUBLISHED


# ===========================================================================
# Team identity, as of the season being built
# ===========================================================================
_SEASON_MAPS: dict[str, dict] = {}


def _season_map(season_key: str, base_map: dict) -> dict:
    """The team map every build_* function actually uses.

    The caller hands in build_team_map()'s present-day table; this swaps in the
    identities that season really had (Sonics, not Thunder) so historical teams
    and their players don't fall out of every by-team lookup. Cached per season —
    the builders each ask for it, and it costs a game-log read.
    """
    if season_key not in _SEASON_MAPS:
        from ingest import load_scope_games
        games = load_scope_games(season_key, ["Regular Season", "Playoffs"], refresh=False)
        _SEASON_MAPS[season_key] = season_team_map(season_key, games, base_map)
    return _SEASON_MAPS[season_key]


def prune_stale(directory, keep: set[str]):
    """Delete per-team JSON in `directory` we no longer write. A team that
    renames (Bobcats -> Hornets) changes slug, and the old file would otherwise
    linger forever as a second, stale copy of that franchise's season."""
    if not keep or not directory.exists():   # nothing written = nothing to trust
        return
    for p in directory.glob("*.json"):
        if p.name not in keep:
            p.unlink()


# ===========================================================================
# Impact (RAPM) — {season}/player-impact.json
# ===========================================================================
def build_impact(season_key: str, team_map: dict, *, min_poss_emit: int = 100,
                 box_prior_poss: float = 4000.0):
    """Emit RAPM from the cached nba_rapm output.

    The Player Stats page lazily merges this by player id (same pattern as Hog
    Charts' ensureImpact), so it stays a separate, smaller fetch.

    Box-prior ("⁺") columns are computed here rather than by
    nba_rapm.add_bayesian_rapm, which raises NameError on its trailing attrs
    line; the blend itself is identical.
    """
    pkl = CACHE_DIR / f"rapm_{season_compact(season_key)}_RegularSeason_alphaauto.pkl"
    if not pkl.exists():
        print(f"  [skip] player-impact: {pkl.name} not found")
        return None

    team_map = _season_map(season_key, team_map)
    df = pd.read_pickle(pkl).copy()

    feat = [c for c in ["PTS_100", "AST_100", "STL_100", "BLK_100", "TOV_100", "REB_100"]
            if c in df.columns]
    df["ORAPM_BP"] = df["ORAPM"]
    df["DRAPM_BP"] = df["DRAPM"]
    if feat:
        from sklearn.linear_model import Ridge
        train = df[(df["POSS"] >= df["POSS"].median())
                   & df[feat + ["ORAPM", "DRAPM"]].notna().all(axis=1)]
        if len(train) >= 20:
            X = train[feat].values
            mu, sig = X.mean(0), X.std(0) + 1e-8
            om = Ridge(alpha=5.0).fit((X - mu) / sig, train["ORAPM"].values)
            dm = Ridge(alpha=5.0).fit((X - mu) / sig, train["DRAPM"].values)
            idx = df.dropna(subset=feat).index
            Xs = (df.loc[idx, feat].values - mu) / sig
            box_o = pd.Series(om.predict(Xs), index=idx).reindex(df.index).fillna(0.0)
            box_d = pd.Series(dm.predict(Xs), index=idx).reindex(df.index).fillna(0.0)
            a = df["POSS"] / (df["POSS"] + box_prior_poss)
            df["ORAPM_BP"] = a * df["ORAPM"] + (1 - a) * box_o
            df["DRAPM_BP"] = a * df["DRAPM"] + (1 - a) * box_d
    df["RAPM_BP"] = df["ORAPM_BP"] + df["DRAPM_BP"]

    df = df[df["POSS"] >= min_poss_emit].sort_values("RAPM", ascending=False)

    records = []
    for _, r in df.iterrows():
        tm = team_map.get(r["TEAM_ABBREVIATION"], {})
        records.append({
            "id": int(r["PLAYER_ID"]), "n": r["PLAYER_NAME"],
            "tid": tm.get("id"), "t": tm.get("name", r["TEAM_ABBREVIATION"]),
            "conf": tm.get("conf"),
            "poss": int(round(r["POSS"])),
            "orapm": rnd(r["ORAPM"], 2), "drapm": rnd(r["DRAPM"], 2), "rapm": rnd(r["RAPM"], 2),
            "orapm_bp": rnd(r["ORAPM_BP"], 2), "drapm_bp": rnd(r["DRAPM_BP"], 2),
            "rapm_bp": rnd(r["RAPM_BP"], 2),
            "non": rnd(r["ON_NET"], 1), "noff": rnd(r["OFF_NET"], 1), "onoff": rnd(r["ON_OFF"], 1),
        })

    # ── Points Responsible ────────────────────────────────────────────────
    # Shares player-impact.json because it has the same shape and the same
    # constraint: it's solved from regular-season stints.
    try:
        from ingest import load_stints
        from points_resp import compute_points_resp
        stints, names = load_stints(season_key, "Regular Season")
        if stints is not None and not stints.empty:
            resp, cov = compute_points_resp(stints, names)
            by_id = {r["id"]: r for r in resp}
            for rec in records:
                r = by_id.get(rec["id"])
                if r:
                    rec["resp"] = r["resp"]
                    rec["resp_sc"] = r["scored_sh"]
                    rec["resp_ast"] = r["ast_sh"]
            print(f"    points-resp: {len(by_id)} players, "
                  f"{cov['pct']}% of assists attributed")
    except Exception as e:
        print(f"  [warn] points-resp skipped: {e}")

    # ── Rim APM ───────────────────────────────────────────────────────────
    # Same stints and filters as RAPM, plus the regular-season shot feed.
    # rim_pts / rim_deter / rim_contest are percentage points, negative =
    # better; rim_fga is opponent rim attempts faced on the floor.
    try:
        from ingest import load_stints
        from rim_apm import compute_season
        stints, _ = load_stints(season_key, "Regular Season")
        # Read the cache directly: ingest.load_shots re-pulls from nba_api when
        # the file is missing, and export must stay offline.
        shot_pkl = CACHE_DIR / f"shots_{season_key}_regular_season.pkl"
        shots = pd.read_pickle(shot_pkl) if shot_pkl.exists() else None
        if stints is not None and not stints.empty and shots is not None and not shots.empty:
            rim = compute_season(stints, shots).set_index("PLAYER_ID")
            n = 0
            for rec in records:
                if rec["id"] in rim.index:
                    r = rim.loc[rec["id"]]
                    rec["rim_pts"] = rnd(r["RIM_PTS"], 2)
                    rec["rim_deter"] = rnd(r["RIM_DETER"], 2)
                    rec["rim_contest"] = rnd(r["RIM_CONTEST"], 2)
                    rec["rim_fga"] = int(r["OPP_RIM_FGA_ON"])
                    n += 1
            print(f"    rim-apm: {n} players (league rim share "
                  f"{rim['LG_RIM_SHARE'].iloc[0]:.3f}, rim FG% {rim['LG_RIM_FG'].iloc[0]:.3f})")
    except Exception as e:
        print(f"  [warn] rim-apm skipped: {e}")

    write_json({"players": records, "meta": _meta(season_key, n_players=len(records))},
               "player-impact.json", DATA_DIR / season_key)
    return records


# ===========================================================================
# Team Stats — {season}/team-stats{,-playoffs,-all}.json
# ===========================================================================
def build_team_stats(season_key: str, team_map: dict, *, refresh: bool = False):
    """One file per scope; each re-solves its own opponent-adjusted ratings."""
    from ingest import load_scope_games, refresh_team_games
    from team_stats import compute_team_stats

    # Pull each season_type at most once (scopes overlap — 'all' reuses the same
    # feeds as 'reg'/'playoffs'). Hog Charts' nightly re-downloads the PBP 4×
    # for exactly this reason (ARCHITECTURE_REVIEW G/H2); don't inherit it.
    if refresh:
        for st in {st for types, _ in SCOPES.values() for st in types}:
            refresh_team_games(season_key, st)

    team_map = _season_map(season_key, team_map)
    for scope, (season_types, _suffix) in SCOPES.items():
        games = load_scope_games(season_key, season_types, refresh=False)
        if games.empty:
            print(f"  [skip] team-stats ({scope}): no games")
            continue
        adjust = scope in ADJUST_SCOPES
        records = compute_team_stats(games, team_map, adjust=adjust)
        write_json({"team_stats": records,
                    "meta": _meta(season_key, scope=scope, n_teams=len(records),
                                  adjusted=adjust)},
                   scope_filename("team-stats", scope), DATA_DIR / season_key)


# ===========================================================================
# Player Stats — {season}/player-stats{,-playoffs,-all}.json
# ===========================================================================
def build_player_stats(season_key: str, team_map: dict, *, refresh: bool = False):
    """One file per scope. RAPM stays in player-impact.json — the page merges it
    lazily by player id so this table paints without waiting on it."""
    from ingest import (load_player_feeds, load_rosters, load_scope_games,
                        refresh_player_feeds)
    from player_stats import compute_player_stats, team_defense_aggregates

    # Pull each season_type's feeds at most once, then reuse across scopes.
    if refresh:
        for st in {st for types, _ in SCOPES.values() for st in types}:
            try:
                refresh_player_feeds(season_key, st)
            except Exception as e:
                print(f"  [warn] player feeds {st}: {e}")
    rosters = load_rosters(season_key, refresh=refresh)

    team_map = _season_map(season_key, team_map)
    for scope, (season_types, _suffix) in SCOPES.items():
        feeds = [f for f in (load_player_feeds(season_key, st) for st in season_types) if f]
        if not feeds:
            print(f"  [skip] player-stats ({scope}): no feeds")
            continue
        team_def = team_defense_aggregates(
            load_scope_games(season_key, season_types, refresh=refresh))
        records = compute_player_stats(feeds, team_map, rosters, team_def)
        write_json({"players": records, "meta": _meta(season_key, scope=scope,
                                                      n_players=len(records))},
                   scope_filename("player-stats", scope), DATA_DIR / season_key)


# ===========================================================================
# Lineups — {season}/lineup-index.json + {season}/lineups/{slug}.json
# ===========================================================================
def build_lineups(season_key: str, team_map: dict, *, refresh: bool = False):
    """Per-team lineup combos for every scope and size.

    One JSON per team (~20KB) rather than one giant file — the per-team split is
    the pattern the Hog Charts review explicitly calls correct for anything big.
    """
    import pandas as _pd

    from ingest import load_stints
    from lineups import MIN_POSS_FULL, MIN_POSS_SHORT, compute_combo_stats, scaled_min_poss

    # Load each season_type's stints once, then compose scopes from them.
    per_type: dict[str, tuple] = {}
    for st in {s for types, _ in SCOPES.values() for s in types}:
        stints, names = load_stints(season_key, st, refresh=refresh)
        if stints is not None and not stints.empty:
            per_type[st] = (stints, names)
    if not per_type:
        print("  [skip] lineups: no stints")
        return

    by_scope: dict[str, dict] = {}
    all_names: dict = {}
    for scope, (season_types, _sfx) in SCOPES.items():
        parts = [per_type[st] for st in season_types if st in per_type]
        if not parts:
            continue
        stints = _pd.concat([p[0] for p in parts], ignore_index=True)
        names = {k: v for p in parts for k, v in p[1].items()}
        thresh = scaled_min_poss(MIN_POSS_SHORT if scope == "playoffs" else MIN_POSS_FULL,
                                 stints)
        print(f"  lineups ({scope}): {len(stints):,} stints, min poss {thresh}")
        by_scope[scope] = compute_combo_stats(stints, names, min_poss=thresh)
        all_names.update(names)

    # Full player names for the roster map. nba_stints' name_lookup comes from the
    # PBP feed and is abbreviated ("A. Caruso"), which is fine for the last-name
    # combo label but wrong next to a headshot — pull real names from the player
    # feeds we already cache, and fall back to the PBP name if a player is missing.
    from ingest import load_player_feeds
    full_names: dict = {}
    for st in {s for types, _ in SCOPES.values() for s in types}:
        feeds = load_player_feeds(season_key, st)
        if feeds:
            base = feeds["base"]
            full_names.update(dict(zip(base["PLAYER_ID"].astype(int),
                                       base["PLAYER_NAME"])))

    # id -> display name, so the dropdown shows real team names.
    id_to_name = {v["id"]: v["name"] for v in _season_map(season_key, team_map).values()}
    team_ids = sorted({t for s in by_scope.values() for t in s})

    out_dir = DATA_DIR / season_key / "lineups"
    slugs, teams = {}, []
    for tid in team_ids:
        name = id_to_name.get(tid, str(tid))
        slug = slugify(name)
        slugs[name] = slug
        teams.append(name)
        # Roster map for every player appearing in this team's combos, so the
        # page can render a headshot + full name + link from the `p` id lists
        # without repeating names on all ~850 combo rows.
        pids = {p for scope in SCOPES
                for rows in by_scope.get(scope, {}).get(tid, {}).values()
                for r in rows for p in r["p"]}
        payload = {"team": name, "team_id": tid,
                   "roster": {str(p): full_names.get(p) or all_names.get(p, str(p))
                              for p in sorted(pids)},
                   **{scope: by_scope.get(scope, {}).get(tid, {}) for scope in SCOPES}}
        write_json_quiet(payload, f"{slug}.json", out_dir)

    prune_stale(out_dir, {f"{s}.json" for s in slugs.values()})
    n_combos = sum(len(v) for s in by_scope.values() for t in s.values() for v in t.values())
    print(f"  lineups/{{slug}}.json           {len(teams)} teams, {n_combos:,} combos")

    # League-wide percentile pools. The page only ever holds ONE team's file, so
    # it can't build a league pool itself — and "90th percentile among your own
    # team's units" is a much weaker statement than "vs every unit in the league".
    # Ship 101 breakpoints (p0..p100) per stat per size per scope: Percentile.rank
    # binary-searches them directly, and it's ~60KB instead of every raw value.
    import numpy as _np
    PCT_KEYS = ["NetRtg", "ORtg", "DRtg", "Diff",
                "AST_100", "TOV_100", "REB_100", "STL_100", "BLK_100"]
    pools: dict = {}
    for scope, per_team in by_scope.items():
        pools[scope] = {}
        for size in map(str, SIZES_PUBLISHED):
            rows = [r for t in per_team.values() for r in t.get(size, [])]
            if len(rows) < 5:
                continue
            block = {}
            for k in PCT_KEYS:
                vals = sorted(r[k] for r in rows if r.get(k) is not None)
                if len(vals) < 5:
                    continue
                block[k] = [round(float(v), 2) for v in
                            _np.quantile(vals, _np.linspace(0, 1, 101))]
            pools[scope][size] = block

    write_json({"teams": sorted(teams), "slugs": slugs, "sizes": list(SIZES_PUBLISHED),
                "pools": pools, "meta": _meta(season_key, n_teams=len(teams))},
               "lineup-index.json", DATA_DIR / season_key)


def write_json_quiet(data, filename, directory):
    """write_json without the per-file size log (30 teams would spam the build)."""
    import json as _json

    from build_common import sanitize_for_json
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / filename, "w") as f:
        f.write(_json.dumps(sanitize_for_json(data), separators=(",", ":"), allow_nan=False))


# ===========================================================================
# Shot Charts — {season}/shots/{slug}.json + shots-index.json + zone-baselines.json
# ===========================================================================
def build_shots(season_key: str, team_map: dict, *, refresh: bool = False):
    """Per-team shot files, a slim index, and league zone baselines.

    Scope-aware like everything else: each scope gets its own subdirectory of
    per-team files, since a playoff shot chart should show playoff shots only.
    """
    from ingest import load_shots, refresh_shots
    from shots import build_team_payloads, league_baselines, prepare
    from zones import ZONE_NAMES

    if refresh:
        for st in {s for types, _ in SCOPES.values() for s in types}:
            try:
                refresh_shots(season_key, st)
            except Exception as e:
                print(f"  [warn] shots {st}: {e}")

    per_type = {}
    for st in {s for types, _ in SCOPES.values() for s in types}:
        df = load_shots(season_key, st)
        if df is not None and not df.empty:
            per_type[st] = df
    if not per_type:
        print("  [skip] shots: no data")
        return

    id_to_name = {v["id"]: v["name"] for v in _season_map(season_key, team_map).values()}
    index = {"zones": ZONE_NAMES, "scopes": {}}

    for scope, (season_types, _sfx) in SCOPES.items():
        parts = [per_type[st] for st in season_types if st in per_type]
        if not parts:
            continue
        df = prepare(pd.concat(parts, ignore_index=True))
        payloads = build_team_payloads(df, id_to_name)

        out_dir = DATA_DIR / season_key / "shots" / scope
        for tid, p in payloads.items():
            write_json_quiet(p, f"{p['slug']}.json", out_dir)
        prune_stale(out_dir, {f"{p['slug']}.json" for p in payloads.values()})

        # Slim index: what the dropdown needs, nothing more (B3).
        index["scopes"][scope] = {
            "teams": sorted((p["team"], p["slug"], p["gp"]) for p in payloads.values()),
            "baselines": league_baselines(df),
        }
        n_shots = sum(len(p["shots"]) // 5 for p in payloads.values())
        print(f"  shots ({scope}): {len(payloads)} teams, {n_shots:,} shots")

    index["meta"] = _meta(season_key)
    write_json(index, "shots-index.json", DATA_DIR / season_key)


# ===========================================================================
# On/Off engine data — {season}/onoff/{scope}/{slug}.json
# ===========================================================================
def build_onoff(season_key: str, team_map: dict, *, refresh: bool = False):
    """Per-team stints + stint-tagged shots, so the browser can compute ANY
    combination's on/off and the opponent's shot profile with no threshold.

    This is evidence, not answers: precomputing every combination is ~280k rows
    per team per scope and still couldn't answer "these four guys, and how do
    opponents shoot at the rim against them".
    """
    import pandas as _pd

    from ingest import load_shots, load_stints
    from onoff import build_payloads

    id_to_name = {v["id"]: v["name"] for v in _season_map(season_key, team_map).values()}
    full_names = {}
    for st in {s for types, _ in SCOPES.values() for s in types}:
        from ingest import load_player_feeds
        feeds = load_player_feeds(season_key, st)
        if feeds:
            b = feeds["base"]
            full_names.update(dict(zip(b["PLAYER_ID"].astype(int), b["PLAYER_NAME"])))

    per_type = {}
    for st in {s for types, _ in SCOPES.values() for s in types}:
        stints, names = load_stints(season_key, st, refresh=refresh)
        shots = load_shots(season_key, st, refresh=refresh)
        if stints is not None and not stints.empty:
            per_type[st] = (stints, names, shots)
    if not per_type:
        print("  [skip] onoff: no stints")
        return

    index = {"scopes": {}}
    for scope, (season_types, _sfx) in SCOPES.items():
        if scope not in ONOFF_SCOPES:     # see ONOFF_SCOPES — "all" isn't worth the bytes
            continue
        parts = [per_type[st] for st in season_types if st in per_type]
        if not parts:
            continue
        stints = _pd.concat([p[0] for p in parts], ignore_index=True)
        names = {k: v for p in parts for k, v in p[1].items()}
        names.update(full_names)          # prefer real names over PBP initials
        shot_parts = [p[2] for p in parts if p[2] is not None and not p[2].empty]
        shots = _pd.concat(shot_parts, ignore_index=True) if shot_parts else None

        payloads = build_payloads(stints, shots, names, id_to_name)
        out_dir = DATA_DIR / season_key / "onoff" / scope
        entries = []
        for tid, p in payloads.items():
            slug = slugify(p["team"])
            write_json_quiet(p, f"{slug}.json", out_dir)
            entries.append([p["team"], slug])
        prune_stale(out_dir, {f"{slug}.json" for _team, slug in entries})
        index["scopes"][scope] = {"teams": sorted(entries)}
        n_sh = sum(len(p["shots"]) // 4 for p in payloads.values())
        n_st = sum(len(p["stints"]) // 10 for p in payloads.values())
        print(f"  onoff ({scope}): {len(payloads)} teams, {n_st:,} stints, {n_sh:,} shots tagged")

    index["meta"] = _meta(season_key)
    write_json(index, "onoff-index.json", DATA_DIR / season_key)


# ===========================================================================
# Meta / freshness
# ===========================================================================
def _meta(season_key: str, **extra) -> dict:
    return {"season": season_key, "built_at": _data_freshness(season_key), **extra}


def _data_freshness(season_key: str) -> str:
    """ISO date of the most recent game across scopes — the build stamp. Using
    the data date (not wall clock) keeps JSON byte-identical when no new games
    have arrived, so a nightly run with nothing new produces no diff."""
    latest = None
    for pkl in CACHE_DIR.glob(f"team_games_{season_key}_*.pkl"):
        try:
            d = pd.to_datetime(pd.read_pickle(pkl)["GAME_DATE"], errors="coerce").max()
            if pd.notna(d) and (latest is None or d > latest):
                latest = d
        except Exception:
            pass
    return latest.date().isoformat() if latest is not None else f"{season_key.split('-')[0]}-04-30"


def write_seasons_index():
    built = sorted([p.name for p in DATA_DIR.iterdir()
                    if p.is_dir() and re.fullmatch(r"\d{4}-\d{2}", p.name)], reverse=True)
    write_json(built, "seasons.json", DATA_DIR)
    return built


# ===========================================================================
# Driver
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="NBA season key e.g. 2025-26 (repeatable)")
    ap.add_argument("--refresh", action="store_true",
                    help="re-pull fresh game data from nba_api (nightly mode)")
    args = ap.parse_args()
    seasons = args.season or DEFAULT_SEASONS

    print("Loading team map from nba_api…")
    team_map = build_team_map()

    for season_key in seasons:
        print(f"\n=== {season_key} ===")
        build_team_stats(season_key, team_map, refresh=args.refresh)
        build_player_stats(season_key, team_map, refresh=args.refresh)
        build_impact(season_key, team_map)
        build_lineups(season_key, team_map, refresh=args.refresh)
        build_shots(season_key, team_map, refresh=args.refresh)
        build_onoff(season_key, team_map, refresh=args.refresh)

    print(f"\nAvailable seasons: {write_seasons_index()}")
    print("\nDone. Serve with:  python -m http.server 8000 --directory nba_charts/site")


if __name__ == "__main__":
    main()
