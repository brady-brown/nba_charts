"""
nightly.py — One-shot nightly rebuild for the NBA charts site.

Run by cron. Pulls the day's new games, recomputes everything from scratch, and
exports fresh static JSON. The git commit + deploy that follow are handled by a
wrapper, and only fire when the exported JSON actually changed (the build stamp
is the latest game date, so a night with no games produces no diff).

Three phases, deliberately separated so you can point at each one:

  1. INGEST   the only phase that talks to nba_api. Every feed is pulled exactly
              once per season_type here, so the later phases never re-download
              (Hog Charts' nightly fetches the PBP 4x for want of this step —
              ARCHITECTURE_REVIEW H2).
  2. COMPUTE  RAPM ridge over the fresh stints. The heavy one.
  3. EXPORT   build_site reads caches and writes site/data/**. No network.

Usage:
    python nba_charts/pipeline/nightly.py                  # default season(s)
    python nba_charts/pipeline/nightly.py --season 2025-26
    python nba_charts/pipeline/nightly.py --skip-rapm      # fast: everything else
    python nba_charts/pipeline/nightly.py --skip-ingest    # rebuild JSON from cache
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))     # upstream nba_rapm / nba_stints
sys.path.insert(0, str(PIPELINE_DIR))     # sibling pipeline modules

from build_common import CACHE_DIR, DEFAULT_SEASONS, SCOPES, season_compact

# Every season_type any scope needs — each gets pulled once.
SEASON_TYPES = sorted({st for types, _ in SCOPES.values() for st in types})


def _step(label: str, fn, *args, **kwargs):
    """Run one pipeline step, timed. A failure is reported and skipped rather
    than killing the whole nightly — a flaky endpoint shouldn't cost us the
    other five pages (the previous night's JSON simply stays put)."""
    t0 = time.monotonic()
    try:
        fn(*args, **kwargs)
        print(f"    ✓ {label}  ({time.monotonic() - t0:.0f}s)")
        return True
    except Exception as e:
        print(f"    ✗ {label} FAILED: {e}")
        traceback.print_exc(limit=2)
        return False


# ===========================================================================
# 1. Ingest — the only phase that hits nba_api
# ===========================================================================
def ingest(season_key: str):
    from ingest import (refresh_player_feeds, refresh_rosters, refresh_shots,
                        refresh_stints, refresh_team_games)

    for st in SEASON_TYPES:
        _step(f"team games ({st})",   refresh_team_games,   season_key, st)
        _step(f"player feeds ({st})", refresh_player_feeds, season_key, st)
        _step(f"shots ({st})",        refresh_shots,        season_key, st)
        # Stints are incremental by construction: nba_stints caches PBP + rotation
        # per game under stint_cache/, so only tonight's games actually hit the API.
        _step(f"stints ({st})",       refresh_stints,       season_key, st)
    _step("rosters", refresh_rosters, season_key)


# ===========================================================================
# 2. Compute — RAPM over the fresh stints
# ===========================================================================
def recompute_rapm(season_key: str, *, ridge_alpha="auto"):
    """Refit RAPM and write the pkl build_site.build_impact reads.

    Uses the stints ingest just refreshed, so RAPM, on/off and the Lineups page
    are all solved from the same possessions.
    """
    from ingest import load_stints
    from nba_rapm import compute_rapm

    stints, name_lookup = load_stints(season_key, "Regular Season")
    if stints is None or stints.empty:
        raise RuntimeError("no stints — cannot fit RAPM")

    rapm = compute_rapm(season_key, season_type="Regular Season",
                        ridge_alpha=ridge_alpha, stints_df=stints,
                        name_lookup=name_lookup)
    out = CACHE_DIR / f"rapm_{season_compact(season_key)}_RegularSeason_alphaauto.pkl"
    rapm.to_pickle(out)
    print(f"      wrote {out.name} ({len(rapm)} players)")


# ===========================================================================
# 3. Export — no network
# ===========================================================================
def export(season_key: str, team_map: dict):
    import build_site
    # refresh=False everywhere: ingest already pulled everything this run.
    _step("team-stats",   build_site.build_team_stats,   season_key, team_map)
    _step("player-stats", build_site.build_player_stats, season_key, team_map)
    _step("player-impact", build_site.build_impact,      season_key, team_map)
    _step("lineups",      build_site.build_lineups,      season_key, team_map)
    _step("shots",        build_site.build_shots,        season_key, team_map)
    _step("onoff",        build_site.build_onoff,        season_key, team_map)


# ===========================================================================
# Cache headers (ARCHITECTURE_REVIEW A2)
# ===========================================================================
def write_headers(built_seasons: list[str]):
    """Emit site/_headers so the CDN stops revalidating megabytes every visit.

    Past seasons are frozen and can be cached forever. The current season changes
    once a night. seasons.json must stay short-lived — it's what decides which
    season is "live", so a stale copy would pin the whole site to last year.
    Generated from seasons.json rather than hand-maintained, so it can't rot when
    a new season starts in October.
    """
    from build_common import SITE_DIR

    live = built_seasons[0] if built_seasons else None
    lines = [
        "# Generated by nightly.py — do not edit by hand.",
        "",
        "/data/seasons.json",
        "  Cache-Control: public, max-age=300",
        "",
    ]
    for s in built_seasons[1:]:       # every season except the live one is frozen
        lines += [f"/data/{s}/*", "  Cache-Control: public, max-age=31536000, immutable", ""]
    if live:
        lines += [f"/data/{live}/*", "  Cache-Control: public, max-age=3600", ""]
    lines += [
        "/js/*", "  Cache-Control: public, max-age=3600", "",
        "/css/*", "  Cache-Control: public, max-age=3600", "",
    ]
    path = SITE_DIR / "_headers"
    path.write_text("\n".join(lines))
    print(f"  _headers written (live={live}, frozen={built_seasons[1:] or 'none'})")


# ===========================================================================
# Driver
# ===========================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", action="append", help="NBA season key (repeatable)")
    ap.add_argument("--skip-ingest", action="store_true",
                    help="skip the network phase; rebuild JSON from cache")
    ap.add_argument("--skip-rapm", action="store_true",
                    help="skip the heavy RAPM refit")
    args = ap.parse_args()
    seasons = args.season or DEFAULT_SEASONS

    import build_site
    from build_common import build_team_map

    t0 = time.monotonic()
    print("Loading team map…")
    team_map = build_team_map()

    for season_key in seasons:
        print(f"\n=== nightly: {season_key} ===")

        print("\n[1/3] ingest (nba_api)")
        if args.skip_ingest:
            print("    skipped (--skip-ingest)")
        else:
            ingest(season_key)

        print("\n[2/3] compute RAPM")
        if args.skip_rapm:
            print("    skipped (--skip-rapm)")
        else:
            _step("RAPM ridge", recompute_rapm, season_key)

        print("\n[3/3] export JSON")
        export(season_key, team_map)

    built = build_site.write_seasons_index()
    write_headers(built)
    print(f"\nDone in {(time.monotonic() - t0) / 60:.1f} min. Seasons: {built}")


if __name__ == "__main__":
    main()
