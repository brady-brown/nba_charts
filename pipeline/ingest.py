"""
ingest.py — Pull fresh raw data from nba_api for the nightly rebuild.

The site recomputes everything each night, so this module owns the "go get the
new games" step. Each function is cheap and idempotent: re-running it re-pulls
the current state of a season from the API and overwrites the local cache.

Cheap pulls (one API call per season, safe to run every night):
    refresh_team_games(season)   full team box score game log → cache/team_games_{season}.pkl
                                 (feeds the ridge-SOS Net Ratings model)

Heavy pulls (per-game PBP, used by RAPM) live in the upstream nba_stints.py and
are incremental/cached there; the nightly orchestrator calls those separately.
"""

from __future__ import annotations

import socket
import time
from pathlib import Path

import pandas as pd

CACHE_DIR = Path(__file__).resolve().parent.parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _slug(season_type: str) -> str:
    return season_type.lower().replace(" ", "_")


def _api_call(fn, *args, **kwargs):
    """Shared backoff with the PBP fetcher — see nba_stints._api_call.

    Every stats.nba.com call in this module goes through here. The endpoint
    throttles hard during backfills (a whole season of PBP in one run), and its
    throttle looks like either a read timeout or an empty body that surfaces as
    a JSON "Expecting value" error. nba_stints' 5/15/45s schedule is what lets a
    1,000-game pull finish clean; a shorter one just burns its retries inside
    the same throttle window.
    """
    global _nba_stints
    if _nba_stints is None:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        import nba_stints
        _nba_stints = nba_stints
    return _nba_stints._api_call(fn, *args, **kwargs)


_nba_stints = None


class IncompleteFetch(RuntimeError):
    """A per-team pull finished with teams missing.

    Raised instead of returning partial data so the cache is never written from
    it: load_* only re-fetches when the file is absent, so a half-written pickle
    would silently freeze the gap in place until someone deleted it by hand.
    """


def refresh_team_games(season: str, season_type: str = "Regular Season",
                       timeout: int = 60) -> pd.DataFrame:
    """Pull every team's per-game box score for one season+season_type.

    Caches to cache/team_games_{season}_{season_type}.pkl. One LeagueGameFinder
    call returns the whole season's team-game rows, so this is the full nightly
    refresh for Team Stats — always current, no incremental logic needed.
    """
    from nba_api.stats.endpoints import leaguegamefinder

    socket.setdefaulttimeout(timeout)
    df = leaguegamefinder.LeagueGameFinder(
        season_nullable=season,
        season_type_nullable=season_type,
        league_id_nullable="00",
        player_or_team_abbreviation="T",
        timeout=timeout,
    ).get_data_frames()[0]

    out = CACHE_DIR / f"team_games_{season}_{_slug(season_type)}.pkl"
    df.to_pickle(out)
    print(f"  refreshed {out.name}: {len(df)} rows, {df['GAME_ID'].nunique()} games")
    return df


def load_team_games(season: str, season_type: str = "Regular Season",
                    refresh: bool = False) -> pd.DataFrame | None:
    """Load one season_type's cached team game log, re-pulling if asked."""
    out = CACHE_DIR / f"team_games_{season}_{_slug(season_type)}.pkl"
    if refresh or not out.exists():
        return refresh_team_games(season, season_type)
    return pd.read_pickle(out)


def load_scope_games(season: str, season_types: list[str],
                     refresh: bool = False) -> pd.DataFrame:
    """Concatenate the game logs for a scope (e.g. ['Regular Season','Playoffs']
    for the 'all' scope). Returns an empty frame if nothing is available."""
    frames = []
    for st in season_types:
        df = load_team_games(season, st, refresh=refresh)
        if df is not None and not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# ---------------------------------------------------------------------------
# Player feeds (Player Stats page)
# ---------------------------------------------------------------------------
# Three league-wide calls per season_type — cheap enough to refresh nightly:
#   Base(Totals)  counting + shooting totals (sum exactly when combining scopes)
#   Advanced      USG/TS/eFG/AST%/REB%/TOV%/ORtg/DRtg/PIE (rates)
#   Bio           height/weight/age/college/draft
_PLAYER_FEEDS = ("base", "adv", "bio")


def refresh_player_feeds(season: str, season_type: str = "Regular Season",
                         timeout: int = 60) -> dict[str, pd.DataFrame]:
    from nba_api.stats.endpoints import (leaguedashplayerbiostats,
                                         leaguedashplayerstats)
    socket.setdefaulttimeout(timeout)
    st = _slug(season_type)

    def _base():
        return leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, season_type_all_star=season_type,
            measure_type_detailed_defense="Base", per_mode_detailed="Totals",
            timeout=timeout).get_data_frames()[0]

    def _adv():
        return leaguedashplayerstats.LeagueDashPlayerStats(
            season=season, season_type_all_star=season_type,
            measure_type_detailed_defense="Advanced", per_mode_detailed="PerGame",
            timeout=timeout).get_data_frames()[0]

    def _bio():
        return leaguedashplayerbiostats.LeagueDashPlayerBioStats(
            season=season, season_type_all_star=season_type,
            timeout=timeout).get_data_frames()[0]

    out = {"base": _api_call(_base), "adv": _api_call(_adv), "bio": _api_call(_bio)}
    for name, df in out.items():
        df.to_pickle(CACHE_DIR / f"player_{name}_{season}_{st}.pkl")
    print(f"  refreshed player feeds {season} {season_type}: "
          f"{len(out['base'])} base / {len(out['adv'])} adv / {len(out['bio'])} bio")
    return out


def load_player_feeds(season: str, season_type: str = "Regular Season",
                      refresh: bool = False) -> dict[str, pd.DataFrame] | None:
    st = _slug(season_type)
    paths = {n: CACHE_DIR / f"player_{n}_{season}_{st}.pkl" for n in _PLAYER_FEEDS}
    if refresh or not all(p.exists() for p in paths.values()):
        try:
            return refresh_player_feeds(season, season_type)
        except Exception as e:
            print(f"  [warn] player feeds {season} {season_type}: {e}")
            return None
    return {n: pd.read_pickle(p) for n, p in paths.items()}


def refresh_rosters(season: str, timeout: int = 60) -> pd.DataFrame:
    """Position / jersey / experience for every player (30 calls, one per team).

    These aren't in any league-wide endpoint, and they're what the player card's
    identity chips need.
    """
    from nba_api.stats.endpoints import commonteamroster
    from nba_api.stats.static import teams as _static_teams

    socket.setdefaulttimeout(timeout)
    frames, failed = [], []
    for t in _static_teams.get_teams():
        # A silent miss would leave a whole team's players with no position.
        try:
            frames.append(_api_call(
                lambda tid=t["id"]: commonteamroster.CommonTeamRoster(
                    team_id=tid, season=season, timeout=timeout).get_data_frames()[0]))
        except Exception as e:
            failed.append(t["abbreviation"])
            print(f"    [warn] roster {t['abbreviation']} failed: {e}")
    if failed:
        raise IncompleteFetch(f"rosters {season}: {len(failed)} teams missing: {failed}")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    df.to_pickle(CACHE_DIR / f"rosters_{season}.pkl")
    print(f"  refreshed rosters_{season}.pkl: {len(df)} players")
    return df


def load_rosters(season: str, refresh: bool = False) -> pd.DataFrame | None:
    out = CACHE_DIR / f"rosters_{season}.pkl"
    if refresh or not out.exists():
        try:
            return refresh_rosters(season)
        except Exception as e:
            print(f"  [warn] rosters: {e}")
            return None
    return pd.read_pickle(out)


# ---------------------------------------------------------------------------
# Stints (Lineups page — and the same engine RAPM uses)
# ---------------------------------------------------------------------------
# nba_stints owns the per-game PBP/rotation fetch and caches each game under
# stint_cache/, so this is incremental by construction: only games not seen
# before hit the API. Crucially this is the SAME engine nba_rapm consumes, so
# the Lineups page and on/off/RAPM agree by construction — Hog Charts runs two
# independent stint engines here and they disagree by design (ARCHITECTURE_REVIEW G2).
def refresh_stints(season: str, season_type: str = "Regular Season"):
    """Build + cache all 5v5 stints for one season_type. Returns (stints, names)."""
    import pickle
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import nba_stints

    st = _slug(season_type)
    nba_stints.get_game_ids(season, season_type=season_type, force_refresh=True)
    stints, names = nba_stints.build_stints(season, season_type=season_type)
    stints.to_pickle(CACHE_DIR / f"stints_{season}_{st}.pkl")
    with open(CACHE_DIR / f"stint_names_{season}_{st}.pkl", "wb") as f:
        pickle.dump(names, f)
    print(f"  refreshed stints_{season}_{st}.pkl: {len(stints)} stints, {len(names)} players")
    return stints, names


def load_stints(season: str, season_type: str = "Regular Season",
                refresh: bool = False):
    """Load cached stints + name lookup for one season_type, or (None, None)."""
    import pickle
    st = _slug(season_type)
    sp = CACHE_DIR / f"stints_{season}_{st}.pkl"
    np_ = CACHE_DIR / f"stint_names_{season}_{st}.pkl"
    if refresh or not (sp.exists() and np_.exists()):
        try:
            return refresh_stints(season, season_type)
        except Exception as e:
            print(f"  [warn] stints {season} {season_type}: {e}")
            return None, None
    with open(np_, "rb") as f:
        names = pickle.load(f)
    return pd.read_pickle(sp), names


# ---------------------------------------------------------------------------
# Shots (Shot Charts page)
# ---------------------------------------------------------------------------
def refresh_shots(season: str, season_type: str = "Regular Season",
                  timeout: int = 60) -> pd.DataFrame:
    """Every shot with coordinates for the season — one call per team (30)."""
    from nba_api.stats.endpoints import shotchartdetail
    from nba_api.stats.static import teams as _static_teams

    socket.setdefaulttimeout(timeout)
    # PERIOD + MINUTES/SECONDS_REMAINING are what let onoff.py place each shot in
    # the stint it happened in ("how do opponents shoot with X on the floor").
    # Don't trim them out — without a clock there's no way to join shots to stints.
    keep = ["GAME_ID", "GAME_DATE", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID",
            "PERIOD", "MINUTES_REMAINING", "SECONDS_REMAINING",
            "LOC_X", "LOC_Y", "SHOT_DISTANCE", "SHOT_MADE_FLAG", "SHOT_TYPE"]
    path = CACHE_DIR / f"shots_{season}_{_slug(season_type)}.pkl"
    frames, failed = [], _static_teams.get_teams()
    for sweep in range(2):                # stats.nba.com times out a team or two most runs
        pending, failed = failed, []
        if sweep and pending:
            print(f"    retrying {len(pending)} teams after a pause")
            time.sleep(60)
        for t in pending:
            try:
                df = _api_call(lambda tid=t["id"]: shotchartdetail.ShotChartDetail(
                    team_id=tid, player_id=0, season_nullable=season,
                    season_type_all_star=season_type,
                    context_measure_simple="FGA", timeout=timeout,
                ).get_data_frames()[0])
                if not df.empty:
                    frames.append(df[keep])
            except Exception as e:
                failed.append(t)
                print(f"    [warn] shots {t['abbreviation']} failed: {e}")
    if failed:
        # One team timing out shouldn't cost the other 29 their new shots, so it
        # keeps its last good rows. With nothing to keep, refuse the partial pull.
        names = [t["abbreviation"] for t in failed]
        if not path.exists():
            raise IncompleteFetch(f"shots {season} {season_type}: {len(failed)} teams missing: {names}")
        prior = pd.read_pickle(path)
        frames.append(prior.loc[prior["TEAM_ID"].isin([t["id"] for t in failed]), keep])
        print(f"    [warn] kept last good shots for {names}")
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out.to_pickle(path)
    print(f"  refreshed {path.name}: {len(out):,} shots")
    return out


def load_shots(season: str, season_type: str = "Regular Season",
               refresh: bool = False) -> pd.DataFrame | None:
    path = CACHE_DIR / f"shots_{season}_{_slug(season_type)}.pkl"
    if refresh or not path.exists():
        try:
            return refresh_shots(season, season_type)
        except Exception as e:
            print(f"  [warn] shots {season} {season_type}: {e}")
            return None
    return pd.read_pickle(path)


if __name__ == "__main__":
    import sys
    season = sys.argv[1] if len(sys.argv) > 1 else "2025-26"
    what = sys.argv[2] if len(sys.argv) > 2 else "team_games"
    if what == "shots":
        for st in ("Regular Season", "Playoffs"):
            refresh_shots(season, st)
        raise SystemExit
    if what == "stints":
        for st in ("Regular Season", "Playoffs"):
            refresh_stints(season, st)
    else:
        refresh_team_games(season)
