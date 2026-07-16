# nba_stints.py
"""
Reconstruct 5v5 lineup stints for NBA games.

Lineups are reconstructed from PlayByPlayV3 (the only mandatory API call
per game).  If a GameRotation cache file already exists for a game, it is
used as ground-truth instead — giving exact IN_TIME_REAL / OUT_TIME_REAL
intervals.  New games fall back to PBP-derived lineups (~97.5% accuracy
vs. GameRotation), so the GameRotation API is never called going forward.

One API call per game (PlayByPlayV3).  GameRotation is read from cache
only when previously fetched.

Ported from the WNBA version (wnba/data/stints.py). Differences vs WNBA:
  * league_id "00" (NBA) instead of "10" (WNBA)
  * 12-minute quarters (720s) instead of 10-minute (600s)
  * season strings look like "2024-25" instead of "2024"
  * PlayByPlayV3 instead of V2 — the NBA stats API stopped returning data
    for PlayByPlayV2, so the play-by-play parser is rewritten against V3's
    schema (string actionType, ISO-8601 `clock`, shotValue, etc.).

This module is self-contained: the small local CSV cache that the WNBA
project kept in data/cache.py is folded in here.
"""

import hashlib
import re
import time
import unicodedata
from bisect import bisect_right
from pathlib import Path

import pandas as pd

LEAGUE_ID = "00"   # NBA
QUARTER_SEC = 720  # NBA 12-min quarters
OT_SEC = 300       # 5-min OT

_BASE_SLEEP = 0.0          # seconds between clean API calls
_RETRY_WAITS = (5, 15, 45) # backoff schedule on timeout/error


def _api_call(fn, *args, **kwargs):
    """Call fn(*args, **kwargs) with exponential backoff on timeout/server errors."""
    if _BASE_SLEEP > 0:
        time.sleep(_BASE_SLEEP)
    last_exc = None
    for wait in (None, *_RETRY_WAITS):
        if wait is not None:
            print(f"  [retry] sleeping {wait}s before retry ...")
            time.sleep(wait)
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            # Retry on timeouts and empty-response errors; re-raise anything else.
            if "timed out" in msg.lower() or "Read timed out" in msg or \
               "Expecting value" in msg or "ConnectionError" in msg or \
               "RemoteDisconnected" in msg:
                last_exc = e
                continue
            raise
    raise last_exc


# ── Local cache ────────────────────────────────────────────────────────────────

CACHE_DIR = Path(__file__).parent / "stint_cache"
CACHE_DIR.mkdir(exist_ok=True)


# ── Cross-game team roster index ───────────────────────────────────────────────
# Loaded lazily from all cached rotation files.  Maps team_id →
# list of (person_id, first_name, last_name) deduped by (pid, team).
# Used as a fallback name-resolver: "Jay. Williams" on OKC → scan every
# Williams ever on OKC, match first-name prefix "Jay" → Jaylin (1631119).

_ROSTER_IDX: dict[int, list[tuple[int, str, str]]] | None = None


def _team_roster() -> dict[int, list[tuple[int, str, str]]]:
    """Return the lazy-loaded cross-game team→player roster."""
    global _ROSTER_IDX
    if _ROSTER_IDX is not None:
        return _ROSTER_IDX

    idx: dict[int, list[tuple[int, str, str]]] = {}
    seen: set[tuple[int, int]] = set()   # (pid, tid) pairs already added

    for f in CACHE_DIR.glob("rotation_*.csv"):
        try:
            df = pd.read_csv(f, usecols=["PERSON_ID", "PLAYER_FIRST", "PLAYER_LAST", "TEAM_ID"])
        except Exception:
            continue
        for row in df.itertuples(index=False):
            try:
                pid = int(row.PERSON_ID)
                tid = int(row.TEAM_ID)
            except (TypeError, ValueError):
                continue
            if (pid, tid) in seen:
                continue
            seen.add((pid, tid))
            first = str(row.PLAYER_FIRST).strip()
            last  = str(row.PLAYER_LAST).strip()
            idx.setdefault(tid, []).append((pid, first, last))

    _ROSTER_IDX = idx
    return idx


def _cache_key(name: str, **kwargs) -> str:
    param_str = "_".join(f"{k}={v}" for k, v in sorted(kwargs.items()))
    hash_suffix = hashlib.md5(param_str.encode()).hexdigest()[:8]
    return f"{name}_{hash_suffix}.csv"


def load_from_cache(name: str, **kwargs) -> pd.DataFrame | None:
    path = CACHE_DIR / _cache_key(name, **kwargs)
    if path.exists():
        return pd.read_csv(path)
    return None


def save_to_cache(df: pd.DataFrame, name: str, **kwargs) -> None:
    key = _cache_key(name, **kwargs)
    df.to_csv(CACHE_DIR / key, index=False)


def get_game_ids(
    seasons,
    season_type: str = "Regular Season",
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Pull all NBA game IDs for one or more seasons.

    Parameters
    ----------
    seasons     : str or list of str, e.g. "2024-25" or ["2023-24", "2024-25"]
    season_type : "Regular Season" | "Playoffs"
    """
    from nba_api.stats.endpoints import leaguegamefinder

    if isinstance(seasons, str):
        seasons = [seasons]

    all_frames = []
    for season in seasons:
        kwargs = dict(season=season, season_type=season_type)
        if not force_refresh:
            cached = load_from_cache("game_ids", **kwargs)
            if cached is not None:
                cached["GAME_ID"] = cached["GAME_ID"].astype(str).str.zfill(10)
                all_frames.append(cached)
                continue

        print(f"[api] Fetching game IDs — season={season} ...")
        finder = _api_call(
            leaguegamefinder.LeagueGameFinder,
            league_id_nullable=LEAGUE_ID,
            season_nullable=season,
            season_type_nullable=season_type,
        )
        df = (
            finder.get_data_frames()[0][["GAME_ID", "GAME_DATE", "MATCHUP"]]
            .drop_duplicates("GAME_ID")
            .reset_index(drop=True)
        )
        save_to_cache(df, "game_ids", **kwargs)
        all_frames.append(df)

    return pd.concat(all_frames, ignore_index=True) if all_frames else pd.DataFrame()


def get_pbp(game_id: str, force_refresh: bool = False) -> pd.DataFrame:
    """Pull play-by-play events (V3) for a single game."""
    from nba_api.stats.endpoints import playbyplayv3

    kwargs = dict(game_id=game_id)
    if not force_refresh:
        cached = load_from_cache("pbp", **kwargs)
        if cached is not None:
            return cached

    print(f"[api] Fetching PBP — game_id={game_id} ...")
    pbp = _api_call(playbyplayv3.PlayByPlayV3, game_id=game_id)
    df = pbp.get_data_frames()[0]
    save_to_cache(df, "pbp", **kwargs)
    return df


def get_game_rotation(game_id: str, force_refresh: bool = False) -> pd.DataFrame:
    """Pull player on-court intervals (GameRotation) for a single game."""
    from nba_api.stats.endpoints import gamerotation

    kwargs = dict(game_id=game_id)
    if not force_refresh:
        cached = load_from_cache("rotation", **kwargs)
        if cached is not None:
            return cached

    print(f"[api] Fetching rotation — game_id={game_id} ...")
    rot = _api_call(gamerotation.GameRotation, game_id=game_id, league_id=LEAGUE_ID)
    # GameRotation returns two data frames: [0] = AwayTeam, [1] = HomeTeam.
    away_df = rot.get_data_frames()[0].copy()
    home_df = rot.get_data_frames()[1].copy()
    home_df["HOME_AWAY"] = "home"
    away_df["HOME_AWAY"] = "away"
    df = pd.concat([home_df, away_df], ignore_index=True)
    save_to_cache(df, "rotation", **kwargs)
    return df


def get_player_stats(
    season: str,
    season_type: str = "Regular Season",
    measure_type: str = "Base",
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Pull per-game and per-100-possession stats for all NBA players in a season.
    Returns (per_game_df, per_100_df).

    measure_type: "Base" for box stats, "Advanced" for USG_PCT, PACE, etc.
    """
    from nba_api.stats.endpoints import leaguedashplayerstats

    frames = {}
    for per_mode in ("PerGame", "Per100Possessions"):
        kwargs = dict(season=season, season_type=season_type,
                      per_mode=per_mode, measure_type=measure_type)
        if not force_refresh:
            cached = load_from_cache("player_stats", **kwargs)
            if cached is not None:
                frames[per_mode] = cached
                continue

        print(f"[api] Fetching player stats — season={season}, mode={per_mode}, "
              f"measure={measure_type} ...")
        stats = _api_call(
            leaguedashplayerstats.LeagueDashPlayerStats,
            league_id_nullable=LEAGUE_ID,
            season=season,
            season_type_all_star=season_type,
            per_mode_detailed=per_mode,
            measure_type_detailed_defense=measure_type,
        )
        df = stats.get_data_frames()[0]
        save_to_cache(df, "player_stats", **kwargs)
        frames[per_mode] = df

    return frames["PerGame"], frames["Per100Possessions"]


# ── Time helpers ──────────────────────────────────────────────────────────────

def _period_offset(period: int) -> float:
    if period <= 4:
        return (period - 1) * QUARTER_SEC
    return 4 * QUARTER_SEC + (period - 5) * OT_SEC


def _period_len(period: int) -> float:
    return QUARTER_SEC if period <= 4 else OT_SEC


_CLOCK_RE = re.compile(r"PT(\d+)M([\d.]+)S")
# V3 rebound descriptions carry the rebounder's running offensive/defensive
# rebound tally, e.g. "Horford REBOUND (Off:0 Def:1)".
_REB_RE = re.compile(r"Off:(\d+)\s*Def:(\d+)")


def _clock_to_elapsed(period, clock) -> float | None:
    """Convert a V3 ISO-8601 game clock (e.g. 'PT12M00.00S' = time remaining
    in the period) into seconds elapsed since the start of the game."""
    m = _CLOCK_RE.match(str(clock))
    if not m:
        return None
    try:
        remaining = int(m.group(1)) * 60 + float(m.group(2))
        return _period_offset(int(period)) + (_period_len(int(period)) - remaining)
    except (TypeError, ValueError):
        return None


# ── Lineup intervals from GameRotation ─────────────────────────────────────────

def _rotation_intervals(game_id: str):
    """
    Build the merged list of 5v5 stint intervals for a game from GameRotation.

    Returns (intervals, home_team_id, away_team_id, name_lookup) where each
    interval is a dict with t_start, t_end (seconds elapsed), home_lineup and
    away_lineup (frozensets of PERSON_ID). Returns (None, ...) on failure.
    """
    try:
        rot = get_game_rotation(game_id)
    except Exception as e:
        print(f"  [warn] {game_id} rotation: {e}")
        return None, None, None, {}

    if rot is None or rot.empty:
        return None, None, None, {}

    rot = rot.copy()
    # IN/OUT_TIME_REAL are tenths of a second of elapsed game time.
    rot["in_s"] = rot["IN_TIME_REAL"].astype(float) / 10.0
    rot["out_s"] = rot["OUT_TIME_REAL"].astype(float) / 10.0

    home_ids = rot.loc[rot["HOME_AWAY"] == "home", "TEAM_ID"].unique()
    away_ids = rot.loc[rot["HOME_AWAY"] == "away", "TEAM_ID"].unique()
    if len(home_ids) != 1 or len(away_ids) != 1:
        return None, None, None, {}
    home_team_id, away_team_id = int(home_ids[0]), int(away_ids[0])

    name_lookup = {
        int(r.PERSON_ID): f"{r.PLAYER_FIRST} {r.PLAYER_LAST}".strip()
        for r in rot.itertuples()
    }

    home_rot = rot[rot["HOME_AWAY"] == "home"]
    away_rot = rot[rot["HOME_AWAY"] == "away"]

    def on_court(side_rot: pd.DataFrame, mid: float) -> frozenset:
        sub = side_rot[(side_rot["in_s"] <= mid) & (side_rot["out_s"] > mid)]
        return frozenset(int(p) for p in sub["PERSON_ID"])

    # Every sub time (in or out) is a segment boundary.
    bounds = sorted(set(rot["in_s"]).union(set(rot["out_s"])))
    if len(bounds) < 2:
        return None, None, None, {}

    segments = []
    for t0, t1 in zip(bounds[:-1], bounds[1:]):
        if t1 <= t0:
            continue
        mid = (t0 + t1) / 2.0
        home_lu = on_court(home_rot, mid)
        away_lu = on_court(away_rot, mid)
        if len(home_lu) != 5 or len(away_lu) != 5:
            continue  # data gap — skip rather than emit a wrong lineup
        segments.append({
            "t_start": t0,
            "t_end": t1,
            "home_lineup": home_lu,
            "away_lineup": away_lu,
        })

    # Merge adjacent segments that share the same 10 players (a true stint is a
    # maximal interval with both lineups unchanged — e.g. one team subbing while
    # the other holds creates a boundary we don't want to split on).
    merged: list[dict] = []
    for seg in segments:
        if (
            merged
            and merged[-1]["t_end"] == seg["t_start"]
            and merged[-1]["home_lineup"] == seg["home_lineup"]
            and merged[-1]["away_lineup"] == seg["away_lineup"]
        ):
            merged[-1]["t_end"] = seg["t_end"]
        else:
            merged.append(dict(seg))

    return merged, home_team_id, away_team_id, name_lookup


# ── PBP-only lineup reconstruction ────────────────────────────────────────────

_SUB_IN_RE = re.compile(r"SUB:\s+(.+?)\s+FOR\s+")


def _lineups_from_pbp_events(
    pbp_df: pd.DataFrame,
    home_team_id: int,
    away_team_id: int,
) -> tuple[list[dict], dict]:
    """
    Reconstruct 5v5 stint intervals purely from PBP substitution events.
    No GameRotation API call required.

    Opening lineup detection
    ------------------------
    "Pre-sub only" fails when the first sub happens before all 5 starters touch
    the ball.  Instead we scan the whole period: any player who is subbed OUT
    before ever being subbed IN must have started the period.  Combined with
    players appearing in non-sub events who were never subbed in, this reliably
    recovers all 5 starters per team even when early subs happen.

    Lineups carry forward across periods for teams where detection fails (handles
    between-period substitutions that have no PBP event).

    Returns
    -------
    intervals : list of {t_start, t_end, home_lineup, away_lineup}
    name_lookup : {player_id: display_name}
    """
    pbp = pbp_df.sort_values("actionNumber").reset_index(drop=True)

    def _ascii(s: str) -> str:
        """Strip accents: 'Nurkić' → 'Nurkic', 'Jokić' → 'Jokic'."""
        return unicodedata.normalize("NFD", s).encode("ascii", "ignore").decode()

    # Regex to extract the outgoing player's name from a sub description.
    # "SUB: Jay. Williams FOR Wiggins" → "Wiggins"
    _FOR_RE = re.compile(r"\bFOR\s+(.+)$")

    # Build name → player_id, display name, and pid → primary team.
    #
    # Three sources are indexed, all normalized through _ascii so accented
    # characters (Nurkić → Nurkic) match description lookups:
    #   1. playerName column — the standard last-name field
    #   2. "FOR <name>" extracted from sub descriptions — the exact abbreviated
    #      form used in the description when this player is the outgoing player
    #      (e.g. "Jay. Williams", "K. Williams").  This is the key fix for
    #      teams with 3+ same-surname players: once a player is subbed OUT, we
    #      learn exactly which abbreviation the API uses for them, so future
    #      lookups of "Jay. Williams" resolve to the right ID.
    # Both sources are built upfront over the full game PBP so Q1 lookups can
    # use information from Q4 sub events.
    name_to_id: dict[str, int] = {}
    name_to_ids: dict[str, list[int]] = {}   # name → all player IDs with that name
    name_lookup: dict[int, str] = {}
    pid_team_votes: dict[int, dict[int, int]] = {}   # pid → {team_id: count}

    def _register(key: str, pid: int) -> None:
        for k in (key, _ascii(key)):
            name_to_id[k] = pid
            lst = name_to_ids.setdefault(k, [])
            if pid not in lst:
                lst.append(pid)

    for row in pbp.itertuples(index=False):
        try:
            pid = int(row.personId)
            if pid == 0:
                continue
        except (TypeError, ValueError):
            continue
        try:
            tid = int(row.teamId)
        except (TypeError, ValueError):
            tid = 0
        if tid and tid != 0:
            pid_team_votes.setdefault(pid, {})
            pid_team_votes[pid][tid] = pid_team_votes[pid].get(tid, 0) + 1

        raw_name = getattr(row, "playerName", None)
        disp_name = getattr(row, "playerNameI", None) or raw_name
        if raw_name and not isinstance(raw_name, float):
            _register(str(raw_name), pid)
        if disp_name and not isinstance(disp_name, float):
            name_lookup[pid] = str(disp_name)

        # Source 2: description "FOR <name>" on sub events gives the exact
        # abbreviated form the API uses for the outgoing player.
        if str(getattr(row, "actionType", "")) == "Substitution":
            desc = str(getattr(row, "description", "") or "")
            mf = _FOR_RE.search(desc)
            if mf:
                out_desc_name = mf.group(1).strip()
                # This name uniquely identifies pid — overwrite any ambiguous
                # last-name entry with a single-element list.
                for k in (out_desc_name, _ascii(out_desc_name)):
                    name_to_id[k] = pid
                    name_to_ids[k] = [pid]   # single-element: unambiguous

    # pid → team_id (the team they most often appear for in this game's PBP)
    pid_to_team: dict[int, int] = {
        pid: max(votes, key=votes.get)
        for pid, votes in pid_team_votes.items()
    }

    def _resolve_in_pid(
        in_name: str, team_lineup: frozenset, sub_team_id: int
    ) -> int | None:
        """
        Look up the incoming player's ID from the description name.

        1. Try exact match, then ASCII-normalized match.
        2. If the name has an abbreviated first-name prefix (e.g. 'Je. Green'),
           strip it and fall back to the last name to get the candidate pool.
        3. When multiple candidates exist (same last name), first filter to those
           on the substituting team (handles two "Barnes"s on opposite teams),
           then among those pick the one NOT currently in the lineup.
        """
        def _pick(ids: list[int]) -> int | None:
            if len(ids) == 1:
                return ids[0]
            # Filter to players on the subbing team
            team_ids = [p for p in ids if pid_to_team.get(p) == sub_team_id]
            if len(team_ids) == 1:
                return team_ids[0]
            # Among team candidates, pick the one off the court
            pool = team_ids if team_ids else ids
            off_court = [p for p in pool if p not in team_lineup]
            return off_court[0] if len(off_court) == 1 else None

        for key in (in_name, _ascii(in_name)):
            ids = name_to_ids.get(key, [])
            if ids:
                result = _pick(ids)
                if result is not None:
                    return result

        # Try stripping abbreviated first name: "Je. Green" → "Green"
        parts = in_name.strip().split()
        if len(parts) >= 2 and parts[0].endswith("."):
            last_name = " ".join(parts[1:])
            for key in (last_name, _ascii(last_name)):
                ids = name_to_ids.get(key, [])
                if ids:
                    result = _pick(ids)
                    if result is not None:
                        return result

        # Fallback 3: cross-game team roster — prefix match.
        # "Jay. Williams" → Williams on OKC whose first starts with "Jay".
        parts = in_name.strip().split()
        first_part = _ascii(parts[0].rstrip(".")).lower() if parts else ""
        last_part  = _ascii(" ".join(parts[1:])).lower() if len(parts) >= 2 else ""
        full_ascii = _ascii(in_name.strip()).lower()

        if len(parts) >= 2:
            roster = _team_roster().get(sub_team_id, [])
            candidates = [
                pid for pid, first, last in roster
                if _ascii(last).lower() == last_part
                and _ascii(first).lower().startswith(first_part)
            ]
            if len(candidates) == 1:
                return candidates[0]
            off_court = [p for p in candidates if p not in team_lineup]
            if len(off_court) == 1:
                return off_court[0]

        # Fallback 4: treat entire in_name as last name in team roster.
        # Handles bare last names ("Young") and suffix-style names ("Jemison III")
        # where the description omits the first name entirely.
        roster = _team_roster().get(sub_team_id, [])
        last_cands = [pid for pid, first, last in roster if _ascii(last).lower() == full_ascii]
        if len(last_cands) == 1:
            return last_cands[0]
        if last_cands:
            off_court = [p for p in last_cands if p not in team_lineup]
            if len(off_court) == 1:
                return off_court[0]

        # Fallback 5: search all teams — player may have only appeared under a
        # different team_id in cached games (two-way call-up, trade, waiver).
        # Only return if exactly one player across the entire cache matches,
        # to avoid false positives on common names like "Young".
        all_cands: list[int] = []
        for tid_other, other_roster in _team_roster().items():
            if tid_other == sub_team_id:
                continue
            if len(parts) >= 2:
                all_cands.extend(
                    pid for pid, first, last in other_roster
                    if _ascii(last).lower() == last_part
                    and _ascii(first).lower().startswith(first_part)
                )
            else:
                all_cands.extend(
                    pid for pid, first, last in other_roster
                    if _ascii(last).lower() == full_ascii
                )
        unique_cands = list(dict.fromkeys(all_cands))
        if len(unique_cands) == 1:
            return unique_cands[0]

        return None

    def _detect_starters(period_pbp: pd.DataFrame, team_id: int,
                          prior_lineup: frozenset) -> set[int]:
        """
        Infer the period-opening lineup for one team.

        Walk events chronologically:
        - Non-sub event: player appeared on court and wasn't subbed in → starter.
        - Sub OUT: outgoing player was on court before the sub → starter (if not
          subbed in earlier this period).
        - Sub IN: record player as subbed-in so they're excluded from starters.

        If exactly 5 are found: perfect.
        If < 5: detection failed — caller falls back to carry-forward.
        If > 5: spurious extras crept in because one or more sub-IN names
          couldn't be resolved (player appeared in later events and was
          mistakenly classified as a starter).  Reduce to 5 by keeping the
          players with the earliest first-appearance action number — genuine
          starters appear before any sub wave, extras appear after.
        """
        subbed_in_so_far: set[int] = set()
        confirmed_starters: set[int] = set()
        first_seen_action: dict[int, int] = {}   # pid → first actionNumber

        for row in period_pbp.sort_values("actionNumber").itertuples(index=False):
            try:
                tid = int(row.teamId)
            except (TypeError, ValueError):
                continue
            if tid != team_id:
                continue

            atype = str(row.actionType)
            action_num = int(getattr(row, "actionNumber", 0))

            if atype == "Substitution":
                try:
                    out_pid = int(row.personId)
                except (TypeError, ValueError):
                    continue
                if out_pid not in subbed_in_so_far:
                    confirmed_starters.add(out_pid)
                    first_seen_action.setdefault(out_pid, action_num)

                desc = str(getattr(row, "description", "") or "")
                m = _SUB_IN_RE.match(desc)
                if m:
                    proxy = frozenset(confirmed_starters)
                    in_pid = _resolve_in_pid(m.group(1), proxy, team_id)
                    if in_pid:
                        subbed_in_so_far.add(in_pid)
            else:
                try:
                    pid = int(row.personId)
                    if pid == 0:
                        continue
                except (TypeError, ValueError):
                    continue
                if pid not in subbed_in_so_far:
                    confirmed_starters.add(pid)
                    first_seen_action.setdefault(pid, action_num)

        if len(confirmed_starters) > 5:
            # Keep the 5 with the earliest first-appearance; extras are
            # sub-IN players whose name we failed to resolve so they were
            # never added to subbed_in_so_far.
            confirmed_starters = set(
                sorted(confirmed_starters, key=lambda p: first_seen_action.get(p, 0))[:5]
            )

        return confirmed_starters

    intervals: list[dict] = []
    home_lineup: frozenset = frozenset()
    away_lineup: frozenset = frozenset()

    for period in sorted(pbp["period"].dropna().unique()):
        period_pbp = pbp[pbp["period"] == period]
        period_start = _period_offset(int(period))
        period_end   = period_start + _period_len(int(period))

        # ── Detect opening lineup for this period ────────────────────────────
        new_home = _detect_starters(period_pbp, home_team_id, home_lineup)
        new_away = _detect_starters(period_pbp, away_team_id, away_lineup)

        # Use detected lineup if we got exactly 5; otherwise carry forward
        # (between-period subs have no PBP events, so the previous lineup is
        # the right starting point for teams we can't pin down).
        if len(new_home) == 5:
            home_lineup = frozenset(new_home)
        if len(new_away) == 5:
            away_lineup = frozenset(new_away)

        t_current = period_start

        # ── Walk subs chronologically, grouping same-clock subs ──────────────
        # Multiple subs during a single timeout share the same clock value.
        # Emit one stint before the group, then apply all swaps at once so no
        # sub in the group is silently skipped by the elapsed <= t_current guard.
        subs = period_pbp[period_pbp["actionType"] == "Substitution"].sort_values(
            "actionNumber"
        )

        # Decode every sub row into (elapsed, out_pid, in_pid, team)
        decoded: list[tuple[float, int, int, int]] = []
        for row in subs.itertuples(index=False):
            elapsed = _clock_to_elapsed(int(period), getattr(row, "clock", None))
            if elapsed is None or elapsed < t_current:
                continue
            try:
                out_pid = int(row.personId)
                tid     = int(row.teamId)
            except (TypeError, ValueError):
                continue
            desc = str(getattr(row, "description", "") or "")
            m = _SUB_IN_RE.match(desc)
            if not m:
                continue
            team_lineup = home_lineup if tid == home_team_id else away_lineup
            in_pid = _resolve_in_pid(m.group(1), team_lineup, tid)
            if in_pid is None:
                continue
            if tid not in (home_team_id, away_team_id):
                continue
            decoded.append((elapsed, out_pid, in_pid, tid))

        # Group by elapsed time and process each wave
        i = 0
        while i < len(decoded):
            elapsed = decoded[i][0]
            # Collect all subs at this exact timestamp
            j = i
            while j < len(decoded) and decoded[j][0] == elapsed:
                j += 1
            wave = decoded[i:j]
            i = j

            # Emit stint before this wave (only if time actually advanced)
            if elapsed > t_current and len(home_lineup) == 5 and len(away_lineup) == 5:
                intervals.append({
                    "t_start":     t_current,
                    "t_end":       elapsed,
                    "home_lineup": home_lineup,
                    "away_lineup": away_lineup,
                })
            t_current = elapsed

            # Apply all swaps in the wave
            for _, out_pid, in_pid, tid in wave:
                if tid == home_team_id:
                    home_lineup = frozenset((home_lineup - {out_pid}) | {in_pid})
                else:
                    away_lineup = frozenset((away_lineup - {out_pid}) | {in_pid})

        # ── Emit stint to end of period ──────────────────────────────────────
        if len(home_lineup) == 5 and len(away_lineup) == 5 and period_end > t_current:
            intervals.append({
                "t_start":     t_current,
                "t_end":       period_end,
                "home_lineup": home_lineup,
                "away_lineup": away_lineup,
            })

    return intervals, name_lookup


# ── Per-game stint builder ─────────────────────────────────────────────────────

def _team_ids_from_pbp(pbp: pd.DataFrame) -> tuple[int | None, int | None]:
    """Return (home_team_id, away_team_id) by scanning the PBP location column."""
    home_id = away_id = None
    for row in pbp.itertuples(index=False):
        try:
            tid = int(row.teamId)
        except (TypeError, ValueError):
            continue
        if not tid:
            continue
        loc = str(getattr(row, "location", "") or "").strip().lower()
        if loc == "h" and home_id is None:
            home_id = tid
        elif loc in ("a", "v") and away_id is None:
            away_id = tid
        if home_id is not None and away_id is not None:
            break
    return home_id, away_id


def _game_stints(game_id: str) -> tuple[list[dict], dict]:
    # ── PBP: cache → API (always needed for possession/scoring stats) ────────
    try:
        pbp = get_pbp(game_id)
    except Exception as e:
        print(f"  [warn] {game_id} pbp: {e}")
        return [], {}
    if pbp is None or pbp.empty:
        return [], {}

    pbp = pbp.sort_values("actionNumber").reset_index(drop=True)

    # ── Lineup intervals: rotation cache → derive from PBP ───────────────────
    # Use the GameRotation cache when it exists (exact ground-truth).  If not
    # cached, reconstruct lineups from PBP events — no GameRotation API call.
    rot_cache_path = CACHE_DIR / _cache_key("rotation", game_id=game_id)
    if rot_cache_path.exists():
        intervals, home_team_id, away_team_id, name_lookup = _rotation_intervals(game_id)
        if not intervals:
            return [], {}
    else:
        home_team_id, away_team_id = _team_ids_from_pbp(pbp)
        if home_team_id is None or away_team_id is None:
            print(f"  [warn] {game_id} could not determine home/away from PBP")
            return [], {}
        intervals, name_lookup = _lineups_from_pbp_events(pbp, home_team_id, away_team_id)
        if not intervals:
            print(f"  [warn] {game_id} PBP lineup reconstruction produced no intervals")
            return [], {}

    n = len(intervals)
    # Points per interval per team.
    h_pts = [0.0] * n
    a_pts = [0.0] * n
    # Oliver possession inputs per interval per team:
    #   POSS = FGA - OREB + TOV + 0.44 * FTA
    h_fga = [0.0] * n; a_fga = [0.0] * n          # field-goal attempts (made + missed)
    h_oreb = [0.0] * n; a_oreb = [0.0] * n        # offensive rebounds
    h_tov = [0.0] * n; a_tov = [0.0] * n          # turnovers
    h_fta = [0.0] * n; a_fta = [0.0] * n          # free-throw attempts (made + missed)
    # Box counting stats per interval — feed the Lineups page's per-100 columns.
    # PBP V3 has no assist/steal/block id columns, so these come from the
    # description text (the same heuristic the NBA's own feed forces on you).
    h_ast = [0.0] * n; a_ast = [0.0] * n          # assists
    h_reb = [0.0] * n; a_reb = [0.0] * n          # total rebounds (off + def)
    h_stl = [0.0] * n; a_stl = [0.0] * n          # steals
    h_blk = [0.0] * n; a_blk = [0.0] * n          # blocks

    starts = [iv["t_start"] for iv in intervals]
    last_end = intervals[-1]["t_end"]

    def find_interval(elapsed: float) -> int | None:
        if elapsed < starts[0] or elapsed > last_end:
            return None
        idx = bisect_right(starts, elapsed) - 1
        return idx if idx >= 0 else None

    # Team of the most recent missed shot — used to classify *team* rebounds
    # (which carry no Off/Def tally) as offensive vs defensive.
    last_miss_team: int | None = None
    # Per-player running offensive-rebound count, read straight from the V3
    # "(Off:N Def:N)" tally. A rebound is offensive iff that count ticks up.
    player_oreb_seen: dict[int, int] = {}

    for row in pbp.itertuples(index=False):
        elapsed = _clock_to_elapsed(row.period, row.clock)
        if elapsed is None:
            continue
        atype = str(row.actionType)
        desc = str(getattr(row, "description", "") or "")

        # Steals and blocks arrive as their OWN rows with a blank actionType
        # ("Dunn STEAL (1 STL)", "Bogdanovic BLOCK (1 BLK)"), paired to the
        # turnover/miss by actionNumber. The row's team is already the defending
        # team, so credit it directly — no flipping.
        is_stl = "STEAL (" in desc
        is_blk = "BLOCK (" in desc
        if atype not in ("Made Shot", "Missed Shot", "Free Throw", "Rebound",
                         "Turnover") and not (is_stl or is_blk):
            continue

        try:
            tid = int(row.teamId)
        except (TypeError, ValueError):
            tid = None
        if not tid:  # 0 / NaN team id (e.g. neutral events) — skip
            continue
        is_home = tid == home_team_id
        is_away = tid == away_team_id

        idx = find_interval(elapsed)

        if is_stl or is_blk:
            if idx is not None and (is_home or is_away):
                if is_stl:
                    (h_stl if is_home else a_stl)[idx] += 1.0
                if is_blk:
                    (h_blk if is_home else a_blk)[idx] += 1.0
            continue

        if atype == "Made Shot":
            # Made field goal
            if idx is not None and (is_home or is_away):
                pts = float(row.shotValue) if row.shotValue else 2.0
                if is_home:
                    h_pts[idx] += pts; h_fga[idx] += 1.0
                else:
                    a_pts[idx] += pts; a_fga[idx] += 1.0
                # An assisted make names the passer inline: "... (Melton 1 AST)".
                # The assist belongs to the shooting team, so no flip.
                if "AST)" in desc:
                    (h_ast if is_home else a_ast)[idx] += 1.0
            last_miss_team = None

        elif atype == "Missed Shot":
            # Missed field goal
            if idx is not None and (is_home or is_away):
                if is_home:
                    h_fga[idx] += 1.0
                else:
                    a_fga[idx] += 1.0
            last_miss_team = tid

        elif atype == "Free Throw":
            # Free throw (made or missed). V3 leaves shotResult blank for FTs,
            # so detect a miss from the description.
            if idx is not None and (is_home or is_away):
                made = "MISS" not in desc.upper()
                if is_home:
                    h_fta[idx] += 1.0
                    if made:
                        h_pts[idx] += 1.0
                else:
                    a_fta[idx] += 1.0
                    if made:
                        a_pts[idx] += 1.0
            # A missed last FT can be rebounded; treat shooter as last miss.
            last_miss_team = tid if "MISS" in desc.upper() else None

        elif atype == "Rebound":
            # Classify offensive vs defensive directly from the scorer's tally.
            # Player rebounds carry "(Off:N Def:N)"; the rebound is offensive
            # iff this player's offensive count incremented. Team rebounds have
            # no tally, so fall back to "same team as the last miss".
            m = _REB_RE.search(desc)
            if m:
                try:
                    pid = int(row.personId)
                except (TypeError, ValueError):
                    pid = None
                off_count = int(m.group(1))
                is_offensive = off_count > player_oreb_seen.get(pid, 0)
                player_oreb_seen[pid] = off_count
            else:
                # Team rebound: offensive if grabbed by the team that missed.
                is_offensive = last_miss_team is not None and tid == last_miss_team

            if idx is not None and (is_home or is_away):
                # Total rebounds count every board; h_oreb stays offensive-only
                # because the possession formula depends on it.
                (h_reb if is_home else a_reb)[idx] += 1.0
                if is_offensive:
                    if is_home:
                        h_oreb[idx] += 1.0
                    else:
                        a_oreb[idx] += 1.0
            last_miss_team = None

        elif atype == "Turnover":
            # Turnover
            if idx is not None and (is_home or is_away):
                if is_home:
                    h_tov[idx] += 1.0
                else:
                    a_tov[idx] += 1.0
            last_miss_team = None

    def poss(fga, oreb, tov, fta) -> float:
        # Dean Oliver possession estimate.
        return fga - oreb + tov + 0.44 * fta

    stints: list[dict] = []
    for i, iv in enumerate(intervals):
        home_poss = poss(h_fga[i], h_oreb[i], h_tov[i], h_fta[i])
        away_poss = poss(a_fga[i], a_oreb[i], a_tov[i], a_fta[i])
        if home_poss + away_poss <= 0:
            continue
        stints.append({
            "game_id": game_id,
            "t_start": iv["t_start"],
            "t_end": iv["t_end"],
            "home_team_id": home_team_id,
            "away_team_id": away_team_id,
            "home_lineup": iv["home_lineup"],
            "away_lineup": iv["away_lineup"],
            "home_pts": h_pts[i],
            "away_pts": a_pts[i],
            "home_poss": home_poss,
            "away_poss": away_poss,
            # Box counting stats (Lineups per-100 columns). Additive — existing
            # consumers (nba_rapm, nba_lineup) select the columns they need.
            "home_ast": h_ast[i], "away_ast": a_ast[i],
            "home_reb": h_reb[i], "away_reb": a_reb[i],
            "home_tov": h_tov[i], "away_tov": a_tov[i],
            "home_stl": h_stl[i], "away_stl": a_stl[i],
            "home_blk": h_blk[i], "away_blk": a_blk[i],
        })

    return stints, name_lookup


# ── Public API ────────────────────────────────────────────────────────────────

def build_stints(
    seasons,
    season_type: str = "Regular Season",
    time_limit_s: float | None = None,
    max_games: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Build all 5v5 lineup stints for the given season(s).

    Parameters
    ----------
    seasons      : str or list of str, e.g. "2024-25" or ["2023-24", "2024-25"]
    season_type  : "Regular Season" | "Playoffs"
    time_limit_s : stop fetching new games after this many wall-clock seconds;
                   returns whatever was collected so far (useful for quick sketches)
    max_games    : stop after processing this many games (alternative to time_limit_s)

    Returns
    -------
    stints_df   : DataFrame with one row per stint
    name_lookup : dict mapping PERSON_ID → player name string
    """
    game_ids_df = get_game_ids(seasons, season_type=season_type)
    game_ids = game_ids_df["GAME_ID"].astype(str).str.zfill(10).tolist()

    if max_games is not None:
        game_ids = game_ids[:max_games]

    all_stints: list[dict] = []
    combined_names: dict = {}

    t0 = time.monotonic()
    games_processed = 0
    for i, gid in enumerate(game_ids):
        if time_limit_s is not None and (time.monotonic() - t0) >= time_limit_s:
            print(f"  [time limit] stopping after {games_processed} games "
                  f"({time_limit_s:.0f}s elapsed)")
            break
        if i % 25 == 0:
            print(f"  [{i+1}/{len(game_ids)}] game {gid}")
        game_stints, game_names = _game_stints(gid)
        all_stints.extend(game_stints)
        combined_names.update(game_names)
        games_processed += 1

    if not all_stints:
        return pd.DataFrame(), {}

    df = pd.DataFrame(all_stints)
    print(f"Built {len(df):,} stints across {games_processed} games.")
    return df, combined_names


if __name__ == "__main__":
    stints_df, names = build_stints("2024-25", season_type="Regular Season")
    print(stints_df.head())
