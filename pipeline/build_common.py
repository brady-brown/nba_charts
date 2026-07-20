"""
build_common.py — Shared helpers for every NBA charts build script.

Exists because the Hog Charts pipeline learned this the hard way: season
detection, slugify, and the NaN-safe JSON writer were copy-pasted across ~10
build scripts, and the NaN-cleaning rule especially must never diverge (the
browser's JSON.parse rejects bare NaN and the page hangs on "Loading…").
See ARCHITECTURE_REVIEW.md D1/G5. One import, no drift.

Nothing here talks to the network except _build_team_map (nba_api's bundled
static team table).
"""

from __future__ import annotations

import json
import os
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PIPELINE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = PIPELINE_DIR.parent          # repo root — pipeline/ lives at the top
SITE_DIR     = PROJECT_ROOT / "site"
DATA_DIR     = SITE_DIR / "data"
CACHE_DIR    = PROJECT_ROOT / "cache"


# ---------------------------------------------------------------------------
# Seasons
# ---------------------------------------------------------------------------
# NBA-native season keys ("2025-26"), NEWEST FIRST — this order drives the season
# dropdown and decides which season _headers treats as "live" (the rest are frozen
# and cached forever). Add to this list as caches are built; everything downstream
# keys off it, so extending history is a one-line edit.
DEFAULT_SEASONS = ["2025-26", "2024-25", "2023-24", "2022-23", "2021-22", "2020-21", "2019-20", "2018-19", "2017-18", "2016-17",
                   "2015-16", "2014-15", "2013-14", "2012-13", "2011-12", "2010-11", "2009-10", "2008-09", "2007-08", "2006-07", "2005-06", "2004-05",
                   "2003-04", "2002-03", "2001-02", "2000-01", "1999-00", "1998-99", "1997-98", "1996-97"]


def current_season() -> str:
    """The NBA season key that is live today (new season starts in October)."""
    override = os.environ.get("OVERRIDE_SEASON")
    if override:
        return override
    today = date.today()
    start = today.year if today.month >= 10 else today.year - 1
    return f"{start}-{str(start + 1)[2:]}"


def season_compact(season_key: str) -> str:
    """'2025-26' -> '202526' (the form the RAPM cache filenames use)."""
    start, end2 = season_key.split("-")
    return f"{start}{end2}"


# ---------------------------------------------------------------------------
# Scopes
# ---------------------------------------------------------------------------
# NBA analogue of Hog Charts' reg/conf/nonconf/post/all. Each scope re-solves
# its own opponent-adjusted ratings so a toggle reflects only that scope's games.
#   key      -> (nba_api season_type(s), json filename suffix)
SCOPES = {
    "reg":      (["Regular Season"],              ""),
    "playoffs": (["Playoffs"],                    "-playoffs"),
    "all":      (["Regular Season", "Playoffs"],  "-all"),
}

# Which scopes get the ridge SOS opponent adjustment. The NBA regular season
# schedule is near-identical for everyone (measured SOS spread: ±0.8 per 100), so
# adjusting reorders teams by noise for no signal — ratings stay raw there. The
# playoffs are the opposite: who you face is the whole story.
ADJUST_SCOPES = {"playoffs"}

# Scopes the Lineup Builder ships raw stint data for. "all" is deliberately
# excluded: it's exactly reg+playoffs concatenated, so it nearly doubles the
# payload (~14MB/season) to answer a question nobody asks — mixing regular-season
# and playoff possessions into one on/off split isn't a meaningful unit of
# analysis. Git keeps blobs forever, so this is worth not shipping.
ONOFF_SCOPES = ("reg", "playoffs")


def scope_filename(stem: str, scope: str) -> str:
    """('team-stats', 'playoffs') -> 'team-stats-playoffs.json'"""
    return f"{stem}{SCOPES[scope][1]}.json"


# ---------------------------------------------------------------------------
# Team metadata: abbreviation -> {id, name, conf}
# ---------------------------------------------------------------------------
# Conference isn't in nba_api's static table, so it's hardcoded (stable: 30
# teams, East/West). team_id + full_name come from nba_api.
_EAST = {"ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DET", "IND",
         "MIA", "MIL", "NYK", "ORL", "PHI", "TOR", "WAS"}

# nba_api's static table uses a few abbreviations that differ from the stats
# endpoints' game logs; normalize so lookups never miss.
_ABBR_FIX = {"GS": "GSW", "SA": "SAS", "NO": "NOP", "NY": "NYK",
             "PHO": "PHX", "BRK": "BKN"}


def build_team_map() -> dict[str, dict]:
    from nba_api.stats.static import teams as _static_teams
    out: dict[str, dict] = {}
    for t in _static_teams.get_teams():
        abbr = _ABBR_FIX.get(t["abbreviation"], t["abbreviation"])
        out[abbr] = {
            "id":   t["id"],
            "name": t["full_name"],
            "conf": "East" if abbr in _EAST else "West",
        }
    return out


# ---------------------------------------------------------------------------
# JSON output
# ---------------------------------------------------------------------------
def sanitize_for_json(obj):
    """Recursively replace NaN/Inf with None and numpy scalars with Python ones.

    Never remove this: json.dumps emits bare `NaN`/`Infinity`, which are invalid
    JSON — the browser throws a SyntaxError and the page stalls on "Loading…".
    """
    if isinstance(obj, float):
        return None if (obj != obj or obj in (float("inf"), float("-inf"))) else obj
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return sanitize_for_json(float(obj))
    if isinstance(obj, np.bool_):
        return bool(obj)
    # pandas missing-value scalars (pd.NA / pd.NaT) aren't Python floats, so the
    # isinstance(float) check above misses them and json.dumps(allow_nan=False)
    # raises "NAType is not JSON serializable". Reached only for scalars —
    # dict/list/tuple are recursed above — so pd.isna returns a plain bool here.
    try:
        if obj is not None and pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj


def write_json(data, filename, directory):
    """Write compact, NaN-safe JSON and log the size."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    with open(path, "w") as f:
        f.write(json.dumps(sanitize_for_json(data), separators=(",", ":"),
                           allow_nan=False))
    print(f"  {filename:<30s} {os.path.getsize(path)/1024:8.1f} KB")


def slugify(name: str) -> str:
    """URL-safe slug. MUST stay identical to slugify() in site/js/common.js —
    per-team JSON files are looked up by this slug from the browser."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def rnd(v, d):
    """Round, passing None/NaN through as None."""
    if v is None:
        return None
    v = float(v)
    return None if v != v else round(v, d)


# ===========================================================================
# VARIABLE GLOSSARY
# ===========================================================================
# PIPELINE_DIR    Path   directory holding the build scripts.
# SITE_DIR        Path   static site root (served as-is).
# DATA_DIR        Path   site/data — parent of per-season JSON dirs.
# CACHE_DIR       Path   repo-root cache/ holding upstream .pkl artifacts.
# DEFAULT_SEASONS list   season keys built when --season isn't passed.
# SCOPES          dict   scope key -> (nba_api season_type list, filename suffix).
# _EAST           set    team abbreviations in the Eastern Conference.
# _ABBR_FIX       dict   nba_api static abbr -> stats-endpoint abbr.
