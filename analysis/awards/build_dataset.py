"""Join the site's per-season player JSON to the award-team selections.

One row per player-season (regular season scope, 1996-97 onward), carrying
every end-of-season stat the site publishes plus the three award labels:

    all_nba / all_defense / all_rookie   0 = not selected, else 1/2/3 = team

Team context (wins, net rating, conference) is merged in by team id, because
"how good was your team" is one of the variables under test -- so it has to sit
in the same frame as the box-score columns, not outside the analysis.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "site" / "data"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from wiki_awards import norm, parse_page  # noqa: E402

AWARDS = ("all_nba", "all_defense", "all_rookie")

# Wikipedia uses the name a player went by that season; the NBA's own feed uses
# their current legal name, retroactively. Only names that differ after norm().
ALIASES = {
    "penny hardaway": "anfernee hardaway",
    "ron artest": "metta world peace",
    "metta sandiford-artest": "metta world peace",
    "world peace": "metta world peace",
    "nene hilario": "nene",
}


def _load_awards(cache: Path) -> pd.DataFrame:
    frames = []
    for award in AWARDS:
        rows = parse_page((cache / f"{award}.html").read_text(encoding="utf-8"))
        df = pd.DataFrame(rows)
        df["award"] = award
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["key"] = out["player"].map(norm).replace(ALIASES)
    return out


def _season_frame(season: str) -> pd.DataFrame:
    players = json.loads((DATA / season / "player-stats.json").read_text())["players"]
    df = pd.DataFrame(players)

    impact_path = DATA / season / "player-impact.json"
    if impact_path.exists():
        imp = pd.DataFrame(json.loads(impact_path.read_text())["players"])
        keep = ["id", "poss", "orapm", "drapm", "rapm", "non", "noff", "onoff",
                "resp", "resp_sc", "resp_ast"]
        imp = imp[[c for c in keep if c in imp.columns]]
        df = df.merge(imp, on="id", how="left")

    teams = pd.DataFrame(json.loads((DATA / season / "team-stats.json").read_text())["team_stats"])
    wl = teams["record"].str.split("–|-", regex=True, expand=True).astype(float)
    teams["team_w"], teams["team_l"] = wl[0], wl[1]
    teams["team_winpct"] = teams["team_w"] / (teams["team_w"] + teams["team_l"])
    tcols = {"team_id": "tid", "net_eff": "team_net", "off_eff": "team_off",
             "def_eff": "team_def", "rank": "team_rank", "off_rank": "team_off_rank",
             "def_rank": "team_def_rank", "pace": "team_pace"}
    teams = teams[list(tcols) + ["team_w", "team_l", "team_winpct"]].rename(columns=tcols)
    df = df.merge(teams, on="tid", how="left")

    df["season"] = season
    df["season_end"] = int(season[:4]) + 1
    df["draft_year"] = pd.to_numeric(df["draft"].str.slice(0, 4), errors="coerce")
    df["key"] = df["n"].map(norm).replace(ALIASES)
    return df


def _flag_rookies(df: pd.DataFrame) -> pd.DataFrame:
    """Rookie season, with fallbacks for the seasons the bio feed came up short.

    `exp == "Rookie"` is the primary signal, but it is null for ~6% of rows
    (nearly all of them 1996-97). Two backstops recover the rest: a draft year
    equal to the season's start year, and -- for anyone who reached the league
    late, like Juan Carlos Navarro in 2007-08 -- a first appearance anywhere in
    the panel. First-appearance is meaningless in 1996-97, where every player
    is new to the panel, so it is not applied there.
    """
    first = df.groupby("id")["season"].transform("min")
    panel_start = df["season"].min()
    unknown = df["exp"].isna()
    df["is_rookie"] = (
        df["exp"].eq("Rookie")
        | (unknown & df["draft_year"].eq(df["season_end"] - 1))
        | (unknown & df["season"].eq(first) & df["season"].ne(panel_start))
    )
    return df


def build(cache: Path, seasons: list[str] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    seasons = seasons or sorted(p.name for p in DATA.iterdir()
                                if p.is_dir() and re.fullmatch(r"\d{4}-\d{2}", p.name))
    awards = _load_awards(cache)
    awards = awards[awards["season"].isin(seasons)]

    df = pd.concat([_season_frame(s) for s in seasons], ignore_index=True)
    for award in AWARDS:
        sel = awards[awards["award"] == award][["season", "key", "team_num"]]
        sel = sel.drop_duplicates(["season", "key"]).rename(columns={"team_num": award})
        df = df.merge(sel, on=["season", "key"], how="left")
        df[award] = df[award].fillna(0).astype(int)

    # Derived columns the raw feed does not carry.
    df["min_total"] = df["mpg"] * df["gp"]
    df["pts_total"] = df["ppg"] * df["gp"]
    df["stocks"] = df["spg"] + df["bpg"]
    df["ast_to"] = df["apg"] / df["tpg"].replace(0, pd.NA)

    df = _flag_rookies(df)

    matched = awards.merge(df[["season", "key"]].drop_duplicates(),
                           on=["season", "key"], how="left", indicator=True)
    return df, matched


if __name__ == "__main__":
    cache = Path(sys.argv[1])
    df, matched = build(cache)
    out = ROOT / "analysis" / "awards" / "player_seasons.parquet"
    df.to_parquet(out, index=False)
    print(f"{len(df):,} player-seasons x {df.shape[1]} cols -> {out}")
    for a in AWARDS:
        print(f"  {a}: {(df[a] > 0).sum()} selections",
              dict(df[a].value_counts().sort_index()))
    miss = matched[matched["_merge"] == "left_only"]
    print(f"\nunmatched selections: {len(miss)} / {len(matched)}")
    for _, r in miss.iterrows():
        print("   ", r["season"], r["award"], r["player"])
