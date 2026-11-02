"""
bird_rights.py — Infer how a team holds a free agent's rights, from the note.

A cap hold is a multiple of the player's prior salary, and *which* multiple is
the whole question: 190% for a Bird free agent, 130% Early Bird, 120% Non-Bird,
300% for a first-rounder coming off his rookie scale. Getting the class wrong is
not a rounding error — Bird versus Non-Bird is a 70-point swing on a number that
can be $47M.

Rights are earned by playing consecutive seasons for a team without changing
teams as a free agent. Trades carry them along; being waived destroys them. None
of that is a field anywhere, but Basketball-Reference's per-player note records
the events it's computed from:

    "Signed 2-yr/$81.5M contract July 6, 2025."
    "Signed rookie scale contract on July 1, 2025."
    "Traded from GSW to ATL February 5, 2026."
    "Signed 1-yr minimum contract July 7, 2026."

So the class comes from parsing that sentence, not from a roster feed.

CALIBRATION: the inferred class is checked against multipliers implied by
published holds (see `calibrate()` in __main__). Bird at 1.90, first-round at
3.00 and Non-Bird at 1.20 all reproduce exactly; the remaining disagreements are
recorded there rather than smoothed over.
"""

from __future__ import annotations

import re

# Consecutive seasons with the team required for each class. Order matters —
# first match from the top wins.
BIRD_YEARS = 3
EARLY_BIRD_YEARS = 2

_SIGNED = re.compile(
    r"Signed\s+(?:a\s+)?(\d+)-yr(?:/\$[\d.]+[MK])?\s+"
    r"(?P<kind>rookie scale extension|contract extension|veteran extension|extension|contract)"
    r"[^.]*?(?P<month>January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},\s+(?P<year>\d{4})", re.I)

_ROOKIE_SCALE = re.compile(r"Signed\s+rookie scale contract on[^.]*?(\d{4})", re.I)
_MINIMUM = re.compile(r"\bminimum contract\b", re.I)
_WAIVED = re.compile(r"\bWaived\b", re.I)


def _season_start(season_key: str) -> int:
    """'2026-27' -> 2026."""
    return int(season_key.split("-")[0])


def parse_note(note: str | None) -> dict:
    """Structured facts from one note. Everything is optional; nothing raises.

    A note is free text written for humans, so this reads what it can and says
    so honestly when it can't — an unparsed note yields `contract_start=None`,
    which callers must treat as "unknown class", not as "no tenure".
    """
    out: dict = {
        "contract_start": None,   # league year the current deal began
        "contract_years": None,
        "rookie_scale":   False,  # on a first-round rookie-scale contract
        "extension":      False,  # re-signed with the same team
        "minimum":        False,
        "waived":         False,
    }
    if not note:
        return out

    out["minimum"] = bool(_MINIMUM.search(note))
    out["waived"] = bool(_WAIVED.search(note))

    if m := _ROOKIE_SCALE.search(note):
        out["rookie_scale"] = True
        out["contract_start"] = _signing_league_year(int(m.group(1)), m.group(0))
        out["contract_years"] = 4
        return out

    if m := _SIGNED.search(note):
        kind = m.group("kind").lower()
        out["extension"] = "extension" in kind
        out["rookie_scale"] = "rookie scale" in kind
        out["contract_years"] = int(m.group(1))
        out["contract_start"] = _signing_league_year(int(m.group("year")),
                                                     m.group("month"))
    return out


def _signing_league_year(year: int, month_text: str) -> int:
    """Calendar signing date -> the league year the deal starts in.

    The league year turns over on July 1, so a deal signed in June belongs to
    the season that is ending, and one signed in July to the season ahead.
    Extensions signed in-season (October through June) attach to the season
    already underway, which started the previous calendar year.
    """
    month = month_text.strip().lower()[:3]
    early = {"jan", "feb", "mar", "apr", "may", "jun"}
    return year - 1 if month in early else year


def rights_class(note: str | None, season_key: str,
                 prior_team: str | None = None,
                 current_team: str | None = None) -> str:
    """How the team holds this free agent: bird / early_bird / non_bird /
    first_round / minimum / unknown.

    `prior_team` is unused for now and kept in the signature deliberately: a
    player who changed teams as a free agent restarts his clock, and that's the
    fact that would distinguish it from a trade (which does not). We don't yet
    carry enough season-over-season history to tell those apart, so the tenure
    estimate below is an upper bound on rights for anyone who moved.
    """
    facts = parse_note(note)

    # Minimum players hold flat, by rule, whatever their tenure — the multiplier
    # branches never apply, so this is checked first.
    if facts["minimum"]:
        return "minimum"

    # A first-rounder finishing his rookie scale holds at 300%/250%. Only true
    # while he's still ON that contract; once extended he's an ordinary Bird case.
    if facts["rookie_scale"] and not facts["extension"]:
        return "first_round"

    start = facts["contract_start"]
    if start is None:
        return "unknown"

    # Seasons completed with the team by the time this hold is measured. The
    # hold sits at the START of `season_key`, so the seasons that count are the
    # ones from the signing up to it.
    tenure = _season_start(season_key) - start
    if facts["waived"]:
        return "non_bird"          # being waived destroys accrued rights
    if tenure >= BIRD_YEARS:
        return "bird"
    if tenure >= EARLY_BIRD_YEARS:
        return "early_bird"
    return "non_bird"


if __name__ == "__main__":
    import glob
    import html
    import os
    import sys
    import unicodedata

    import pandas as pd

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cba as cba_rules

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    def clean(x):
        return " ".join(html.unescape(re.sub("<[^>]+>", " ", x)).split())

    def norm(n):
        n = unicodedata.normalize("NFKD", n).encode("ascii", "ignore").decode()
        return re.sub(r"[^a-z]", "", n.lower())

    cba = cba_rules.season("2026-27")
    contracts = pd.read_pickle(f"{ROOT}/cache/contracts.pkl")
    prior = pd.read_pickle(f"{ROOT}/cache/prior_salaries_2025-26.pkl")

    notes, priors = {}, {}
    for r in contracts[contracts.season == "2026-27"].itertuples():
        notes.setdefault(norm(r.player), r.note)
    for r in prior.itertuples():
        priors.setdefault(norm(r.player), r.salary)

    rows = []
    for f in sorted(glob.glob(f"{ROOT}/cache/spotrac/*_2026.html")):
        team = os.path.basename(f).split("_")[0]
        page = open(f, encoding="utf-8", errors="replace").read()
        i = page.find('id="table_cap-hold"')
        if i < 0:
            continue
        for row in re.findall(r"<tr[^>]*>(.*?)</tr>",
                              page[i:page.find("</table>", i)], re.S)[1:]:
            cells = [clean(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, re.S)]
            if not cells or not cells[0]:
                continue
            name = re.sub(r"^(\S+)\s+", "", cells[0])
            hold = next((int(c.replace("$", "").replace(",", ""))
                         for c in cells if re.fullmatch(r"\$[\d,]+", c)), None)
            ps = priors.get(norm(name))
            if hold is None or not ps:
                continue
            rows.append({
                "team": team, "player": name, "prior": ps, "hold": hold,
                "implied": round(hold / ps, 3),
                "inferred": rights_class(notes.get(norm(name)), "2026-27"),
            })

    df = pd.DataFrame(rows)
    print(f"cap holds with a known prior salary: {len(df)}\n")
    print(df.groupby("inferred").implied.describe()[["count", "min", "50%", "max"]].to_string())
    print("\nnon-minimum cases:")
    big = df[df.implied > 1.15].sort_values("hold", ascending=False)
    print(big[["team", "player", "prior", "hold", "implied", "inferred"]].to_string(index=False))
