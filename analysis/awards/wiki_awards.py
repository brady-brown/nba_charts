"""Scrape the NBA award-team tables off Wikipedia into tidy selection rows.

Three pages, one shape each, but the shape drifts across eras: the All-NBA page
alone splits into four tables (two teams pre-1955, a Positions column from
1956, a third team from 1988, positionless from 2023). So rather than pattern
match per era, every ``wikitable`` whose first header cell is "Season" is
expanded into a full rowspan/colspan grid and the header pair is read to learn
which column pairs are (Players, Teams) for which team number.

Output rows: season ("1996-97"), player, franchise, team_num (1/2/3),
selection_no (the "(N)" career-selection counter Wikipedia appends).
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from bs4 import BeautifulSoup

PAGES = {
    "all_nba": "https://en.wikipedia.org/wiki/All-NBA_Team",
    "all_defense": "https://en.wikipedia.org/wiki/NBA_All-Defensive_Team",
    "all_rookie": "https://en.wikipedia.org/wiki/NBA_All-Rookie_Team",
}
SEASON_RE = re.compile(r"^(\d{4})[–-](\d{2,4})$")
COUNT_RE = re.compile(r"\s*\((\d+)\)\s*$")
TIE_RE = re.compile(r"\s*\(tie\)\s*$", re.I)
MARK_RE = re.compile(r"[*^†‡~§]|\[\s*[a-z0-9]+\s*\]", re.I)
TEAM_ORD = {"first": 1, "second": 2, "third": 3}
SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}


def grid(table) -> list[list[str]]:
    """Expand a table to a dense grid, honouring rowspan and colspan."""
    out: list[list[str]] = []
    for r, tr in enumerate(table.select("tr")):
        while len(out) <= r:
            out.append([])
        col = 0
        for cell in tr.find_all(["th", "td"], recursive=False):
            while col < len(out[r]) and out[r][col] is not None:
                col += 1
            text = cell.get_text(" ", strip=True)
            rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
            for dr in range(rs):
                while len(out) <= r + dr:
                    out.append([])
                row = out[r + dr]
                for dc in range(cs):
                    while len(row) <= col + dc:
                        row.append(None)
                    row[col + dc] = text
            col += cs
    return out


def _column_map(g: list[list[str]]) -> dict[int, int]:
    """{grid column of a Players cell -> team number}, from the header pair."""
    top, sub = g[0], g[1]
    out: dict[int, int] = {}
    for c, label in enumerate(sub):
        if label != "Players":
            continue
        word = (top[c] or "").split()[0].lower()
        if word in TEAM_ORD:
            out[c] = TEAM_ORD[word]
    return out


def clean_name(raw: str) -> tuple[str, int]:
    """Strip the "(tie)" flag, the career-selection counter, HOF/active marks
    and footnote refs -- in that order, since they nest right to left."""
    raw = TIE_RE.sub("", raw)
    m = COUNT_RE.search(raw)
    name = MARK_RE.sub("", COUNT_RE.sub("", raw))
    return re.sub(r"\s+", " ", name).strip(), int(m.group(1)) if m else 1


def season_label(text: str) -> str | None:
    m = SEASON_RE.match(text.strip())
    if not m:
        return None
    return f"{m.group(1)}-{m.group(2)[-2:]}"


def parse_page(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "lxml")
    rows: list[dict] = []
    for table in soup.select("table.wikitable"):
        g = grid(table)
        if len(g) < 3 or not g[0] or (g[0][0] or "") != "Season":
            continue
        cols = _column_map(g)
        if not cols:
            continue
        for line in g[2:]:
            season = season_label(line[0] or "")
            if not season:
                continue
            for c, team_num in cols.items():
                if c >= len(line) or not line[c]:
                    continue
                cell = line[c]
                if cell.lower().startswith("no second team"):
                    continue
                name, count = clean_name(cell)
                if not name:
                    continue
                franchise = line[c + 1] if c + 1 < len(line) else ""
                rows.append({"season": season, "player": name,
                             "franchise": franchise or "",
                             "team_num": team_num, "selection_no": count})
    # A season can appear in two tables (era splits overlap on nothing, but be
    # safe): drop exact duplicates while keeping order.
    seen, uniq = set(), []
    for r in rows:
        key = (r["season"], r["player"], r["team_num"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    return uniq


def norm(name: str) -> str:
    """Fold a name for joining: accents, punctuation, suffixes, case.

    Initials are glued back together, because Wikipedia spaces them ("P. J.
    Brown") while the NBA feed does not ("P.J. Brown").
    """
    s = unicodedata.normalize("NFKD", name)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().replace("'", "").replace("’", "").replace(".", " ")
    s = re.sub(r"[^a-z ]", " ", s)
    parts = [p for p in s.split() if p not in SUFFIXES]

    out: list[str] = []
    initials = ""
    for part in parts:
        if len(part) == 1:
            initials += part
            continue
        if initials:
            out.append(initials)
            initials = ""
        out.append(part)
    if initials:
        out.append(initials)
    return " ".join(out)


if __name__ == "__main__":
    import json
    import sys
    from collections import Counter
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
    for award, url in PAGES.items():
        f = cache / f"{award}.html"
        rows = parse_page(f.read_text(encoding="utf-8"))
        c = Counter(r["season"] for r in rows)
        mod = {s: n for s, n in c.items() if s >= "1996-97"}
        print(f"{award}: {len(rows)} rows, {len(c)} seasons "
              f"({min(c)}..{max(c)}); modern sizes {sorted(set(mod.values()))}")
        odd = {s: n for s, n in mod.items() if n not in (10, 15)}
        print("   off-size modern seasons:", odd or "none")
        (cache / f"{award}.json").write_text(json.dumps(rows, indent=1))
