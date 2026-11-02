"""Parse a flattened Wikipedia awards table (an RTFD paste) into tidy rows.

The paste is one line per table cell, read left-to-right across each row.
Player cells keep a leading space (the flag/HOF glyph that Wikipedia puts
before the name collapses to whitespace); franchise cells do not -- that is
what tells the two apart, and it survives mid-season trades, where one player
carries two franchise lines (Dominique Wilkins, 1993-94).

The source table's columns are First/Second/Third team and its rows are
positions, so the Nth player inside a season block belongs to team N % 3 + 1.
That rule is verified against 2023-24 and 2024-25, which are positionless and
so exercise it with no position headers to lean on.

Season headers live in a merged cell that the paste sometimes drops (2023-24),
so seasons are assigned by chunking players in file order -- every award has a
fixed roster size per year -- and headers are then checked against the chunks.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

POS_HEADERS = {"Forward", "Center", "Guard", "Forwards", "Guards", "Centers"}
SEASON_RE = re.compile(r"^(\d{4})[–-](\d{2})$")
COUNT_RE = re.compile(r"\s*\((\d+)\)\s*$")
MARK_RE = re.compile(r"[*^†‡~]|\[[a-z0-9]+\]", re.I)


def rtfd_to_text(path: Path) -> list[str]:
    """RTFD/RTF -> plain text via macOS textutil (keeps the leading spaces)."""
    return subprocess.run(
        ["textutil", "-convert", "txt", "-stdout", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()


def clean_name(raw: str) -> tuple[str, int | None]:
    m = COUNT_RE.search(raw)
    return MARK_RE.sub("", COUNT_RE.sub("", raw)).strip(), int(m.group(1)) if m else None


def next_season(season: str) -> str:
    y = int(season[:4]) + 1
    return f"{y}-{(y + 1) % 100:02d}"


def parse(path: Path, per_season: int = 15, n_teams: int = 3) -> list[dict]:
    header: str | None = None
    entries: list[dict] = []          # one per player cell, in file order

    for raw in rtfd_to_text(path):
        line = raw.strip()
        if not line:
            continue
        if m := SEASON_RE.match(line):
            header = f"{m.group(1)}-{m.group(2)}"
            continue
        if line in POS_HEADERS:
            continue
        if raw.startswith(" "):       # player cell
            name, count = clean_name(line)
            entries.append({"header": header, "player": name,
                            "selection_no": count or 1, "franchises": []})
            header = None             # a header applies to the first player only
        elif entries:                 # franchise cell (or the second of a trade)
            entries[-1]["franchises"].append(line)

    if len(entries) % per_season:
        raise ValueError(f"{len(entries)} players is not a multiple of {per_season}")

    rows: list[dict] = []
    season: str | None = None
    for start in range(0, len(entries), per_season):
        chunk = entries[start:start + per_season]
        stated = chunk[0]["header"]
        season = stated or (next_season(season) if season else None)
        if season is None:
            raise ValueError("first season block has no header to anchor on")
        strays = [e["header"] for e in chunk[1:] if e["header"]]
        if strays:
            raise ValueError(f"season header {strays} inside the {season} block")
        for i, e in enumerate(chunk):
            rows.append({
                "season": season,
                "player": e["player"],
                "franchise": " / ".join(e["franchises"]),
                "team_num": i % n_teams + 1,
                "selection_no": e["selection_no"],
            })
    return rows


if __name__ == "__main__":
    import sys
    from collections import Counter
    rows = parse(Path(sys.argv[1]))
    c = Counter(r["season"] for r in rows)
    print(f"{len(rows)} rows, {len(c)} seasons: {min(c)} .. {max(c)}")
    bad = {s: n for s, n in c.items() if n != 15}
    print("bad season sizes:", bad or "none")
    for r in rows[:6] + rows[-6:]:
        print(r)
