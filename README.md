# NBA Charts

Free NBA analytics: team stats, player stats + RAPM, lineups, a live lineup
builder, and shot charts. Static site — no backend at runtime.

## How it works

Two stages, same shape as the site it's modelled on:

1. **Pipeline** (`pipeline/`) hits `nba_api`, computes everything, and writes
   compact JSON into `site/data/{season}/`.
2. **Site** (`site/`) is plain HTML/CSS/vanilla JS that `fetch()`es that JSON.

The build stamp is the **date of the most recent game**, not wall-clock time — so
a run with no new games rewrites byte-identical JSON, produces no git diff, and
triggers no deploy.

## Layout

```
site/                 static site (Cloudflare Pages serves this directory)
  data/{season}/      the committed JSON the pages read
  js/                 common.js (nav/scopes), player-card.js, zone-chart.js,
                      court.js, onoff-engine.js
pipeline/
  nightly.py          the orchestrator: ingest -> compute RAPM -> export
  ingest.py           the ONLY module that talks to nba_api
  build_site.py       reads caches, writes site/data/**
  build_common.py     season/scope config, slugify, NaN-safe write_json
  zones.py            THE shot-zone classifier (mirrored by site/js/zone-chart.js)
  net_ratings.py      ridge SOS model (playoffs only — see below)
  team_stats.py  player_stats.py  lineups.py  onoff.py  shots.py
  verify_onoff.py     validates our PBP-derived on/off vs nba.com's official feed
nba_stints.py         THE stint engine: play-by-play -> who was on the floor
nba_rapm.py           RAPM + on/off + the garbage-time filter
nba_lineup.py         stint restacker
```

## Deciding notes

- **One stint engine.** `nba_stints` feeds RAPM, on/off, Lineups and the Lineup
  Builder, so a 1-man lineup equals that player's on/off *by construction*.
  Filters must match too (garbage time / min stint poss), not just the engine.
- **No opponent adjustment in the regular season.** Every NBA team plays a
  near-identical schedule (measured SOS spread: ±0.8 per 100), so adjusting moves
  teams by noise. The playoffs *are* adjusted — see `ADJUST_SCOPES`.
- **Zone geometry lives in one place** (`pipeline/zones.py`), mirrored in
  `site/js/zone-chart.js`. If you change an arc, re-check both — and re-check the
  label positions, which must classify into their own zone.

## Running it

```bash
pip install -r requirements.txt

python pipeline/nightly.py                    # full nightly (ingest + RAPM + export)
python pipeline/nightly.py --skip-ingest      # rebuild JSON from cache (fast)
python pipeline/nightly.py --skip-rapm        # everything but the RAPM refit
python pipeline/build_site.py --season 2025-26

python -m http.server 8000 --directory site   # preview
```

Caches (`cache/`, `stint_cache/`) are gitignored and rebuildable. The per-game
play-by-play cache is ~1.7GB, which is why the nightly runs where that cache
lives rather than on a cold CI runner.
