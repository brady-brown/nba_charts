#!/usr/bin/env bash
# run_nightly.sh — what cron actually calls.
#
# Rebuilds the site from fresh nba_api data and pushes only if something changed.
# Cloudflare Pages (GitHub backend) deploys on push, so "no new games" must produce no
# commit — nightly.py guarantees that by stamping builds with the latest game
# date rather than wall-clock time, making a quiet night byte-identical.
#
# Cron (2AM CT, after west-coast games settle):
#   0 2 * * *  /Users/bradybrown/Documents/projects/nba_api/nba_charts/pipeline/run_nightly.sh >> /tmp/nba_nightly.log 2>&1

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SITE_DATA="nba_charts/site/data"
SITE_HEADERS="nba_charts/site/_headers"

cd "$REPO" || exit 1
echo "=== nightly $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="

# shellcheck disable=SC1091
source .venv/bin/activate 2>/dev/null || { echo "no venv"; exit 1; }

if ! python3 nba_charts/pipeline/nightly.py "$@"; then
  echo "build failed — leaving the previous night's JSON in place"
  exit 1
fi

# Only the generated site output is ever committed; caches stay local.
git add -- "$SITE_DATA" "$SITE_HEADERS" || exit 1
if git diff --cached --quiet -- "$SITE_DATA" "$SITE_HEADERS"; then
  echo "no data changes — nothing to deploy"
  exit 0
fi

STAMP=$(python3 -c "import json;print(json.load(open('$SITE_DATA/2025-26/team-stats.json'))['meta']['built_at'])" 2>/dev/null || date -u +%F)
git commit -m "Nightly data rebuild (games through ${STAMP})" || exit 1

# Remote may have moved (a manual push, another run). Rebase our commit on top;
# the data is regenerate-everything, so a rebase can't lose anything meaningful.
git pull --rebase --autostash origin main || { echo "pull failed"; exit 1; }
git push origin main || { echo "push failed"; exit 1; }
echo "pushed — Cloudflare Pages will deploy"
