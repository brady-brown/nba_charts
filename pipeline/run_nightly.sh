#!/usr/bin/env bash
# run_nightly.sh — what the LaunchAgent calls (see com.bradybrown.nba-nightly.plist).
#
# Runs from this Mac because stats.nba.com doesn't answer GitHub-hosted runners.
# It lives in its own clone at ~/nba-nightly/nba_charts, because macOS won't let a
# LaunchAgent read ~/Documents, and that clone only ever builds committed code.
# Rebuilds the live season from fresh nba_api data and pushes only if something
# changed. Cloudflare deploys on push, so "no new games" must produce no commit —
# nightly.py guarantees that by stamping builds with the latest game date rather
# than wall-clock time, making a quiet night byte-identical.
#
#   pipeline/run_nightly.sh              # live season
#   pipeline/run_nightly.sh 2025-26      # a named one

set -uo pipefail

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="$REPO/../.venv/bin/python"
LOG="$HOME/Library/Logs/nba-nightly.log"
LOCK="/tmp/nba-nightly.lock"

# NBA seasons start in October; Oct 2026 and Jan 2027 are both "2026-27".
year=$(date +%Y); month=$((10#$(date +%m)))
[ "$month" -ge 10 ] && start=$year || start=$((year - 1))
SEASON="${1:-$start-$(printf %02d $(((start + 1) % 100)))}"

if [ -f "$LOG" ] && [ "$(wc -l < "$LOG")" -gt 4000 ]; then
  tail -n 2000 "$LOG" > "$LOG.tmp" && mv "$LOG.tmp" "$LOG"
fi
exec >> "$LOG" 2>&1

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() {
  say "FAILED: $1"
  osascript -e "display notification \"$1\" with title \"NBA nightly failed\"" 2>/dev/null || true
  exit 1
}

# Keep an overlapping run out rather than queueing it; it would race on the push.
if ! mkdir "$LOCK" 2>/dev/null; then
  say "another run holds $LOCK — skipping"
  exit 0
fi
trap 'rmdir "$LOCK"' EXIT

# The active gh login can't see this private repo, so git talks to GitHub as its owner.
as_owner() {
  git -c credential.helper= -c credential.https://github.com.helper= \
      -c 'credential.helper=!f() { echo username=brady-brown; echo "password=$(gh auth token -u brady-brown)"; }; f' "$@"
}

say "=== nightly start ($SEASON) ==="
cd "$REPO" || fail "no repo at $REPO"
[ -x "$PYTHON" ] || fail "no venv at $PYTHON"
as_owner pull -q --rebase --autostash origin main || fail "pull failed"

"$PYTHON" -u pipeline/nightly.py --season "$SEASON" || fail "build failed, see $LOG"

# Only the generated site output is ever committed; caches stay local.
SITE_OUTPUT=("site/data/$SEASON" site/data/seasons.json site/_headers)
git add -- "${SITE_OUTPUT[@]}" || fail "git add failed"
if git diff --cached --quiet -- "${SITE_OUTPUT[@]}"; then
  say "no data changes — nothing to deploy"
else
  STAMP=$("$PYTHON" -c "import json;print(json.load(open('site/data/$SEASON/team-stats.json'))['meta']['built_at'])" 2>/dev/null || date -u +%F)
  git commit -q -m "Nightly data rebuild (games through ${STAMP})" -- "${SITE_OUTPUT[@]}" || fail "commit failed"
fi

# A commit from a night whose push failed also goes out here.
as_owner fetch -q origin main 2>/dev/null || true
if [ -z "$(git log --oneline origin/main..HEAD 2>/dev/null)" ]; then
  say "nothing to push"
  say "=== nightly done ==="
  exit 0
fi

# The data is regenerate-everything, so a rebase can't lose anything meaningful.
as_owner pull -q --rebase --autostash origin main || fail "pull failed"
as_owner push -q origin main || fail "push failed"
say "pushed — Cloudflare will deploy"
say "=== nightly done ==="
