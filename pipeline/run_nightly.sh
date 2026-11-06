#!/usr/bin/env bash
# run_nightly.sh — what .github/workflows/nightly-build.yml calls on the MacBook's
# self-hosted runner. Also runnable by hand, and by the old LaunchAgent
# (com.bradybrown.nba-nightly.plist), which is kept as a disabled fallback.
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
# Under Actions the output also has to reach the run log, not just the file.
if [ -n "${GITHUB_ACTIONS:-}" ]; then
  exec > >(tee -a "$LOG") 2>&1
else
  exec >> "$LOG" 2>&1
fi

say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }
fail() {
  say "FAILED: $1"
  osascript -e "display notification \"$1\" with title \"NBA nightly failed\"" 2>/dev/null || true
  exit 1
}

# Keep an overlapping run out rather than queueing it; it would race on the push.
# The lock records its owner's pid, so a run that was killed outright (a
# cancelled job, a dead battery) can't leave a lock that blocks every night after.
if ! mkdir "$LOCK" 2>/dev/null; then
  holder=$(cat "$LOCK/pid" 2>/dev/null)
  if [ -n "$holder" ] && kill -0 "$holder" 2>/dev/null; then
    say "run $holder holds $LOCK — skipping"
    exit 0
  fi
  say "clearing stale lock left by pid ${holder:-unknown}"
  rm -rf "$LOCK"
  mkdir "$LOCK" || fail "cannot take $LOCK"
fi
echo $$ > "$LOCK/pid"
trap 'rm -rf "$LOCK"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Under Actions, push with the job's GITHUB_TOKEN (the workflow passes it in as
# NIGHTLY_GIT_TOKEN). By hand, the active gh login can't see this private repo,
# so git talks to GitHub as its owner.
if [ -n "${NIGHTLY_GIT_TOKEN:-}" ]; then
  GIT_CRED='credential.helper=!f() { echo username=x-access-token; echo "password=$NIGHTLY_GIT_TOKEN"; }; f'
else
  GIT_CRED='credential.helper=!f() { echo username=brady-brown; echo "password=$(gh auth token -u brady-brown)"; }; f'
fi
as_owner() {
  git -c credential.helper= -c credential.https://github.com.helper= -c "$GIT_CRED" "$@"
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
