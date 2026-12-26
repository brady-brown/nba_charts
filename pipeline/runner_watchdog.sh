#!/bin/bash
# Keeps a self-hosted GitHub Actions runner alive on the MacBook.
#
# Why: when the Mac sleeps long enough for the runner's OAuth token to lapse,
# GitHub drops the runner's registration. On wake the listener logs "The runner
# registration has been deleted from the server, please re-configure", exits
# with "no retry needed", and launchd leaves it dead (Dec 1 and Dec 9 2026 —
# a week of nightlies queued then cancelled each time). GitHub still lists the
# runner as "offline", so it looks merely disconnected; restarting can't fix it.
#
# This script, run every 10 minutes and on wake by a LaunchAgent:
#   - does nothing if the listener is running;
#   - if the listener's last words say the registration was deleted, fetches a
#     fresh registration token with `gh` and re-registers (same name/labels, so
#     the workflow's runs-on still matches);
#   - otherwise just restarts the service.
#
# usage: runner_watchdog.sh <runner_dir> <owner/repo> <runner_name> <labels> <gh_user>
# Installed by install_runner_watchdog.sh — launchd can't read ~/Documents, so
# the LaunchAgent runs a copy in ~/Library/Application Support.
set -u
DIR=$1 REPO=$2 NAME=$3 LABELS=$4 GH_USER=$5
export PATH=/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin
log() { echo "[$(date '+%F %T')] [$NAME] $*"; }

pgrep -f "$DIR/bin/Runner.Listener" >/dev/null && exit 0

OUT="$HOME/Library/Logs/actions.runner.${REPO/\//-}.$NAME/stdout.log"
cd "$DIR" || { log "no runner dir $DIR"; exit 1; }

if [ -f "$OUT" ] && tail -n 20 "$OUT" | grep -q "registration has been deleted"; then
  log "registration deleted by GitHub — re-registering"
  TOKEN=$(gh auth token --user "$GH_USER") || { log "gh has no token for $GH_USER"; exit 1; }
  API=repos/$REPO/actions/runners
  RM=$(GH_TOKEN=$TOKEN gh api -X POST "$API/remove-token" --jq .token) || { log "remove-token failed"; exit 1; }
  REG=$(GH_TOKEN=$TOKEN gh api -X POST "$API/registration-token" --jq .token) || { log "registration-token failed"; exit 1; }
  ./svc.sh stop >/dev/null 2>&1
  ./svc.sh uninstall >/dev/null 2>&1
  ./config.sh remove --token "$RM" >/dev/null 2>&1   # clears local .runner even if the server side is gone
  ./config.sh --unattended --url "https://github.com/$REPO" --token "$REG" \
    --name "$NAME" --labels "$LABELS" --work _work --replace || { log "config.sh failed"; exit 1; }
  ./svc.sh install >/dev/null && ./svc.sh start >/dev/null && log "re-registered"
else
  # After "Runner session is invalid" (a lapsed session, not a deleted
  # registration) the listener exits and launchd keeps the job loaded but
  # stopped. svc.sh start is `launchctl load`, which fails on a loaded job with
  # "Load failed: 5: Input/output error" (Dec 24-26 2026), so kick it instead.
  log "listener not running — restarting service"
  SVC="gui/$(id -u)/actions.runner.${REPO/\//-}.$NAME"
  if launchctl print "$SVC" >/dev/null 2>&1; then
    launchctl kickstart -k "$SVC" || log "kickstart failed"
  else
    ./svc.sh start >/dev/null 2>&1 || log "svc.sh start failed"
  fi
fi
sleep 15
pgrep -f "$DIR/bin/Runner.Listener" >/dev/null && log "listener running" || log "listener still down"
