#!/bin/bash
# Installs (or refreshes) the LaunchAgent that runs runner_watchdog.sh every
# 10 minutes and at login/wake. Re-run after editing runner_watchdog.sh.
#   pipeline/install_runner_watchdog.sh
# Uninstall:
#   launchctl bootout gui/$UID ~/Library/LaunchAgents/com.bradybrown.nba-runner-watchdog.plist
set -eu
LABEL=com.bradybrown.nba-runner-watchdog
DEST="$HOME/Library/Application Support/nba-runner-watchdog"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/nba-runner-watchdog.log"

mkdir -p "$DEST"
cp "$(dirname "$0")/runner_watchdog.sh" "$DEST/runner_watchdog.sh"
chmod +x "$DEST/runner_watchdog.sh"

cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$DEST/runner_watchdog.sh</string>
    <string>$HOME/actions-runner-nba</string>
    <string>brady-brown/nba_charts</string>
    <string>Bradys-MacBook-Pro-nba</string>
    <string>nba</string>
    <string>brady-brown</string>
  </array>
  <key>StartInterval</key><integer>600</integer>
  <key>RunAtLoad</key><true/>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
EOF

launchctl bootout "gui/$UID" "$PLIST" 2>/dev/null || true
launchctl bootstrap "gui/$UID" "$PLIST"
echo "installed $LABEL — log: $LOG"
