#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TARGET="$HOME/Library/LaunchAgents/dev.alingo.api.plist"

sed "s|__ROOT__|$ROOT|g" "$ROOT/deploy/dev.alingo.api.plist.template" > "$TARGET"
launchctl bootout "gui/$(id -u)/dev.alingo.api" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$TARGET"
launchctl enable "gui/$(id -u)/dev.alingo.api"

echo "Alingo API installed as a LaunchAgent."
