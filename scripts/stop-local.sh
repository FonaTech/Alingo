#!/usr/bin/env bash
set -euo pipefail

for session in alingo-api alingo-audio; do
  if tmux has-session -t "$session" 2>/dev/null; then
    tmux kill-session -t "$session"
    echo "Stopped $session"
  fi
done
