#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_PORT="${ALINGO_PORT:-8870}"
AUDIO_URL="${ALINGO_AUDIO_WORKER_URL:-http://127.0.0.1:8771}"

echo "Alingo local deployment"
echo "======================="
for session in alingo-api alingo-audio; do
  if tmux has-session -t "$session" 2>/dev/null; then
    echo "$session: running"
  else
    echo "$session: stopped"
  fi
done

echo
echo "API (127.0.0.1:$API_PORT):"
curl -fsS --max-time 2 "http://127.0.0.1:$API_PORT/api/v1/setup/status" 2>/dev/null || echo "offline"

echo
echo "Audio worker ($AUDIO_URL):"
curl -fsS --max-time 2 "${AUDIO_URL%/}/health" 2>/dev/null || echo "offline"

echo
"$ROOT/scripts/model-status.sh"
