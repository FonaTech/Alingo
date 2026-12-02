#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
API_PORT="${ALINGO_PORT:-8870}"
API_SESSION="alingo-api"
AUDIO_SESSION="alingo-audio"
API_URL="http://127.0.0.1:$API_PORT"
AUDIO_URL="${ALINGO_AUDIO_WORKER_URL:-http://127.0.0.1:8771}"

if ! command -v tmux >/dev/null 2>&1; then
  echo "tmux is required (install with: brew install tmux)" >&2
  exit 1
fi
if [[ ! -x "$ROOT/.venv/bin/python" || ! -f "$ROOT/frontend/dist/index.html" ]]; then
  echo "Installation is incomplete. Run bash scripts/bootstrap-macos.sh first." >&2
  exit 1
fi
if lsof -nP -iTCP:"$API_PORT" -sTCP:LISTEN >/dev/null 2>&1 && \
  ! tmux has-session -t "$API_SESSION" 2>/dev/null; then
  echo "Port $API_PORT is already occupied by a non-Alingo process." >&2
  exit 1
fi

source "$ROOT/scripts/ollama-local.sh"
ensure_ollama

start_session() {
  local name="$1"
  local command="$2"
  if tmux has-session -t "$name" 2>/dev/null; then
    return
  fi
  tmux new-session -d -s "$name" "cd $(printf '%q' "$ROOT") && exec $command"
}

start_session "$AUDIO_SESSION" "$(printf '%q' "$ROOT/scripts/run-audio-worker.sh")"
start_session "$API_SESSION" "env ALINGO_PORT=$(printf '%q' "$API_PORT") $(printf '%q' "$ROOT/scripts/run-production.sh")"

wait_for_url() {
  local label="$1"
  local url="$2"
  for _attempt in $(seq 1 120); do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      echo "$label is online: $url"
      return
    fi
    sleep 0.25
  done
  echo "$label did not become healthy. Recent logs:" >&2
  tmux capture-pane -p -t "$3" -S -80 >&2 || true
  exit 1
}

wait_for_url "Audio worker" "${AUDIO_URL%/}/health" "$AUDIO_SESSION"
wait_for_url "Alingo API" "$API_URL/api/v1/setup/status" "$API_SESSION"

echo "Alingo is ready: $API_URL"
echo "Status: $ROOT/scripts/local-status.sh"
