# Used by the installer and the launcher to reuse or start the loopback Ollama.
ensure_ollama() {
  local url="${ALINGO_OLLAMA_URL:-http://127.0.0.1:11434}"
  url="${url%/}"
  if curl -fsS --max-time 2 "$url/api/tags" >/dev/null 2>&1; then
    return
  fi
  if [[ "$url" != "http://127.0.0.1:11434" ]]; then
    echo "Configured Ollama server is unavailable. Start it first." >&2
    return 1
  fi
  if ! command -v ollama >/dev/null; then
    echo "Ollama is required. Install it before starting Alingo." >&2
    return 1
  fi
  if ! tmux has-session -t alingo-ollama 2>/dev/null; then
    local executable
    executable="$(command -v ollama)"
    tmux new-session -d -s alingo-ollama \
      "$(printf 'exec env OLLAMA_HOST=127.0.0.1:11434 %q serve' "$executable")"
  fi
  local attempt
  for attempt in {1..30}; do
    if curl -fsS --max-time 2 "$url/api/tags" >/dev/null 2>&1; then
      return
    fi
    sleep 1
  done
  echo "Ollama did not start. Check tmux capture-pane -p -t alingo-ollama." >&2
  return 1
}
