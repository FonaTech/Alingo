#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

profile="${1:---full}"
if [[ $# -gt 1 || "$profile" != "--full" && "$profile" != "--core" ]]; then
  echo "Usage: bash scripts/bootstrap-macos.sh [--full|--core]" >&2
  exit 2
fi
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo "This installer supports macOS on Apple silicon. Use an arm64 Terminal." >&2
  exit 1
fi
if ! xcode-select -p >/dev/null 2>&1; then
  echo "Install Xcode Command Line Tools with: xcode-select --install" >&2
  exit 1
fi
for command in uv node pnpm cmake ffmpeg ollama tmux; do
  command -v "$command" >/dev/null || { echo "Required tool missing: $command (see README.md)" >&2; exit 1; }
done
if ! node -e 'process.exit(Number(process.versions.node.split(".")[0]) >= 24 ? 0 : 1)'; then
  echo "Use Node.js 24 or later." >&2
  exit 1
fi
# Allow Hugging Face downloads during setup even if an earlier runtime set offline modes.
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0

uv sync --locked --python 3.11
pnpm --dir frontend install --frozen-lockfile
pnpm --dir frontend build
bash "$ROOT/scripts/download-models.sh" "$profile"
source "$ROOT/scripts/ollama-local.sh"
ensure_ollama
model="${ALINGO_TURN_PLANNER_MODEL:-qwen3:4b-instruct-2507-q8_0}"
export OLLAMA_HOST="${ALINGO_OLLAMA_URL:-http://127.0.0.1:11434}"
if ! ollama show "$model" >/dev/null 2>&1; then
  ollama pull "$model"
fi

echo "Installation complete. Start Alingo with: bash scripts/start-local.sh"
