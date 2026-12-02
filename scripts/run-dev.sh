#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export ALINGO_ENV=development
export ALINGO_FRONTEND_DIST="$ROOT/frontend/dist"
export ALINGO_PORT="${ALINGO_PORT:-8870}"

"$ROOT/.venv/bin/uvicorn" alingo.main:app \
  --host 127.0.0.1 --port "$ALINGO_PORT" --reload &
API_PID=$!
trap 'kill "$API_PID" 2>/dev/null || true' EXIT

cd "$ROOT/frontend"
COREPACK_ENABLE_DOWNLOAD_PROMPT=0 corepack pnpm dev
