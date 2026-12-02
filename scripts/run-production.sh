#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export ALINGO_ENV=production
export ALINGO_FRONTEND_DIST="$ROOT/frontend/dist"
export ALINGO_HOST="${ALINGO_HOST:-127.0.0.1}"
export ALINGO_PORT="${ALINGO_PORT:-8870}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

exec "$ROOT/.venv/bin/uvicorn" alingo.main:app \
  --host "$ALINGO_HOST" --port "$ALINGO_PORT" --workers 1
