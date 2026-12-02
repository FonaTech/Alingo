#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

export ALINGO_DATA_DIR="${ALINGO_DATA_DIR:-$ROOT/data}"
models="$ALINGO_DATA_DIR/models/huggingface"
if [[ -f "$models/mlx-community--Qwen3-ASR-0.6B-8bit/.alingo-complete" ]]; then
  export ALINGO_ASR_REFINER_MODEL="${ALINGO_ASR_REFINER_MODEL:-$models/mlx-community--Qwen3-ASR-0.6B-8bit}"
fi
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HOME="${HF_HOME:-$ALINGO_DATA_DIR/models/huggingface-cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
python="$ROOT/.venv/bin/python"
if [[ -x "$ROOT/.audio-venv/bin/python" ]]; then
  python="$ROOT/.audio-venv/bin/python"
fi
"$python" "$ROOT/scripts/register-model-cache.py" \
  --data-dir "$ALINGO_DATA_DIR"
exec "$python" -m alingo.audio_worker
