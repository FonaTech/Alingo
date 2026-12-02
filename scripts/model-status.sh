#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA_DIR="${ALINGO_DATA_DIR:-$ROOT/data}"
MODEL_ROOT="$DATA_DIR/models/huggingface"
LOG_FILE="$DATA_DIR/model-download.log"
PID_FILE="$DATA_DIR/model-download.pid"
TAIL_LINES="${ALINGO_STATUS_LOG_LINES:-20}"

if [[ ! "$TAIL_LINES" =~ ^[0-9]+$ ]]; then
  printf 'ALINGO_STATUS_LOG_LINES must be a non-negative integer.\n' >&2
  exit 2
fi

follow=false
if [[ "${1:-}" == "--follow" ]]; then
  follow=true
elif [[ "$#" -ne 0 ]]; then
  printf 'Usage: %s [--follow]\n' "$0" >&2
  exit 2
fi

printf 'Alingo model download\n'
printf '=====================\n'
if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    process="$(ps -p "$pid" -o etime= -o command= 2>/dev/null || true)"
    printf 'Worker: running (PID %s, %s)\n' "$pid" "${process# }"
  else
    printf 'Worker: stopped (stale PID file: %s)\n' "${pid:-invalid}"
  fi
else
  printf 'Worker: not running\n'
fi

show_model() {
  local label="$1"
  local directory="$2"
  local marker_required="$3"
  shift 3

  local size='0 B'
  if [[ -d "$directory" ]]; then
    size="$(du -sh "$directory" 2>/dev/null | awk '{print $1}')"
  fi

  local required_count="$#"
  local present_count=0
  local missing=''
  local relative
  for relative in "$@"; do
    if [[ -s "$directory/$relative" ]]; then
      present_count=$((present_count + 1))
    else
      if [[ -n "$missing" ]]; then
        missing="$missing, "
      fi
      missing="${missing}${relative}"
    fi
  done

  local state='pending'
  if [[ "$marker_required" == false && "$present_count" -eq "$required_count" ]]; then
    state='complete'
  elif [[ -f "$directory/.alingo-complete" && "$present_count" -eq "$required_count" ]]; then
    state='complete'
  elif [[ -d "$directory" ]]; then
    state='partial'
  fi

  printf '\n%-42s %s\n' "$label" "$state"
  local marker_state='not required'
  if [[ "$marker_required" == true ]]; then
    marker_state="$([[ -f "$directory/.alingo-complete" ]] && printf yes || printf no)"
  fi
  printf '  Size: %s | Required files: %s/%s | Marker: %s\n' \
    "$size" "$present_count" "$required_count" "$marker_state"
  if [[ -n "$missing" ]]; then
    printf '  Missing: %s\n' "$missing"
  fi
}

show_model \
  'Whisper small Q5 (streaming ASR)' \
  "$DATA_DIR/models/whisper" \
  false \
  'ggml-small-q5_1.bin'

show_model \
  'Chatterbox 4-bit (core TTS)' \
  "$MODEL_ROOT/mlx-community--chatterbox-4bit" \
  true \
  'config.json' 'model.safetensors' 'conds.safetensors' 'tokenizer.json'

show_model \
  'S3 Tokenizer V2 (Chatterbox codec)' \
  "$MODEL_ROOT/mlx-community--S3TokenizerV2" \
  true \
  'config.json' 'model.safetensors'

show_model \
  'OmniVoice 4-bit (broad TTS)' \
  "$MODEL_ROOT/mlx-community--OmniVoice-4bit" \
  true \
  'config.json' 'model.safetensors' 'tokenizer.json' \
  'audio_tokenizer/config.json' 'audio_tokenizer/model.safetensors'

show_model \
  'Qwen3 ASR 0.6B 8-bit (refiner)' \
  "$MODEL_ROOT/mlx-community--Qwen3-ASR-0.6B-8bit" \
  true \
  'config.json' 'model.safetensors' 'tokenizer_config.json' 'vocab.json' 'merges.txt'

show_model \
  'Multilingual E5 small (embeddings)' \
  "$MODEL_ROOT/intfloat--multilingual-e5-small" \
  true \
  'config.json' 'model.safetensors' 'modules.json' 'sentencepiece.bpe.model' 'tokenizer.json'

show_model \
  'ECAPA VoxCeleb (speaker identity)' \
  "$MODEL_ROOT/speechbrain--spkrec-ecapa-voxceleb" \
  true \
  'hyperparams.yaml' 'embedding_model.ckpt' 'classifier.ckpt' \
  'mean_var_norm_emb.ckpt' 'label_encoder.txt'

printf '\nRecent log: %s\n' "$LOG_FILE"
printf '%s\n' '--------------------'
if [[ -f "$LOG_FILE" ]]; then
  tail -n "$TAIL_LINES" "$LOG_FILE"
else
  printf '(no log yet)\n'
fi

if $follow; then
  printf '\nFollowing log; press Ctrl-C to stop viewing. The downloader will continue.\n'
  touch "$LOG_FILE"
  exec tail -f "$LOG_FILE"
fi
