#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCRIPT_PATH="$ROOT/scripts/start-model-download.sh"
DATA_DIR="${ALINGO_DATA_DIR:-$ROOT/data}"
MODEL_ROOT="$DATA_DIR/models/huggingface"
LOG_FILE="$DATA_DIR/model-download.log"
PID_FILE="$DATA_DIR/model-download.pid"
HF_BIN="${ALINGO_HF_BIN:-$ROOT/.audio-venv/bin/hf}"
HF_WORKERS="${ALINGO_HF_WORKERS:-1}"

timestamp() {
  date -u '+%Y-%m-%dT%H:%M:%SZ'
}

log() {
  printf '[%s] %s\n' "$(timestamp)" "$*"
}

proxy_value() {
  local output="$1"
  local key="$2"
  printf '%s\n' "$output" | awk -v key="$key" '$1 == key && $2 == ":" { print $3; exit }'
}

detect_system_proxy() {
  command -v scutil >/dev/null 2>&1 || return 1

  local output enabled host port
  output="$(scutil --proxy 2>/dev/null)" || return 1
  enabled="$(proxy_value "$output" HTTPSEnable)"
  host="$(proxy_value "$output" HTTPSProxy)"
  port="$(proxy_value "$output" HTTPSPort)"

  if [[ "$enabled" != "1" || -z "$host" || -z "$port" ]]; then
    enabled="$(proxy_value "$output" HTTPEnable)"
    host="$(proxy_value "$output" HTTPProxy)"
    port="$(proxy_value "$output" HTTPPort)"
  fi

  [[ "$enabled" == "1" && -n "$host" && -n "$port" ]] || return 1
  printf 'http://%s:%s\n' "$host" "$port"
}

configure_network() {
  local proxy="${ALINGO_PROXY:-}"
  if [[ -z "$proxy" ]]; then
    proxy="$(detect_system_proxy || true)"
  fi
  if [[ -z "$proxy" ]]; then
    proxy="${HTTPS_PROXY:-${https_proxy:-${HTTP_PROXY:-${http_proxy:-}}}}"
  fi

  # A SOCKS proxy makes huggingface_hub require the optional socksio package.
  unset ALL_PROXY all_proxy
  if [[ -n "$proxy" ]]; then
    export HTTP_PROXY="$proxy"
    export HTTPS_PROXY="$proxy"
    export http_proxy="$proxy"
    export https_proxy="$proxy"
    log "Using the configured HTTPS proxy"
  else
    log "No proxy detected; using the direct network connection"
  fi

  export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
  export HF_HUB_OFFLINE=0
  export HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-300}"
  export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-60}"
  export HF_HUB_DISABLE_PROGRESS_BARS="${HF_HUB_DISABLE_PROGRESS_BARS:-1}"
}

model_files_ready() {
  local repo_id="$1"
  local destination="$2"
  shift 2

  local relative
  for relative in "$@"; do
    if [[ ! -s "$destination/$relative" ]]; then
      log "$repo_id is missing required file: $relative"
      return 1
    fi
  done
}

download_model() {
  local repo_id="$1"
  local destination="$2"
  local required_csv="$3"
  local revision="$4"
  shift 4

  local marker="$destination/.alingo-complete"
  local required_files=()
  local relative
  while IFS= read -r relative; do
    [[ -n "$relative" ]] && required_files+=("$relative")
  done <<EOF
$(printf '%s' "$required_csv" | tr ',' '\n')
EOF

  if [[ -f "$marker" ]] && grep -Fxq "revision=$revision" "$marker" && \
    model_files_ready "$repo_id" "$destination" "${required_files[@]}"; then
    log "Already complete: $repo_id"
    return
  fi

  mkdir -p "$destination"
  rm -f "$marker"

  local args=(download "$repo_id" --revision "$revision" --local-dir "$destination" --max-workers "$HF_WORKERS")
  local pattern
  for pattern in "$@"; do
    args+=(--include "$pattern")
  done
  args+=(--exclude 'models--*')

  log "Downloading $repo_id -> $destination"
  "$HF_BIN" "${args[@]}"
  model_files_ready "$repo_id" "$destination" "${required_files[@]}"
  {
    printf 'repository=%s\n' "$repo_id"
    printf 'revision=%s\n' "$revision"
    printf 'completed_at=%s\n' "$(timestamp)"
  } > "$marker.tmp"
  mv -f "$marker.tmp" "$marker"
  log "Completed $repo_id"
}

worker_exit() {
  local exit_code=$?
  if [[ "$exit_code" -eq 0 ]]; then
    log "All Hugging Face models are complete"
  else
    log "Download worker stopped with exit code $exit_code; run the start script again to resume"
  fi

  if [[ -f "$PID_FILE" ]] && [[ "$(cat "$PID_FILE" 2>/dev/null || true)" == "$$" ]]; then
    rm -f "$PID_FILE"
  fi
}

run_worker() {
  trap worker_exit EXIT
  mkdir -p "$MODEL_ROOT"
  local pid_tmp="$PID_FILE.$$"
  printf '%s\n' "$$" > "$pid_tmp"
  mv "$pid_tmp" "$PID_FILE"
  configure_network
  log "Starting sequential downloads with $HF_WORKERS Hugging Face worker(s)"

  download_model \
    'mlx-community/chatterbox-4bit' \
    "$MODEL_ROOT/mlx-community--chatterbox-4bit" \
    'config.json,model.safetensors,conds.safetensors,tokenizer.json,Cangjie5_TC.json' \
    f1d7b9696e1b6242e64eb8c4a823b6d1a50425a8 \
    '*.json' '*.safetensors'

  download_model \
    'mlx-community/S3TokenizerV2' \
    "$MODEL_ROOT/mlx-community--S3TokenizerV2" \
    'config.json,model.safetensors' \
    e0c9886f0e1c35ae85b1f27277416fb19fc72bec \
    'config.json' 'model.safetensors'

  download_model \
    'mlx-community/OmniVoice-4bit' \
    "$MODEL_ROOT/mlx-community--OmniVoice-4bit" \
    'config.json,model.safetensors,tokenizer.json,audio_tokenizer/config.json,audio_tokenizer/model.safetensors' \
    e568702be8aa470656cbaa27e33281b3e272b729 \
    '*.json' '*.jinja' '*.safetensors' 'audio_tokenizer/*'

  download_model \
    'mlx-community/Qwen3-ASR-0.6B-8bit' \
    "$MODEL_ROOT/mlx-community--Qwen3-ASR-0.6B-8bit" \
    'config.json,model.safetensors,tokenizer_config.json,vocab.json,merges.txt' \
    89e96d92ba34aca20b3e29fb10cc284097d1219f \
    '*.json' '*.txt' '*.safetensors'

  download_model \
    'intfloat/multilingual-e5-small' \
    "$MODEL_ROOT/intfloat--multilingual-e5-small" \
    'config.json,model.safetensors,modules.json,sentencepiece.bpe.model,tokenizer.json' \
    614241f622f53c4eeff9890bdc4f31cfecc418b3 \
    '1_Pooling/config.json' 'config.json' 'model.safetensors' 'modules.json' \
    'sentence_bert_config.json' 'sentencepiece.bpe.model' 'special_tokens_map.json' \
    'tokenizer.json' 'tokenizer_config.json'

  download_model \
    'speechbrain/spkrec-ecapa-voxceleb' \
    "$MODEL_ROOT/speechbrain--spkrec-ecapa-voxceleb" \
    'hyperparams.yaml,embedding_model.ckpt,classifier.ckpt,mean_var_norm_emb.ckpt,label_encoder.txt' \
    0f99f2d0ebe89ac095bcc5903c4dd8f72b367286 \
    '*.ckpt' '*.json' '*.txt' '*.yaml'
}

pid_is_running() {
  [[ -f "$PID_FILE" ]] || return 1
  local pid
  pid="$(cat "$PID_FILE" 2>/dev/null || true)"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null
}

if [[ "${1:-}" == "--foreground" ]]; then
  if pid_is_running; then
    echo "A model download is already running. Check scripts/model-status.sh." >&2
    exit 1
  fi
  run_worker
  exit 0
fi

if [[ "${1:-}" == "--worker" ]]; then
  mkdir -p "$DATA_DIR"
  run_worker >> "$LOG_FILE" 2>&1
  exit 0
fi

if [[ "$#" -ne 0 ]]; then
  printf 'Usage: %s [--foreground]\n' "$0" >&2
  exit 2
fi

if [[ ! -x "$HF_BIN" ]]; then
  printf 'Hugging Face CLI not found at %s\n' "$HF_BIN" >&2
  printf 'Run scripts/download-models.sh once to install the audio runtime.\n' >&2
  exit 1
fi

if [[ ! "$HF_WORKERS" =~ ^[1-9][0-9]*$ ]]; then
  printf 'ALINGO_HF_WORKERS must be a positive integer.\n' >&2
  exit 2
fi

mkdir -p "$DATA_DIR" "$MODEL_ROOT"
if pid_is_running; then
  printf 'Model download is already running (PID %s).\n' "$(cat "$PID_FILE")"
  printf 'Status: %s/scripts/model-status.sh\n' "$ROOT"
  exit 0
fi
rm -f "$PID_FILE"

touch "$LOG_FILE"
if command -v tmux >/dev/null 2>&1; then
  session_name='alingo-model-download'
  tmux has-session -t "$session_name" 2>/dev/null && tmux kill-session -t "$session_name"
  worker_command="$(printf 'ALINGO_DATA_DIR=%q ALINGO_HF_BIN=%q ALINGO_HF_WORKERS=%q %q --worker' \
    "$DATA_DIR" "$HF_BIN" "$HF_WORKERS" "$SCRIPT_PATH")"
  tmux new-session -d -s "$session_name" "$worker_command"
elif command -v screen >/dev/null 2>&1; then
  screen -DmS alingo-model-download \
    /usr/bin/env \
    "ALINGO_DATA_DIR=$DATA_DIR" \
    "ALINGO_HF_BIN=$HF_BIN" \
    "ALINGO_HF_WORKERS=$HF_WORKERS" \
    "$SCRIPT_PATH" --worker
else
  nohup "$SCRIPT_PATH" --worker >/dev/null 2>&1 < /dev/null &
fi

worker_pid=''
for _attempt in 1 2 3 4 5 6 7 8 9 10; do
  if pid_is_running; then
    worker_pid="$(cat "$PID_FILE")"
    break
  fi
  sleep 0.2
done

if [[ -z "$worker_pid" ]]; then
  printf 'The model download worker failed to start. Recent log output:\n' >&2
  tail -n 20 "$LOG_FILE" >&2 || true
  exit 1
fi

printf 'Model download started in the background (PID %s).\n' "$worker_pid"
printf 'Status: %s/scripts/model-status.sh\n' "$ROOT"
printf 'Log: %s\n' "$LOG_FILE"
