#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export ALINGO_DATA_DIR="${ALINGO_DATA_DIR:-$ROOT/data}"
MODEL_DIR="$ALINGO_DATA_DIR/models"
RUNTIME_DIR="$ALINGO_DATA_DIR/runtime"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
PYPI_INDEX="${ALINGO_PYPI_INDEX:-https://pypi.org/simple}"
profile="${1:---full}"
if [[ $# -gt 1 || "$profile" != "--full" && "$profile" != "--core" ]]; then
  echo "Usage: bash scripts/download-models.sh [--full|--core]" >&2
  exit 2
fi
mkdir -p "$MODEL_DIR/whisper" "$RUNTIME_DIR" "$ALINGO_DATA_DIR/tmp"

fetch_verified() {
  local url="$1" path="$2" sha="$3"
  if [[ -f "$path" ]] && printf '%s  %s\n' "$sha" "$path" | shasum -a 256 -c --status; then
    return
  fi
  local partial="$path.part"
  curl -fsSL --retry 3 "$url" -o "$partial"
  if ! printf '%s  %s\n' "$sha" "$partial" | shasum -a 256 -c --status; then
    echo "SHA-256 mismatch for $path" >&2
    return 1
  fi
  mv -f "$partial" "$path"
}

WHISPER_RUNTIME="$RUNTIME_DIR/whisper.cpp"
if [[ ! -x "$WHISPER_RUNTIME/build/bin/whisper-cli" || ! -x "$WHISPER_RUNTIME/build/bin/whisper-server" ]]; then
  whisper_revision=4523d0ce373ee4b2176b3251fff29fd4864fcf38
  fetch_verified \
    "https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/$whisper_revision" \
    "$RUNTIME_DIR/whisper-source.tar.gz" \
    a1d830863beced93ac523a0d43ea52afdf270c9ee0b9f74799af22d4a44d9977
  mkdir -p "$WHISPER_RUNTIME"
  tar -xzf "$RUNTIME_DIR/whisper-source.tar.gz" --strip-components=1 -C "$WHISPER_RUNTIME"
  cmake -S "$WHISPER_RUNTIME" -B "$WHISPER_RUNTIME/build" \
    -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON
  cmake --build "$WHISPER_RUNTIME/build" --config Release \
    --parallel "${ALINGO_BUILD_JOBS:-4}" --target whisper-cli whisper-server
fi
whisper_model_revision=5359861c739e955e79d9a303bcbc70fb988958b1
fetch_verified \
  "$HF_ENDPOINT/ggerganov/whisper.cpp/resolve/$whisper_model_revision/ggml-small-q5_1.bin" \
  "$MODEL_DIR/whisper/ggml-small-q5_1.bin" \
  ae85e4a935d7a567bd102fe55afc16bb595bdb618e11b2fc7591bc08120411bb

if [[ "$profile" == "--core" ]]; then
  bash "$ROOT/scripts/download-meeting-models.sh"
  exit 0
fi

uv venv --allow-existing "$ROOT/.audio-venv" --python "${ALINGO_AUDIO_PYTHON:-3.11}"
AUDIO_PYTHON="$ROOT/.audio-venv/bin/python"
uv pip install --python "$AUDIO_PYTHON" --default-index "$PYPI_INDEX" \
  -e "$ROOT" \
  'mlx-audio[stt,tts,server]==0.4.6' \
  'torch==2.8.0' 'torchaudio==2.8.0' 'speechbrain==1.1.0' \
  'sentence-transformers==5.6.1' 'huggingface-hub==1.25.1' \
  'accelerate>=1.0' pydub soundfile librosa safetensors
OMNI_RUNTIME="$RUNTIME_DIR/OmniVoice-MLX"
if [[ ! -f "$OMNI_RUNTIME/pyproject.toml" ]]; then
  omni_revision=21de4138cc8fc0ef88fad2d8e755973ee1982b97
  curl -fsSL --retry 3 \
    "https://codeload.github.com/ailuntx/OmniVoice-MLX/tar.gz/$omni_revision" \
    -o "$RUNTIME_DIR/omnivoice-source.tar.gz"
  mkdir -p "$OMNI_RUNTIME"
  tar -xzf "$RUNTIME_DIR/omnivoice-source.tar.gz" --strip-components=1 -C "$OMNI_RUNTIME"
fi
uv pip install --python "$AUDIO_PYTHON" --no-deps --default-index "$PYPI_INDEX" -e "$OMNI_RUNTIME"
if [[ ! -s "$MODEL_DIR/meeting-diarization/convtasnet-libri3mix.onnx" ]]; then
  # The forward/export path needs the network and filterbanks. Training extras are optional.
  uv pip install --python "$AUDIO_PYTHON" --default-index "$PYPI_INDEX" 'onnx==1.23.2'
  uv pip install --python "$AUDIO_PYTHON" --default-index "$PYPI_INDEX" --no-deps \
    'asteroid==0.7.0' 'asteroid-filterbanks==0.4.0'
fi
ALINGO_EXPORT_PYTHON="$AUDIO_PYTHON" bash "$ROOT/scripts/download-meeting-models.sh"
bash "$ROOT/scripts/start-model-download.sh" --foreground
"$AUDIO_PYTHON" "$ROOT/scripts/register-model-cache.py" --data-dir "$ALINGO_DATA_DIR"
