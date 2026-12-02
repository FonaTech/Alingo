#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
target="${ALINGO_DATA_DIR:-$root/data}/models/meeting-diarization"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
source=https://github.com/k2-fsa/sherpa-onnx/releases/download
hf="${HF_ENDPOINT:-https://huggingface.co}"

verify_base() {
  (cd "$1" && shasum -a 256 -c --status <<'SUMS'
d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d  segmentation.int8.onnx
53cab20ba8f2eb2f6e2d89ecc18e88ef3222169b61b4419cbc13666744a4574b  campplus.onnx
f86cd6c509f331f0e20b07bd48d1b2eb7de54202643401c4e84695ac861a0e5a  wespeaker-resnet34.onnx
759a0326c99b6fc695bebb7ac9c8037c3d15d44ecf277c07d8d6edfb44db0084  sepformer-whamr16k.onnx
SUMS
  )
}

mkdir -p "$target"
target="$(cd "$target" && pwd)"
if ! [[ -f "$target/SEGMENTATION-LICENSE" ]] || ! verify_base "$target"; then
  echo "Downloading the meeting segmentation, voiceprint, and separation models"
  curl -fsSL --retry 3 \
    "$source/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2" \
    -o "$work/segmentation.tar.bz2"
  tar -xjf "$work/segmentation.tar.bz2" -C "$work" \
    sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx \
    sherpa-onnx-pyannote-segmentation-3-0/LICENSE
  curl -fsSL --retry 3 \
    "$source/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx" \
    -o "$work/campplus.onnx"
  curl -fsSL --retry 3 "$source/speaker-recongition-models/wespeaker_zh_cnceleb_resnet34.onnx" \
    -o "$work/wespeaker-resnet34.onnx"
  separator="$hf/codebucketsolutions/sepformer-whamr16k-onnx/resolve/9e2bd8ea10824394f796a1a5229a0478dce3d119"
  curl -fsSL --retry 3 "$separator/sepformer.onnx?download=true" -o "$work/sepformer-whamr16k.onnx"
  mv "$work/sherpa-onnx-pyannote-segmentation-3-0/model.int8.onnx" "$work/segmentation.int8.onnx"
  verify_base "$work"
  for file in segmentation.int8.onnx campplus.onnx wespeaker-resnet34.onnx sepformer-whamr16k.onnx; do
    install -m 644 "$work/$file" "$target/$file.part"
    mv -f "$target/$file.part" "$target/$file"
  done
  install -m 644 "$work/sherpa-onnx-pyannote-segmentation-3-0/LICENSE" "$target/SEGMENTATION-LICENSE"
else
  echo "Meeting models verified in the local cache"
fi

if [[ -n "${ALINGO_EXPORT_PYTHON:-}" && ! -s "$target/convtasnet-libri3mix.onnx" ]]; then
  echo "Downloading and converting the three-output Conv-TasNet model"
  three="$hf/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k/resolve/4d2ee438cee8cc31708770028ab2332287da4f01"
  curl -fsSL --retry 3 "$three/pytorch_model.bin?download=true" -o "$work/three.bin"
  "$ALINGO_EXPORT_PYTHON" "$root/scripts/export-meeting-separator.py" \
    "$work/three.bin" "$work/convtasnet-libri3mix.onnx"
  install -m 644 "$work/convtasnet-libri3mix.onnx" "$target/convtasnet-libri3mix.onnx.part"
  mv -f "$target/convtasnet-libri3mix.onnx.part" "$target/convtasnet-libri3mix.onnx"
fi
