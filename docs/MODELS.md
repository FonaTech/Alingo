# Models and training

[Documentation](README.md) · [简体中文](zh-CN/README.md#模型卡)

The [model inventory](../models/manifest.json) lists checkpoint revisions, checksums where available, and installation profiles. The full and core profiles both install multilingual Whisper, the Qwen conversation model, and the room voiceprint models. The full profile adds a second recognizer, neural voices, and a three-output separator. Model licenses are listed with their upstream sources. [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Multilingual endpointing

A single classifier combines a frozen Smart Turn v3.2 CPU encoder with 37 loudness, spectral, pitch, and voicing features. The learned fusion head has 16 hidden units. A high score starts speculative recognition. The pause and continuation logic still determines when audio is committed. Set `ALINGO_VAD_PREDICT_ENDPOINT=false` to disable speculative recognition. [Feature extraction and scoring](TURN_TAKING.md) · [Smart Turn checkpoint](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/f766f81d3cfdf7737ac64aad813d91bbfd56bf93)

Training used 2,277 original windows across 23 languages and 564 gain- and noise-augmented windows. The validation split of 449 windows was used to select the model and calibrate the shared threshold. The calibration targeted roughly 10% false speculative starts on continuation examples in validation. The 1,620-window test spans 24 languages. Tamil calls appear only in testing. ASCEND held out two speakers and Tamil EOT held out five calls. Pipecat samples preserve the upstream train and test splits, with local validation partitioned by sample ID. Pipecat includes recorded and synthetic speech. [Training metadata and split counts](../models/turn-endpoint-multilingual-evaluation.json)

| Source | Pinned revision | Samples used |
| --- | --- | --- |
| [Pipecat training](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train/tree/a6f945a) | `a6f945a` | Row groups 0–18 from `data/train-00000-of-00083.parquet` |
| [Pipecat testing](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/tree/c195b72) | `c195b72` | Row groups 0–9 from `data/train-00000-of-00010.parquet` |
| [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND/tree/8373177a94199e0dfb50c480f3cef49aae9a88b0) | `8373177a94199e0dfb50c480f3cef49aae9a88b0` | `waves.tar.bz2` and the [checked-in endpoint labels](../models/turn-endpoint-labels.csv) |
| [Tamil EOT](https://huggingface.co/datasets/santhosh-005/tamil-eot/tree/f498831) | `f498831` | First 450 rows from `data/test-00000-of-00001.parquet` |

Extract the three Parquet samples with PyArrow and name them `smart-train.sample.parquet`, `smart-test.sample.parquet`, and `tamil-test.sample.parquet`. Save a corresponding `*.groups.json` array of row group indices beside each sample. Point the following command at those files and the ASCEND archive.

```sh
mkdir -p data/endpoint-multilingual
uv run --locked --extra endpoint-training python scripts/train-multilingual-endpoint.py /absolute/path/to/subsets \
  --ascend-archive /absolute/path/to/waves.tar.bz2 \
  --ascend-labels models/turn-endpoint-labels.csv \
  --encoder backend/alingo/services/smart-turn-v3.2-cpu.onnx \
  --features-cache data/endpoint-multilingual/features.npz \
  --model backend/alingo/services/turn_endpoint_multilingual.json \
  --report models/turn-endpoint-multilingual-evaluation.json
```

The default chart and latency numbers are based on the committed evaluation report. [Evaluation and metric definitions](EVALUATION.md)

## Meeting models

The diarization pipeline uses Pyannote Segmentation 3.0 with Sherpa-ONNX. CAM++ and WeSpeaker signatures identify speakers across segments. SepFormer separates two sources, and the full profile adds Conv-TasNet for three-source overlap. The installer verifies the downloaded artifacts and builds the three-source ONNX file from the upstream checkpoint. [Speaker separation](MEETINGS.md) · [Model inventory](../models/manifest.json)

The [historical ECAPA-TDNN calibration](../models/room-speaker-evaluation.json) used 18 training speakers, three validation speakers, and two test speakers from ASCEND. This was an earlier speaker model. The [hybrid meeting evaluation](../models/meeting-hybrid-evaluation.json) measures the CAM++ and WeSpeaker pipeline.
