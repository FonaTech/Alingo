# Third-party notices

Alingo's original code and documentation use [Apache-2.0](LICENSE). The following materials retain their separate terms. The release source archive ships the acoustic endpoint assets listed below. The installer retrieves the other models from upstream.

## Assets in the source archive

| Asset | Terms and attribution |
| --- | --- |
| [Smart Turn v3.2 CPU ONNX](backend/alingo/services/smart-turn-v3.2-cpu.onnx) | BSD-2-Clause, copyright 2024–2025 Daily. The ONNX file is unchanged from [Pipecat's model distribution](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/f766f81d3cfdf7737ac64aad813d91bbfd56bf93). [Bundled license](backend/alingo/services/smart-turn-LICENSE.txt) |
| [Prosody weights](backend/alingo/services/turn_endpoint_model.json), [multilingual fusion weights](backend/alingo/services/turn_endpoint_multilingual.json), [derived endpoint labels](models/turn-endpoint-labels.csv) | CC BY-SA 4.0. Alingo generated numeric features and boundary labels and fitted the endpoint classifiers using [ASCEND, Holy Lovenia et al.](https://huggingface.co/datasets/CAiRE/ASCEND/tree/8373177a94199e0dfb50c480f3cef49aae9a88b0). The multilingual model also used CC BY 4.0 [Pipecat samples](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train/tree/a6f945a) and [Tamil EOT samples](https://huggingface.co/datasets/santhosh-005/tamil-eot/tree/f498831). [CC BY-SA 4.0 legal text](https://creativecommons.org/licenses/by-sa/4.0/legalcode.en) |

The source archive includes aggregate evaluation reports and no original corpus audio. See the [dataset partitions and methods](models/turn-endpoint-multilingual.md).

## Models fetched during setup

| Component | Upstream terms and source |
| --- | --- |
| whisper.cpp and quantized multilingual Whisper Small | MIT. [Runtime](https://github.com/ggml-org/whisper.cpp/blob/4523d0ce373ee4b2176b3251fff29fd4864fcf38/LICENSE) · [Converted weights](https://huggingface.co/ggerganov/whisper.cpp/tree/5359861c739e955e79d9a303bcbc70fb988958b1) |
| Qwen3 conversation and turn-planning model | Apache-2.0. [Public Ollama tag](https://ollama.com/library/qwen3:4b-instruct-2507-q8_0) |
| Pyannote Segmentation 3.0 | MIT, copyright 2022 CNRS. The Sherpa-ONNX archive includes the MIT notice. [Upstream model](https://huggingface.co/pyannote/segmentation-3.0) · [ONNX release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-segmentation-models) |
| CAM++ and WeSpeaker | Apache-2.0 project licenses. Alingo retrieves Sherpa-ONNX exports. [3D-Speaker](https://github.com/modelscope/3D-Speaker/blob/main/LICENSE) · [WeSpeaker](https://github.com/wenet-e2e/wespeaker/blob/master/LICENSE) · [ONNX downloads](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) |
| SepFormer WHAMR! 16 kHz | Apache-2.0 checkpoint, retrieved as the third-party ONNX conversion. [SpeechBrain checkpoint](https://huggingface.co/speechbrain/sepformer-whamr16k) · [ONNX conversion](https://huggingface.co/codebucketsolutions/sepformer-whamr16k-onnx/tree/9e2bd8ea10824394f796a1a5229a0478dce3d119) |
| Conv-TasNet Libri3Mix 16 kHz clean | Joris Cosentino's model card declares CC BY-SA 4.0 in metadata and CC BY-SA 3.0 Unported in the attribution text. Alingo downloads the original checkpoint and converts it locally. The converted weights are kept out of the release archive. [Pinned source and attribution](https://huggingface.co/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k/blob/4d2ee438cee8cc31708770028ab2332287da4f01/README.md) |
| MLX Qwen3-ASR and MLX Chatterbox | Apache-2.0. [Qwen3-ASR](https://huggingface.co/mlx-community/Qwen3-ASR-0.6B-8bit/tree/89e96d92ba34aca20b3e29fb10cc284097d1219f) · [Chatterbox](https://huggingface.co/mlx-community/chatterbox-4bit/tree/f1d7b9696e1b6242e64eb8c4a823b6d1a50425a8) |
| S3TokenizerV2 | The [MLX conversion](https://huggingface.co/mlx-community/S3TokenizerV2/tree/e0c9886f0e1c35ae85b1f27277416fb19fc72bec) identifies [CosyVoice2-0.5B](https://huggingface.co/FunAudioLLM/CosyVoice2-0.5B) as its Apache-2.0 source. The conversion card supplies no separate license declaration. |
| OmniVoice MLX | Apache-2.0 model and runtime. The downloaded audio tokenizer comes with its own license file. [Weights](https://huggingface.co/mlx-community/OmniVoice-4bit/tree/e568702be8aa470656cbaa27e33281b3e272b729) · [Runtime](https://github.com/ailuntx/OmniVoice-MLX/tree/21de4138cc8fc0ef88fad2d8e755973ee1982b97) |
| Multilingual E5 Small and ECAPA-TDNN | MIT and Apache-2.0, respectively. [E5](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3) · [ECAPA](https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb/tree/0f99f2d0ebe89ac095bcc5903c4dd8f72b367286) |

Python and JavaScript packages remain subject to their upstream licenses. Their dependency graphs are recorded in [uv.lock](uv.lock) and [pnpm-lock.yaml](frontend/pnpm-lock.yaml).
