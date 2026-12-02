# Evaluation and reproduction

[Documentation](README.md) · [简体中文](zh-CN/EVALUATION.md)

The endpoint test contains 1,620 held-out windows, including 854 turn endings and 766 pauses followed by continued speech. The fusion model started recognition early for 345 turn endings. The original model did so for 114. Figure 1a uses each model's deployed threshold. The test spans 24 languages with unequal sample counts. [Counts, language groups, and checkpoint checksum](../models/turn-endpoint-multilingual-evaluation.json)

![Bar charts of endpoint prediction and controlled speech overlap](assets/evaluation.svg)

**Figure 1. Held-out endpoint and overlap tests.** **a** shows offline window metrics. End recall uses the 854 true endings as its denominator. False preview rate uses the 766 continuation windows. **b** uses additive, single-channel mixes of independent recorded voices, with three cases per speaker count. Each output group is assigned to its strongest reference by absolute waveform correlation. A match requires at least 0.50, and duplicate references count once. Bar labels give the fraction of cases in which every reference was matched. Extra output groups are possible. [Endpoint report](../models/turn-endpoint-multilingual-evaluation.json) · [Overlap report](../models/meeting-hybrid-evaluation.json)

## Metric definitions

Let $N_E$ and $N_C$ be the counts of ending and continuation windows. Let $n_E$ and $n_C$ count windows in each group that triggered speculative recognition.

$$
\mathrm{recall}_{\mathrm{end}}=\frac{n_E}{N_E},\quad
\mathrm{FPR}_{\mathrm{preview}}=\frac{n_C}{N_C},\quad
\mathrm{BA}=\frac{1+\mathrm{recall}_{\mathrm{end}}-\mathrm{FPR}_{\mathrm{preview}}}{2}.
$$

FPR is the false positive rate. BA is balanced accuracy. Continued speech can cancel an early start. The false preview rate measures speculative work and cancellations. False replies require a separate end-to-end measurement. [Timing and turn policy](TURN_TAKING.md)

## Voiceprints and timing

| Scope | Data | Measured result |
| --- | --- | --- |
| Endpoint classification latency | Darwin arm64, one CPU thread, 48 warmed-up windows | Median 37.14 ms and 95th percentile 40.61 ms for fusion features and inference |
| Same-speaker discrimination | Two held-out ASCEND speakers, eight clips, 12 same-speaker pairs, 16 different-speaker pairs | Area under the receiver operating characteristic curve was 0.9115 for CAM++ and 0.9375 after fusion. Both matched 8/8 nearest neighbors. |
| Live multi-device path | Two shared microphone connections and one personal connection | Utterances from all three locations appeared together. The personal device kept its account label, and other connections received updates. |
| Upload path | One controlled mixture with three overlapping voices | Three speaker-attributed transcript entries |

The latency test covers feature extraction and classification. Audio capture and speech recognition are outside that interval. The voiceprint comparison covers two held-out people. All three four-speaker mixtures matched a maximum of three references. Speaker loudness differences and natural reverberation require separate tests. [Endpoint report](../models/turn-endpoint-multilingual-evaluation.json) · [Room report](../models/meeting-hybrid-evaluation.json)

An earlier upload pipeline processed 21.2 minutes of audio and 39.8 minutes of video from the AMI meeting corpus. Scoring used a 50 ms grid and optimal one-to-one speaker mapping on manually annotated nonoverlapping speech. These results cover long media imports. Figure 1b measures controlled overlap in single-channel mixes. [Long-media report](../models/meeting-transcription-evaluation.json)

## Reproduction

See the [endpoint training instructions](MODELS.md#multilingual-endpointing) for the pinned corpora and training script. The [meeting report](../models/meeting-hybrid-evaluation.json) defines the reference matching and grouping for separation. The [realtime replay script](../scripts/e2e-realtime-smoke.py) runs against an isolated test instance with an empty database and a mono PCM16 WAV.

With Matplotlib installed, run `python3 scripts/plot-evaluation.py` to regenerate Figure 1 from its two JSON reports. Bar heights use the underlying counts or rates. Labels show one decimal place or the original sample counts.
