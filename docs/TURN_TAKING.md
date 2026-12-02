# Acoustic endpointing and semantic turn-taking

[Documentation](README.md) · [简体中文](zh-CN/TURN_TAKING.md)

Voice activity detection (VAD) checks for speech onset. Acoustic endpoint prediction can start recognition while the server is still waiting for the speaker. Once the audio is committed, the language model evaluates the addressee, the utterance's completeness, and who should speak next.

```mermaid
stateDiagram-v2
    [*] --> Listen
    Listen --> Speech: Speech detected
    Speech --> Preview: High score after a pause in private chat
    Preview --> Speech: Speaker continues
    Preview --> Commit: Commit condition met
    Speech --> Commit: Silence or duration limit
    Commit --> Plan: Transcript and context
    Plan --> Listen: Noise or record only
    Plan --> Speech: Buffer and wait for continuation
    Plan --> Reply: Assistant takes the next turn
    Reply --> Listen: Reply complete
    Reply --> Speech: User interrupts private playback
```

**Figure 1.** Voice turn states. The system still accepts audio while the speculative transcript is in progress.

## Frames, loudness, and pitch

The processing sample rate is $f_s=16{,}000$ Hz. Each 20 ms frame contains $320$ samples and occupies $640$ bytes. When WebRTC VAD detects speech, the server compares the frame amplitude with a configurable threshold. Let $x[n]$ be the PCM sample divided by $32768$. The de-meaned amplitude is

$$
r=\sqrt{\frac{1}{N}\sum_{n=0}^{N-1}(x[n]-\bar{x})^2}.
$$

Tail pitch uses normalized autocorrelation at 8 kHz. The first qualifying local peak $\tau^*$ gives $f_0=8000/\tau^*$. A rise in pitch together with the loudness estimate can extend the pause window. A complete sentence can also end with rising pitch in a tonal language. [Audio features](../backend/alingo/services/voice_activity.py)

The system extracts 12 features from each of two 600 ms speech windows. Spectra use a 40 ms Hann window. The energy share for frequency band $\mathcal{B}$ is

$$
\phi_{\mathcal{B}}(i)=
\frac{\sum_{k\in\mathcal{B}}|X_i[k]|^2}
 {\max(1,\sum_{k\ge4}|X_i[k]|^2)}.
$$

Other features include changes in log loudness and pitch, plus the fraction of voiced frames. Let $a,b\in\mathbb{R}^{12}$ be the recent and preceding features and $v\in[0,1]$ the fraction of the preceding window available. The input is $u=[a;b;a-b;v]\in\mathbb{R}^{37}$. [Frequency bands and windows](../backend/alingo/services/turn_endpoint.py)

## Fusion score and speculative ASR

Smart Turn v3.2 reads up to 8 seconds of audio. It produces a score $p$ from an 80-channel log-Mel spectrogram with single-threaded ONNX inference. After clipping $p$ to $[0.001,0.999]$, the system appends its logit to the 37 statistical features to construct $z$. The fusion head computes

$$
d_j=\min\bigl(8,\max\bigl(-8,\frac{z_j-\mu_j}{s_j}\bigr)\bigr),\qquad
P_{\mathrm{end}}=\sigma\bigl(\tanh(dW+b)\,w+c\bigr).
$$

$\mu$ and $s$ are the per-feature training location and scale. $W$ and $b$ are the parameters of the 16-unit hidden layer. $w$ and $c$ map its output to a scalar, and $\sigma$ is the sigmoid. When Smart Turn fails to load or run, the statistical features feed a fallback model. [Fusion head](../backend/alingo/services/multilingual_endpoint.py) · [Log-Mel features](../backend/alingo/services/smart_turn.py)

Private chat checks for speculative recognition after 500 ms of silence. The default commit threshold is 900 ms. The tail-prosody check can extend it by 350 ms. A score above the calibrated threshold can start recognition early. The pause rules and continued speech govern the actual commit. A room sends captured audio to its diarization queue. [Training and calibration](MODELS.md#multilingual-endpointing)

## Semantic turn planning

The planner sees the current candidates, ten recent messages, speaker information, and the assistant's involvement in the exchange. It returns speech quality, addressee, completeness, next speaker, and whether the user answered the assistant. The application checks these fields before acting.

| Evidence | Action |
| --- | --- |
| Silence marker or nonverbal sound | Discard through the fast path |
| Confident noise, or unclear speech addressed elsewhere | Discard at model-reported confidence of at least 0.80 |
| Meaningful discussion between participants | Keep in the room transcript |
| Incomplete private utterance while the user holds the floor | Buffer for a continuation, with a default wait of 1.8 seconds |
| Answer to a recent assistant question or clear request to the assistant | Generate a reply and synthesize audio |
| Unclear speech explicitly directed to the assistant | Ask the speaker to repeat it |

The value 0.80 is an application threshold for the model's self-reported confidence. Measuring end-to-end false decisions requires independent calibration. Readable room speech can still be stored if planning times out. [Turn decisions](../backend/alingo/realtime.py)

## Measuring latency

The critical path to the first playable reply includes the pause decision, uncompleted recognition work, turn planning, first-segment generation, synthesis, and transport.

$$
T_{\mathrm{first\ audio}} =
T_{\mathrm{pause}} + T_{\mathrm{ASR\ remaining}} + T_{\mathrm{plan}} +
T_{\mathrm{first\ segment}} + T_{\mathrm{TTS}} + T_{\mathrm{transport}}.
$$

Warm-up and device queues count within their corresponding stages. Recognition can overlap the pause, so the equation includes only ASR work remaining after the audio commit. Measuring playback in the browser requires a separate player event. [Measured results](EVALUATION.md) · [Realtime replay](../scripts/e2e-realtime-smoke.py)

## Transcript candidate weights

Let $a_i$ be candidate $i$'s mean text similarity to other candidates and $s_i$ its similarity to the partial transcript. The comparison case-folds text and removes nonword characters. A single candidate uses $a_i=1$. If partial text is unavailable, $s_i=a_i$.

$$
w_i = \frac{r_i (0.55 + 0.30 a_i + 0.15 s_i)}
 {\sum_j r_j (0.55 + 0.30 a_j + 0.15 s_j)} .
$$

The backend prior $r_i$ is 0.54 for Qwen3-ASR, 0.46 for Whisper, and 0.42 for other backends. A transcript revised by the planner must reach 0.72 similarity with at least one candidate and pass the length and structure checks. The combined score guides routing. Estimating its error rate requires separate data. [Candidate fusion](../backend/alingo/services/transcription.py) · [Transcript checks](../backend/alingo/realtime.py)
