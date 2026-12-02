# Meeting capture and speaker separation

[Documentation](README.md) · [简体中文](zh-CN/MEETINGS.md)

Each live connection tracks its capture mode, location, and timing. Personal devices label speech with the signed-in account. Shared microphones use acoustic segmentation and map voiceprints to speaker profiles within the room. Multiple shared microphones can feed the same room on separate tracks.

```mermaid
flowchart TD
    P["Personal device"] --> I["Account label"]
    M["Shared microphone or uploaded recording"] --> S["Speaker segmentation"]
    S --> Q{"Overlapping speech"}
    Q -->|Yes| N["Separate sources and check candidate tracks"]
    Q -->|No| C["Extract voiceprints"]
    N --> C
    C --> K["Room speaker profile or unknown label"]
    I --> A["Transcription and context analysis"]
    K --> A
    A --> R[("Attributed meeting transcript")]
    A --> G["Live reply for questions or action items"]
    R --> G
```

**Figure 1.** Personal and shared capture paths. Imports produce a transcript that users can query after the job completes.

## Speaker changes and overlap

Sherpa-ONNX runs Pyannote Segmentation 3.0. Overlapping active speakers remain represented in the segmentation. For adjacent people who talk without a pause, the system uses the acoustic speaker boundary when available. Short gaps between segments from the same speaker can be bridged. Live stitching also checks the connection's track identifier and segment timing. [Diarization and stitching](../backend/alingo/services/meeting_diarization.py) · [Live room ingestion](../backend/alingo/realtime.py)

A mono recording $x$ can be approximated as the sum of $K$ speech sources $s_i$ and noise $\epsilon$.

$$
x(t)=\sum_{i=1}^{K}s_i(t)+\epsilon(t).
$$

Separation operates on overlapping windows up to 4 seconds long. The full profile tries a three-output Conv-TasNet model first. The number of active speakers and candidate evidence determine whether the system uses SepFormer or retains a low-confidence mixture. Given a matrix of candidate tracks $S$, least squares estimates each track's contribution:

$$
\hat a=\arg\min_a\lVert Sa-x\rVert_2^2,
\qquad |\hat a_i|\lVert S_i\rVert_2\ge0.24\lVert x\rVert_2.
$$

Tracks that pass the threshold can be attributed. Residual separation attempts are limited by runtime, energy, and correlation checks. The ability to resolve sources depends on the single-channel recording. In the four-person tests, one source still overlapped a separated track. Echo and duplicate capture across rooms can make attribution harder. [Source separation](../backend/alingo/services/meeting_separation.py) · [Evaluation](EVALUATION.md)

## Voiceprints and incremental updates

CAM++ produces a 192-dimensional unit vector $u$. WeSpeaker produces a 256-dimensional unit vector $v$. The combined signature concatenates both parts. Its CAM++ prefix also supports matching older profiles.

$$
e=[\sqrt{0.65}\,u;\sqrt{0.35}\,v],\quad
e_x^{\mathsf{T}}e_y=0.65\,u_x^{\mathsf{T}}u_y+0.35\,v_x^{\mathsf{T}}v_y.
$$

For a profile centroid $c$ and examples $\mathcal{E}$, the score combines 78% centroid similarity and 22% maximum example similarity.

$$
S(e)=0.78\cos(e,c)+0.22\max_{q\in\mathcal{E}}\cos(e,q).
$$

The application checks the highest score, the gap to the runner-up, and other speakers already assigned in the same window. High-confidence matches update the centroid and can retain up to four encrypted examples. An uncertain speaker may remain unidentified. Owners can review a room speaker's display name and role. [Profile matching](../backend/alingo/services/room_transcript.py)

## Imports, retrieval, and action items

An import decodes the first audio track into 16 kHz mono. The default limits are 512 MiB and two hours of audio. The background job stores speaker labels, source, and offsets in the original recording. When audio retention is enabled, the corresponding segments are encrypted. Users can download the transcript or ask questions in the room. [Asynchronous imports](../backend/alingo/services/meeting_imports.py)

Room retrieval matches terms in the transcript, speaker identity, role, and capture location. Let $Q$, $T$, and $I$ denote query, transcript, and identity term sets. Phrase bonuses and semantic similarity contribute to the candidate score.

$$
s=|Q\cap T|+2|Q\cap I|+3\mathbf{1}_{q\subset I}
  +2\mathbf{1}_{q\subset T}+3\max(0,\cos(q,d)-0.65).
$$

Here $q\subset I$ and $q\subset T$ indicate that the complete query appears in the corresponding text. If semantic scoring times out, lexical ranking remains available. [Room search](../backend/alingo/services/room_transcript.py)

The reply model receives relevant and recent excerpts with source numbers, speaker labels, timestamps, and detected language codes. It resolves first-person references against the speaker label. The reply prompt asks the model to retain negation and uncertainty and to separate proposals from recorded decisions. [Reply context](../backend/alingo/realtime.py)
