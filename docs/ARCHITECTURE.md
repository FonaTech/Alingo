# Runtime architecture

[Documentation](README.md) · [简体中文](zh-CN/ARCHITECTURE.md)

The browser captures microphone input with AudioWorklet and streams signed, mono PCM16 frames to FastAPI over WebSocket. Each connection has its own buffer and recording state. A hybrid room can receive several device streams and store their utterances in a single transcript with timestamps and speaker information.

```mermaid
flowchart LR
    B["Browser · React + AudioWorklet"] <-->|"WebSocket · PCM and events"| A["API · FastAPI"]
    B <-->|"HTTP · Settings, history, uploads"| A
    A --> E["Speech onset / endpointing / diarization"]
    E --> W["Local audio worker"]
    W --> H["whisper.cpp / MLX ASR"]
    H --> P["Cleanup and turn planning"]
    P <-->|"Turn decisions and replies"| L["Local Ollama"]
    P --> D[("SQLite · Sessions and messages")]
    D --> R["Meeting and library search"]
    R --> L
    L --> T["MLX or macOS voices"]
    T --> B
```

**Figure 1.** Process boundaries for audio, messages, and inference. ASR is automatic speech recognition. Uploads arrive over HTTP and use the same speaker analysis as live rooms.

## Processes

| Component | Default binding | Implementation |
| --- | --- | --- |
| Web app, API, and WebSocket | `127.0.0.1:8870` | [Application](../backend/alingo/main.py), [HTTP API](../backend/alingo/api.py), [realtime handler](../backend/alingo/realtime.py) |
| Audio worker | `127.0.0.1:8771` | [Audio worker](../backend/alingo/audio_worker.py) |
| Whisper inference server | `127.0.0.1:8772` | Started by the audio worker. The Whisper CLI provides a fallback. |
| Ollama | `127.0.0.1:11434` | [Model providers](../backend/alingo/services/providers.py) |
| Database and audio assets | `data/` | [Database](../backend/alingo/db.py), [asset store](../backend/alingo/services/assets.py) |

The audio worker can return Whisper and Qwen3-ASR candidates. Unicode-aware cleanup removes silence markers and non-speech placeholders. The fusion step ranks candidates by agreement, backend weights, and evidence from partial transcripts. The turn planner can revise the highest-ranked text within the similarity and length checks. [Transcript fusion](../backend/alingo/services/transcription.py)

During generation, the server cuts text into playable segments at punctuation and length boundaries. The audio worker chooses a synthesis route from the language and available models. The full profile supports Chatterbox and OmniVoice. The core profile uses macOS voices. The browser receives typed JSON events and playable audio as binary frames. [Reply streaming](../backend/alingo/realtime.py) · [Speech synthesis](../backend/alingo/audio_worker.py)

## Events and storage

| Event | Purpose |
| --- | --- |
| `audio.start` | Declares the sample rate, continuous capture flag, and device capture mode |
| `input.committed` | Reports the commit reason, pause duration, and acoustic prediction |
| `asr.pending` | Shows provisional text while waiting for the speaker to continue |
| `asr.ignored` | Ends processing for unusable or background speech |
| `asr.final` | Returns the transcript, speaker information, and stage timings |
| `room.message` | Broadcasts a saved message to other room connections |
| `response.started` / `response.completed` | Tracks reply streaming, citations, and completion |

SQLite uses write-ahead logging and foreign-key checks. Session and knowledge records are retrieved within their authorization scopes. Passwords are hashed with Argon2. AES-GCM protects audio assets, voiceprints, and supported secret fields. Anyone with filesystem access to the database can read ordinary transcripts and indexes. [Storage models](../backend/alingo/models.py) · [Keys and sessions](../backend/alingo/security.py)
