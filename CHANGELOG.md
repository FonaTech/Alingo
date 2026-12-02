# Changelog

## [0.1.1] — 2026-12-02

- Added English and Simplified Chinese interface preferences, including localized voice-consent prompts.
- Added language selection for the multilingual Whisper checkpoint and language-aware macOS playback.
- Preserved detected language codes in Whisper transcription and grounded multilingual meeting summaries in speaker labels.
- Made English the primary technical documentation and added linked Chinese editions and a README directory.
- Rewrote the endpoint fusion formula using GitHub-compatible math.

## [0.1.0] — 2026-12-02

### Added

- Hybrid meeting capture, source labels, and room-wide transcript updates.
- Speaker-attributed meeting uploads and retrieval over meeting history.
- First-run installer with public model downloads, verification and resumable setup.
- Technical reference, evaluation plots, license notices, and GitHub CI.

### Changed

- Fused acoustic endpointing, multi-example room voiceprints and separation-informed diarization.
- Local language-model planning before voice turns are saved or answered.
- The default conversation and turn-planning model is the public Ollama Qwen3 4B Instruct Q8 tag.

### Fixed

- Filtered silence tags and non-speech phonemes before creating messages or room voiceprints.
- Meaningful room speech and short answers retain their conversational context.
- Offline Chatterbox tokenizer caches are created on first installation.

[Release notes](RELEASE_NOTES.md)
