# Alingo v0.1.0

Alingo's first public release targets Apple silicon Macs. First-time setup builds the web app and downloads public model weights, including the default Ollama model. Start with the [installation guide](docs/INSTALL.md).

## Highlights

- Hybrid rooms combine shared microphones and individually signed-in devices. Each device can tag its capture location.
- Speaker segmentation follows back-to-back turns. The full installer adds three-output separation for overlapping speech.
- Voice turns are classified before storage or response. The assistant discards non-speech artifacts, records human discussion, and uses preceding turns to understand short replies.
- Audio and video imports run as background jobs. Completed transcripts include speaker labels and can support questions or action-item summaries.
- Technical documentation covers the acoustic features, model equations, room retrieval and evaluation.

## Upgrading

Back up the existing installation's data directory. Stop Alingo, place the release in a new directory, and move or point that copy to the existing data directory. The backend checks the SQLite schema and creates a backup when a schema migration is required. [Upgrade procedure](docs/INSTALL.md#upgrade)

## Known limits

- This installer is tested on Apple silicon macOS. Client browsers can run on other systems when they can reach the server over trusted HTTPS.
- A shared microphone can miss quiet speakers. Four-speaker mixtures remained partially unresolved in the documented tests.
- Imported media uses its first audio track. Language and transcription quality depend on the selected audio models.
- Third-party model weights and generated acoustic artifacts retain their upstream terms. [Third-party notices](THIRD_PARTY_NOTICES.md)

## 中文摘要

本版支持混合收音、按人上传转写，以及根据会议原话整理待办。首次安装会按配置下载模型。请在 Apple 芯片 Mac 上按[中文快速开始](README.zh-CN.md)安装，随后从会话设置选择收音方式。
