# Alingo

Alingo runs a voice assistant and a searchable meeting transcript on your Mac. It listens for natural pauses, decides when to reply, and preserves who said what when people share a microphone or join from separate devices.

[简体中文](README.zh-CN.md) · [Documentation](#documentation) · [Release notes](RELEASE_NOTES.md) · [Apache-2.0](LICENSE)

![Alingo's English interface with English, French, and Spanish meeting transcripts and an English action-item summary](docs/assets/alingo-room-en.png)

Three demo participants speak English, French, and Spanish. Alingo transcribes each in the original language and summarizes the action items in English. The speech samples use synthesized voices.

## Quick start

**Platform** · Apple silicon Mac. The release was exercised on macOS 26.4.1. Use a native arm64 Terminal. The first installation needs internet access and several gigabytes of downloads. Leave about 15 GB free for the full profile, including model caches and build files.

With [Homebrew](https://brew.sh/) installed, open Terminal in the unpacked release directory. If the Xcode Command Line Tools are missing, run `xcode-select --install` and wait for the system installer.

```sh
brew install uv node@24 cmake ffmpeg ollama tmux
export PATH="$(brew --prefix node@24)/bin:$PATH"
npm install --global pnpm@11.18.0
bash scripts/bootstrap-macos.sh
bash scripts/start-local.sh
```

The setup command builds the web app, downloads the selected models from their public sources, and pulls the default Qwen model into local Ollama. If a download stops, rerun the same setup command.

Open [Alingo on this Mac](http://127.0.0.1:8870/) and create the first administrator account. In a private chat, start voice capture and grant microphone access. In a room, select **Personal device** or **Shared microphone**. Session settings also accept an audio or video upload for speaker-attributed transcription and follow-up questions.

| Installer | Included |
| --- | --- |
| `bash scripts/bootstrap-macos.sh` | Whisper, the Qwen conversation model, a second speech recognizer, neural voices, speech separation, and semantic search |
| `bash scripts/bootstrap-macos.sh --core` | Whisper, the Qwen conversation model, macOS voices, voiceprints, and two-output speech separation |

Use `bash scripts/local-status.sh` to check the services and `bash scripts/stop-local.sh` to stop the app. The [installation guide](docs/INSTALL.md) covers network access, multiple devices, updates, and logs.

## Languages

Alingo's interface supports English and Simplified Chinese in browsers on macOS, Linux, and Windows. It follows the preferred system language reported by the browser, with English as the fallback. Set **Interface language** during setup or under **Settings → Account**. **Conversation language** controls speech recognition independently. The bundled multilingual Whisper model has 99 language options and automatic detection. Spoken replies depend on the selected synthesis model or installed macOS voices. [Language settings](docs/INSTALL.md#interface-and-speech-languages)

## Meetings

Each browser in a hybrid room chooses its own capture mode. Personal devices identify speakers by account. Shared microphones use acoustic segmentation and room voiceprints. A room transcript can retain human discussion while the assistant waits for a direct request. The assistant uses the transcript to answer questions and identify action items, owners, and deadlines.

Speech separation can recover simultaneous speakers within one recording. Close voices, room echo, and four or more concurrent speakers can still produce attribution errors. Review speaker labels before using the transcript as a formal record. See the [measured results](docs/EVALUATION.md) and [speaker-separation implementation](docs/MEETINGS.md).

## Documentation

| Topic | English | 中文 |
| --- | --- | --- |
| Installation and language settings | [Install and operate](docs/INSTALL.md) | [安装与运维](docs/zh-CN/INSTALL.md) |
| Processes, events, and storage | [Architecture](docs/ARCHITECTURE.md) | [运行架构](docs/zh-CN/ARCHITECTURE.md) |
| Speech detection, endpointing, and latency | [Voice turns](docs/TURN_TAKING.md) | [语音回合](docs/zh-CN/TURN_TAKING.md) |
| Capture, speaker separation, and retrieval | [Meetings](docs/MEETINGS.md) | [会议分流](docs/zh-CN/MEETINGS.md) |
| Experiments and reproduction | [Evaluation](docs/EVALUATION.md) | [实验与复现](docs/zh-CN/EVALUATION.md) |
| Model inventory and training | [Models and training](docs/MODELS.md) | [模型卡](docs/zh-CN/README.md#模型卡) |
| Building a release | [Release preparation](docs/RELEASE.md) | [发布准备](docs/zh-CN/RELEASE.md) |

[English documentation index](docs/README.md) · [中文文档目录](docs/zh-CN/README.md)

## Development and license

The [contribution guide](CONTRIBUTING.md) lists the test commands. The [technical documentation](docs/README.md) links to the runtime, mathematical definitions, and evaluation files.

Alingo source code and its original documentation are available under [Apache-2.0](LICENSE). Bundled acoustic artifacts have their own terms. The [third-party notices](THIRD_PARTY_NOTICES.md) identify the artifacts and point to the upstream model licenses.
