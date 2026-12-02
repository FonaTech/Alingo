# Alingo

Alingo runs a voice assistant and a searchable meeting transcript on your Mac. It listens for natural pauses, decides when to reply, and preserves who said what when people share a microphone or join from separate devices.

[简体中文](README.zh-CN.md) · [Technical documentation](docs/README.md) · [Release notes](RELEASE_NOTES.md) · [Apache-2.0](LICENSE)

![Alingo running in a demo meeting with speaker labels, capture locations, and an action-item summary](docs/assets/alingo-room.png)

The running application with fictional meeting data.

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

Open [Alingo on this Mac](http://127.0.0.1:8870/) and create the first administrator account. In a private chat, enable continuous conversation (持续对话) and grant microphone access. In a room, select **Personal device (个人设备)** or **Shared microphone (共享麦克风)**. Room settings (会话设置) also accept an audio or video upload for speaker-attributed transcription and follow-up questions.

| Installer | Included |
| --- | --- |
| `bash scripts/bootstrap-macos.sh` | Whisper, the Qwen conversation model, a second speech recognizer, neural voices, speech separation, and semantic search |
| `bash scripts/bootstrap-macos.sh --core` | Whisper, the Qwen conversation model, macOS voices, voiceprints, and two-output speech separation |

Use `bash scripts/local-status.sh` to check the services and `bash scripts/stop-local.sh` to stop the app. The [installation guide](docs/INSTALL.md) covers network access, multiple devices, updates, and logs.

## Meetings

Each browser in a hybrid room chooses its own capture mode. Personal devices identify speakers by account. Shared microphones use acoustic segmentation and room voiceprints. A room transcript can retain human discussion while the assistant waits for a direct request. The assistant uses the transcript to answer questions and identify action items, owners, and deadlines.

Speech separation can recover simultaneous speakers within one recording. Close voices, room echo, and four or more concurrent speakers can still produce attribution errors. Review speaker labels before using the transcript as a formal record. See the [measured results](docs/EVALUATION.md) and [speaker-separation implementation](docs/MEETINGS.md).

## Development and license

The [contribution guide](CONTRIBUTING.md) lists the test commands. The [technical documentation](docs/README.md) links to the runtime, mathematical definitions, and evaluation files.

Alingo source code and its original documentation are available under [Apache-2.0](LICENSE). Bundled acoustic artifacts have their own terms. The [third-party notices](THIRD_PARTY_NOTICES.md) identify the artifacts and point to the upstream model licenses.
