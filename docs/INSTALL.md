# Installation and operation

[Documentation](README.md) · [简体中文](zh-CN/INSTALL.md)

Install the prerequisites for an Apple silicon Mac in the [quick start](../README.md#quick-start). Keep the unpacked installation in a stable directory. The startup scripts use the Python environments and web build generated there.

## First installation

```sh
bash scripts/bootstrap-macos.sh
bash scripts/start-local.sh
```

The default `--full` profile installs Whisper, Qwen3, a second speech recognizer, neural voices, and semantic search models. It converts the three-output speech separator to ONNX on your Mac. The `--core` profile uses macOS voices and includes Whisper, Qwen3, room voiceprints, and two-output separation. Rerun the same command to retry an interrupted download. The installer checks SHA-256 for pinned single-file downloads and marks Hugging Face snapshots ready once the required files are present. Ollama stores its weights in a separate cache. [Model inventory](../models/manifest.json)

Open [the local app](http://127.0.0.1:8870/) and create the first administrator account with a password of at least ten characters. In a hybrid room, select **Shared microphone** for a microphone used by multiple people. Each participant using a separate device can sign in and select **Personal device**. To add the full models after installing core, stop the services and rerun the installer with the default profile.

## Interface and speech languages

The interface supports English and Simplified Chinese in browsers on macOS, Linux, and Windows. **Use system language** is the default and follows the preferred language reported by the browser. A missing or unsupported language uses English on first open. Choose a fixed language during setup or under **Settings → Account → Interface language**. Account preferences are saved across sign-ins. The Mac installation requirements apply to the host running the backend.

**Conversation language** is a separate setting. Choose **Detect automatically** for speech in different languages, or select a language supported by the multilingual Whisper model. The selected language guides recognition and replies. Automatic spoken replies use the language detected for the turn. Voice availability depends on the synthesis model or the voices installed on macOS. [Voice turns](TURN_TAKING.md) · [Model inventory](../models/manifest.json)

## Data paths and logs

| Item | Default location |
| --- | --- |
| Database, encrypted audio, and model caches | `data/`. Export `ALINGO_DATA_DIR` to use another directory. |
| Ollama model weights | Ollama's `OLLAMA_MODELS` directory |
| API logs | `tmux capture-pane -pt alingo-api -S -80` |
| Audio worker logs | `tmux capture-pane -pt alingo-audio -S -80` |
| Service status | `bash scripts/local-status.sh` |

`bash scripts/stop-local.sh` stops the API and audio worker. Ollama can continue serving other programs. If the installer started Ollama, its logs are in the `alingo-ollama` tmux session. Once the models are available, local inference can run offline. When a remote model provider is selected, it receives the context authorized for that session.

## Other devices

Browsers require a secure context for microphone access. The host browser can use the loopback address. Other devices should connect through a common hostname with trusted HTTPS. Use a reverse proxy that supports WebSocket and forwards to the loopback API on port `8870`. The [Caddy example](../Caddyfile) uses an internal certificate authority.

Copy [.env.example](../.env.example) to `.env`, add the client HTTPS origin to `ALINGO_ALLOWED_ORIGINS`, and set `ALINGO_COOKIE_SECURE=true`. Sign in through the HTTPS address. Keep the audio worker, Whisper, and Ollama on loopback. With Caddy's internal certificate authority, every participating device needs to trust that authority.

## Upgrade

Stop the services and back up `data/` along with the key material used to decrypt it. Unpack the new version in a separate directory and run setup there. Move the data directory or point the new installation to it through `ALINGO_DATA_DIR`. Use the same macOS user if the key is stored in Keychain. Startup checks the database version and creates a pre-migration backup when the schema changes. Check the transcripts and audio before removing the old directory.
