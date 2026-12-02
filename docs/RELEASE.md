# Preparing a GitHub release

[Documentation](README.md) · [简体中文](zh-CN/RELEASE.md)

The current repository version is `0.1.1`. The public Git tag is `v0.1.1`.

1. Run the [backend and frontend checks](../CONTRIBUTING.md#checks). Install the chosen profile in a clean directory and verify the setup screen and microphone flow.
2. Run `uv run --no-project --python 3.11 python scripts/package-release.py`. The command writes a source ZIP and checksum under `.release/`. Unpack the archive and check the [README](../README.md), [license](../LICENSE) and [model inventory](../models/manifest.json).
3. Commit the source tree to the GitHub repository and push the matching version tag. Create a GitHub release with the contents of [RELEASE_NOTES.md](../RELEASE_NOTES.md).
4. Attach the source ZIP and its SHA-256 file to the release. GitHub also generates source archives from the tag. A recipient can verify the attached archive with `shasum -a 256 -c alingo-v0.1.1-source.zip.sha256`.

The packaging script includes release documentation, source, tests, dependency locks and inventoried small acoustic artifacts. User data, development caches and separately downloaded models stay out of the source ZIP. The installer retrieves dependencies and runtime models after extraction. [GitHub release management](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)

## v0.1.0 verification

The source package was tested on Apple silicon with macOS 26.4.1, Python 3.11.9, Node.js 24, and pnpm 11.18.0. The clean core installation downloaded the Whisper and meeting model files and pulled the public Qwen3 4B model. A Mandarin WAV replay completed recognition, response generation, and playback audio generation. The full installer created a separate audio environment and converted the three-output separator. Its inference checks used upstream-verified local model files. Both neural voice routes generated 24 kHz audio. The ZIP includes a running screenshot with fictional meeting data.
