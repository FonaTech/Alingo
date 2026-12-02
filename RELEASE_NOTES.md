# Alingo v0.1.1

## Languages

- The interface supports English and Simplified Chinese in browsers on macOS, Linux, and Windows. It defaults to the language reported by the browser and falls back to English. Save a fixed language under **Settings → Account**.
- Conversation language is independent of the interface. The bundled multilingual Whisper checkpoint offers 99 language options and automatic detection.
- The assistant uses the selected or recognized language to guide spoken replies. The macOS route now selects an installed voice that matches the requested language when available.
- The [multilingual room demo](README.md) shows English, French, and Spanish transcribed in the same meeting, with action items summarized in English.

## Documentation

- The English technical documents are primary, with paired Simplified Chinese pages under [docs/zh-CN](docs/zh-CN/README.md). The [README documentation directory](README.md#documentation) links directly to each topic.
- The [endpoint fusion formula](docs/TURN_TAKING.md#fusion-score-and-speculative-asr) now uses supported math commands. The same equation appears in both language editions.

## Upgrade

Keep a backup of the current data directory, then follow the [upgrade steps](docs/INSTALL.md#upgrade) in the new source directory. Existing accounts can change their interface language after sign-in. [Third-party notices](THIRD_PARTY_NOTICES.md)

## 中文摘要

新增英文和简体中文界面。macOS、Linux 和 Windows 浏览器默认跟随首选语言，检测失败或暂无翻译时用英语。对话语言单独设置，支持 Whisper 多语种识别及自动检测。英文是主文档，中文作为配套版本。README 新增直达目录，并修复了两种语言文档中的公式渲染问题。
