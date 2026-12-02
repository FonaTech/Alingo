# Alingo technical documentation

Alingo combines audio capture, on-device speech processing and a local language model. Each stage keeps its own decision boundary. Acoustic prediction can start speech recognition early. A semantic planner decides who should speak next once recognition returns.

| Document | Contents |
| --- | --- |
| [Installation and operation](INSTALL.md) | First install, model profiles, startup, upgrades and HTTPS |
| [Architecture](ARCHITECTURE.md) | Process boundaries, WebSocket events and server data flow |
| [Voice turns](TURN_TAKING.md) | Resampling, acoustics, endpoint score, semantic decisions and latency |
| [Meetings](MEETINGS.md) | Segmentation, overlap, voiceprints, import and retrieval |
| [Evaluation](EVALUATION.md) | Measured figures, denominators and reproduction |
| [Model inventory](../models/manifest.json) | Model revisions and installation profile |
| [Third-party notices](../THIRD_PARTY_NOTICES.md) | Licenses and attribution |
| [Release preparation](RELEASE.md) | Local build, archive and GitHub release checklist |

[English quick start](../README.md) · [中文快速开始](../README.zh-CN.md)
