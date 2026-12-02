# 安装与运维

[English](../INSTALL.md) · [中文文档目录](README.md)

按 [快速开始](../../README.zh-CN.md#快速开始) 安装 Apple 芯片 Mac 所需的工具。将解压后的目录保留在固定位置。安装脚本会创建 Python 环境并构建网页，服务运行时会使用这两个目录。

## 首次安装

```sh
bash scripts/bootstrap-macos.sh
bash scripts/start-local.sh
```

默认 `--full` 安装 Whisper、Qwen3、辅助转写、神经语音合成和语义检索模型，并自动把三路重叠分离权重转换为 ONNX。`--core` 使用原生 macOS 语音，仍提供 Whisper、Qwen3、共享麦克风声纹和双路分离。需要恢复下载时重复运行原命令。固定的单文件下载会先做 SHA-256 校验。Hugging Face 多文件快照按固定提交下载，必需文件齐备后写入完成标记。Ollama 将语言模型放在它自己的缓存目录。[模型清单](../../models/manifest.json)

安装完成后，打开 [本机网页](http://127.0.0.1:8870/) 创建管理员账号。首次设置要求密码长度至少十位。每个会场至少选一支共享麦克风。个人成员用独立账号登录后选择个人设备。想从轻量版升级到完整版时，先停止服务，再用默认安装命令完成下载。

## 界面和语音语言

macOS、Linux 和 Windows 上的浏览器都可使用英语或简体中文界面。默认「跟随系统语言」，使用浏览器报告的首选语言。首次打开时，如果检测失败或该语言暂无翻译，界面采用英语。可在首次设置或「设置 → 账户 → 界面语言」固定显示语言，并随账号保存。安装章节中的 Mac 要求适用于运行后台的主机。

「对话语言」独立于界面设置。可使用自动识别，也可选择 Whisper 多语言模型支持的语种。自动模式会用本轮检测到的语言引导语音回复。可用音色取决于合成模型或 macOS 已安装的音色。

## 数据路径与日志

| 内容 | 默认位置 |
| --- | --- |
| 数据库、加密音频、模型缓存 | `data/`，可导出 `ALINGO_DATA_DIR` 另设目录 |
| Ollama 权重 | Ollama 的 `OLLAMA_MODELS` 目录 |
| API 日志 | `tmux capture-pane -pt alingo-api -S -80` |
| 音频工作进程日志 | `tmux capture-pane -pt alingo-audio -S -80` |
| 运行状态 | `bash scripts/local-status.sh` |

`bash scripts/stop-local.sh` 停止 API 和音频工作进程。Ollama 可以继续供其他本地应用使用。如果是安装脚本启动的 Ollama，日志位于 `alingo-ollama` 的 tmux 会话。模型拉取后，默认服务可以在本机离线处理推理。选用远程模型供应商时，授权范围内的上下文会发送到该供应商。

### Other devices

浏览器麦克风需要可信的安全上下文。主机本机可使用回环地址。其他设备应通过同一个可达域名和可信 HTTPS 证书访问。反向代理只需转发到 API 的回环端口 `8870`，并支持 WebSocket。默认的 [Caddy 配置](../../Caddyfile) 展示了内部证书部署。

复制 [.env.example](../../.env.example) 为 `.env` 后，将 `ALINGO_ALLOWED_ORIGINS` 加入客户端实际访问的 HTTPS 地址，再设 `ALINGO_COOKIE_SECURE=true`。通过受信任的 HTTPS 地址后登录。保持音频工作进程、Whisper 和 Ollama 的内部端口在回环地址上。使用 Caddy 内部 CA 时，每台参与设备需要信任该 CA。

### Upgrade

停止应用，备份整个 `data/` 目录。备份需要包括本机密钥或对应系统钥匙串条目。把新版本解压到独立目录，执行安装命令后，将原数据目录迁移或通过 `ALINGO_DATA_DIR` 指向原位置。用同一 macOS 用户启动，以便继续使用原有密钥。启动时会检查数据库版本，必要时生成迁移前备份。验证历史记录后再清理旧目录。
