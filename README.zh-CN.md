# Alingo

Alingo 在 Mac 本地运行语音助手，并生成可检索的会议记录。它会判断何时接话。多人共用一个麦克风或从各自设备加入时，会议记录会保留发言归属。

[English](README.md) · [技术文档](docs/README.md) · [发布说明](RELEASE_NOTES.md) · [Apache-2.0](LICENSE)

![Alingo 运行界面，显示发言者、收音地点和会议待办](docs/assets/alingo-room.png)

截图来自实际运行的应用，会议数据为演示示例。

## 快速开始

**运行环境** · Apple 芯片 Mac。本版在 macOS 26.4.1 上验证。使用原生 arm64 终端。首次安装需要联网并下载数 GB 的模型。完整安装建议预留约 15 GB，供模型缓存和构建文件使用。

安装 [Homebrew](https://brew.sh/zh-cn/) 后，在终端进入解压后的目录。如果缺少 Xcode 命令行工具，先运行 `xcode-select --install`，等待系统完成安装。

```sh
brew install uv node@24 cmake ffmpeg ollama tmux
export PATH="$(brew --prefix node@24)/bin:$PATH"
npm install --global pnpm@11.18.0
bash scripts/bootstrap-macos.sh
bash scripts/start-local.sh
```

安装脚本会构建前端，从公开来源下载对应模型，并通过本机 Ollama 拉取默认的 Qwen 模型。下载中断后，重新运行同一条安装命令。

打开 [本机 Alingo](http://127.0.0.1:8870/) 创建首个管理员账号。私聊打开「持续对话」并授予浏览器麦克风权限。进入房间后，按设备选择「个人设备」或「共享麦克风」。上传录音或视频可在「会话设置」中完成，转写后可以按人检索并追问。

| 安装方式 | 包含功能 |
| --- | --- |
| `bash scripts/bootstrap-macos.sh` | Whisper、Qwen、辅助语音识别、神经语音合成、多人分离及语义检索 |
| `bash scripts/bootstrap-macos.sh --core` | Whisper、Qwen、macOS 系统语音、声纹识别及双路重叠分离 |

使用 `bash scripts/local-status.sh` 查看运行状态，使用 `bash scripts/stop-local.sh` 停止应用。[安装与运维](docs/INSTALL.md) 说明了跨设备访问、升级和日志。

## 会议场景

混合房间允许每个浏览器各自选择收音方式。个人设备按登录账号署名。共享麦克风用声学分段和房间声纹标注发言者。会议成员之间的发言会入档，助手判断收到指派或提问后再回应。它能根据会议原话整理事项、负责人和期限。

同一轨中的重叠发言可尝试分离。相似声线、房间回声和四人以上同时说话时仍可能发生归属错误。作为正式会议记录使用前，请核对发言者标签。[声纹和分离实验](docs/EVALUATION.md) · [说话人分段实现](docs/MEETINGS.md)

## 开发和许可

[贡献指南](CONTRIBUTING.md) 包含测试命令。[技术文档](docs/README.md) 收录架构、公式和实验数据。

Alingo 源码与原创文档采用 [Apache-2.0](LICENSE)。附带的声学模型和数据制品适用各自许可。[第三方许可说明](THIRD_PARTY_NOTICES.md)
