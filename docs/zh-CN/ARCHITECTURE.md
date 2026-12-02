# 运行架构

[English](../ARCHITECTURE.md) · [中文文档目录](README.md)

浏览器使用 AudioWorklet 读取麦克风，并把单声道有符号 PCM16 帧发送到 FastAPI 的 WebSocket。服务为每条连接维护缓冲和录音状态。混合房间可以同时接收几条设备音轨，随后将带时间和发言归属的消息写入同一个房间。

```mermaid
flowchart LR
    B["浏览器 · React + AudioWorklet"] <-->|"WebSocket · PCM 与事件"| A["API · FastAPI"]
    B <-->|"HTTP · 设置、历史、上传"| A
    A --> E["开口检测 / 断句 / 房间分轨"]
    E --> W["本机音频工作进程"]
    W --> H["whisper.cpp / MLX ASR"]
    H --> P["文本清洗 / 轮次判断"]
    P <-->|"结构化判定 / 回复生成"| L["本机 Ollama"]
    P --> D[("SQLite · 会话与发言")]
    D --> R["会议检索 / 知识库"]
    R --> L
    L --> T["MLX 或 macOS 语音"]
    T --> B
```

图 1　音频、消息和模型的进程边界。ASR 指自动语音识别。上传会从 HTTP 进入后台任务，并使用与实时会议相同的说话人分析。

## 会话和进程

| 组件 | 默认绑定 | 实现 |
| --- | --- | --- |
| Web 页面、API 与 WebSocket | `127.0.0.1:8870` | [main.py](../../backend/alingo/main.py)、[api.py](../../backend/alingo/api.py)、[realtime.py](../../backend/alingo/realtime.py) |
| 音频工作进程 | `127.0.0.1:8771` | [audio_worker.py](../../backend/alingo/audio_worker.py) |
| Whisper 推理服务 | `127.0.0.1:8772` | 音频工作进程启动，具备命令行备用转写 |
| Ollama | `127.0.0.1:11434` | [模型供应商](../../backend/alingo/services/providers.py) |
| 数据库与音频制品 | `data/` | [db.py](../../backend/alingo/db.py)、[assets.py](../../backend/alingo/services/assets.py) |

音频转写支持 Whisper 和 Qwen3-ASR 候选。服务使用 Unicode 文本清洗去除空白标记和非语音占位符，再根据候选一致性、来源权重和增量转写证据排序。轮次模型可以轻度纠正候选文本，输出文本仍须满足与候选的相似度和长度检查。[候选融合](../../backend/alingo/services/transcription.py)

助手生成文本时，服务按标点和长度切出可朗读片段。音频工作进程按语言和可用模型选择合成路线。完整版支持 Chatterbox 和 OmniVoice。核心版使用 macOS 系统语音。语音对话的回复流与会话状态通过带类型的 JSON 事件发送，可播放片段使用二进制音频。[回复流](../../backend/alingo/realtime.py) · [合成实现](../../backend/alingo/audio_worker.py)

## 事件与存储

| 事件 | 接收方用途 |
| --- | --- |
| `audio.start` | 声明采样率、连续录音和当前设备的收音策略 |
| `input.committed` | 记录音频提交原因、静音时长与声学预测 |
| `asr.pending` | 展示暂存文本并等待续说 |
| `asr.ignored` | 结束低质量或背景语音的处理 |
| `asr.final` | 接收发言、归属和各阶段耗时 |
| `room.message` | 向同房间的其他连接同步已持久化消息 |
| `response.started` / `response.completed` | 呈现流式回答、来源和完成状态 |

SQLite 开启预写日志和外键检查。私聊、房间和系统资料按授权范围读取。密码使用 Argon2 哈希。AES-GCM 保护音频制品、声纹和受支持的秘密字段。SQLite 中的普通转写和索引仍可由能读取数据库文件的人访问。安装目录和备份的权限决定了这些数据的本机边界。[存储模型](../../backend/alingo/models.py) · [密钥和会话](../../backend/alingo/security.py)
