# 声学断句与语义轮次

[English](../TURN_TAKING.md) · [中文文档目录](README.md)

声学预测负责提前转写。语音活动检测（VAD）持续检查是否有人开口。提交音频后，语言模型再判断这句话的对象、完整度和下一轮归属。图 1 给出了这些阶段的交接。

```mermaid
stateDiagram-v2
    [*] --> Listen
    Listen --> Speech: 检测到开口
    Speech --> Preview: 私聊静音后得到高分
    Preview --> Speech: 用户续说
    Preview --> Commit: 到达提交条件
    Speech --> Commit: 静音或片段达到上限
    Commit --> Plan: 转写和上下文
    Plan --> Listen: 噪声或仅记录
    Plan --> Speech: 缓存并等待续说
    Plan --> Reply: 助手获得下一轮
    Reply --> Listen: 回复结束
    Reply --> Speech: 用户打断私聊播放
```

图 1　语音回合状态。预转写与正式提交之间可以继续接收音频。

## 音频帧、响度和音高

服务统一使用采样率 $f_s=16,000$ Hz。每帧时长 20 ms，所以每帧有 $320$ 个采样点，占 $640$ 字节。WebRTC VAD 判断有声后，服务将帧内去直流的幅度与配置阈值比较。设 $x[n]$ 是除以 $32768$ 后的 PCM 值，帧幅度定义为

$$
r=\sqrt{\frac{1}{N}\sum_{n=0}^{N-1}(x[n]-\bar{x})^2}.
$$

尾音音高使用 8 kHz 下的归一化自相关。服务取满足阈值的第一个局部峰 $\tau^*$ 来估计 $f_0=8000/\tau^*$。涨调与响度的组合只延长等待窗口。声调语言中的上扬可以出现在完整句末。[音频特征代码](../../backend/alingo/services/voice_activity.py)

前后两个 600 ms 语音窗口分别提取 12 个特征。每组使用 40 ms Hann 窗计算谱。频带 $\mathcal{B}$ 的能量比例定义为

$$
\phi_{\mathcal B}(i)=
\frac{\sum_{k\in\mathcal B}|X_i[k]|^2}
 {\max(1,\sum_{k\ge4}|X_i[k]|^2)}.
$$

能量窗之外的特征包括对数响度变化、音高变化和浊音帧比例。记最近和此前的特征为 $a,b\in\mathbb R^{12}$，此前窗口的可用时长比例为 $v\in[0,1]$。拼接向量为 $u=[a;b;a-b;v]\in\mathbb R^{37}$。[频带和时间窗](../../backend/alingo/services/turn_endpoint.py)

## 融合评分与提前转写

Smart Turn v3.2 读取最多 8 秒音频。波形归一化后转换为 80 通道对数 Mel 频谱，单线程 ONNX 推理给出 $p$。融合层把 $p$ 截到 $[0.001,0.999]$ 再取 logit，与 37 个统计特征拼接为 $z$。融合层计算

$$
d_j=\min\bigl(8,\max\bigl(-8,\frac{z_j-\mu_j}{s_j}\bigr)\bigr),\qquad
P_{\mathrm{end}}=\sigma\bigl(\tanh(dW+b)\,w+c\bigr).
$$

$\mu,s$ 为训练集的逐维位置和尺度，$W,b$ 为具有 16 个隐藏单元的参数。$w,c$ 为标量输出层参数，$\sigma$ 为 sigmoid。Smart Turn 发生加载或推理故障时，只有语音统计特征进入后备模型。[融合实现](../../backend/alingo/services/multilingual_endpoint.py) · [Mel 特征实现](../../backend/alingo/services/smart_turn.py)

私聊在连续静音达到 500 ms 时检查预转写。默认提交静音为 900 ms，尾音判为保留话轮时会再延长 350 ms。预测超过校准阈值可以开始 ASR，实际提交仍受停顿和续说控制。在房间内，音频直接交给分轨队列。[训练和校准](../../models/turn-endpoint-multilingual.md)

## 语义判断

轮次模型使用当前候选、最近十条消息、发言归属和助手是否正在参与交换。它返回语音质量、发言对象、完整度、下一轮归属以及是否回答了助手。应用根据这些字段约束后续行为。

| 证据 | 处理 |
| --- | --- |
| 空白标记或无词语声响 | 快速忽略 |
| LLM 高置信度噪声，或未对助手发出的模糊语音 | 忽略。门限为模型自评 0.80 |
| 有意义的房间讨论 | 入档，等待直接请求 |
| 私聊话语未完成，仍由用户掌握话轮 | 暂存，默认等待续说 1.8 秒 |
| 用户回应近期助手问题，或向助手提出清楚请求 | 进入生成和合成流程 |
| 明确对助手说话，语音内容仍难以辨认 | 请用户复述 |

0.80 是应用策略阈值，来自模型自评字段。端到端误判概率需要单独校准。房间规划超时后仍可记录能辨认的语音。[状态决策](../../backend/alingo/realtime.py)

## 时延测量

首段可播放回答的关键路径包括停顿判定、提交后剩余转写、轮次规划、首段生成和语音合成。可按下式标注测量边界。

$$
T_{\mathrm{first\ audio}} =
T_{\mathrm{pause}} + T_{\mathrm{ASR\ remaining}} + T_{\mathrm{plan}} +
T_{\mathrm{first\ segment}} + T_{\mathrm{TTS}} + T_{\mathrm{transport}}.
$$

模型预热和设备排队会计入各相应阶段。ASR 与停顿可重叠，因此式中使用提交后的剩余 ASR 时间。浏览器回放到首包还需单独记录播放器状态。[实测指标](EVALUATION.md) · [实时回放测试脚本](../../scripts/e2e-realtime-smoke.py)

## 转写候选的权重

设 $a_i$ 为候选 $i$ 与其他候选的平均文本相似度，$s_i$ 为它与实时暂存文本的相似度。比较前会统一大小写并去除非词字符。单候选取 $a_i=1$。缺少实时暂存文本时取 $s_i=a_i$。

$$
w_i = \frac{r_i (0.55 + 0.30 a_i + 0.15 s_i)}
 {\sum_j r_j (0.55 + 0.30 a_j + 0.15 s_j)} .
$$

固定先验 $r_i$ 对 Qwen3-ASR、Whisper 和其他来源分别取 0.54、0.46 和 0.42。语义模型可从候选中纠错。重建文本必须与至少一个候选的相似度达到 0.72，并通过长度和结构检查。合成的估计置信度适合会话分流，需要独立数据才能校准成错误率。[候选融合](../../backend/alingo/services/transcription.py) · [重建检查](../../backend/alingo/realtime.py)
