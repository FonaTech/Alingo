# 实验结果与复现

[English](../EVALUATION.md) · [中文文档目录](README.md)

断句测试使用 1,620 个留出窗口，其中 854 个在当前轮结束，766 个在停顿后续说。融合模型在 345 个真实结束窗口上提前启动转写，原始模型在 114 个窗口上启动。图 1a 使用各模型实际部署的阈值。测试覆盖 24 种语言，各语言样本数不同。[窗口计数、语言分组和预训练模型校验值](../../models/turn-endpoint-multilingual-evaluation.json)

![断句实验和受控重叠实验的柱状图](../assets/evaluation.svg)

**图 1　断句和重叠发言的留出样本结果。** **a** 为实测离线窗口指标。结束召回率的分母为 854 个真实结束窗口，误预转写率的分母为 766 个续说窗口。**b** 输入为独立人声加和形成的受控单路混音，每种说话人数有 3 例。每个输出组按最高绝对波形相关性分配参考声源，相关性至少为 0.50 才计入，并按声源去重。柱上分数为覆盖全部参考声源的样本数。命中率允许有额外输出组。[断句原始数据](../../models/turn-endpoint-multilingual-evaluation.json) · [混音原始数据](../../models/meeting-hybrid-evaluation.json)

## 指标定义

若 $N_E$ 个样本为结束，$N_C$ 个为继续，$n_E$ 和 $n_C$ 分别是两组中触发预转写的样本数，则

$$
\mathrm{recall}_{\mathrm{end}}=\frac{n_E}{N_E},\quad
\mathrm{FPR}_{\mathrm{preview}}=\frac{n_C}{N_C},\quad
\mathrm{BA}=\frac{1+\mathrm{recall}_{\mathrm{end}}-\mathrm{FPR}_{\mathrm{preview}}}{2}.
$$

FPR 指假阳性率，BA 指平衡准确率。误启动可以被续说取消。它衡量提前推理成本和取消频率，不能直接换算成误回复率。[时延边界和回合策略](TURN_TAKING.md)

## 声纹与计时

| 范围 | 数据 | 实测结果 |
| --- | --- | --- |
| 端点分类耗时 | Darwin arm64，单 CPU 线程，预热后 48 条窗口 | 融合特征与推理中位 37.14 ms，第 95 百分位 40.61 ms |
| 声纹异同性 | ASCEND 留出 2 位说话人、8 条录音。12 个同人对和 16 个异人对 | CAM++ 的受试者工作特征曲线下面积 0.9115，融合后 0.9375。最近邻正确数均为 8/8 |
| 多设备实时路径 | 两条共享麦克风连接和一条个人设备连接 | 三处录音汇总，个人设备保留账号标签，跨连接收到消息 |
| 上传转写路径 | 一条三人重叠合成录音 | 得到三条按人归属的记录 |

计时只涵盖特征提取和分类，语音采集与转写在其外。声纹测试只覆盖两位留出者。四说话人混音的三例均最多命中三位，说话人间音量差和真实混响仍需独立评估。[断句评估报告](../../models/turn-endpoint-multilingual-evaluation.json) · [房间评估报告](../../models/meeting-hybrid-evaluation.json)

较早的上传管线在 AMI 会议语料上处理了一段 21.2 分钟音频和一段 39.8 分钟视频。在人工标注的非重叠发言上，按 50 ms 网格和最优一对一说话人映射计分。这组记录适合核对长媒体导入，与图 1b 的受控单麦克风重叠实验使用不同口径。[长媒体评估数据](../../models/meeting-transcription-evaluation.json)

## 复现

端点训练脚本和固定语料版本见 [多语种断句复现](../../models/turn-endpoint-multilingual.md)。会议分离实验的参考匹配方法和分组结果记录在 [混合会议评估 JSON](../../models/meeting-hybrid-evaluation.json)。在独立测试实例上运行 [实时语音回放](../../scripts/e2e-realtime-smoke.py) 时，可从提交事件和首段回复事件提取各阶段时间。脚本需要空数据库和单声道 PCM16 WAV。

安装 Matplotlib 后可用 `python3 scripts/plot-evaluation.py` 从两份 JSON 重新绘图。图中柱高按原始值计算，标签四舍五入到一位小数或显示原样本计数。
