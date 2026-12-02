# 多语种语音断句与会议识别

## 声学断句

浏览器持续发送 16 kHz PCM。WebRTC VAD 先检测开口，停顿 500 ms 后在后台预测本轮是否结束。频谱、响度、音高和浊音比例分别取最近及更早的窗口，并计算窗口间变化。已预训练的 Smart Turn v3.2 CPU 编码器读取最多 8 秒音频并保持冻结。训练程序将它的输出与 37 个统计特征融合，重新训练 16 个隐藏单元的判别层。各语言使用同一模型。高分时可以提前转写，实际提交仍由静音时长和续说逻辑控制。选择 `ALINGO_VAD_PREDICT_ENDPOINT=false` 可关闭预转写。[Smart Turn v3.2 模型](https://huggingface.co/pipecat-ai/smart-turn-v3/tree/f766f81d3cfdf7737ac64aad813d91bbfd56bf93)

训练使用 23 种语言的 2,277 个原始窗口及 564 个增益、噪声增强窗口。449 个验证窗口用于选择结构，并以各验证语料的继续说话误预转写率约 10% 校准统一阈值。1,620 个留出窗口覆盖 24 种语言，其中泰米尔语通话只用于测试。各语言的样本量分布在评估 JSON 中。ASCEND 留出集有 2 位未参与训练的说话人，泰米尔语窗口来自 5 个留出电话。Pipecat 样本沿用上游训练和测试分片，本地验证按样本 ID 切分。Pipecat 包含真人和合成音频。[Pipecat 训练集](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-train/tree/a6f945a) · [Pipecat 测试集](https://huggingface.co/datasets/pipecat-ai/smart-turn-data-v3.2-test/tree/c195b72) · [ASCEND](https://huggingface.co/datasets/CAiRE/ASCEND/tree/8373177a94199e0dfb50c480f3cef49aae9a88b0) · [Tamil EOT](https://huggingface.co/datasets/santhosh-005/tamil-eot/tree/f498831)

| 留出窗口指标 | 第一版 | 多语种融合 |
|---|---:|---:|
| 平衡准确率 | 50.8% | 68.3% |
| 真结束能提前转写 | 13.3% | 40.4% |
| 停顿后续说却提前转写 | 11.7% | 3.8% |

在本机对 48 条保留片段做 CPU 单线程预热后计时，融合模型中位 37.14 ms，P95 为 40.61 ms，包含特征提取。实测英语回放触发了提前转写，并完成本地回复。窗口分类指标衡量对已有语音结束的预测，开口漏检和端到端时延需要独立评价。[多语种评估 JSON](turn-endpoint-multilingual-evaluation.json)

## 后续应用与历次实验

当前私聊和房间都会先评估候选语音的质量。会议发言通过判定后入档，再按发言对象和上下文决定是否开口。当前声纹方法结合 CAM++ 与 WeSpeaker。实时分段、重叠分离、语义检索和阈值见[说话人分离实现](../docs/zh-CN/MEETINGS.md)及[语义轮次](../docs/zh-CN/TURN_TAKING.md)。

早期声纹校准使用冻结的 ECAPA-TDNN。ASCEND 训练、验证和测试分组分别有 18、3、2 位说话人，比较窗口为 1 秒或 2 秒。一次两位留出说话人的无静音拼接中，实际边界为 2.0 秒，预测为 2.2 秒。该结果使用当时的 ECAPA-TDNN 路线。[早期报告](room-speaker-evaluation.json) · [当前混合会议实验](meeting-hybrid-evaluation.json)

## 复现与授权

从上面的固定版本下载 Parquet 和 ASCEND 的 `waves.tar.bz2`。从 Pipecat 训练分片 `data/train-00000-of-00083.parquet` 读取 row groups 0–18，从测试分片 `data/train-00000-of-00010.parquet` 读取 row groups 0–9。对 Tamil EOT 的 `data/test-00000-of-00001.parquet` 只取头 450 条。可用 PyArrow 的 `ParquetFile.read_row_groups` 和 `iter_batches` 提取，分别写成 `smart-train.sample.parquet`、`smart-test.sample.parquet`、`tamil-test.sample.parquet`，同时在同目录写下对应的 `*.groups.json` 行组索引数组。

```sh
mkdir -p data/endpoint-multilingual
uv run --locked --extra endpoint-training python scripts/train-multilingual-endpoint.py /absolute/path/to/subsets \
  --ascend-archive /absolute/path/to/waves.tar.bz2 \
  --ascend-labels models/turn-endpoint-labels.csv \
  --encoder backend/alingo/services/smart-turn-v3.2-cpu.onnx \
  --features-cache data/endpoint-multilingual/features.npz \
  --model backend/alingo/services/turn_endpoint_multilingual.json \
  --report models/turn-endpoint-multilingual-evaluation.json
```

Pipecat 训练与测试音频及 Tamil EOT 按 CC BY 4.0 授权，ASCEND 及用它拟合的判别层权重按 CC BY-SA 4.0 分发。Smart Turn 权重按 BSD 2-Clause 授权，SHA-256 为 `2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f`。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) · [Smart Turn 许可证](../backend/alingo/services/smart-turn-LICENSE.txt)
