# 第一版断句模型

当前语音流程使用[多语种断句模型](turn-endpoint-multilingual.md)。

在会话里开启「持续对话」后，浏览器每 20 ms 发送一帧 16 kHz 单声道 PCM。WebRTC VAD 根据多频带能量检测开口，服务端保留开口前的音频。默认静音阈值为 900 ms。句尾音高与响度呈现继续说话的迹象时，阈值延长 350 ms。转写期间保持录音，已经提交的语音可以和紧接着的续说一起重新转写。

断句预测器使用 12 个响度、频谱和音高特征。连续静音 500 ms 后，它检查停顿前 600 ms 的声音。评分达到验证集选出的阈值时，服务端先启动本地转写。用户续说会取消预转写。达到断句时长才提交语音，随后由语义模型决定是否回答。可将 `ALINGO_VAD_PREDICT_ENDPOINT` 设为 `false` 关闭预转写。

## 数据与标记

训练语料使用 Holy Lovenia 等人的 ASCEND 普通话及中英混合自然对话。按语料的原始说话人划分训练、验证和测试。人工语音片段时间戳用于生成两类标签。后续由另一人接话的片段标为轮次结束。同一人短暂停顿后继续说的片段，以及单个片段内出现的自然停顿，标为继续说话。这些标签描述可观察的接话行为。标记表包含片段标识、停顿位置、时长和数值特征。语料和基于它生成的标记与模型权重采用 CC BY-SA 4.0。[ASCEND 数据与授权](https://huggingface.co/datasets/CAiRE/ASCEND/tree/8373177a94199e0dfb50c480f3cef49aae9a88b0) · [论文](https://aclanthology.org/2022.lrec-1.788/) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)

## 复现

把 ASCEND 指定版本的 `waves.tar.bz2`、`train_metadata.csv`、`validation_metadata.csv` 和 `test_metadata.csv` 放在同一目录。用评估 JSON 的 `max_clips` 复现所用样本数。

```sh
uv run --locked python scripts/train-endpoint-model.py /absolute/path/to/ASCEND \
  --max-clips NUMBER_FROM_REPORT \
  --labels models/turn-endpoint-labels.csv \
  --model backend/alingo/services/turn_endpoint_model.json \
  --report models/turn-endpoint-evaluation.json
```

## 计时

`input.committed` 提供静音时长、断句评分和是否已启动预转写。`asr.final` 提供提交后的转写等待和语义轮次判断耗时。`scripts/e2e-realtime-smoke.py` 按实时速度回放 WAV，同时记录首段回复音频到达时间。评估 JSON 里的提前量以 900 ms 静音基线计算，衡量本地转写可以提前启动多久。端到端时间还取决于转写、语义判断、回复生成和语音合成。
