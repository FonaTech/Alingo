# 会议录音转写

新房间默认使用混合收音。旧房间可由房主在「会话设置 → 收音方式」切换为混合收音。入会成员在输入框上方为当前浏览器选择「个人设备」或「共享麦克风」，并可填写收音地点。每个浏览器独立记住选择。个人设备按登录账号署名，共享麦克风把检测到的人声分轨并按声纹署名。房间成员实时看到带地点的同一份转写。

在「会话设置 → 导入会议录音或视频」上传带音轨的媒体。任务在本机后台运行，页面可以关闭，服务重启后会继续处理待完成的任务。默认单文件上限 512 MiB，音轨最长两小时。完成后可以下载包含时间和发言者的全文，或直接在房间提问。视频只提取第一条音轨。上传的临时媒体会在任务结束后清理，是否保留加密的分段音频沿用房间设置。

会议分段使用 Sherpa-ONNX、Pyannote Segmentation 3.0 和中英 CAM++ 声纹。系统对低音量录音补偿增益，保留分段模型漏掉的有声片段，在较近的低能量位置拆分长音频供转写。实时流程按采样位置维护同一发言者的上下文，通常把间隔不超过 2.2 秒的相邻片段接到同一条消息。在证据不足时显示「未辨识发言者」。重叠发言的归属仍需人工核对。[Sherpa-ONNX 分段模型](https://k2-fsa.github.io/sherpa/onnx/speaker-diarization/models.html) · [3D-Speaker](https://github.com/alibaba-damo-academy/3D-Speaker)

短暂停顿和无缝接话由说话人分段处理。当同一音轨检测到重叠，SepFormer 和 Conv-TasNet 对混音估计独立人声。系统检查每一路对原混音的贡献，再判断残余音轨是否有足够证据继续拆分。多设备的音轨从接收起独立处理。声纹匹配结合同一发言者的多份可靠样本，以及 CAM++ 和 WeSpeaker 两种签名。原来的 CAM++ 档案可从已有签名匹配，并在高置信度时增加详细签名。高度重叠、回声和声线接近时的分离与归属仍可能需要核对。[SepFormer](https://huggingface.co/speechbrain/sepformer-whamr16k) · [ONNX 转换](https://huggingface.co/codebucketsolutions/sepformer-whamr16k-onnx/tree/9e2bd8ea10824394f796a1a5229a0478dce3d119) · [三路 Conv-TasNet](https://huggingface.co/JorisCos/ConvTasNet_Libri3Mix_sepclean_16k/tree/4d2ee438cee8cc31708770028ab2332287da4f01) · [混合收音与声纹实验](meeting-hybrid-evaluation.json)

已有加密音频的旧会议可通过 `scripts/repair-room-transcript.py` 重整。脚本默认只检查数量，加上 `--apply` 才会生成新版记录并切换该房间的收音方式。旧录音和旧消息留在原会话中，原始分片可通过会话消息接口的 `originals=true` 参数查看。旧版时间戳来自转写写入时间，重建的录音时间为近似值。

在另一台设备初始化时使用 `uv sync --locked`、现有音频服务依赖、FFmpeg 和 `scripts/download-meeting-models.sh`。脚本从发布源下载并校验模型。要在新设备生成三路模型，可将 `ALINGO_EXPORT_PYTHON` 指向装有 Torch、Asteroid 和 ONNX 的 Python，再运行下载脚本。三路模型作者在模型页的元数据和归属文字中列出了不同版本的 CC BY-SA。安装脚本下载原检查点，在本机转换。发布包不分发转换后的权重。[第三方许可说明](../THIRD_PARTY_NOTICES.md)[会议实验结果](meeting-transcription-evaluation.json)
