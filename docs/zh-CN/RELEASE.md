# 发布准备

[English](../RELEASE.md) · [中文文档目录](README.md)

当前版本为 `0.1.1`，Git 标签为 `v0.1.1`。

1. 在干净目录安装对应配置，检查首次设置、语音输入、转写和播放，再运行[前后端测试](../../CONTRIBUTING.md#checks)。
2. 执行 `uv run --no-project --python 3.11 python scripts/package-release.py`。在 `.release/` 获取源码 ZIP 与校验文件。解包检查 [README](../../README.zh-CN.md)、[许可证](../../LICENSE)和[模型清单](../../models/manifest.json)。
3. 提交源码并推送对应版本标签。以[发布说明](../../RELEASE_NOTES.md)建立 GitHub Release，上传源码 ZIP 和 SHA-256 文件。
4. 解包前可执行 `shasum -a 256 -c alingo-v0.1.1-source.zip.sha256` 校验附件。

打包脚本收录源码、文档、测试、依赖锁和随包分发的小型声学制品。首次安装会从公开来源获取其余模型。[GitHub 发布管理](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository)
