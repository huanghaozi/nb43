---
license: apache-2.0
language:
- zh
- en
base_model:
- Nanbeige/Nanbeige4.3-3B
- Nanbeige/Nanbeige4.3-3B-Dflash2
base_model_relation: quantized
tags:
- gguf
- nanbeige
- dflash2
- cpu
- arm64
- speculative-decoding
---

# Nanbeige4.3-3B G256 与 DFlash2

适配 [nb43 CPU 推理工具](https://github.com/huanghaozi/nb43) 的第三方本地量化。来源为 Nanbeige LLM Lab 的 [主模型](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) 与 [DFlash2 官方 GGUF](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF)。各文件均为修改版。许可和来源见 LICENSE、NOTICE。

| 文件 | 用途 | 字节 |
|---|---|---:|
| main-G256.gguf | 已校准的目标模型，部分量化权重采用 G256 共享比例 | 2349956320 |
| draft-G256.gguf | 配对的 5 层 DFlash2 草稿模型，不能单独回答问题 | 495264992 |
| coarse-384.bin | 可选的秩 384 词表候选筛选矩阵，仅配合本仓库主模型 | 69182464 |

G256 在选定的 Q4_0 线性层上让连续八个 32 元素块共享一个半精度比例。磁盘仍保留 GGUF 的块格式，运行时可无损重排这些块。量化本身有精度损失。语言模型头和词嵌入不假定共享同一格式。主模型来自本地 BF16 转换和校准，草稿由官方 BF16 GGUF 再量化。筛选矩阵由输出权重和激活统计拟合，格式为配套程序专用。

建议直接使用配套启动器下载和检查 SHA-256，或手动下载三项并核对 SHA256SUMS。普通推理程序对 Nanbeige 和 DFlash2 的支持存在差异。启用候选预筛选或允许近似接受草稿都可能改变回答。模型可能产生事实错误、重复或计算错误。此处没有针对实际双节点主机的整模型吞吐承诺。

This is an unofficial quantized derivative. The target, draft and optional low-rank shortlist are intended for the linked CPU runner. A draft block contains one anchor and up to seven proposed positions. Acceptance depends on the prompt and verification policy. Use generated, committed tokens when measuring throughput.

## 可选的 T32 权重

[T32 发布页](https://github.com/huanghaozi/nb43/releases/tag/v0.1.6)提供 `t32-v1.bin` 的 11 个顺序分片。拼接后 1377644640 字节，SHA-256 为 `e1fb2075a5235d8a15d0342b17178cbb359f39039be1597f6995c0c257f72ee7`。该文件只含 22 个物理层的 154 张线性权重，格式见 [打包程序](tests/pack_t32.py)。需要配合上述 G256 主模型使用。其余参数、嵌入和输出头继续使用原文件。两轮计算都保留。

主模型的 BF16 权重直接进行带激活统计的量化。每连续 32 个值使用一个 binary16 比例和 32 个带符号的 3 位整数，包含比例时平均 3.5 位。修改后的权重使用原模型的 Apache-2.0 许可。精度和回答内容可能与 G256 有差异。

## 可选的轻量 MTP 预测头

[v0.1.13 发布页](https://github.com/huanghaozi/nb43/releases/tag/v0.1.13)提供 `mtp-v1.bin`，共 4,351,130 字节，SHA-256 为 `8c46a43dba80a133755b3a2691a770b54b94145f22800ed52514dc97da7362c7`。

该预测头是独立训练的实验模型，使用 Nanbeige4.3-3B 的 T32 桌面回放作为教师。教师在脚本内的通用合成问题上生成序列，训练使用 78,977 个位置，留出 6,080 个位置选择训练轮次和置信门槛。权重与模型修改沿用 Apache-2.0 许可。未修改主模型的词表、采样或 T32 文件。只使用 `m1` 或 `m2` 才会额外下载此文件。原始权重清单不包含这一新增文件，校验和见 v0.1.13 的 SHA256SUMS-release.txt。


### 连续验算用的第二版预测头

[v0.1.14 发布页](https://github.com/huanghaozi/nb43/releases/tag/v0.1.14)提供 `mtp-v2.bin`，共 8,677,658 字节，SHA-256 为 `de75000c26f44edc1a753af0f7112a55ba8ffffe9811a1c595765227555bf836`。仅 `u` 使用，沿用上述教师、合成数据划分和 Apache-2.0 许可。训练时从 T32 临时 GGUF 的输入词向量和输出矩阵提取词表特征。导出时将投影折入小头的词表，推理时无需额外的教师权重。主模型、T32 和词表保持不变。


### 第三版预测头

[v0.1.15 发布页](https://github.com/huanghaozi/nb43/releases/tag/v0.1.15)提供 `mtp-v3.bin`，共 8,973,338 字节，SHA-256 为 `ef8f464bf8263866914a14a93ddbf83ae3356911a658c4b5d5c7a884577b81f4`。`w`、`v`、`go` 和显式使用 `--v3` 的运行使用此文件。沿用相同的 T32 教师、合成数据和 Apache-2.0 许可。第三版使用独立归一化和额外的残差层，未修改主模型。


### 第四版预测头

[v0.1.19 发布页](https://github.com/huanghaozi/nb43/releases/tag/v0.1.19)提供 `mtp-v4.bin`，共 8,973,338 字节，SHA-256 为 `6025b0912ea1c6108b483411f1406dde96bdaf47da8c2c8250c3c308750002a8`。继承 v3 文件格式、384 维隐藏层、4,096 个候选词和 Apache-2.0 许可。新增训练样本为脚本生成的合成指令和 T32 教师回复。训练使用 217,285 个位置。推理仍保留完整的主模型验收、重复惩罚和原有终止条件。默认用于 `run` 和 `check`，旧版对照用 `--v3`。
