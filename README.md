# nb43 · Nanbeige4.3-3B 双 NUMA CPU 推理

一个面向 Linux ARM64 的单请求实验版。支持主模型独立生成和 DFlash2 推测解码，使用非思考模板。需要 ARMv8.6-A 级别 CPU，包含 FP16、DotProd、I8MM。SVE2 且向量长度为 128 位时，单位置 G256 矩阵自动选用固定宽度内核。其他向量长度回退到 NEON。只用 CPU。

[下载程序](https://github.com/huanghaozi/nb43/releases/tag/v0.1.2) · [GitHub 权重分片](https://github.com/huanghaozi/nb43/releases/tag/weights-v1) · [Hugging Face 完整权重](https://huggingface.co/huanghaozi/Nanbeige4.3-3B-G256-DFlash2-GGUF) · [模型来源与变更](WEIGHTS.md) · [SHA-256](SHA256SUMS) · [编译和验证](BUILD.md)

## 第一次运行

用普通用户进入有写权限且允许执行程序的目录，预留 4 GiB 磁盘。依赖 Python 3.9+ 和 GNU wget。若目录中已有同名脚本，请换一个新目录。无需 sudo、编译或安装 pip 包。

```sh
wget -nv https://github.com/huanghaozi/nb43/releases/download/v0.1.2/b.py
python3 b.py s
```

`s` 首次下载约 2.36 GB，校验后在节点 0 上用两个 CPU 对“你好”最多生成 8 个 token。首个允许使用的 CPU 留空。看到 `DONE` 后先看 SSH 是否正常、`VmSwap` 是否为 0。这里只检查模型能运行，输出很短，速度波动大。随时可按 Ctrl+C。检测到资源不足时会显示 `STOP`。不要通过 sudo 重试。

| 命令 | 用途 |
|---|---|
| `python3 b.py` | 只看系统状态，不下载、不执行推理 |
| `python3 b.py i` | 下载并校验全部三项权重和程序，不运行模型 |
| `python3 b.py s` | 单节点 2 线程，主模型，512 上下文，最多 8 token |
| `python3 b.py d` | 2+2 线程，默认严格 DFlash2，首次另下载约 495 MB |
| `python3 b.py 8` | 4+4 线程，严格 DFlash2 |
| `python3 b.py 16` | 8+8 线程，严格 DFlash2，需主动选择 |
| `python3 b.py 8 --single` | 相同 8 个线程全在节点 0，用于对照 |
| `python3 b.py 8 --plain` | 4+4 线程，主模型独立解码 |
| `python3 b.py 8 --fast` | 4+4 线程，近似加速，另需约 69 MB 筛选矩阵 |

每条命令只跑一次。请逐档观察，保持系统空闲。没有自动扫线程、并发请求、后台常驻或上传测试记录。若 SSH 卡顿，先停止，保留屏幕上最后几行。

## 从旧版升级和比较算子

已经运行过旧版时，在原脚本目录用另一个文件名下载。保留原有的 `b.py` 和 `c.py`。各版共用权重目录，新程序约 9 MB，脚本名 `d.py` 和本版 `b.py` 的内容完全相同。

```sh
wget -nv https://github.com/huanghaozi/nb43/releases/download/v0.1.2/d.py
python3 d.py p
```

已经单独测试过 16 线程、确认机器空闲的用户，可以选择以下对照。每次只选一项。每个命令默认最多生成 32 个 token。低接受率时，`f` 可能比 `p16` 慢。

| 命令 | 主模型解码和验证 |
|---|---|
| `python3 d.py p16` | 8+8 线程，主模型独立解码，使用分块激活量化 |
| `python3 d.py f` | 等同 `16 --fast`，8+8 线程，DFlash2 近似验收，可能改变输出 |
| `python3 d.py f --ref-head` | 仅将词表筛选恢复为原来的 8 个工作线程 |
| `python3 d.py f --ref-prep` | 仅恢复原始激活量化及打包方法 |
| `python3 d.py f --ref-prep --ref-head` | 同版程序中同时关闭两项算子改动 |

本版把适用的单位置和八位置激活按 256 个输入元素分块。八位置验证时，各线程各自完成整块的 Q8 量化与 I8MM 打包。在 16 线程的近似档，每两个线程共同处理原先一个词表分片。保留八个分片的阈值、采样方式与候选并集。权重与验收间距不变。程序不自动升档，不改系统设置。

- `WORK` 的 pack1、pack8 为分块准备次数，head16 为配对筛选调用次数。checked 为开发时逐块比对次数，正常运行是 0。
- `WINDOW full` 单独统计 7 个提议的完整轮次，`WINDOW short` 为提议数不足 7 的轮次。verify_ms、round_ms 为每轮平均验证耗时和总耗时。最终速度看 `DFLASH tps`。COARSE 计时在起草和验证内部，不能重复相加。
- `DIGEST` 为已提交 token ID 的非加密摘要，可比较相同配置和同一输入的短测。摘要相同无法证明回答正确。
- `pins` 从专用线程池连接后开始检查，跳过初始化试算。pin_bad 的第 i 位代表观察到的第 i 个工作槽与预期 CPU 不匹配。要同时检查观察总数与 workers 是否相等。

`p` 等同于 `d --plain`，只运行一次 2+2 线程主模型解码，默认 1024 上下文、32 个输出上限。以下是可单独使用的短命令，均不加载草稿。

| 命令 | CPU 布局 | 双节点重排区的页面策略 |
|---|---|---|
| `python3 d.py p` | 2+2 | 请求使用基础页 |
| `python3 d.py p --system-pages` | 2+2 | 遵循系统默认，保留分片 |
| `python3 d.py a` | 单节点 4 | 遵循系统默认 |
| `python3 d.py a8` | 单节点 8 | 遵循系统默认 |
| `python3 d.py p8` | 4+4 | 请求使用基础页 |
| `python3 d.py p16` | 8+8 | 请求使用基础页 |

本版在双节点模式下，只对新分配的 CPU 重排缓冲区内部整页调用 `madvise(MADV_NOHUGEPAGE)`，然后由两组 CPU 分别首次写入对应的权重分片。目的是让相邻分片有机会按基础页独立放置。没有修改宿主机透明大页设置、强制迁移或复制整份权重。系统不接受该提示时，保留原有的首次写入策略并记录错误码。使用 `--system-pages` 可隔离这一改动。比较不同 CPU 数量时请留意系统负载和短测试波动。

- `PAGES advice` 为请求成功数与请求次数。成功只表示内核接受了提示。未启用时显示 0/0。
- `huge_KiB` 是退出前整个进程的匿名大页总量，包括重排区以外的内存。读不到时为 -1。
- `pins` 为有效绑核匹配的工作槽数与观察到的槽数。每个工作线程在首次完整分片时检查一次。与 `workers` 对照。
- `LOCAL data / scale / head` 对应加载时量化数据、共享比例表、输出头各自的预期节点页数与抽样页数。每个触碰的区域取 8 页，跳过小于 64 KiB 的区域。0/0 表示没有有效样本。各项不代表运行期读流量。

## 输入与复现

```sh
python3 b.py d -p '为什么海水是咸的？'
python3 b.py 8 -f question.txt --ctx 4096 -n 128
```

文件是 UTF-8 的单条用户消息。无需自己套聊天模板。程序加上空的思考段，不插入解题提示。默认贪心解码，最近 64 个 token 的重复惩罚为 1.05。没有禁止重复的硬规则。普通档默认生成上限 32，可用 `-n` 选 1 到 512。上下文支持 512、1024、2048、4096、8192，包含输入、输出及 8 个保留位置。上下文过长会终止，不会静默截断。8192 是本版保护上限，未对所有长度进行质量验证。

默认 DFlash2 以一个锚点加最多七个提议为一块，要求草稿 token 与主模型本步选择一致。它是配套的草稿模型，区别于主模型内置的 MTP 预测头。量化、分块和不同计算顺序可能导致临界位置的 logits 变化。比较答案优先用 `--plain`。**`--fast` 会改变答案**，使用秩 384 的近似词表预筛选和 5.0 的 logit 差容限，不能混作严格模式的速度或质量。

默认从 GitHub 串行下载，每秒上限约 10 MiB，自动拼接。中断后重跑同一条命令，从完整且 SHA-256 正确的分片继续。可加 `--hf` 从 Hugging Face 下载整文件，失败后建议去掉该选项。程序始终从版本固定的 GitHub Release 下载。权重和程序保存在脚本旁的 `.nb43-<uid>` 私有目录，安装时检查每个新文件的完整 SHA-256，后续对未变化的权重使用缓存校验记录。重新执行 `i` 强制校验。下载脚本本身的校验值见 GitHub Release。

## 如何比较

固定题目、上下文和生成上限，只改变一个变量。可在同一档用 `--b1 neon` 对比 `--b1 auto`，或用 `--b1 legacy` 测试原有的临时展开路径。先用 `--plain` 观察 B1，再用带草稿的命令观察 B8。双节点要求 CPU 编号按节点连续分组，单节点对照需在保留最低编号 CPU 后仍有足够 CPU。没有足够 CPU 时程序会拒绝该档。

| 输出 | 解释 |
|---|---|
| `PLAN workers / split` | 绑定的 CPU 数及是否请求双节点分片 |
| `NUMA local / sampled` | 对重排区的页位置抽样。sampled=0 表示内核未返回可用结果，无法推断页位置 |
| `direct_b1 / flat_b8` | 走直接 GEMV 和 8 位置路径的调用计数，均非 token 数 |
| `FLAT saved / errors` | 理论减少的字节数以及回收失败次数。实际内存看 VmHWM |
| `RAM decoded` | Linux 进程峰值 VmHWM、当前 VmRSS 和 VmSwap，单位 KiB，不含启动器 |
| `PLAIN / DFLASH` | n 为输入 token，prefill 和 all 分别为预填充与解码秒数，net 为实际输出，tps=net/all。wall 另含加载和退出 |
| `n_drafted / n_accepted / span` | 提议数、接受数、每步实际提交 token 数。短输出和自然结束会影响结果 |

NUMA 按行分片，先由各节点 CPU 写入对应的私有重排区。分配策略、已有驻留页和内核自动平衡都可能改变实际归属。B8 的主要 G256 线性层使用 I8MM。4+4 档对较长的已确定前缀启用紧凑 KV 布局。8+8 档将每个 KV 头的计算分给两名工作线程并保留原始布局。切换 CPU 档时也可能切换注意力路径。合成矩阵微基准不能预测整模型速度。

## 运行保护

启动前要求可见内存余量至少 10 GiB，检查系统负载、可见 cgroup 层级及压力。工作进程降低优先级，限制 CPU 亲和性和 9 GiB 虚拟地址空间。每约 0.5 秒检查一次，RSS 达到 6 GiB、交换达到 32 MiB、余量低于 4 GiB、出现明显压力或相关 cgroup 计数增加时会停止。加载和推理共用 45 秒（s）、120 秒（普通短上下文）或 180 秒（4K/8K）超时。下载时间另计。启动器退出时子进程请求由内核终止。监控仅覆盖本进程和系统可见指标，无法保证其他服务或 SSH 始终可用。

模型文件与筛选矩阵按 Apache-2.0 分发，见 [NOTICE](NOTICE) 和 [许可](licenses/Apache-2.0.txt)。代码基于 [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/4a31d3ebe52d0c407e039e34224ac7d5c9cead70)，见 [MIT License](LICENSE) 与 [依赖许可](licenses)。
