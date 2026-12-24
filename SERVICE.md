# NB43 常驻聊天服务

适用于双 NUMA 的 Linux ARM64 服务器，按 Debian 12、systemd 252、Python 3.11、GNU wget、sudo 和 GNU coreutils 设计。需要 FP16、DotProd、I8MM，两个节点各有 12 个可用 CPU，另预留最低编号 CPU。服务复用 T32 三位权重、MTP v4 和 v0.1.20 投影内核。每次候选都用主模型验算。T32 输出可能与 G256 不同。

## 安装或更新

在之前运行 `b.py`、`z.py` 或 `aa.py` 的目录，以原来的普通用户执行。安装器用这个账号读取已有缓存，写入系统文件和启动服务时调用 sudo。两个单元都指定 `User=root` 和 `Group=root`，不创建任何用户或组。部署前请检查代码和 [发布包校验值](https://github.com/huanghaozi/nb43/releases/download/v0.1.22/SHA256SUMS-release.txt)。

```sh
cd /storage/tmp
wget -q -O nb22.pyz https://github.com/huanghaozi/nb43/releases/download/v0.1.22/nb43.pyz
sha256sum nb22.pyz
python3 -I nb22.pyz install
```

程序从安装包旁的 `.nb43-<UID>` 中校验并复用已有文件，缺失时自动下载。首次安装会在 `/opt/nb43` 独立保存一份 root 所有的程序和权重，请为此预留 4 GiB 磁盘。无缓存时下载目录也需要约 4 GiB。默认配置启动前检查主机与 cgroup 可用内存，至少 11136 MiB，含 4096 MiB 基础余量、6336 MiB 长 KV 和 704 MiB 短 KV。内存按需触页，长输入另有工作区开销。请给其他负载留余量。系统启动无需联网，也不依赖临时目录。更新保留密钥、端口、主机和整理开关，将原先的 `NB43_CONTEXT=4096` 迁移到 `131072`，其他显式长度保留，会重启服务并中断正在生成的请求。

安装器执行 daemon-reload、enable、restart 和 is-active。模型、MTP 预测头和线程池常驻。完成所用缓存路径的预热并绑定端口后才通知 systemd 就绪。请求之间清空 KV 索引、预测状态、采样器和重复惩罚历史。客户端每次提交完整的对话历史。

## 启动时的内存整理

`nb43.service` 使用 `Wants` 和 `After` 先启动 `nb43-compact.service`。这个 oneshot 在 API 启动前向 `/proc/sys/vm/compact_memory` 写一次 1，记录前后的 buddyinfo 和部分 vmstat 计数。重新启动服务也会触发。运行中和每个请求前都不会整理，不清理页缓存，不改全局 THP、自动 NUMA 平衡或持久 sysctl。

这项操作影响全机所有内存区域，可能暂时增加其他负载的延迟。请安排空闲时段部署。接口缺失、只读、失败或超过 90 秒时允许 API 继续启动，查看整理单元日志判断结果。API 异常退出后等待 15 秒重启，10 分钟内最多启动三次。反复失败时先查日志。

```sh
sudo systemctl status nb43 --no-pager
sudo journalctl -b -u nb43-compact -u nb43 -n 100 --no-pager
curl -fsS http://127.0.0.1:8000/health
```

整理单元正常完成后可以显示 inactive。临时禁用可执行 `sudo touch /etc/nb43/skip-compact`，重新启用用 `sudo rm -f /etc/nb43/skip-compact`，下次启动生效。此开关不影响人工操作。对照时固定提示词、生成长度、温度和服务器负载，比较多次重启后的请求耗时和高阶空闲块。单次恢复无法单独证明碎片是唯一原因。日志中的 CHAT 耗时含分词、预填充和传输等待，与命令行 decode-only 统计口径不同。

## 核对程序和速度

```sh
curl -fsS http://127.0.0.1:8000/health
sudo python3 -I /opt/nb43/nb43.pyz compare
sudo journalctl -u nb43 -g 'Ready |DECODE |OPS |SPEED ' -n 16 -o cat --no-pager
```

`compare` 需要本机回环可访问服务，使用默认短 FP16 或全 FP16 配置。在空闲时运行，会临时另载入一份模型，依次执行三组 CLI 和本机 HTTP 测试。每组都用同一个二进制、同一条太阳系提示词、相同模板、FP16 KV、温度 0 和 32 个输出 token。它先核对 systemd 主进程的工作子进程 `/proc/<pid>/exe` 与安装包的 SHA-256，再核对两边输入长度、输出长度及文本。测试不重启服务，不整理内存。比较 `cli_median` 和 `service_median`，`ratio` 是后者除以前者。实际聊天的历史长度、采样、KV 精度、MTP 接受率可能不同。

* `SPEED decode_tps` 使用原生完整生成时间，含首次解码、验算、采样、管道及流式发送等待。`total_tps` 还包含分词、预填充，不含 HTTP 读入和最终封包。`http_total` 在客户端统计完整往返。普通 JSON 另有 `X-NB43-Decode-TPS` 响应头。启动预热单列 WARMUP。
* `ttft_ms` 计至首个生成 token。与 CLI 一样，最后一个输入 token 放在首轮解码。`prefill_tps` 分子为其余输入数，耗时含分词和清理索引。`pipe_ms` 含 Python 和套接字等待，`sample_ms` 统计采样。每一项已计入解码时间。
* `DECODE` 给出本次实际 KV 位宽、模型计算图总时长与每轮平均、最慢轮、超过 40 ms 的轮数、缺页、非自愿切换及累计内核态 CPU 毫秒。CPU 毫秒跨线程累加。系统抖动需与多次请求对照，计数本身不能证明内存碎片。
* `OPS` 给出预填充块数、打包注意力、共享 KV、双位置 I8MM 投影、融合 FFN、共读词表和 MTP 命中数。观察 `mm` 是否等于 `expected_mm`，每次双位置验算有 308 个投影。量化 KV 保留旋转，QKV 分开投影，`qkv=0` 时仍可命中 I8MM。短 FP16 请求保留原来的 QKV 合并。绑核通过 `DECODE pins=24/24` 确认。启动时 LOCAL 显示的是加载采样。
* `/health` 返回版本、总容量、长缓存和短缓存配置与默认采样参数。它不会返回密钥或对话内容。

## 客户端

默认地址 `http://127.0.0.1:8000/v1`，模型 ID 为 `nb43`。除 `GET /health` 外需要 Bearer 密钥。密钥位于 `/etc/nb43/api-key`，权限 0600，经 systemd 凭据文件传给服务，不通过命令行参数或日志传递。请勿在截图中展示密钥。

```sh
export OPENAI_BASE_URL=http://127.0.0.1:8000/v1
export OPENAI_API_KEY="$(sudo cat /etc/nb43/api-key)"
curl -fsSN "$OPENAI_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $OPENAI_API_KEY" -H "Content-Type: application/json" \
  -d '{"model":"nb43","messages":[{"role":"user","content":"用一句话介绍太阳系。"}],"max_tokens":64,"stream":true}'
```

使用已安装 OpenAI Python SDK 的客户端，沿用上面的环境变量。

```python
from openai import OpenAI
client = OpenAI()
reply = client.chat.completions.create(
    model="nb43",
    messages=[{"role": "system", "content": "回答简洁。"},
              {"role": "user", "content": "介绍土星。"}],
    max_completion_tokens=128,
    temperature=0,
)
print(reply.choices[0].message.content)
```

* 支持 `GET /v1/models`、`GET /v1/models/nb43`、`POST /v1/chat/completions`。支持普通 JSON、流式 SSE、`stream_options.include_usage`、`finish_reason` 和 `[DONE]`。
* 支持文本 system、developer（映射为 system）、user、assistant，含文本数组。一次一个生成请求，并发生成返回 429。请求体至多 16 MiB，模板处理后 UTF-8 输入至多 8 MiB。不支持 Responses、工具调用、多模态、结构化生成、批量生成和自定义惩罚。
* 模板、历史、输入和生成共享 131072 个 token。省略 `max_tokens` 和 `max_completion_tokens` 时可以用完剩余容量，遇到 EOS 或 stop 会提前结束。显式上限二选一，至少 1，输入加预留输出超过总容量会返回 HTTP 400。客户端发送的 512 或 2048 仍生效。usage 包含模板及触发 stop 的已生成 token。
* 采用[模型卡聊天示例](https://huggingface.co/Nanbeige/Nanbeige4.3-3B#4-quickstart)中的温度 0.6、`top_p=0.95`、`top_k=20`，保留非思考模板。支持温度 0 或 0.0001 至 2、top_p 0.000001 至 1、top_k 0 至 166144（0 关闭）、seed 0 至 4294967294 和最多 4 个 stop 字符串。显式温度 0 走 CLI 贪心路径和 1.05 重复惩罚，正温度采样不额外施加重复惩罚。
* [Nginx 配置片段](nb43-nginx.conf) 放入已有 HTTPS server，客户端 Base URL 填 `https://你的域名/nb43/v1`。代理保留鉴权、关闭响应缓冲并支持长连接。之前 256 KiB 的代理上限也需要调整。长输入预填充时按块进度发送 SSE 注释，客户端仍需设置足够的超时。
* 这是受信任环境中的本地 HTTP 服务。主单元使用只读文件系统、清空 Linux capabilities 并启用内核参数写保护。两个进程以 root 身份运行，务必保护程序、配置和凭据。请通过 SSH 隧道或带 TLS、访问控制和限流的反向代理远程使用，关闭代理的 SSE 缓冲。不要直接暴露到公网。

## 日常管理

```sh
sudoedit /etc/nb43/service.conf
sudo systemctl restart nb43
sudo journalctl -fu nb43
```

配置支持 `NB43_HOST`（IPv4，默认 127.0.0.1）、`NB43_PORT`（默认 8000，可用 1024 至 65535）和下列选项。

| 配置 | 默认 | 用途 |
|---|---|---|
| NB43_CONTEXT | 131072 | 模板、输入和输出共用，1024 的倍数，最大 131072 |
| NB43_KV_BITS | 4 | 长序列 K 和 V 同用 Q4_0，可设 8 或 16。128K 下双 FP16 仅缓存就需要 22 GiB |
| NB43_SHORT_CONTEXT | 4096 | 输入加请求上限放得下时采用短 FP16。取 1024 的倍数，最多 8192，0 关闭，受总容量限制 |
| NB43_TIMEOUT | 300 | 30 至 3600 秒，连续无原生进度的超时，触发后由 systemd 恢复 |

未指定上限按剩余空间选择路径，默认走长缓存。每个请求开始前决定一次，途中不切换。请求之间不共享历史。量化 KV 会改变数值和部分输出。对比质量和速度时固定 KV、提示词、采样与长度。128K 是容量上限，越长的历史会增加预填充和注意力耗时。

密钥轮换时用 sudoedit 修改 `/etc/nb43/api-key` 并重启，使用 32 至 256 位不含空白的随机 ASCII 字符。

停用并取消自启用 `sudo systemctl disable --now nb43.service`。如需卸载，停用后移除 `/etc/systemd/system/nb43.service` 和 `/etc/systemd/system/nb43-compact.service`，执行 `sudo systemctl daemon-reload`。程序和权重在 `/opt/nb43`，配置和密钥在 `/etc/nb43`，按需保留。命令行缓存独立。

## 构建和检查

在 Linux 仓库根目录执行 `python3 install.py build nb43.pyz`。安装包仅含 Python 代码、单元、脚本和文档，二进制和权重按照 b.py 清单验证。离线协议测试用 `python3 tests/service.py`。单元校验用 `systemd-analyze verify systemd/nb43.service systemd/nb43-compact.service`。测试不会实际整理内存。

参考 [Linux 内存整理](https://docs.kernel.org/admin-guide/sysctl/vm.html#compact-memory)、[systemd 单元依赖](https://man7.org/linux/man-pages/man5/systemd.unit.5.html)、[systemd 凭据与隔离](https://man7.org/linux/man-pages/man5/systemd.exec.5.html) 和 [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/)。
