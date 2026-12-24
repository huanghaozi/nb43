# NB43 常驻聊天服务

适用于双 NUMA 的 Linux ARM64 服务器，按 Debian 12、systemd 252、Python 3.11、GNU wget、sudo 和 GNU coreutils 设计。需要 FP16、DotProd、I8MM，两个节点各有 12 个可用 CPU，另预留最低编号 CPU。服务复用 T32 三位权重、MTP v4 和 v0.1.20 投影内核。每次候选都用主模型验算。T32 输出可能与 G256 不同。

## 安装或更新

在之前运行 `b.py`、`z.py` 或 `aa.py` 的目录，以原来的普通用户执行。安装器用这个账号读取已有缓存，写入系统文件和启动服务时调用 sudo。两个单元都指定 `User=root` 和 `Group=root`，不创建任何用户或组。部署前请检查代码和 [发布包校验值](https://github.com/huanghaozi/nb43/releases/download/v0.1.21/SHA256SUMS-release.txt)。

```sh
cd /storage/tmp
wget -q https://github.com/huanghaozi/nb43/releases/download/v0.1.21/nb43.pyz
sha256sum nb43.pyz
python3 -I nb43.pyz install
```

如果有旧的同名文件，下载时用 `-O nb43-21.pyz` 并使用该文件名。程序从安装包旁的 `.nb43-<UID>` 中校验并复用已有文件，缺失时自动下载。首次安装会在 `/opt/nb43` 独立保存一份 root 所有的程序和权重，请为此预留 4 GiB 磁盘。无缓存时下载目录也需要约 4 GiB。运行时至少需要 4 GiB 可用内存。系统启动无需联网，也不依赖临时目录。更新保留密钥和配置，会重启服务并中断正在生成的请求。

安装器执行 daemon-reload、enable、restart 和 is-active。模型、MTP 预测头和线程池常驻。完成一次短预热并绑定端口后才通知 systemd 就绪。请求之间清空 KV 索引、预测状态、采样器和重复惩罚历史。客户端每次提交完整的对话历史。

## 启动时的内存整理

`nb43.service` 使用 `Wants` 和 `After` 先启动 `nb43-compact.service`。这个 oneshot 在 API 启动前向 `/proc/sys/vm/compact_memory` 写一次 1，记录前后的 buddyinfo 和部分 vmstat 计数。重新启动服务也会触发。运行中和每个请求前都不会整理，不清理页缓存，不改全局 THP、自动 NUMA 平衡或持久 sysctl。

这项操作影响全机所有内存区域，可能暂时增加其他负载的延迟。请安排空闲时段部署。接口缺失、只读、失败或超过 90 秒时允许 API 继续启动，查看整理单元日志判断结果。API 异常退出后等待 15 秒重启，10 分钟内最多启动三次。反复失败时先查日志。

```sh
sudo systemctl status nb43 --no-pager
sudo journalctl -b -u nb43-compact -u nb43 -n 100 --no-pager
curl -fsS http://127.0.0.1:8000/health
```

整理单元正常完成后可以显示 inactive。临时禁用可执行 `sudo touch /etc/nb43/skip-compact`，重新启用用 `sudo rm -f /etc/nb43/skip-compact`，下次启动生效。此开关不影响人工操作。对照时固定提示词、生成长度、温度和服务器负载，比较多次重启后的请求耗时和高阶空闲块。单次恢复无法单独证明碎片是唯一原因。日志中的 CHAT 耗时含分词、预填充和传输等待，与命令行 decode-only 统计口径不同。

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
* 支持文本 system、developer（映射为 system）、user、assistant，含文本数组。一次一个生成请求，并发生成返回 429。请求体至多 256 KiB，模板处理后输入至多 64 KiB。不支持 Responses、工具调用、多模态、结构化生成、批量生成和自定义惩罚。
* `max_tokens` 和 `max_completion_tokens` 二选一，1 至 2048，省略时最多 512，受上下文剩余容量限制。模板、输入和输出共用上下文，另留 8 个 token。超限返回 400。默认贪心，沿用 1.05 重复惩罚。支持 `temperature`（0 或 0.0001 至 2）、`top_p`（0.000001 至 1）、`seed`（0 至 4294967294）、最多 4 个 stop 字符串。usage 计入模板和触发 stop 时已生成的 token。
* 这是受信任环境中的本地 HTTP 服务。主单元使用只读文件系统、清空 Linux capabilities 并启用内核参数写保护。两个进程以 root 身份运行，务必保护程序、配置和凭据。请通过 SSH 隧道或带 TLS、访问控制和限流的反向代理远程使用，关闭代理的 SSE 缓冲。不要直接暴露到公网。

## 日常管理

```sh
sudoedit /etc/nb43/service.conf
sudo systemctl restart nb43
sudo journalctl -fu nb43
```

配置支持 `NB43_HOST`（IPv4，默认 127.0.0.1）、`NB43_PORT`（默认 8000，可用 1024 至 65535）、`NB43_CONTEXT`（1024、2048、4096、8192，默认 4096）和 `NB43_TIMEOUT`（30 至 3600 秒，默认 300）。单请求超时会终止工作进程，由 systemd 恢复服务。密钥轮换时用 sudoedit 修改 `/etc/nb43/api-key` 并重启，使用 32 至 256 位不含空白的随机 ASCII 字符。

停用并取消自启用 `sudo systemctl disable --now nb43.service`。如需卸载，停用后移除 `/etc/systemd/system/nb43.service` 和 `/etc/systemd/system/nb43-compact.service`，执行 `sudo systemctl daemon-reload`。程序和权重在 `/opt/nb43`，配置和密钥在 `/etc/nb43`，按需保留。命令行缓存独立。

## 构建和检查

在 Linux 仓库根目录执行 `python3 install.py build nb43.pyz`。安装包仅含 Python 代码、单元、脚本和文档，二进制和权重按照 b.py 清单验证。离线协议测试用 `python3 tests/service.py`。单元校验用 `systemd-analyze verify systemd/nb43.service systemd/nb43-compact.service`。测试不会实际整理内存。

参考 [Linux 内存整理](https://docs.kernel.org/admin-guide/sysctl/vm.html#compact-memory)、[systemd 单元依赖](https://man7.org/linux/man-pages/man5/systemd.unit.5.html)、[systemd 凭据与隔离](https://man7.org/linux/man-pages/man5/systemd.exec.5.html) 和 [OpenAI Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/)。
