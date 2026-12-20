# 构建与验证

`build.sh` 在 Linux x86_64 机器上交叉编译 Linux AArch64 静态程序。服务器可直接用发布版。构建依赖 Git、CMake、Ninja、Python 3 与 pip、binutils、sha256sum。使用无空格的构建路径，建议预留 5 GiB。

```sh
JOBS=3 sh build.sh
python3 tests/launcher.py
```

脚本拉取 [llama.cpp 的固定版本](https://github.com/ggml-org/llama.cpp/commit/4a31d3ebe52d0c407e039e34224ac7d5c9cead70)，下载并校验 Zig 0.14.1 的 Linux x86_64 wheel。也可将该版本上游源码和编译器分别放在 `build-arm64/llama` 与 `build-arm64/ziglang`。产物为 `build-arm64/nb43`。构建路径和 Git 元数据会影响二进制哈希。发布启动器固定了发布版哈希，不会自动加载本地编译的程序。

主程序为单次、单序列的专用驱动，源自 speculative-simple 示例。自有重排实现使用上游 ggml 的接口。只支持这里的权重布局和固定源码版本。链接脚本从 Zig 生成的静态 C++ 链接命令取得运行库参数，加入推理对象文件和四个 ggml 包装函数。使用 pthread，关闭 OpenMP、GPU 和在线模型拉取。源代码位于 `src/`。

## 单位置算子验证

以下测试需要 `qemu-aarch64` 和已下载的 `main-G256.gguf`。在仓库根目录执行，修改第一行中的路径即可。测试读取五种真实矩阵各 1024 行，覆盖 3072、6144、10752 三种输入宽度。独立标量实现从原始 GGUF 的低半字节和高半字节解码。三组输入包含逐块变化的正负缩放与极值。

```sh
m=/path/to/main-G256.gguf
d=build-arm64
"$d/cxx" -std=c++17 -O2 -Isrc tests/flat1.cpp "$d/flat1.o" "$d/flat128.o" -static -o "$d/check"
qemu-aarch64 -cpu neoverse-n2 "$d/check" "$m" $(python3 tests/offsets.py "$m")
```

通过时两种后端各有 15360 个输出数值等于标量结果。该测试覆盖单位置 GEMV，不衡量生成质量或真机速度。

## 验证记录

- 本地运行过启动器的 8 组测试，涵盖断点续传、损坏分片拒绝、绑核、内存与压力保护、模板、清单、短命令、内存策略选项和超时清理。下载测试以模拟 wget 返回可控字节。
- 在 QEMU 的 Neoverse N2 CPU 模式下加载发布权重，单节点 2 线程主模型与 4 线程严格 DFlash2 对“你好”生成的前 8 个 token 解码文本一致。对相同输入，8 线程和 16 线程近似模式生成的前 12 个 token 解码文本一致。严格模式和近似模式之间的输出有差异。
- 8 线程严格模式还运行了一组 154 个输入 token、9 个输出 token 的用例。进入了 128 位置前缀分块路径，记录到 392 个打包块，COMPACT8 回收失败次数为零。该用例只检查跨块运行。
- 仿真环境不能测量物理 NUMA 页归属、实际吞吐或目标主机内存峰值。请在目标机上先跑 `s`，再单独测试后续档位。


## v0.1.1 内存策略对照

在支持透明大页和 /proc/self/smaps 的 Linux 构建机上可以单独验证基础页设置的范围、边界页、原始数据保持和线程顺序。此测试在本机架构上运行，只操作一个临时的 32 页匿名映射，不需要 GGUF 或双节点硬件。

```sh
c++ -std=c++17 -D_GNU_SOURCE -Isrc tests/placement.cpp -o build-arm64/check-pages
build-arm64/check-pages
```

v0.1.1 在 QEMU Neoverse N2 模式下分别使用默认系统策略与基础页提示，加载相同的主模型生成 8 个 token。相同输入的输出字节一致，两个模式均报告 pins=4/4。仿真不提供真实双节点页归属数据。
