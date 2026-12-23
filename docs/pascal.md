# 在 Tesla P100 上运行 llama.cpp

`sm60` 分支面向计算能力 **6.0** 的 NVIDIA Tesla P100（GP100）。
GTX 10 系列和 Tesla P40 请使用 [main 分支](https://github.com/jimmypury/llama.cpp-pascal-optimized/tree/main) 的 SM 6.1 版本。可用
`nvidia-smi --query-gpu=name,compute_cap --format=csv` 查看型号和计算能力。

## 下载预编译包

从 [Releases](https://github.com/jimmypury/llama.cpp-pascal-optimized/releases) 下载对应系统的压缩包和 `SHA256SUMS`。选择文件名中含有 `p100-sm60-cu129` 的附件。
Windows 使用 `windows-x64.zip`，Linux 使用 `linux-x64.tar.gz`。需要支持 AVX2 的 x86-64 CPU 及兼容 CUDA 12.9 的 NVIDIA 驱动。Linux 包基于 Ubuntu 24.04，需系统提供 OpenSSL 3 和 libgomp。Windows 需安装 Microsoft Visual C++ 2015–2022 x64 运行库。

压缩包自带 CUDA Runtime 和 cuBLAS，无需安装开发工具包。解压整个目录，保留程序旁的动态库。进入解压目录后在 Linux 运行 `./llama-cli --list-devices`，在 Windows PowerShell 运行 `.\llama-cli.exe --list-devices` 检查显卡是否可见。下面示例中的 `./build-pascal/bin/` 相应换成解压目录。模型需单独下载。

[Pascal CUDA 12.9 Release](https://github.com/jimmypury/llama.cpp-pascal-optimized/actions/workflows/pascal-release.yml) 在 sm60 更新时自动运行，纯文档改动除外。也可以选择 sm60 并点击 Run workflow。两端均通过编译、SM 6.0 机器码检查、主机端分块点积校验和帮助命令检查后，工作流会生成以 `p100-sm60-cu129-` 开头的版本标签并发布两个压缩包及校验文件。托管构建机不执行 GPU 推理。

## 真机自检和性能对比

解压后在 Linux 运行 `./test-p100`，在 Windows PowerShell 运行 `.\test-p100.exe`。无需模型。测试在 GPU 上执行 11 种权重的矩阵运算，并与 CPU 结果比对，覆盖非紧密排列的输入列、MoE 跳过槽位、重复专家及跨越临时缓冲区边界的 PTQ1 矩阵。成功会打印 `P100 graph computations passed`。退出码 77 表示跳过，请检查 NVIDIA 驱动及 `CUDA_VISIBLE_DEVICES`。加 `--host` 仅在 CPU 上运行内核共用的解码和点积计算，无法验证 GPU 调度。

GP100 支持双路 FP16 运算，缺少 DP4A 指令。本版整合了 `sm60_gemini` 中的分块解码。对 Q4_0、Q4_1、Q5_0、Q5_1、Q8_0、Q2_K、Q3_K、Q4_K、Q5_K、Q6_K 和 PTQ1_0 的普通稠密矩阵，1 至 8 列 FP32 输入可以共用解码后的权重。直接读取激活值并以 FP32 累加，省去临时 Q8 缓冲区。输出不超过 1024 行、每行至少 4 个量化块时，内核用四个 warp 合算一行，其他情况用一个 warp。求和顺序会影响浮点舍入。

对于上述 Q 系列格式，MoE 可以直接按专家 ID 读取权重，最多处理 8 个 token，ID 为 -1 的位置输出零。PTQ1 只用于稠密矩阵。带显式缩放的 MoE 和特殊布局保留原有调度。P100 在使用 FP32 cuBLAS 转换大型连续二维量化权重时按行分块，目标缓冲区大小为 512 MiB，不限制模型的总显存。

在解压目录下用同一模型比较两次的 `tg128`（逐词生成）和 `pp512`（提示处理）。先确认日志显示模型已卸载到 P100。以下是 Linux 示例，Windows 可在 PowerShell 用 `$env:GGML_CUDA_P100_GEMV="off"` 关闭专用解码，删除该环境变量即可恢复。

```sh
MODEL=/path/to/model.gguf
./llama-bench -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 3
GGML_CUDA_P100_GEMV=off ./llama-bench -m "$MODEL" -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -p 512 -n 128 -r 3
```

关闭后，常规 Q 系列使用原有调度，PTQ1 使用分块 cuBLAS 路径。两种路径的数值舍入可能不同。实际速度取决于具体模型、批量和显存占用，目前还没有 P100 实测数据。

## 编译

建议在 Linux 上使用 CUDA Toolkit 12.9、受其支持的 GCC 和 CMake。
CUDA 13 已移除对 SM 6.0 的离线编译支持。先用 `nvcc --version` 确认当前工具链。
安装多个版本时可通过 `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc` 指定编译器。

```sh
git clone --branch sm60 https://github.com/jimmypury/llama.cpp-pascal-optimized.git
cd llama.cpp-pascal-optimized
cmake -S . -B build-pascal -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON -DGGML_CUDA_FA=ON -DCMAKE_CUDA_ARCHITECTURES=60-real \
    -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_UI=OFF
cmake --build build-pascal --config Release -j 4 --target \
    llama-server llama-bench llama-perplexity test-turbo3-native test-p100 test-gdn-chunk-pascal
ctest --test-dir build-pascal -C Release -R '^(test-turbo3-cpu|test-p100-host)$' --output-on-failure
ctest --test-dir build-pascal -C Release -L cuda --output-on-failure
```

如果手动安装了 CUDA 且链接器找不到 cuBLAS 或 CUDA Runtime，请将工具链的 lib64 目录加入 `LD_LIBRARY_PATH` 后再构建。
内存不足时把 `-j 4` 降为 `-j 2`。此构建保留服务器 API，省去前端构建。
显卡测试遇到不支持的设备可能显示 `Skipped`，需要在真机上看到 `Passed` 才算通过。
若有多块显卡，可用 `CUDA_VISIBLE_DEVICES` 选择测试卡。

## 选择缓存配置

先用实际 GGUF 路径替换下例的 `MODEL`。从单路、4096 上下文和 Q8 开始，记下显存用量和输出。
若显存不足，可减少 `-ngl` 或降低 `-c`。

```sh
MODEL=/path/to/model.gguf
./build-pascal/bin/llama-server -m "$MODEL" -ngl 99 -np 1 -c 4096 \
    -fa on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 8080
```

想进一步压缩缓存时，停止上一进程后尝试 Turbo3。以下层号示例适用于 **28 层全注意力** 的 Qwen3-0.6B。

```sh
./build-pascal/bin/llama-server -m "$MODEL" -ngl 99 -np 1 -c 4096 \
    -fa on -ctk turbo3 -ctv turbo3 --kv-q8-layers 0-6,21-27 \
    --host 127.0.0.1 --port 8080
```

- `--kv-q8-layers` 按模型原始层号从 0 开始，可写 `3,7,11-15`。只选有独立 K/V 的全注意力层。混合模型应先核对层号，循环层和滑动窗口层会被拒绝。
- 去掉该参数可对所有适用层使用 Turbo3。K 和 V 需同时为 `turbo3`，开启 Flash Attention，不支持 MLA。CUDA 原生路径覆盖同宽的 128、256 和 512 维头，特殊布局或掩码可能回退到 CPU。
- 每 32 个值占 14 字节，含缩放因子折合 3.5 bit/值。压缩有损，若出现答非所问或重复，先增加 Q8 层或恢复全 Q8/FP16。
- `--checkpoint-max-mib N` 限制服务器单次自动检查点大小。默认 -1 继承 `--cache-ram`，0 关闭自动捕获。此参数不限制 GPU KV 缓存总量。

## 实测与精度风险

下面是 CPU 上使用 Qwen3-0.6B Q4_K_M 的一次短样本对照。KV 列是 `llama-bench` 在 256 个缓存位置的 K 和 V 数据量。
困惑度由 `llama-perplexity` 对同一份 `docs/build.md` 的前 8 个 128-token 分块计算，越低越好。此样本很小，不能代表其他模型或 GPU 的推理效果。

| 缓存 | KV 数据量 | 困惑度 |
|---|---:|---:|
| FP16 | 28.00 MiB | 15.38 |
| Q8_0 | 14.88 MiB | 15.64 |
| Turbo3，层 0–6、21–27 用 Q8_0 | 10.50 MiB | 18.50 |
| 全 Turbo3 | 6.12 MiB | 4584.71 |

**这个模型不建议全层使用 Turbo3**。纯 Turbo3 在简单问答中也出现过答非所问。优先尝试 Q8，显存不足时再逐步减少 Q8 层。
同一批解码后的量化值通过了注意力数值测试，但该测试不衡量丢失的量化精度。GPU 吞吐量和正确性仍需在真机验证。

可用下面的命令复查混合配置。对照实验中，去掉 `--kv-q8-layers` 并将 K/V 同时改成 `f16`、`q8_0` 或 `turbo3`。

```sh
./build-pascal/bin/llama-perplexity -m "$MODEL" -ngl 0 -fa on \
    -ctk turbo3 -ctv turbo3 --kv-q8-layers 0-6,21-27 \
    -f docs/build.md -b 128 -c 128 -t 2 --chunks 8
```

## 对比性能

保持模型、上下文、批大小和 GPU 层数相同，对比提示处理和逐词生成。确认日志中有 CUDA 设备和 GPU 卸载层数。

```sh
for kv in f16 q8_0 turbo3; do
    ./build-pascal/bin/llama-bench -m "$MODEL" -ngl 99 -fa on \
        -ctk "$kv" -ctv "$kv" -p 512 -n 128 -r 3
done
```

| 功能 | 适用条件和调试开关 |
|---|---|
| Turbo3 | CUDA 直接读取压缩块，预填充和解码共用寄存器内核。`GGML_CUDA_T3_DECODE_TILE` 支持 `auto`、`scalar`、`warp1`、`warp4`。 |
| PTQ1 | 仅针对已有 PTQ1_0 三值权重的稠密矩阵。超过 8 列时分块解码权重并调用 cuBLAS SGEMM，单个 FP32 权重缓冲区最多 64 MiB。普通 Q4/Q8 权重不会自动转换。`GGML_CUDA_PTQ1_PASCAL_GEMV=off` 关闭 PTQ1 CUDA 路径。 |
| Gated DeltaNet | SM 6.0 的 FP32 标量门控、宽度 128、至少 64 个 token 时自动启用分段计算。`GGML_CUDA_GDN_PASCAL` 支持 `auto`、`off`、`staged`。实验性分块可设置 `GGML_CUDA_GDN_PASCAL_CHUNK=16` 或 `32`，会增加工作区用量。 |

## 来源及兼容性

- 上游源码快照为 [ggml-org/llama.cpp 2bd161d3](https://github.com/ggml-org/llama.cpp/commit/2bd161d32aa96d469a4ed7d2ad096bde934d1765)，独立仓库省略了上游 GitHub Actions 工作流。
- 移植参考 [joris-sta/llama-cpp-pascal 2c106ec](https://github.com/joris-sta/llama-cpp-pascal/tree/2c106ec878efa05c086b2309515c7ac2190df2bb) 及其基础版本 [spiritbuun/buun-llama-cpp 570463c2](https://github.com/spiritbuun/buun-llama-cpp/tree/570463c281707461ead25498ba1a5a86ce9dbb35)。许可证见 [Pascal](../licenses/LICENSE-llama-cpp-pascal) 和 [Buun](../licenses/LICENSE-buun-llama-cpp)。
- 上游已有独立的 PTQ1 和 Hadamard 计算图。本版复用这些接口，采用本地 Turbo3 缓存类型 144 和逐块缩放。请重新生成缓存并重新编译依赖 `llama_model_params` 的程序。
- 本次移植聚焦硬件推理路径。没有引入原分支的动态 VBR、独立的预填充分块变体、融合带符号旋转的 PTQ1 路径或定制会话恢复与工具流协议。磁盘缓存和工具解析沿用官方实现。参考仓库中的加速数字不能直接套用到本版。
