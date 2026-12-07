# DeepGEMM Ascend

DeepGEMM Ascend is a port of DeepGEMM to the HUAWEI Ascend platform. It is fully API-compatible with DeepGEMM and supports BF16, FP8, FP4 GEMM, MQA logits, and MegaMoE. On Ascend platforms, users can simply install the package and use the same APIs and development workflow as DeepGEMM on other supported platforms.

DeepGEMM Ascend provides a lightweight abstraction over the Ascend MAD (matrix multiply-add) primitives, hiding much of the complexity associated with fractal layouts, alignment constraints, address calculations, and verbose low-level parameters. This enables GEMM kernels to remain both concise and efficient. DeepGEMM Ascend makes extensive use of Ascend-specific optimization techniques, such as sparse data loading and coroutine-based pipelining, to approach the performance limits of the Ascend hardware. These implementations can also serve as references for extreme performance optimization on the Ascend platform.

Despite its lightweight codebase, DeepGEMM Ascend can achieve peak hardware performance across a wide range of matrix shapes.

DeepGEMM Ascend 是华为昇腾平台上的 DeepGEMM 实现。它完全兼容 DeepGEMM 的 API，支持 BF16、FP8、FP4 GEMM、MQA logits 和 MegaMoE 算子。DeepGEMM Ascend 和 DeepGEMM 使用相同的包名，用户只需安装当前包，即可沿用其他平台上 DeepGEMM 的 API 和开发流程。

DeepGEMM Ascend 对昇腾平台的矩阵乘加原语（MAD）提供了一个轻量的抽象，能够隐藏分形矩阵布局、对齐约束、地址计算、参数转换等细节，让 GEMM kernel 的实现保持简洁高效。DeepGEMM Ascend 广泛采用昇腾平台特有的优化技术，包括稀疏数据加载、基于协程的流水线等，以接近硬件的性能极限。这些实现也可以作为昇腾平台极致性能优化的参考。

DeepGEMM Ascend 代码轻量，并且在多种矩阵形状上能达到硬件极限性能。

## News

- 2026.11.26: New release with latest features, optimizations, and fixes. Please see [#35](https://github.com/deepseek-ai/DeepGEMM-Ascend/pull/35) for more details.
- 2026.09.30: Initial release of DeepGEMM Ascend, with support for Ascend 950 devices. The kernels are designed to achieve near-peak hardware performance.

## Quick Start

### Requirements

- HUAWEI Ascend NPU (developed and validated on the Ascend 950 series)
- CANN 9.3.0 toolkit providing `bin/bisheng`, `bin/ld.lld`, with `aclnnGemmSyrk` headers and library installed
- Torch NPU package `torch_npu`
- Python 3.10 or higher
- Compilers and standard libraries with C++20 `<format>` support
- `tilelang`, used by the HC prenorm kernel (declared as a package dependency)
- `tree-sitter` and `tree-sitter-cpp`, used to generate Python type stubs when building from source

### Development

```bash
# Submodule must be cloned
git clone --recursive https://github.com/deepseek-ai/DeepGEMM-Ascend.git
cd DeepGEMM-Ascend

# Link some essential includes and build the C++ extension
cat develop.sh
./develop.sh
```

### Installation

```bash
pip install . --no-build-isolation
```

## Interfaces

### Kernel Interface

Please refer to [DeepGEMM's interfaces](https://github.com/deepseek-ai/DeepGEMM#interfaces) for the kernel APIs.

> [!NOTE]
> The scaling factor format on Ascend differs from NVIDIA's: each pair of UE8M0 scaling factors along the K dimension is packed into an `int16`, and the packed values are stored in MN-major order for optimal hardware efficiency.

Dense BF16, FP8, FP4 and mixed FP8×FP4 GEMMs accept `c` with shape `[M, N]` or `[1, N]`
and the same dtype as `d`. Full C uses atomic add. A contiguous `[1, N]` bias is loaded
and added in the AIV epilogue before the output cast.
The `bf16_gemm_nn` and `fp8_fp4_gemm_nn` interfaces take `A[M, K]` and `B[K, N]`:

```python
deep_gemm.bf16_gemm_nn(a, b, c=bias, d=d)
```

### Utilities

The library provides some utility functions besides the above kernels:

- `deep_gemm.set_num_sms` / `get_num_sms`: set/get the number of AI cores the kernels may use
- `deep_gemm.set_npu_arch` / `get_npu_arch`: override/query the `dav-*` NPU architecture used for JIT compilation, `0` queries the device
- `deep_gemm.set_mk_alignment_for_contiguous_layout` / `get_mk_alignment_for_contiguous_layout`: set/get the group-level M/K alignment for contiguous layout
- `deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout`: get the theoretical minimum M/K alignment
- `deep_gemm.use_deterministic_algorithms` / `get_deterministic_algorithms`: enable/disable deterministic algorithms
- `deep_gemm.transform_sf_into_required_layout`: transform scaling factors into the required layout
- `deep_gemm.transform_k_grouped_sf_into_required_layout`: transform K-grouped scaling factors into the required layout
- `deep_gemm.get_paged_mqa_logits_metadata`: build the scheduling metadata for the paged MQA kernels
- `deep_gemm.aclnn_fp8_fp4_gemm_{nt, nn, tn, tt}` and `deep_gemm.aclnn_bf16_gemm_{nt, nn, tn, tt}`: ACLNN reference GEMMs used to cross-check the kernels in tests
- `deep_gemm.batched_syrk` and `deep_gemm.batched_symm`: ACLNN wrappers computing `D = A @ A.mT` and `D = A @ B` (symmetric `A`), respectively; support 2D and batched 3D tensors.

### Environment Variables

Ascend home path is given by `ASCEND_HOME_PATH` or `ASCEND_TOOLKIT_HOME`.

Each `DG_JIT_*` variable falls back to the corresponding global `DJ_JIT_*` variable when unset, and is snapshotted when the JIT runtime is first created.

- General
    - `DG_JIT_DEBUG`: `0` or `1`, enable JIT debugging features, including compiler commands, load-time reporting, and the selected config per shape; `0` by default
    - `DG_PRINT_CONFIGS`: `0` or `1`, print the selected config for each shape, `0` by default
- JIT cache
    - `DG_JIT_CACHE_DIR`: string, cache directory (or a `:`-separated list of directories) for compiled kernels; lookup searches all paths front-to-back (first hit wins) and a cache miss compiles into the first path, `$HOME/.dj` by default
- Compiler output and artifacts
    - `DG_JIT_PRINT_COMPILER_COMMAND`: `0` or `1`, print compiler and disassembler commands, `0` by default
    - `DG_JIT_PRINT_LOAD_TIME`: `0` or `1`, print kernel load time, `0` by default
    - `DG_JIT_KERNEL_DEBUG_INFO`: `0` or `1`, add Bisheng kernel debug information, `0` by default
- Debugging
    - `DG_JIT_LAUNCH_TIMEOUT`: integer, Ascend kernel launch timeout in seconds; `300` by default, `0` disables it
    - `ASCEND_LAUNCH_BLOCKING`: synchronize the device after every launch, turning asynchronous launch errors into in-line failures

## Performance

Measured on Ascend 950DT (CANN 9.20) using `bench_msprof` with cold L2. Shapes and cases follow the DeepGEMM test suite and cover inference and training workloads of the DeepSeek model series; see `tests/` for reproduction.

### Dense GEMM

Dense GEMM reaches up to **99.8%** of the hardware limit across types:

| Type | M | N | K | Latency (us) | Computation (TFLOPS) | Hardware limit (TFLOPS) | Utilization (%) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP4×FP4 | 4096 | 7168 | 16384 | 565.6 | 1701 | 1730 | 98.3 |
| FP8×FP4 | 4096 | 7168 | 16384 | 1117.8 | 861 | 865 | 99.5 |
| FP8×FP8 | 4096 | 7168 | 16384 | 1117.6 | 861 | 865 | 99.5 |
| BF16×BF16 | 4096 | 7168 | 16384 | 2229.9 | 431 | 432 | 99.8 |

FP8 GEMM for inference:

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 128 | 2112 | 7168 | 15.0 | 258 | 1205 |
| 128 | 576 | 7168 | 10.1 | 105 | 564 |
| 128 | 24576 | 1536 | 20.6 | 468 | 2068 |
| 128 | 32768 | 512 | 10.4 | 415 | 1829 |
| 128 | 7168 | 16384 | 54.8 | 549 | 2456 |
| 128 | 4096 | 7168 | 19.0 | 397 | 1797 |
| 128 | 7168 | 2048 | 10.1 | 373 | 1670 |
| 4096 | 2112 | 7168 | 156.9 | 790 | 319 |
| 4096 | 576 | 7168 | 54.6 | 619 | 689 |
| 4096 | 24576 | 1536 | 362.2 | 854 | 137 |
| 4096 | 32768 | 512 | 164.3 | 837 | 129 |
| 4096 | 7168 | 16384 | 1117.6 | 861 | 186 |
| 4096 | 4096 | 7168 | 282.9 | 850 | 234 |
| 4096 | 7168 | 2048 | 143.4 | 838 | 181 |

### M-Grouped GEMM

Grouped GEMM for DeepSeek MoE experts (FP8×FP4, BF16 output). `#Groups` is the number of experts, and `M per group` the average tokens each receives.

| #Groups | M per group | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 4 | 8192 | 6144 | 7168 | 3722.4 | 818 | 104 |
| 4 | 8192 | 7168 | 3072 | 1778.0 | 856 | 98 |
| 4 | 8192 | 4096 | 4096 | 1356.1 | 855 | 148 |
| 4 | 8192 | 4096 | 2048 | 680.6 | 852 | 148 |
| 8 | 4096 | 6144 | 7168 | 3689.4 | 831 | 136 |
| 8 | 4096 | 7168 | 3072 | 1778.9 | 862 | 130 |
| 8 | 4096 | 4096 | 4096 | 1356.5 | 861 | 180 |
| 8 | 4096 | 4096 | 2048 | 681.0 | 858 | 179 |

### MQA Logits

MQA scoring for the DeepSeek Lightning Indexer. The kernel is FIX-pipe bound rather than compute bound, saturating the FIX pipe at 99% utilization.

| Type | Format | #Q Tokens | #K Tokens | #Heads | Dim | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Prefill | FP8 | 4096 | 8192 | 32 | 128 | 302.6 | 681 | 283 |
| Prefill | FP4 | 4096 | 8192 | 32 | 128 | 277.4 | 743 | 277 |
| Decode | FP8 | 256 | 8192 | 32 | 128 | 150.9 | 565 | 2006 |
| Decode | FP4 | 256 | 8192 | 32 | 128 | 124.2 | 708 | 1349 |

### MegaMoE

通信分步测试、五种时钟对齐位置、32p使用示例与性能原始样本，见 [MegaMoE 使用及性能 README](docs/megamoe/README.md)。

Mega MoE fuses EP dispatch, two grouped GEMMs, SwiGLU, and combine. Benchmarked over EP8 with top-k=6 (each token routed to 6 experts) and one shared expert; all values are averaged across 8 ranks.

| #Experts | Hidden | Intermediate | Tokens | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) | Communication bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 96 | 5120 | 2304 | 64 | 138.7 | 228.5 | 1850.0 | 37.5 |
| 96 | 5120 | 2304 | 256 | 225.5 | 562.5 | 1257.4 | 91.6 |
| 96 | 7168 | 3072 | 64 | 222.2 | 266.4 | 2136.9 | 32.8 |
| 96 | 7168 | 3072 | 256 | 359.2 | 659.2 | 1425.4 | 80.5 |
| 384 | 5120 | 2304 | 4096 | 2567.7 | 790.3 | 567.5 | 128.8 |
| 384 | 5120 | 2304 | 16384 | 9768.6 | 831.0 | 325.0 | 135.2 |
| 384 | 7168 | 3072 | 4096 | 4600.7 | 823.4 | 531.3 | 100.6 |
| 384 | 7168 | 3072 | 16384 | 17904.2 | 846.3 | 269.3 | 103.3 |

#### 在主节点一键测真实 EP64 MegaMoE

在第一台机器 `141.61.54.180` 上启动。其余七台按脚本中的 IP 顺序分配节点 rank。
每台使用 8 张卡，节点间使用兼容的 CPU 架构、Python、PyTorch 和 CANN 环境。多机运行只需在主节点拉取要测的分支。主节点通过 SSH 非交互登录其余节点，结束后通过 SCP 收集结果。首次连接会将主机密钥写入当前用户的 `known_hosts`。
启动器取主节点当前 Git 提交，在 `<repo>/.megamoe-runs/code/` 下准备只包含已提交源码和本次使用的 `_C` 扩展的运行副本。首次用主节点的开发环境编译扩展，按需初始化 DeepJIT 和 magic_enum 子模块。仅修改测试脚本时复用扩展。远端需对相同绝对路径有写权限，可直接通过 SSH 接收运行副本，无需 GitHub 访问或切换自己的工作分支。同一版本再次运行会命中缓存。
每次归档里的 `code_sync.json` 记录提交和各节点的 `source`、`synced` 或 `cached` 状态。`package.log` 保存主节点打包和编译日志。
默认走 LL，使用 FP8 激活、FP4 路由专家权重、一个 FP8 共享专家、384 个路由专家、Top-6、H=5120、I=2304、clamp=10。
默认输入按专家严格均衡，每 rank 的 token 数依次为 32、64、128、256、512、1024。`--routing uniform` 可改用随机路由。

EP64 Flash 一键测和 `tests/test_mega_moe.py` 按每卡 BS 选择 Combine 后端；显式 LL 且未启用 RMSNorm 时，BS 1–4096 的 MTE 和 URMA 都默认开启 sentinel 轮询。

| 每卡 BS | Combine |
| --- | --- |
| 32、64、128 | Base MTE + sentinel |
| 256 | V0 URMA + sentinel |
| 512、1024 | V5 Lag URMA + sentinel |
| 1–4096 内其他 BS | Base MTE + sentinel |

URMA sentinel 路径在 reduce 期间轮询 completion，返回前完成回收。
其他模型形状沿用各自的选择策略。`--combine-sentinel 0` 关闭 sentinel，保持按 BS 选择后端；`--combine-policy mte` 强制使用 MTE，仍默认开启 sentinel；普通 MTE 对照使用 `--combine-policy mte --combine-sentinel 0`。
EP64 启动默认开启时钟对齐。普通启动可用 `--clock-align 0` 关闭，受限 SSH 从 Git 快照读取默认值。
V5 按启动器的节点顺序将前四台、后四台分组。POD 上应按实际 Union 端口分组排列 `--hosts`。
Mixed M-block 的路由会进入 V5 内的固定 M-block 分段路径。


在希望归档结果的目录运行，脚本路径替换为实际 checkout 的绝对路径：

```bash
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 0
python3 /path/to/DeepGEMM-Ascend/scripts/run_megamoe_ep64.py --timer 1
```

在主节点运行 `bash scripts/pull_and_run_megamoe_ep64.sh --timer 0 --LL 0 --bs 256 1024` 可更新当前分支，再测普通路径的两个 BS。省略 `--LL` 时默认走低延迟路径，`--bs` 与 `--num-tokens` 等价。低延迟路径支持每卡最多 4096 tokens。

主节点的 Git 代理地址为 `http://141.4.83.208:9600`。使用认证代理时，将带 URL 编码凭据的完整 URL 单独写入 `~/.config/megamoe/git-proxy`（权限 600）。Git 子进程会用同一 URL 设置 `http_proxy` 和 `https_proxy`。显式设置的 `MEGAMOE_GIT_PROXY` 优先，设为空字符串可直连。

各节点的非交互 shell 若需加载 CANN/Python，追加 `--env-file /absolute/path/to/env.sh`。
该文件在每台机器上分别 source。`--hosts` 可覆盖节点列表，第一项为当前主节点及 rendezvous 地址。`--port` 可覆盖默认端口 8361。

已安装 `/opt/deepgemm-ep64` 的容器可从任意 checkout 运行一键脚本。入口复用容器部署的运行锁、空闲卡预检、worker 环境和 SSH 包装器。源码取自当前 checkout，快照使用部署的运行缓存。未安装该容器部署时，入口使用常规的 SSH 启动方式。`config.json` 记录源码目录和运行缓存目录，`code_sync.json` 记录实际分发的提交。

- `--timer 0` 使用无算子内打点的特化。每个 case 预热 10 次，msprof 正式采 30 次。预热前执行 AllReduce，正式每轮按清 L2、NPU sleep、单元素 FP32 AllReduce、MegaMoE 的顺序执行。每个 rank 的 `*_msprof.csv` 保留 30 个按设备时间排序的 kernel 主记录，含迭代编号、task ID、起止时间和耗时。`rank_max_percentiles.csv` 先按每轮取最慢 rank，再对 30 个值计算 P50/P95/P99（线性插值）。
- `--timer 1` 每个 BS 先做 AllReduce，再用同一输入、同一 timer-on 算子预热 10 轮。随后清零计时器缓冲区，做 AllReduce，执行第 11 轮，仅导出该轮所有 rank 的原始 cycle CSV 和 trace JSON。
- `--timer 0` 同时从每个 rank 的同一份原始采集执行 `msprof --export=on`，将原生 JSON 归档到主节点的 `msprof_json/caseNNN_bs*_shared1/rankNNNN/`。终端按 BS 显示轮数和最慢 rank 的 P50/P95/P99。`--timer 1` 显示各 BS 已收齐的 rank 数。
- 每次启动在主节点当前目录按本地时间（月日时分，24 小时制）创建归档。例如 8 月 3 日 06:05 开启打点会生成 `megamoe_ep64_timer1_08030605`，同一分钟再次启动同一模式会生成 `megamoe_ep64_timer1_run2_08030605`。目录内含参数、每节点日志及 `nodeNN/caseNNN_bs*_shared1/rankNNNN_*`。远端节点的副本保存在 checkout 下的 `.megamoe-runs/<本次目录名>/nodeNN`。启动器在收齐并检查全部结果后返回成功。

#### 单机 EP8：采集 Flash EP64 算量模拟的设备侧 timer

这个候选基于官方 DS + timer `fc5a2b9`（上游 `fd5d22d`），未带批量反量化与 UB 交错优化。
候选使用 v4，原基线是 v3。分别重新编译、安装 DeepGEMM（Python、C++ 扩展和 JIT 头文件用同一个版本）。
真实 EP64 共 384 个 routed experts，每 rank 6 个。这里用实际 EP8、48 个 routed experts 保持每 rank 6 个，
H5120 / I2304 / TopK6；exact balanced 路由下每专家收 BS 条。`shared=1` 是 Flash 配置，`shared=0` 只是附加对照。
这是单机算量模拟，不是 EP64 通信、拓扑或端到端实测。用 8 张健康独占卡；两版各用独立 JIT 缓存和输出目录。

```bash
git submodule update --init --recursive
python -m pip install . --no-build-isolation

export DG_JIT_CACHE_DIR=/absolute/version-specific/jit
export TRACE_ROOT=/absolute/version-specific/traces
mkdir "$TRACE_ROOT"  # 当前 run 新目录，不覆盖原采集
COMMON=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304 --num-experts 48 --num-topk 6
        --num-shared-experts 1 0 --activation-clamp 10 --routing balanced --low-latency 1
        --skip-baseline --skip-correctness --skip-prof)
# 可先用 --num-shared-experts 1 --num-tokens 32 在另一个输出目录做烟测。
python tests/test_mega_moe.py "${COMMON[@]}" --num-tokens 32 64 94 128 256 512 1024 \
  --timer-dir "$TRACE_ROOT/regular"
python tests/test_mega_moe.py "${COMMON[@]}" --num-tokens 4096 --timer-dir "$TRACE_ROOT/bs4096"
```

4096 单独启动，避免将常规组的注册容量从 1024 拉大到 4096。4096 是强制 low-latency 的边界。
`--timer-dir` 每个 case 默认热身10轮 timer-on forward，再导出下一轮；可用 `--timer-warmups` 调整。
每个 case 每 rank 各有一份 `rank0000_timer.json` / `rank0000_timer.csv`（以 rank 为文件名）；CSV 保留原始 cycle，
跨 rank 时钟**没有对齐**。GMM 的 ISSUE 不等于 FIX 完成，不能用它推算硬件忙时或 timer 开销。

自己的脚本可以直接传 `timer=`：

```python
from deep_gemm.mega.timer import allocate_timer, export_trace

timer = allocate_timer(y.device)
deep_gemm.fp8_fp4_mega_moe(y, l1_weights, l2_weights, sym_buffer, timer=timer)
export_trace(timer.cpu().numpy(), "traces/my_run", rank=global_rank)
```

每次采集使用新 buffer 或在同一 stream 中先清零；在 kernel 完成前不要释放或复用。单 rank 的设备 buffer 约 217 MiB；每个逻辑核、每类动态事件上限 8192 条，超限会报错，不输出截断结果。默认 `timer=None`，JIT 使用关闭打点的特化。

`*_ISSUE` 标的是 Scalar 发出指令的区间，不是 DMA、向量或 FIX 完成。v4 不解码旧版 raw；已经导出的 v3 JSON 不受影响。

#### 区域 X：真实 Flash EP64

只跑 Dispatch-pair 候选（balanced BS32/64/96/128/256/512/1024，另跑 BS1024 skew；不跑官方、无 BS4096），并在一次启动里收齐整核耗时和 v4 timer JSON：
用 [区域 X 候选运行手册](tests/dispatch_pair_ep64_x.md)。下面的 OFF/ON 命令保留给独立 timer 开销实验。

按原来的共享盘 runbook 构建、校验并分发候选 wheel。继续用同一批 8 台节点、同一个 CANN/驱动与 host 兼容补丁；
每台用同一候选 wheel、独立 venv/JIT cache。每次 8 台一起启动，不要套一层 torchrun。
`WORLD_SIZE=8`、`RANK=0..7`（节点编号）、相同 `MASTER_ADDR` 和本次独占的 `MASTER_PORT`，网卡和 8 张可见设备沿用已验证配置。
以下是每台节点在候选源码目录运行的命令；`REGIONX_PY` 指向候选 venv 的 Python。`RUN_DIR` 是本次专用结果路径：

```bash
COMMON=(--num-processes 8 --hidden 5120 --intermediate-hidden 2304 --num-experts 384 --num-topk 6
        --num-shared-experts 1 --activation-clamp 10 --routing balanced --low-latency 1
        --skip-baseline --skip-correctness --num-tokens 32 1024)
# 所有节点统一选择其一；tee 后仍应保留 Python 退出码（set -o pipefail）。
# OFF: 不分配计时 tensor；log 的 timer=off 是各 rank 平均 kernel Duration 取最大。
"$REGIONX_PY" -u tests/test_mega_moe.py "${COMMON[@]}"
# ON: 每次 profiler 测量都带 timer，另导出一份独立热 trace。
"$REGIONX_PY" -u tests/test_mega_moe.py "${COMMON[@]}" --profile-timer --timer-dir "$RUN_DIR/traces"
```

这两条是计时实验，不代替正确性。计时前保留 reference correctness；有 DeepEP reference 的环境可去掉
`--skip-baseline --skip-correctness --low-latency 1` 并用 `--skip-prof` 执行正确性，
让测试同时对照低延迟和流式路径。想判断双行搬运是否提速，还需用原 `fc5a2b9` 同配置测一次 timer-off。
扩矩阵时使用原区域 X 的 BS32/64/96/128/256/512/1024，BS4096 单独跑；若另指定 BS，请三组都同步改。

原来的 EP64 balanced 路由适合作为回退/开销对照，不能当双行路径的命中测试。按原 DS 的行排列离线计算：
BS32 每核最多一行；BS1024 首波的 172032 对相邻候选里同源行对为 0（尚未检查 arrival/地址也已经淘汰）。
要验双行分支，可用单机 EP8 的上面命令先采 BS1024，再在 EP64 上把 `--routing balanced` 换成 `--routing skew`
单独采一组 BS1024，并跑同路由的原版对照。只有 trace 确认 `dispatch_rows=2` 才算实机覆盖了分支。

怎么看 v4 图：

- JSON 按物理组排列。每组依次显示 AIC、AIV0、AIV1，每个物理核只有一个泳道。
  整核和轮询包络显示为同轨标记，区间长度在 args.duration_us，CSV 仍保存原始起止 cycle。
  metadata.kernel_span_us 是本 rank 最晚整核标记结束减最早开始，profiler Duration 还覆盖打点边界之外的时间。
- `AIV_METADATA` 和 `AIC_METADATA_WAIT` 保留原来的真实等待。BS32 的旧 rank1 样本两处都约 4.2 ms；
  目前不能判断是冷首跑、某个 peer 迟到，还是 metadata 自身的哪一步慢。用热样本重看。
- `AIV_FINAL_REDUCE_POLL` 包含归约前的轮询、预取和穿插的归约发射。`AIV1_SCHED_POLL` 从一次未推进的轮转到首次观察到推进；
  两个包络都可能包含有用工作。BS1024 旧图 AIV0 00 在最后权重发射和首次归约之间有约 176.5 µs 未标注。
- 在同一 rank 内用 `routed_tile` 对齐该 tile 各 AIV1 的 `AIV_DISPATCH_WAIT/SYNC` 和 AIC 的 `AIC_GMM1_ISSUE`。
  `AIV_DISPATCH_SYNC` 包含 payload drain 和 progress 提交，不是对端已看见的时间；GMM1 开始才是消费端观测。
  两行合搬时第二行只读一次 arrival bit，不另造一个 WAIT 事件；在 `AIV_DISPATCH_ISSUE` 看 `dispatch_rows=2`。
  每 lane/事件族前 256 条带 tag，覆盖首波；看不到双行命中就不要用这轮结果判断合搬是否有效。

### HC Prenorm GEMM

Prenorm GEMM for the DeepSeek mHC (Manifold-Constrained Hyper-Connections) module, which nearly saturates the HBM write bandwidth.

| M | N | K | Latency (us) | Computation (TFLOPS) | Memory bandwidth (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 13 | 24 | 28672 | 6.7 | 3 | 519 |
| 137 | 24 | 28672 | 9.6 | 20 | 1110 |
| 512 | 24 | 28672 | 15.4 | 46 | 2082 |
| 4096 | 24 | 28672 | 72.7 | 78 | 3276 |
| 8192 | 24 | 28672 | 136.7 | 82 | 3463 |

## Contributors

* Project Leads: Kexing Zhou, Zhean Xu, Chenggang Zhao
* GEMM Kernels: Kexing Zhou, Zhean Xu, Yunfan Xiao, Yuhao Meng
* MQA Logits: Anyi Xu, Zhean Xu, Kaifeng Chen
* mHC Kernel: Yuxuan Zhou, Chenggang Zhao, Ruifan Xu, Huanqi Cao, Chenhao Xu
* MegaMoE: Zhean Xu
* SF Layout Kernels: Guanglin Li
* Infrastructure: Kexing Zhou, Kuai Yu

## Acknowledgements

DeepGEMM-Ascend follows the design of the upstream [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) project, which is inspired by [CUTLASS](https://github.com/nvidia/cutlass). The JIT runtime is provided by [DeepJIT](https://github.com/deepseek-ai/DeepJIT). The mHC kernel is backed by [Tilelang](https://github.com/tile-ai/tilelang). We sincerely thank the developers of these projects for their contributions, and gratefully acknowledge Huawei for its technical support and engineering expertise throughout the development of DeepGEMM-Ascend.

## License

This code repository is released under the [MIT License](LICENSE).

## Citation

If you use DeepGEMM-Ascend in your work, please cite:

```bibtex
@misc{deepgemm_ascend2026,
  title     = {DeepGEMM-Ascend: Clean and Efficient BLAS Kernel Library on Ascend NPU},
  author    = {Kexing Zhou and Zhean Xu and Anyi Xu and Chenggang Zhao and
               Yuxuan Zhou and Yunfan Xiao and Guanglin Li and Kaifeng Chen and Yuhao Meng and
               Huanqi Cao and Ruifan Xu and Chenhao Xu and Kuai Yu},
  year      = {2026},
  publisher = {GitHub},
  url       = {https://github.com/deepseek-ai/DeepGEMM-Ascend}
}
```
