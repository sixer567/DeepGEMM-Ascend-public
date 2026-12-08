# Dispatch URMA + MTE 最小消融实验

基于 `ea36c65`（TileXR 通信域接入分支）构建的轻量、单二进制 Dispatch 通信消融工具，用于测量 64P（8 机 × 8 卡）下 **URMA 与 MTE 混跑**的有效带宽与块间节拍特性。

## 关键设计
- **分核方案 A（64 AIV）**：
  - `AIV 0..31`：专职 **URMA**（24 条 6 口 QP + 8 条 2 口 QP + 7 条机内 FullMesh Jetty；跨机严格 `6口:2口 = 3:1`，机内走 FullMesh）。WQE 构造走 **SIMT VF**，SQ 刷写走 **SIMD / `UDMAMte3CopyToSq`**。
  - `AIV 32..63`：专职 **MTE**（双缓冲 `MTE2 -> UB -> MTE3` 搬运 TileXR Peer-Memory，覆盖机内 + 跨机）。
- **Payload 与 M-block 切分**：
  - 单 token：`FP8 (5120B) + Scale (160B) = 5280B`（均 32B 对齐）。
  - 先按本地专家分组（每卡 6 专家）：专家 token `<= 256` 整专家 1 块，`> 256` 按 256 切块（`BS 8~256` 为 6 块，`512` 为 12 块，`1024` 为 24 块）。
  - 相邻 M-block 间支持可配停顿 `--pauses <us>`：每核在上一块提交结束后相对等待，不追赶绝对时间表。同块的 WQE 子波之间不停顿，URMA 的 CQ 在整轮结束时排空；MTE 保持当前块搬运完成后再停顿。它近似调度间隔，不执行真实 SwiGLU。
- **三种流量切分模式 + 读/写双方向**：
  1. `ratio`：按 `URMA:MTE` 比例切分（默认 `100, 75, 50, 25, 0`）。
  2. `align4096`：单 token 前 `4096B` 走 URMA，余数 `1024B + 160B = 1184B` 走 MTE。
  3. `head_mte`：前 `K`（`1` 或 `2`）个 M-block 走 MTE，其余 M-block 走 URMA。
  - 支持 `--directions read write`。READ 为热身和采样共 20 轮各分配一个源槽，不在用例内复用；每个 READ 用例开始前，在计时外遍历独立的 256 MiB 缓冲区，减少 A5 128 MiB L2 的残留缓存影响。缓存行为仍需实机性能验证，不能仅凭 slot 数量宣称全部访问都来自 HBM。
- **最小构建 & 测量口径**：
  - 整个消融矩阵仅编译 **1 个 AIV ELF** + **1 个 Host Runner**，单次 64P 建链连续跑完所有用例。
  - 每 rank 只启动一个进程，URMA、MTE communicator、39 条队列、时钟模型与 kernel ELF 只初始化一次；用例之间不退出、不重新建链。相邻同 BS、同方向用例复用源数据，设备任务缓冲区按容量复用。
  - 每用例热身 **10 次** + 正式采样 **10 次**（`TileXRClockSleepAt` 跨卡齐发）。第 **5、10** 个正式样本分别逐字校验该轮 READ/WRITE 全部应到达的 payload；这两轮开始前清空目标区，防止旧结果掩盖漏传。其他轮次只计时，不宣称其结果已全量校验。校验和清空均在计时外。
  - `Eff BW` 用每轮最慢 rank 耗时的均值计算；`Est. Act BW` 仅扣除名义停顿窗口，是估算值，比较时以 `Eff BW` 为准。报告仅在 10 个完整样本及第 5、10 个样本全量校验均存在时记为 PASS。
  - 默认 `--mte-mem-mib 1024`，以容纳 BS1024 的 20 个 READ 源槽；URMA MR 使用相同的槽布局，另有一个复用的 256 MiB cache scrub 缓冲区。调小数据区导致源槽放不下时会明确报错，不会静默回绕。

## 最小构建（NPU 节点上执行）

```bash
source /usr/local/Ascend/cann/set_env.sh
cmake -S tools/dispatch_ablation -B build/dispatch_ablation \
  -DTILEXR_SOURCE="$TILEXR_SOURCE" \
  -DTILEXR_INSTALL="$TILEXR_INSTALL"
cmake --build build/dispatch_ablation -j8
```

## 64P 运行示例（8 节点各执行一次，NODE=0..7）

```bash
python3 tools/dispatch_ablation/run_ablation.py \
  --build build/dispatch_ablation \
  --output results/dispatch_ablation_64p \
  --node-rank "$NODE" \
  --master-addr "$NODE0_IP" --master-port 29660 \
  --bs 8 16 32 64 128 256 512 1024 \
  --directions read write \
  --ratios 100 75 50 25 0 \
  --head-mte 1 2 \
  --pauses 0 10
```

完成后节点 0 会在 `--output` 下自动生成 `ablation_cases.csv` 和 `ablation_report.md`。
