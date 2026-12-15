# MegaMoE EP64 URMA Dispatch 交接文档

- **更新时间**：2026-12-15
- **工作仓库**：`C:\Hapi_file\MegoMoe\DeepGEMM-Ascend-urma-packet-probe`
- **远端分支**：`sixer/codex/urma-dispatch-packet-probe`（`https://github.com/sixer567/DeepGEMM-Ascend-public`）
- **当前 HEAD**：`77aaa54`（`Add per-batch-per-peer SO arrival mode and fix probe group/prefix bugs`）
- **融合内核基线**：`409f609`（`codex/pr43-urma-m128`，M128/N512/K256，无性能劣化）

---

## 一、核心目标

在 Ascend 950DT EP64（8 机 × 8 卡，H5120 / I2304 / 384 routed experts / TopK6 / 1 shared expert）上，将 low-latency MegaMoE 的 Dispatch 从 UBMEM Pull 改为 **URMA Write**，达成三个目标：
1. **首个 routed GMM1 更早启动**（首块 `M-block 0` 尽快凑齐并发布 `kDispatched`）；
2. **中间块持续不断供、尾块不拖尾**（不牺牲最慢 rank 的整核 P50/P95）；
3. **EP64 多轮精度稳定通过**（避免跨节点乱序、L2 伪共享和未对齐问题）。

---

## 二、前期分支调研与已定位根因（避坑清单）

### 1. `codex/urma-dispatch-data-as-flag-ep16`（`8437522` / `03f06a9`）——EP64 精度问题根因
该分支在 EP16 上把均值压到 727.8 µs，但在 EP64 上有精度问题，根因有 4 条：
1. **`mte_prefix` 写包尾 `commit` 前缺少 `asc_sync_data_barrier(DSB_DDR)`**：仅做了 `asc_sync_pipe(PIPE_MTE3); wait_for_stores();`，EP64 跨平面 UBMEM 写未保远端可见即发布 epoch。
2. **`mte_prefix` 远端写用了 `kWriteThroughShare` 而非 `NOTALLOC_CLEAN`**：跨卡 UBMEM 写应使用 `NOTALLOC_CLEAN`。
3. **接收端读 `commit`（`PIPE_S`）与 MTE2 读 payload（`PIPE_MTE2`）之间缺少 `PIPE_S -> PIPE_MTE2` acquire 同步**。
4. **对齐与 L2 伪共享（参考 `baimangmang3/DeepGEMM-Ascend-public#25` 的 `6aac4f8`）**：
   - `dispatch_packet_bytes` 仅 32B 对齐（`84544 % 128 == 64`），相邻包的 `commit` 尾区与下一个包的 header/X 落在同一个 128B L2 cache line；
   - `ub_push_token` 未做 512B 对齐（PR #25 通过 `6aac4f8` 将 `ub_push_token` 对齐到 512B 解决了 EP64 精度问题；**本分支 `77aaa54` 已合入该修复**）。

### 2. `codex/pr43-urma-fast-start`（`a627e73`）——性能大幅劣化根因
其父提交 `codex/pr43-urma-m128`（`409f609`）本身无劣化，劣化来自 `ec797c0..a627e73`：
1. **`build_metadata` 被 `dispatch_fast_release` 卡住**：AIV0 死等全部 32 个 AIV1 核发完首批包后才发送 `expert_recv_count` 和 `fast_src_metadata`，把打包+发射延迟直接串行加在全卡 `AIV_METADATA` 关键路径上。
2. **同机 peer 走了二次 GM 往返**：先 `input.acts -> UB -> dispatch_send (GM)`，再单缓冲从 `dispatch_send` 读回 UB 写远端 `dispatch_inbox`，彻底破坏同机带宽与流水。

---

## 三、已收敛的架构设计方案

### 1. 发送与接收顺序（双 32-rank 分组 + `local_expert` 主序 + 目的端错峰）
- **双 32-rank 分组（EP64）**：
  - **Phase 0 = 同机 8 rank（UBMEM 直读）+ 跨组 32 rank（URMA 写）= 40 rank**：比“同机 8 + 同组 24（32 rank）”多 25% token，首块 `M128` 凑满概率显著提高，且 32 个跨组 peer 与 32 个 AIV1 核 1:1 对齐。
  - **Phase 1 = 同组跨机 24 rank（URMA 写）**：与跨组 32 rank 分相错开，减少上层交换机 incast。
- **发送三层顺序**：`Phase（先跨组 32，后同组跨机 24） → local_expert（0, 1, ... 优先喂饱首块） → peer（顺时针循环错峰 `peer_for`） → chunk`。
- **接收前缀与搬运（取消 `src_m_stride` 打散）**：
  - 接收端 `probe_source` 按 **`[同机 8 | 跨组 32（逆序错峰） | 同组跨机 24（逆序错峰）]`** 排布 `expert_src_m_end`，使发端最先发出的包恰好落在收端 `M-block 0` 最前面；
  - URMA 数据已落在本卡 HBM，不再需要 `src_m_stride` 打散，改用 `src_m_stride = 1` 连续布局，同一 `src_rank` 的行在 `dispatch_inbox` 和 `routed.l1_acts` 两端严格连续，方便整包/多行连续搬运，也天然满足 `DEEP_GEMM_PACKED_COMBINE` 的连续性要求。
- **同机 8 rank 坚持用 UBMEM 直读（Pull）**：不经 `dispatch_send` / `dispatch_inbox`，不占 URMA SQ/CQ 与 inbox 显存，首块立即可拉。

### 2. 512B 对齐包结构与 Metadata/Scale 发送方式
- **不再单独走 UBMEM 发跨机 `fast_src_metadata`**（`kProbe=true` 时跳过），`count` 仍由 AIV0 写到双缓冲 `expert_recv_count`。
- **远端跨机 packet（`DispatchPacket`，512B 对齐）**：
  - 前半段：`count` 行 `X` 连续排列（`H=5120` 时每行 `5120 B = 10 × 512 B`）；
  - 后半段：每 3 行打包进一个 512B 单元：`3 × SF(160B) + 3 × meta(8B, weight<<32|route) + tail(8B, epoch/stamp) = 512 B`；
  - 16 行满包共 `84,992 B`，彻底消除 128B L2 伪共享。

### 3. 到达检测 A/B 路线：`Data-as-Flag` vs `每批次每 peer 1 条 SO WRITE`
- **`data-as-flag`（1 WQE/包）**：
  - 包尾及每个 SF 组尾写 `epoch`，收端检查每个 512B X 单元末尾 8B `!= 0xFFFFFFFFFFFFFFFF` 且 SF 组尾 `== epoch`；
  - 缺点：需要预填 `0xFF` 哨兵（单轮探针靠 Host `inbox.fill_(-1)`），且输入限制为有限 FP8（不能出现连续 8 字节 `0xFF`）；
  - 若未来融合采用该方案，必须做 `dispatch_inbox` **双缓冲**，并在 **AIV0 进入 `combine_reduce` 的空闲等待期**（与 `combine_input` 哨兵清理同位置）仅清理上一轮实际写过的 512B 尾 32B（EP64 BS1024 全卡仅 ~1.7 MB，每核 ~55 KB，耗时 ~1–3 µs；行数直接复用双缓冲的 `expert_recv_stats`）。
- **`so`（每批次每 peer 1 条 8B `SO WRITE`）**：
  - 新计划（`expert/group/block`）中 `step = core + (task % peers) * senders`，同一 `(src, dst)` 恒由同一 `tx_core` 和同一 SQ 发送；
  - 包尾写单调递增 `stamp = (epoch << 32) | (batch + 1)`；每批次对涉及的 `peer` 去重，在每个 `peer` 最后一个 payload 后补 1 条 8B `SO WRITE` 写到远端 `probe_so_commit[src]`（前 `K-1` 个用 `kStrongFenced = 0x0e`，整批最后 1 条用 `kStrongFencedCompletion = 0x2e`，整批仅 1 个 CQE + 1 次 Doorbell）；
  - 收端仅需 2 次标量读（`tail` 的 `stamp` + `probe_so_commit[src] >= stamp`），**零 `0xFF` 清理、无 FP8 值域限制**；
  - `legacy` 对照路径下每包后补 1 条 8B `SO WRITE` 写 `dispatch_ready[dst]`。

### 4. Inbox 显存与源端紧排评估
- 非紧排最坏上界在 EP64 `capacity=1024` 时单 bank ~2 GB（双缓冲 ~4 GB）。
- 按源端算 `packet_prefix` 紧排（参考 `ep16` `18d9e82`）在 EP16（`E_local=24 > topk=6`）可省 ~73% 显存；但在 EP64（`E_local=6 == topk=6`）最坏数学上界不变，只改善连续局部性与清理范围。
- 若 EP64 双缓冲显存紧张：剔除同机 8 rank（省 12.5%）+ 按实际 decode BS 建根 buffer，或给 `packets_per_source` 设合理冗余上限（如 64 包/source，双缓冲 ~600 MB）加断言兜底；**不要做接收端跨 source 全局紧排**（会多一次跨机 RTT 拖慢首包）。

---

## 四、当前分支 `77aaa54` 已完成的改动与验证

### 已提交并推送的改动（`9cf1fe5..77aaa54`）
1. **A/B 到达协议开关 `--probe-arrival {data-as-flag,so}`**：
   - `deep_gemm/include/deep_gemm/comm/urma.hpp`：新增 `kStrongFenced (0x0e)`、`kStrongFencedCompletion (0x2e)`、`mark_last_write_strong()`。
   - `deep_gemm/include/deep_gemm/layout/mega_moe.hpp`：新增 `ProbeArrival` 与 `probe_so_commit`（每 source 128B 对齐，EP64 仅 8 KB）。
   - `deep_gemm/include/deep_gemm/mega_moe.hpp`：`pack_batch`/`send`/`packet_ready`/`dispatch_probe` 完整支持 `data-as-flag` 与每批次每 peer 1 条 `SO WRITE`。
   - `csrc/apis/mega_moe.hpp`、`csrc/jit_kernels/mega_moe.hpp`、`deep_gemm/mega/inference.py`、`tests/test_mega_moe.py`、`scripts/run_megamoe_ep64.py`：全链路打通 `--probe-arrival`；`so` 模式下 `capture_packets` 自动跳过 `inbox.fill_(-1)` 和有限 FP8 断言。
2. **`kProbeGroup` 同机 8 rank 归属修复**：
   - `comm/mega_moe.hpp`（`probe_source`）、`mega_moe.hpp`（`scan`）和 `scripts/run_megamoe_ep64.py`（`probe_sources`）统一为 `[同机 8 | 跨组 32 | 同组跨机 24]`，`kProbeGroup` 的 `phase 0` 覆盖 `pos < half + local`（前 40 rank）。
3. **`build_metadata` 修复与提速**：
   - `ll_next_epoch` 通过 `ub_meta_bank[1]` 广播给全部 512 线程，修复 `expert_end - expert_begin > 32` 时 `thread_idx >= 32` 写 `0` 的隐患；
   - `kProbe` 下 `32 < num_ranks <= 64`（EP64）改为 **2 个 warp（64 线程）并发一轮轮询**全部 64 个源 rank 的 count 并合并前缀。
4. **合入 PR #25 `6aac4f8`**：`aiv1_epilogue_comm` 中 `ub_push_token` 对齐到 512B。
5. **本地验证状态**：
   - `tests/test_megamoe_timer_cpu.py` 全部 17 项 CPU 单测通过（含新增的 `test_probe_sources_group_places_local_and_cross_in_phase0`）；
   - `py_compile` 检查通过；
   - **尚未在 Ascend 集群执行 CANN/Bisheng 编译与 EP64 实测**。

---

## 五、下一步要改的点与实测清单（给下一个对话的直接 TODO）

### 阶段 1：先在 EP64 集群跑 `77aaa54` 的 A/B 对比（选定到达协议与发包策略）
```bash
# 1) Data-as-Flag 对照
python3 scripts/run_megamoe_ep64.py --LL 1 --clock-align 1 --routing balanced \
    --bs 128 256 512 1024 --probe-plan group --probe-arrival data-as-flag \
    --probe-senders 8 --probe-first-rows 16 --probe-db-bytes 0

# 2) Per-batch-per-peer SO WRITE 对比（零 inbox 清零）
python3 scripts/run_megamoe_ep64.py --LL 1 --clock-align 1 --routing balanced \
    --bs 128 256 512 1024 --probe-plan group --probe-arrival so \
    --probe-senders 8 --probe-first-rows 16 --probe-db-bytes 0
```
重点核对 `bs{BS}_blocks.csv`（块 0、块 1~3、尾块的 `remote_complete` / `copy_complete`）、`bs{BS}_packets.csv`（`db`、`elapsed`、`polls`）以及 `bs{BS}_rx_cores.csv`，并补充对比 `--probe-plan expert / block`、`--probe-senders 16`、`--probe-first-rows 4 / 8 / 16`、`--probe-db-bytes 1 / 0 / 32768` 和 `--routing uniform / skew`。

### 阶段 2：探针里与迁回融合内核 `409f609` 必须改掉的 5 个核心点
当前探针（`77aaa54`）为了快速验证网络与调度，仍保留了几处**仅适合独立探针、不可直接照搬进融合内核**的实现，后续按以下优先级改造：

1. **【P0】把 `pack_rows` 和 `move_rows` 从 SIMT `asc_ldcg/asc_stcg` 换回 MTE2/MTE3 连续 DMA**：
   - **现状问题**：当前 `pack_rows`（合包）和 `move_rows`（解包 + 同机拉取）全用 SIMT `uint4` 拷贝，占用 `PIPE_V`（融合后会与 AIV1 的 SwiGLU/量化争抢向量单元），且 `asc_stcg` 绕过 L2（融合时 AIC 读 `routed.l1_acts` 需要 MTE3 `kWriteThroughShare` 命中 L2）。
   - **改法**：
     - 远端解包：接收端确认到达后加 `DSB_DDR` + `PIPE_S -> PIPE_MTE2` acquire 同步，用 **MTE2（`NOTALLOC_DROP`）** 一次连续拉多行（如 `M128` 下每核连续 4 行 `X` 和 `SF`）到 UB，再用 **MTE3（`kWriteThroughShare`）** 连续写进 `routed.l1_acts`；
     - 发送端合包：用 MTE2/MTE3 3-slot 流水（`stage_idx = row % kNumPullStages`）写本地 `dispatch_send`。
2. **【P0】同机 8 rank 的 `route/weight` 改为 `build_metadata` 顺手发本地 `fast_src_metadata`**：
   - **现状问题**：当前 `move_rows` 对同机每一行都要跨卡做 2 次 4B 标量读（`expert_token_topk_idx` + `topk_weights`）。
   - **改法**：在 `build_metadata` 里仅对**同机 7 个 peer** 发送 8B `fast_src_metadata`（开销极小），接收端本地读 8B 后直接用 MTE2 跨卡拉整行 `X` 和 `SF` + MTE3 `kWriteThroughShare` 写 `routed.l1_acts`。
3. **【P0】取消静态 8 发 / 24 收分核，改为 32 核交错收发 + 计算**：
   - **现状问题**：`senders=8` 只用 8 条 URMA SQ 且发完闲置；`senders=32` 严格先全发完+排空 CQ 才开始收，无法体现首块提前启动。
   - **改法**：迁回融合 `aiv1_epilogue_comm` 时，32 个 AIV1 核统一在主事件循环里交错推进 `advance_dispatch_send`（32 条 SQ 全开，Phase 0 优先）+ `advance_dispatch_pull`（首块优先，不阻塞）+ `advance_epilogue` + `advance_combine_push`。
4. **【P1】按阶段 1 的 A/B 实测结果敲定到达协议与双缓冲**：
   - 若 `so` 延迟与 `data-as-flag` 持平或更快：采用 **`dispatch_inbox` 双缓冲（或单缓冲 + `peer->retired.epoch` 门控）+ 每批次每 peer 1 条 8B `SO WRITE`**，彻底省掉哨兵清零和 FP8 值域限制；
   - 若 `data-as-flag` 明显更快：为 `dispatch_inbox` 和 `expert_recv_stats` 增加 `(epoch & 1)` 双缓冲，并在 **AIV0 进入 `combine_reduce` 初期**复用 `ub_sentinel_block` 异步清理上一轮写过的 512B 尾 32B。
5. **【P1】`build_metadata` 收 count 算 prefix 与发 metadata 并行 + Phase 0 prefix 提前释放**：
   - 在 `kProbeGroup` / 融合双 32-rank 模式下，Phase 0（同机 8 + 跨组 32 = 40 rank）的 count 到齐后即可先发布 Phase 0 prefix 唤醒 AIV1/AIC 启动首块，不等 Phase 1（同组跨机 24 rank）的 count；同时让 Warp 0/1 专职收 count 算 prefix，与其余 warp 发同机 `fast_src_metadata` 并行。
6. **【P2】融合后最终回归验证**：
   - 以 `409f609` 为基线，在 EP64 上同条件对比：首块 `AIC_GMM1_ISSUE` 起点、后续 `AIC_GMM1_WAIT` 气泡、尾块完成时刻、关闭打点后最慢 rank 的 P50/P95，以及多轮连续执行（无 Host inbox 清零）的精度校验。
