# DS timer v4 在 POD 上的 Combine URMA

基线固定为 exp 的 `00042be25a8060501c2c56e03593b3121e15254e`。这个 runner 在 EP64 BS1024 **显式选择 LL**。早期 v3 探针和非 LL 窗口模型保留作参考。首个融合候选应覆盖 LL，沿用 v4 的 Dispatch、GMM、BF16 行布局和尾部 sentinel。

## 本地实验

| 实验 | 只改什么 | 验收 |
| --- | --- | --- |
| R0 传输 | 同一对 peer、同一 BF16 行大小，比较 MTE、逐行 commit、每批 commit。每批 1、16、64 行，左右镜像顺序，每窗 10 热身、20 样本。 | 8 rank 首读逐字校验和目标槽 ACK。记录逐轮 rank-max、批量摊销、退役耗时与 payload GB/s。若 SDK 合并 doorbell 仍慢，下一项单独试批量 WQE 与稀疏完成点。 |
| R1 融合正确性 | 仅在 GMM2 结果就绪后的 AIV1 写回切 CTP。单机用显式测试模式选非 self peer，生产候选用真实拓扑选跨机 peer。 | 对同一输入逐 rank BF16 位级等价，专家计数一致。确认 CTP 行/字节数、同机未选 peer 和 self 走 MTE。重复 epoch、skew、空 owner、尾窗、真实 ring 回绕各至少命中一次。 |
| R2 融合性能 | 同拓扑、同 v4 timer、同输入、同 JIT 配置，MTE/URMA/URMA/MTE。 | 主要看 BS1024 每轮最慢 rank 的 profiler 整核 Duration，10 热身、20 测量取后 10。至少两个独立交替组，按 MTE 自身重复波动判定持平，跨窗重复回退则继续。保留每轮数据和 rank 内 trace。 |

EP8 用 H5120、I2304、E48、TopK6、shared1、clamp10、LL，与 EP64 E384 保持每 rank 6 个 routed expert、同样权重形状和 BS。BS1024 balanced 每 rank 6144 个 BF16 专家结果，约 60 MiB，24 个有效 M-block。按 v4 的布局公式 ring 为 48 个 block。BS2304 balanced 预计 54 块，专门用来触发回绕和不足 16 块的尾窗。BS32/偏斜覆盖小负载及空贡献。按实际计数记录命中，公式估算不当设备回执。

## 设备协议

1. Host 先复用 `HCCLSymmetricBuffer` 已注册的根区域，使用该注册标签单独取得 CTP channel 的地址。GMM2 ring 和 `combine_input` 都在这块根区域内。校验每 peer 的目标 base/size、注册生命周期，以及 owner 到 SQ 的一一归属。控制地址按实际通知通道取得。默认 MTE；实验要求 URMA 时缺 link 或注册失败直接报错，记录用量以排除静默回退。
2. AIV1 等原 `kLinear2Ready`，按原元数据写同一 `combine_input` 槽。保留现有 32 个 row owner，先验证每个 AIV1 一条私有 SQ 能否通过 CTP shared Jetty 覆盖多 peer。按原 row owner 分工才能沿用已有进度计数，也能避免让一个核串行收整卡的 BF16 行。批满、窗口边界及尾段提交；64 条作为首个筛选档，再按实际 SQ credit、ready 等待和尾部数据调批量。确认有限数量的 SQ 可覆盖 EP64，避免按 AIV×peer 盲建队列。有在途空间就继续推进原 Dispatch、SwiGLU 和 Combine。SO 的覆盖范围按实际 QP 核对。
3. **源回收**仅在本窗口所有相关 SQ 确认不再读源 GM 后累计 `kCombineSent`，符合原 16-block 粒度。MTE 分支也要完成其读源。每个 owner 对空份额计入。LL 若从不回绕，可将最后一批完成合并到尾段；回绕用例必须先归还旧窗口，避免 AIC 卡在等 credit。
4. **远端可读**单独验证。旧 ops 的 RO WRITE + 同 QP SO flag 以及 DeepEP 的分 lane CQ/credit/SO 可借鉴。先用探针证明目标 fence 和 ready 通道，证明 local retire 后覆盖源行及对端看到 ready 立即逐字正确。LL 等所有发送通路满足可见性后，走原有 AIV 会合及 sentinel，再归约。以后如需 non-LL，沿用连续的 `combine_ready_prefix`，按实际尾窗发布。

## POD EP64 验收

EP8 的同机 CTP 是验证传输、窗口与同机整核开销的测试配置。真实机间 peer 选择、Clos 带宽以及多 rank 争链路需要在 POD 上测。先测双机可见性，再做 POD EP64 BS1024 的同窗 v4 MTE/URMA，跟同配置、同 timer 的 PC16 参考比较。记录实发跨机 bytes、窗口完成、SQ/CQ 等待、AIC ring credit 等待、Combine 尾部、完整 kernel 的 rank-max。ISSUE span 用于定位提交开销，不用来当链路带宽。加速只能先扣掉 POD 与 PC16 差距中真正由 Combine 决定的部分；Dispatch 保留独立时间账。

## 2026-12-04 的首轮基线

08 CPU3 八卡，CANN 9.3。v4 MTE 的两窗 rank-max 均值为 651.609 和 653.900 µs，总均值 652.755 µs。8 个 rank 的 6 个专家计数各为 1024，重复 BF16 输出一致，8 份原生 v4 trace 齐全。证据在工作区 `outputs/ds-v4-mte-baseline-ep8-r01`。这两个窗属于同一个原生进程，正式 A/B 再重测 MTE。

首个批量探针在 08 编译链接通过。3 次在锁后准入时没有八卡空窗，随后一次通过准入但首个 HCCL all-reduce 就报 507018，未取得 CTP channel 或计时样本。保留 `outputs/ds-v4-urma-batch-ep8-r02` 至 `r05` 的分次证据。

随后在 03 CPU1 的 8×950DT 完成三臂镜像对照。8 rank 首读逐字通过，共 2,880 个设备采样。每窗后 10 轮取逐轮 rank-max 后求均值。数值是微基准的提交至完成合计，计时区间在 ready 和 ACK 之前。

| 行数 / rank / 批 | MTE（µs） | URMA 逐行 commit（µs） | URMA 每批 commit（µs） | 批量对 MTE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1.589 | 4.030 | 3.967 | +149.6% |
| 16 | 12.859 | 14.017 | 12.351 | −3.95% |
| 64 | 50.831 | 54.213 | 35.399 | −30.36% |

64 行批量的同一口径有效 payload 速率为 MTE 12.89 GB/s/rank、CTP 18.51 GB/s/rank。证据 `outputs/ds-v4-urma-batch-ep8-r03cpu1/probe.log`，SHA-256 `7152b9e09fe2214a5e1f84517b32f8dde99a170a84599f0319afdffde9e2059b`。这个 03 的同机传输对照与 08 的融合基线各自成立，整核还须在同一台机器做 MTE/URMA A/B。

同机独立复跑在完成后覆盖源槽，再发 ready，8 rank 首读逐字仍全部通过。16 行的 MTE / 批量 URMA 为 12.859 / 12.408 µs，64 行为 50.870 / 35.664 µs。覆盖、ready、ACK 和校验均在计时区间外。证据 `outputs/ds-v4-urma-batch-ep8-r03cpu1-clobber/probe.log`，SHA-256 `a7ece8474a4dae6bde68b17a029833d908ecbf0881d30aa0c32a4d6bf09c11b6`。

## EP8 LL 融合候选

实验入口为 `SymmBuffer.prepare_combine_urma()` 后 collective 调用 `fp8_fp4_mega_moe(..., low_latency=True, combine_urma=True)`。每个 AIV1 独占一个 SQ，按原路由写 BF16 到原目标槽，self 走 MTE。当前候选用原有底层 Jetty 的 WRITE 与 NOP checkpoint，攒 64 条、到 ring 回绕窗口边界或收尾时提交。SQ 压力、源槽归还和尾部 sentinel 之前收 CQ。CANN 9.3 在 C++20 下的 Hcomm 头文件冲突通过仅对 CTP JIT 使用 C++17 解决。

08 CPU3 在 BS1024 / BS2304 完成原始 MTE 与 CTP 融合核逐 rank BF16 位级对比。专家计数相同，两个 case 全组实际 CTP 行数分别为 43,008 / 96,768，均符合 balanced 工作量；BS2304 执行 54 个 routed M-block，覆盖 48 槽回绕。证据 `outputs/ds-v4-urma-fused-ep8-r04`。

首版全矩阵对应 `6bf9663`，同进程 timer-on ABBA，逐轮 rank-max、每窗后 10 轮。七档 BF16 位级和 CTP 行数校验均已通过。绝对耗时见 `outputs/ds-v4-urma-fused-ep8-abba-r05/summary.json`。

| BS | MTE（µs） | CTP（µs） | CTP 增加率 |
| ---: | ---: | ---: | ---: |
| 32 | 70.17 | 80.45 | 14.64% |
| 64 | 73.10 | 89.10 | 21.88% |
| 96 | 86.82 | 107.67 | 24.02% |
| 128 | 107.66 | 132.53 | 23.11% |
| 256 | 196.57 | 238.39 | 21.28% |
| 512 | 345.94 | 404.94 | 17.05% |
| 1024 | 655.10 | 679.71 | 3.76% |

按各 rank 本地 trace 算最后一笔 Combine ISSUE 到 kernel 尾的距离，再取八 rank 中位数。BS128 为 MTE 12.80 / CTP 37.45 µs，BS512 为 22.42 / 102.69 µs，BS1024 为 48.59 / 96.87 µs。这里包含最后在途传输、握手、归约等，不当作 URMA 带宽。下一版本在下一块 GMM2 尚未就绪时提前提交已攒够的 WQE，先检查尾部能否收短。

等 GMM2 时提前提交的第一组结果：`40332a2` 在 BS≤256 攒到 4 条即提交，`8d72785` 进一步让 BS512/1024 攒到 16 条时提交。两组都与本次进程内的 MTE 比，7 档逐 rank BF16 和 CTP 行数均匹配。

| BS | MTE（µs） | 提前提交 CTP（µs） | CTP 增加率 |
| ---: | ---: | ---: | ---: |
| 32 | 70.32 | 78.13 | 11.11% |
| 64 | 72.30 | 84.43 | 16.78% |
| 96 | 86.54 | 98.71 | 14.07% |
| 128 | 107.87 | 120.65 | 11.85% |
| 256 | 196.12 | 207.10 | 5.60% |
| 512 | 345.59 | 368.00 | 6.48% |
| 1024 | 652.91 | 649.31 | −0.55% |

BS32–256 的证据为 `outputs/ds-v4-urma-fused-ep8-early-abba-r06/summary.json`，该轮共享根容量取 BS256。BS512/1024 的证据为 `outputs/ds-v4-urma-fused-ep8-early-large-r07-resume/summary.json`，共享根容量和首版同为 BS1024。BS1024 的 −0.55% 解读为持平。

统一候选 `7142e80` 用同一份代码和 BS1024 根容量复跑七档。小 BS 有待发数据且 GMM2 尚未就绪就提交，BS512/1024 每批上限缩到 32 条。仍沿用原尾部 sentinel、每 16 块的源 ring 信用和 AIV1 owner。七档 BF16 位级、专家计数和实际 CTP 行数均通过。

| BS | MTE（µs） | CTP（µs） | CTP 增加率 |
| ---: | ---: | ---: | ---: |
| 32 | 70.14 | 77.61 | 10.64% |
| 64 | 72.96 | 84.40 | 15.68% |
| 96 | 86.68 | 99.08 | 14.31% |
| 128 | 107.44 | 120.34 | 12.01% |
| 256 | 196.27 | 206.13 | 5.02% |
| 512 | 346.08 | 361.98 | 4.59% |
| 1024 | 656.51 | 649.12 | −1.13% |

完整计时和 trace 证据在 `outputs/ds-v4-urma-fused-ep8-batch32-r08`。用工作区 `analysis/ds-urma-v4-ep8/run_probe.py <worktree> <new-output> --fused --wait-seconds 150` 执行，`summarize_fused.py <output>` 审计所有 rank 的四窗回执。结论限单机 EP8；POD EP64 的跨机收益需要另测。

候选 `52a6e5d` 在最后一条 WRITE 上设置 fence 和 CQE，去掉单独的 NOP WQE。接收位置、源槽回收和尾部 sentinel 均沿用上述协议。七档 BF16 位级、专家计数和 CTP 行数再次通过。

| BS | MTE（µs） | 最后一条 WRITE 发 CQE（µs） | CTP 增加率 |
| ---: | ---: | ---: | ---: |
| 32 | 69.99 | 77.09 | 10.14% |
| 64 | 72.83 | 83.72 | 14.95% |
| 96 | 86.74 | 98.74 | 13.84% |
| 128 | 107.69 | 119.57 | 11.02% |
| 256 | 196.22 | 205.85 | 4.91% |
| 512 | 346.08 | 360.64 | 4.21% |
| 1024 | 654.63 | 649.12 | −0.84% |

证据在 `outputs/ds-v4-urma-fused-ep8-write-cqe-r10`。去 NOP 对部分档位的差距只有约 1 µs，小 BS 的大头仍在整核尾部。BS1024 压到 649 µs 的主要改动是提前提交与批量上限。首版到统一批量候选的各 rank 本地最后 Combine ISSUE 至 kernel 尾，中位数从 96.87 收到 64.57 µs。

同一提交另跑 BS2304，8 rank 的 BF16 位级对照和 96,768 条 CTP 行计数通过。保存于 `outputs/ds-v4-urma-fused-ep8-write-cqe-wrap-r11`。r10/r11 压缩证据 SHA-256 分别为 `71a3c33dda1f777d28ce1d3c24cae09a3a4d34a9adf88ffecbdabacf18f80c02` 和 `56d710463fbea6dfe5cac89e0d3855cde98c62b4c3fd78a4c70df8d374fc83f8`。
