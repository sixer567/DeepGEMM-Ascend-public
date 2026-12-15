# MegaMoE EP64 交接｜让首个 routed GMM1 更早启动

2026-12-14 · 分支 `codex/urma-dispatch-packet-probe` · 实现 `fa7d0db` · 融合基线 `409f609`（`codex/pr43-urma-m128`）

**最终要验证两个收益。首个 routed GMM1 能否更早发射，Dispatch 能否更早把后续各块送齐。** 同时检查最慢 rank 的整核耗时，避免首块提前、后续断供或尾块变慢。

当前版本只跑 Dispatch，AIC 不执行 GEMM。旧版逐包测量见 `92a5508` 的 EP64 报告。下述新增调度尚未编译或实测。

## 分核与批量收发实验

保留 `--probe-plan legacy` 作为默认对照。使用新计划时，AIV0 生成路由和接收前缀，AIV1 收发。示例命令如下。

```bash
python3 scripts/run_megamoe_ep64.py --LL 1 --clock-align 1 --routing balanced \
    --bs 128 256 512 1024 --probe-plan block --probe-senders 8 --probe-first-rows 4 --probe-db-bytes 0
```

| 计划 | 本核优先级 |
|---|---|
| `expert` | 按本地专家序号推进，每个专家内优先跨组 |
| `group` | 先发跨组所有专家，再发同组跨机数据，各 SQ 独立切换 |
| `block` | 首块、GMM1 首轮其余块、后续块。源端按平均行数估算优先级，接收端按实际前缀和 FRAC_MN 分块 |

新计划默认使用 8 个发送 AIV1、24 个接收 AIV1。选 16 时收发各半，选 32 时每核先发完再接收。每个来源给每个专家的第一包可设为 1～16 行，默认 16，后续每包最多 16 行。按路由扫描分段发布已写完的完整包，扫描结束发布尾包和最终行数。首包拆小会增加包数，源端优先级不影响收发行数。

新计划中，`--probe-db-bytes 0` 按当前可用工作合批，1 逐包，其他值按字节阈值提交。每批最多一个 VF 的 warp 数，每个 SQ 每批敲一次 DB，批尾请求一个 CQE。没有跨核等待凑批。旧版的字节阈值语义见下表。

接收端按前缀搬运远端包和同机行到独立的 X、SF、route/weight 存储区。按最坏路由预留，额外空间约为 `容量 × 专家总数 × (hidden + SF 字节数 + 8)`。离线摘要检查从搬运结果读取。每个包依赖第一次消费它的块，跨块包会计入涉及的所有块。

- `bs*_blocks.csv` 中的 `copy_complete` 包含同机搬运，表示相关搬运 VF 全部完成的观测时刻。尚未接入融合 ring、共享专家或 AIC 的 ready 协议。
- `bs*_rx_cores.csv` 按核输出轮询和搬运的累计系统周期、轮数和无搬运轮数。轮询包含等待前缀，搬运包含本轮所有就绪包。不同核的耗时可以重叠。
- `rank*_packets.json` 的 `batches` 按首包 slot 索引，依次记录 VF 发射前后、打包完成、DB 提交、SQ 搬运发射和完成、Jetty 初始化结束。均为本地时钟观测值，SQ 完成观测可能晚于实际 DMA 完成。打点扰动尚未量化。

下文介绍旧版 `legacy` 对照路径。

## 接手后先跑什么

先在同一套 8 机 × 8 卡 A5 环境跑 BS128、256、512，使用均衡路由、每包提交。先确认包数、内容和跨 rank 时钟，再看首四块及末块。第二轮只改变 Doorbell 策略，第三轮补小 BS、随机和偏斜路由。

从已配置好 EP64 的 0 号节点、仓库根目录执行。多机脚本按 Git HEAD 打包，先确认 HEAD 包含 `fa7d0db`，默认主机列表及顺序与分配的机器一致。自定义机器用 `--hosts` 传入 8 个节点，当前节点放在首位。每机的 8 个 rank 连续编号。

```bash
git merge-base --is-ancestor fa7d0db HEAD
python3 scripts/run_megamoe_ep64.py --LL 1 --clock-align 1 \
    --routing balanced --bs 128 256 512 --probe-db-bytes 1
```

| `--probe-db-bytes` | 当前实现 | 主要观察 |
|---|---|---|
| `1` | 每包敲一次 Doorbell | 首包提交、首块到齐、提交次数 |
| `0` | 各 SQ 在本核当前 expert 的任务结束时提交 | 同一 expert 合批增加的等待 |
| `32768` 或 `65536` | expert 0 逐包提交，后续累计到字节阈值提交 | 保住首块的同时能否加快中间块和尾块 |

以上策略遇到队列容量限制、下一项路由未发布或发送结束时可以提前提交。各核独立推进，没有全组等待。省略该参数会走常规融合路径，无法生成逐包数据。当前分组顺序固定，三种参数只改变提交策略。

```bash
for db in 1 0 32768 65536; do
    python3 scripts/run_megamoe_ep64.py --LL 1 --clock-align 1 \
        --routing balanced --bs 32 64 128 256 512 1024 --probe-db-bytes "$db"
done
```

选出候选后，用相同 BS 分别改成 `--routing uniform` 和 `--routing skew` 复测。每次保留程序打印的输出目录、`config.json`、提交号、CANN 版本和节点顺序。

**检查打点开销。** 普通运行默认预热 10 次，再采集 1 次逐包记录。允许 PMU 采集的环境可追加 `--measure-timer`，关闭和开启打点各预热 10 次、测量 30 次，之后再单独采集一次逐包记录。比较 `bs{BS}_probe_pmu.json` 中 `0` 和 `1` 的 `slowest_rank_us` P50、P95。受限 SSH 模式不支持这个参数。单次逐包记录只能解释这一轮，统计启动时延分布需要重复采集。

## 当前版本具体测了什么

默认配置为 H5120、I2304、384 个 expert、TopK6、1 个共享 expert、M128/N512/K256。BS 表示每个 rank 的 token 数。输入为有限值 FP8 E4M3FN。

| 执行单元 | 在本版本中的工作 |
|---|---|
| AIV0 × 32 | 复用 SIMT 路由扫描，发布源端行数、epoch 和目的端 count。随后各 warp 并行探测分配到的来源和 expert，一个包未到时继续检查其他包 |
| AIV1 × 32 | 按 local expert 主序推进，优先跨组 32 个 peer，再处理同组跨机 24 个 peer。SIMT 从原始输入聚集 X、Scale、路由和权重，复用 Jetty 构造 WQE 并提交 URMA WRITE |
| AIC × 32 | 保留结束同步和 epoch 退休，跳过 GEMM。输出张量 y 无本轮计算结果 |

每包最多 16 行，一条连续 WRITE。H5120 每行 X 为 5120 B，Scale 为 160 B，路由索引和 FP32 权重各 4 B。X 连续放在包首，每 3 行 Scale 和 metadata 加一个 8 B epoch 正好占 512 B。尾组补齐。包长为 `5120 × 行数 + 512 × ceil(行数 / 3)`，16 行共 84,992 B。

接收侧依赖单个对齐 512 B 单元的原子性。每轮在时钟对齐放行前把 inbox 填为 `0xFF`。先看最后一个 Scale 组的 epoch，再检查其余组的 epoch 和每个 X 单元末尾 8 B 的哨兵。有限 FP8 输入排除了全 FF 冲突。整包可以跨多个原子单元，包尾先到仍要等其余单元。

**精度检查覆盖范围。** 采集结束后按 route 排序，比较发送端原始输入和接收端解包结果的 SHA-256，覆盖 X、Scale、route 和 weight，并校验收发记录一一对应。最终内容一致仍可能漏掉过早判定，后续要验证首次判定时读取的数据，并在融合版本检查最终输出和多轮缓冲复用。单轮测试前的全 inbox 初始化也要在恢复融合时单独评估。

## 如何读结果

先打开 `bs{BS}_blocks.csv`，按 `dst` 和 `pool_block` 查看。每个 rank 先看块 0，再看块 1 至 3 和最后一块。每块有 9 个 Linear1 N-block，32 个 AIC 的首轮预取覆盖 `ceil(32 / 9) = 4` 个 M-block。

**跨组填充在离线还原中保留。** 每个目的 rank 对同一 expert 按同机 8、跨组 32、同组跨机 24 的顺序拼接行，沿连续行号切 M128，仅切换 expert 时重新起块。前 40 个来源贡献 160 行、其余贡献 96 行时，第一块取 128 行，第二块取 32 + 96 行。跨块的包同时约束两个块。

`remote_complete` 取覆盖该块的所有跨机包中最晚的 `complete`。同机行占位置，当前没有测同机拉取，纯同机块该列留空，不能填成 0。这个值也没有计入 prefix、本地重排、MTE3 完成、`kDispatched` 发布或 AIC 等待。

再查 `bs{BS}_packets.csv`，用 `src,dst,expert,chunk` 定位包。时间戳已折算到同一参考放行点，单位是系统时钟周期，除以 1000 得到 µs。原始记录保存在各节点目录下的 `rankXXXX_packets.json`。

| 字段 | 解读 |
|---|---|
| `pack_begin / pack_issue` | 发送核提交合包 VF 前后的时间，二者之差只反映发射区间 |
| `batch_pack_observed / db` | 本批合包完成被观测到的时间，以及 Doorbell 提交后的取时。同一批的包共用这两个时间。按 `src,tx_core,batch` 区分批次 |
| `first_poll / last_miss / check_begin` | 首次检查、上次未通过检查、最终通过检查所在轮次的开始时间。首次即通过时 `last_miss` 为空 |
| `tail / complete / polls` | 首次看到包尾、首次确认整包通过的轮次结束时间及轮询次数。同轮完成的包可有相同时间戳 |
| `elapsed / clock_error` | `complete - db` 和两端时钟校准误差界之和。耗时包含排队与探测，时钟误差界不含轮询延迟 |

打点暂存在 UB，发送完成后集中导出。接收侧按每轮 SIMT 检查的起止时间记账。时间戳不要求先排空 CQ。若首包 `first_poll` 已晚于大量 `db`，且多数包一次就通过，应优先排查探测启动偏晚。若 `complete - tail` 大，检查分段到达及轮询周期。若两方案差距接近校时误差或轮询间隔，先重复实验。

## 下一步怎样证明首个 GEMM 更快

1. **先找拖慢整块的包。** 对每个 rank 比较首四块远端到齐时间、相邻块的供给间隔和全轮最晚 `complete`。同时看 `db` 距共同放行点的时间与 `elapsed`，区分源端发得晚和提交后等得久。比较各轮最慢 rank，保留首块、尾块对应的来源和包号。
2. **单独验证小 BS 是否需要分组。** 均衡路由下前 40 个来源平均贡献 `40 × BS / 64` 行，BS128 约 80 行，BS256 约 160 行。固定 Doorbell 策略后再增加直接 56 peer、同组跨机优先的对照。改变发送顺序需要重跑，离线重排行只能测试接收布局。当前版本没有这两个开关。
3. **恢复真实接收和计算。** 在融合路径补同机拉取、prefix、本地重排和发布 `kDispatched` 的时序，检查 AIC 等待 `kMetadataFull` 的时间。继续让 count 与数据发送并行，避免让 AIV0 等首批发送完才发 count。复用已有事件，避免为打点新增流水排空。
4. **与 `409f609` 同条件比较。** 固定输入、路由、节点和时钟配置，明确两边的 Dispatch 开关。每个 rank 从共同放行点量到首个 routed `AIC_GMM1_ISSUE` 的起点，排除 `AIC_SHARED_GMM1_ISSUE`。比较首块、后续等待、末块，以及关闭打点后每轮最慢 rank 的整核 P50/P95。确认精度通过、启动提前且没有把延迟推到后面，再选默认策略。

## 验证状态和代码入口

已通过 27 项 CPU 测试，包括 160 + 96 跨组填充、时钟偏移和摘要不匹配报错。CANN 9.2.3 Bisheng 已编译 5 组内核实例，覆盖 EP32、EP64、两种 hidden、打点开关和融合路径。另做了布局容量、512 B 对齐和 EP16/32/64 peer 映射检查。待验证项包括集群端构建、EP64 多轮精度、真实时延和插桩开销。

- [内核收发和打点](../deep_gemm/include/deep_gemm/mega_moe.hpp) 中查 `pack_dispatch`、`probe_dispatch`、`dispatch_probe`，融合基线查 `aic_gemm_pipeline`。
- [路由和 count](../deep_gemm/include/deep_gemm/comm/mega_moe.hpp) 中查 `build_metadata`。[包布局](../deep_gemm/include/deep_gemm/layout/mega_moe.hpp) 中查 `DispatchPacket`。
- [单 rank 采集和内容校验](../tests/test_mega_moe.py) 中查 `capture_packets`。[多机入口和跨组还原](../scripts/run_megamoe_ep64.py) 中查 `verify_packets`。
- [时钟对齐](megamoe-clock-align.md) 和 [CPU 回归测试](../tests/test_megamoe_timer_cpu.py) 可用于核对计时和输出格式。
