# 官版 DS + v3 timer：Combine URMA 准入

父版本 `fc5a2b91695f26d8b25cae971d8bd2b4b757b91e`（上游 PR35 `fd5d22d`）。默认 UBMEM/MTE、原生 ready 逻辑、调度、量化、共享专家、timer 事件和版本均未变。这个分支先做传输正确性准入，不把同主机数据当跨机性能。

## 两个条件不能混成一个

| 条件 | 原 DS 对应的位置 | 准入证据 |
| --- | --- | --- |
| 允许 AIC 覆盖源 GMM2 ring | AIC 等 `kCombineSent`，以 `kNumCompletionMBlocks=16` 为完成窗口 | `WRITE` 入队或 doorbell 不够。对应 source 的发送已读完，之后立即覆盖，接收端仍读到旧 payload。 |
| 允许接收端读目标 BF16 行 | streaming 的 `combine_ready_prefix`，或 LL 的单独尾部 sentinel | 接收端一看到 ready 就校验整行，不因一开始错误而反复等 payload。要证明 `Drain` 与实际 ready 通道的先后，不把 CQE 单独当成对端可见证明。 |

`combine_window_progress.hpp` 是非 LL 单聚合者的窗口合同。它分别记录提交、源可回收、远端可见；允许环槽按 source-safe 前缀回收，而向接收端发布必须满足同一连续窗口的两条条件。空 owner 也计入，尾窗按实际终点，重复或越窗不会推进。它还不在 MegaMoE 正式路径中；CPU 测试不证明跨核或跨机顺序。

## 原生探针

1. `run_urma_link_probe_08.sh` 在指定单机新建的任务目录运行。它编译小型 host helper，并在设备准入、锁和 `start-once` 后做原生 HCCL all-reduce，逐 rank 查询 HCCL 层 `[1]` 上的 `UB_MEM` / `UBC_CTP`。必须 8/8 rank 有回执才统计。某种 link 出现在图里只代表可尝试建立通道，不等于已传 payload。
2. `urma_combine_litmus.asc` 是传输语义用的独立 AIV 设备探针：每次发 Flash H=5120 的一行 BF16 字节数（10240 B），用 SDK 的 `WriteNbi` / `Drain`，随后立即覆盖源行，再经 UBMEM 发布 ready。接收端看到 ready 就核对每个字，不重试读。`urma_combine_litmus_host.cpp` 通过 HCCL 在**不同协议的通道**上分别取得同一注册标签的目标地址，并在所有连接合上后才提交探针；不要把原 `peer_ptrs` 当 CTP 数据目标。`run_urma_link_probe_08.sh litmus` 显式启用，仍受同样准入和一次性启动约束。它不用于测量性能，也不进入正式 MegaMoE 内核。
3. 原生 probe 通过后才做候选：第一步只走 **非 LL、真实跨机 peer** 的 URMA，不根据 rank 编号猜 host；同机和 self 保持 MTE。使用真实硬件链路、经验证的每 peer 注册地址及明确唯一的 channel/SQ owner，处理 SQ/CQ 实际退役和空 owner。先测尾窗、大小 BS、环回绕；LL 的最终 sentinel 单独对照后再开。不得靠大范围 barrier 或 per-tile FIX 排空获得 ready。

每个有效 A/B 窗保持同版 timer、同配置、同硬件，先拿 BF16 正确性和活跃路径证据，再比较后 10 轮全 rank-max 的融合核耗时。单机 EP8 可做同机回归；若只有 UB-MEM，此处不能证明跨机 Combine。跨机需至少两个获准、空闲且有 `UBC_CTP` 的节点。

## 首轮 08 CPU3 准入

- 初查 8 张卡健康且空闲，但这只是快照。第一次 host 编译发现 `/tmp` inode 耗尽，改用任务目录下的 `TMPDIR`，不清理系统目录；第二次 host 链接补齐与 DS 一样的 `hccl_fwk/hccl/hcomm`。
- 第三次 host helper 通过 CANN 9.3 链接，SHA-256 `2671a71227e6c8817b1a90497b5c729f61f95d95493665c18568c95ce3b52014`。启动门禁复查 **8/8 健康、6/8 空闲**，返回 75；`start-once.txt` 不存在，没有启动 rank。`/home/codex-deepep/ds-urma-combine-link-ep8.kk8tixdm/probe.log` 保留证据。
- 独立 AIV litmus 在 08 的 CANN 9.3 以 `dav-3510` 交叉编译并链接通过。本探针用 `-std=c++17`，避开该版本 Bisheng 和系统 libstdc++ 的 C++20 `<utility>` 重复声明；官版编译配置不变。最终设备对象 SHA-256 `3474a6cd5963e72d2e735cf84b20e21a52ced5478756a4540e7cc6c4496dd272`，日志 `/home/codex-deepep/ds-urma-combine-lint-ep8.DElvcAuY/compile.log`。
- 08 后续空出完整八卡，已跑一次同机原生图谱：all-reduce 结果为 28，退出 0；8/8 rank 全部收齐。HCCL 层 `[1]` 每个非 self 有向 pair 都公开 **2 个 UBC_CTP 链路和 2 个 UB_MEM 链路**（56/56 pair）。已下载的 `outputs/ds-urma-combine-ep8-link-20261204/probe.log` SHA-256 `0de028b0e48e3abec508d585cf0faf4d7f9f354817df2f97c42a48be97ac90c2`。这是图谱和 HCCL 连通，不是 URMA 写回成绩，也不是两台主机。

## 单机 EP8 完成与可见性验证

- 08 同机 8 个 rank 在 HCCL 图谱通过后，通过环形相邻 CTP 通道各发 16 行 × 10240 B。`Drain` 后立即覆盖源行，再通过 UBMEM 发布 ready；接收端首次读取逐字校验全部正确。**8/8** host exit 为 0、`device_status=0x600d`，共 **128** 行，整个启动退出 0。
- 设备对象 SHA-256 `3474a6cd5963e72d2e735cf84b20e21a52ced5478756a4540e7cc6c4496dd272`，host 库 `324630c57365459c1a9ed443bb2e4c6dcc7ab53c97775f288150318393dfabf1`，下载并校验的 `outputs/ds-urma-combine-ep8-litmus-20261204/probe.log` SHA-256 `3c8576ed7d4a1364dfb1ad86494d391e4aab3f3192c0b947d90ad232ef56519d`。原位置 `/home/codex-deepep/ds-urma-combine-link-ep8.bHcTL02E`；构建中 `memset_s` 链接依赖由该 SDK 自带 `libc_sec` 提供。
- 这个结果只支持**本机、单 AIV owner、逐行 Drain** 的顺序。源复用用单行槽验证，真正 GMM2 ring 的绕回、多 owner 和尾窗目前只有 CPU 合同测试，不是原生融合验证。没有启用跨机 Combine，没有跑性能 A/B，也没有改变 timer 或 MTE 默认路径。下一道准入应在两台获准空闲节点的真实 CTP 链路上执行同样的探针，再做非 LL 窗口级融合；不能把逐行 Drain 放进正式数据面来宣称性能无退化。
