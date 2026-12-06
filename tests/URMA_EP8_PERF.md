# 单机 EP8：MTE / URMA 写回微基准

基于 `cdcabea3e6b133d42c5598775bab03ddf0ad7e48` 已通过的 CTP 写回探针。正式 MegaMoE 和 v3 timer 都不变。这里没有 GMM、Dispatch、共享专家或 token 归约，不能把每批行数当完整算子的 BS。

- 08 CPU3 的单机 8×Ascend950DT，CANN 9.3；一个 AIV/rank，对相同相邻 rank 发相同的 BF16 行字节数（H5120，10,240 B/行）。只测一条相邻链路/每 rank，不当多 owner 峰值或跨机数据。
- 分别测每 rank 每批 1、16 行；每档 MTE / URMA / URMA / MTE 交替。每窗热身 10 次，记录 20 次；以每轮八 rank 中最大本地耗时为准，每窗取后 10 轮均值，再对两窗取均值。相对增加率 `(URMA/MTE - 1) × 100%`，正值更慢。
- 区间是 device-side 发起到本地确认该批完成，MTE 用原生 MTE3 完成边界，URMA 用 CANN Drain，两个 backend 都在计时外做 ready/ACK 和收端校验。batch 16 是多笔按行传输后统一等待，不是把数据打成一笔连续写。用 payload 除以观察耗时只能给传输微基准的等效率，不是链路峰值或 MegaMoE 整核 Duration。
- `run_urma_link_probe_08.sh perf` 使用任务隔离目录、CANN 编译、八卡健康/空闲、锁和 start-once 检查；失败保留证据。`summarize_urma_ep8_perf.py` 要求成功退出且完整 8 rank、全部 1,280 条设备采样，不把失败或缺 rank 的数据汇总成成绩。

## 2026-12-04 实测

08 CPU3 本机、八卡；设备结果 8/8 均 `0x600d`，逐字校验通过，进程退出 0。8 个窗 × 20 条 × 8 rank = 1,280 个有效设备周期数，按合同取后 10 轮的 rank-max：

| 每 rank 每批 | MTE 两窗 (µs) | URMA 两窗 (µs) | MTE / URMA 均值 (µs) | URMA / MTE | MTE / URMA 等效 GB/s/rank |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 行 / 10,240 B | 0.6670 / 0.6671 | 3.9308 / 3.8230 | 0.66705 / 3.87690 | 5.812× | 15.35 / 2.64 |
| 16 行 / 163,840 B | 5.3754 / 5.3837 | 13.8517 / 13.9689 | 5.37955 / 13.91030 | 2.586× | 30.46 / 11.78 |

原始回执 `outputs/ds-urma-ep8-transport-perf-WA6J5sHB/probe.log`，SHA-256 `dd897758c53cfaabb3812e4922b54579f5a1a8d934b4cfb8616ba718dcb3fce3`。设备对象 `b989f97b347457cbe8bce6c58147ab86fef52ecdf52fa4ef6deacde314fe017b`，host 库 `ed1cbf51e2631f77effdf24a3df23f7a8a53d95019f55d4e2e02832cc8fd1e81`。数据核验/等待 ACK 不计入指标；目的槽复用仍由 ACK 保护。URMA 使用每行一次默认 `WriteNbi`（自动 commit），每批一次 `Drain`。差距随批量变小，但并未做关闭逐行 commit 的单变量消融，不能把差距全归到 commit。

结论限于单机单 AIV owner：保留同机 MTE。真实跨机性能、批量共用一次 commit、完整融合算子的收益仍未测。
