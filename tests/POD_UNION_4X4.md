# POD Union EP64 两阶段 MegaMoE

适用前提是 EP64 经过 8 个 Union 物理口，每口对应连续的 8 个进程组 rank。进程组 rank 0–31 为第一组，32–63 为第二组。端口映射请从 POD 部署拓扑取得。EP32 可用于两种同步模式的功能和耗时对照，按 0–15 与 16–31 分组，映射为每组两个物理口。HCCL host ID 用于建立 URMA 通道，两份映射按同一进程组 rank 顺序传入。

| 阶段 | Dispatch | Combine |
| --- | --- | --- |
| 0 | 各 rank 拉本组来源的 token 与 scale | 各 rank 将本阶段生成的 routed BF16 行写回本组 |
| 1 | 各 rank 拉另一组来源的 token 与 scale | 各 rank 将本阶段生成的 routed BF16 行写回另一组 |

每阶段按 expert 组织 M-block，允许 Dispatch、GMM1、SwiGLU、GMM2 和 Combine 在阶段内重叠。每个 AIV1 发完阶段 0 的 Dispatch 和 Combine 后，提交剩余 URMA WQE、收完 CQ，并排空 MTE3。两版在排空后按不同的范围切换。

| 模式 | 何时开始跨组 |
| --- | --- |
| `v2` | 当前 AIV1 排空即可开始 |
| `v3` | 同一 rank 的 32 个 AIV1 都排空才开始，零行 AIV1 也参与 |

各版都允许不同 rank 的阶段交错。GMM2 ring 回绕等 `kCombineSent` 放行，阶段 0 的最后一个窗口可以在不足 16 blocks 时收口。路由元数据和小控制消息可以跨组，最终仍通过 Combine sentinel 发布全量结果，并按 top-k 槽顺序归约。

## V4 固定 M-block

`union_sync='v4'` 保留全互拉时每个专家的 M-block 数量和每块有效行数。偶数专家按组内、跨组排源行，奇数专家反过来。相邻同组的纯块共用一个通信段，当前 AIV1 排空后切组。任意路由下，两个来源组的边界落在块内时，该块只分通信、不分 GEMM。

以 EP64 balanced 的 rank 0 为例，表里的纯块序列用 V2 的旧块号对照。V4 timer 里的块号沿专家顺序重新编号。

| BS | 每专家的原版块 | V4 通信顺序 |
| --- | --- | --- |
| 32 | 一块，有效 32 行 | 各块先填本组 16 行，再填跨组 16 行。凑齐块后算一次，跨组写回后补组内写回 |
| 256 | 一块，有效 256 行 | 各块先填本组 128 行，再填跨组 128 行。凑齐块后算一次，跨组写回后补组内写回 |
| 512 | 两块，各 256 行 | `M0 / M6 M7 / M1 M2 / M8 M9 / M3 M4 / M10 M11 / M5` |
| 1024 | 四块，各 256 行 | `M0 M1 / M12…M15 / M2…M5 / M16…M19 / M6…M9 / M20…M23 / M10 M11` |

混合段只在跨组行也写入后发布 `kDispatched`。跨组 Dispatch 和跨组 Combine 可按块重叠。跨组排空后补组内 Combine，两个组都写完才发布 `kCombineSent`。长混合段最多留一个 16-block 完成窗口，纯块保留原来的窗口回绕。V4 的跨组放行仍然以当前 AIV1 为单位。

## V5 延后组内 Combine

`union_sync='v5'` 复用 V4 的 workspace。两组来源都能填成整块、两组都非空、所有 routed M-block 能放入现有 48 槽 ring 时启用延后写回。BS512、1024 的 balanced 用例符合这些条件。每个 rank 先拉完本组 D1，期间允许同组 C1。D1 发完后暂停 C1，排空换到 D2。D2 发完后排空，再补 C1。C1 发完后排空，最后发 C2。每个 AIV1 排空自己的 MTE 和 URMA 后即可换组，不同 AIV1 可以错相。

BS32、256 的 balanced 用例沿用 V4 混合块，保留原块大小和有效行数，顺序为 D1 → D2/C2 → C1。两组边界不对齐或总块数超过 ring 时也沿用 V4 有界调度。

## 启用

在每个 rank 用同一份端口映射和模式构造 buffer，派生视图可从 base buffer 继承。端口 ID 允许任意编号，连续的每 8 个 rank 必须使用同一 ID，各区段的 ID 必须互异。提供端口映射时，`union_sync` 默认选择 `v3`。

```python
sym = deep_gemm.SymmBuffer(
    group, num_experts, capacity, num_topk, hidden, intermediate_hidden,
    num_shared_experts=num_shared_experts, union_port_ids=rank_union_ports,
    union_sync='v4',  # 保留原版 M-block，按相邻同组的块切换
)
sym.prepare_combine_urma(rank_hosts)
deep_gemm.fp8_fp4_mega_moe(
    y, l1_weights, l2_weights, sym,
    shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
    low_latency=True, combine_urma=True, timer=timer,
)
```

开启两阶段但使用 MTE Combine 时，省略 `prepare_combine_urma` 并传 `combine_urma=False`。全互拉基线使用单独构造的 buffer，省略 `union_port_ids`。所有组合使用同一组输入、权重、物理 rank 映射和 timer v4。阶段切换等待记入 AIV1 lane 的 `AIV1_SCHED_POLL`。

## 从 EP64 runner 切换

v2、v3、v4 和 v5 共用支持这些模式的 wheel。JIT 按模式分别编译并缓存 kernel。在协调节点上用同一个 `$WHEEL` 生成两个 run 目录。`$HOSTS` 是按 rank 顺序排列的 8 台主机地址，`PORT_ORDER` 是同一顺序下的 8 个物理 Union 端口 ID。每一项对应主机上的连续 8 个 rank。

```bash
python tests/run_dispatch_pair_ep64.py prepare "$RUN_V2" \
  --hosts "$HOSTS" --wheel "$WHEEL" --port "$PORT_V2" \
  --union-sync v2 --union-port-order "${PORT_ORDER[@]}"

python tests/run_dispatch_pair_ep64.py prepare "$RUN_V3" \
  --hosts "$HOSTS" --wheel "$WHEEL" --port "$PORT_V3" \
  --union-sync v3 --union-port-order "${PORT_ORDER[@]}"
```

按现有 EP64 流程在 8 台节点启动对应的 run。所有节点使用同一个 run 目录，节点编号依然是 0–7。模式和端口映射写入 run 的 manifest，`audit` 会核对各 rank 记录的模式。省略两项 Union 参数可准备全互拉基线。

## 验证

- CPU 检查运行实际的专家游标、任务调度器和完成窗口计算。从仓库根目录执行。
  ```sh
  c++ -std=c++20 -Itests/timer_cpu_stubs -Ideep_gemm/include \
      tests/pod_union_schedule_cpu.cpp -o /tmp/pod_union_schedule_cpu
  /tmp/pod_union_schedule_cpu
  ```
- POD 正确性对拍使用 EP64，H=5120、I=2304、384 routed experts、top-k=6、一个共享专家。先跑 BS256、1024 的 balanced 和 skew，再跑 BS2304 balanced 覆盖 48-block ring 回绕。另造一个阶段 0 无 routed 行的用例，同一 buffer 连跑不同路由以检查 v3 到达计数每轮清零。
- POD 性能用每轮 64 rank 中最慢的整核耗时。先对照全互拉 URMA 和两阶段 URMA，再用两阶段 MTE 看 Combine 后端的差异。同时采物理口吞吐，核实同一阶段的两组流量能一起跑到预期带宽。
