# X 区：只跑 Dispatch-pair 候选，EP64 一次出耗时和 v4 JSON

一套 8 节点 × 8 卡，同一个 EP64 session 依次跑 **balanced：BS32、64、96、128、256、512、1024**，最后追加 **BS1024 skew** 检查双行命中。均为每 rank BS、Flash (H5120 / I2304 / E384 / TopK6)、1 个 FP8 共享专家、`low_latency=True`。**不跑官方组，不跑 BS4096，不跑 Golden**。

每个 case：前 10 次真实 forward 热身，再做 20 次 **timer-off** 整核 profiler 采样。后 10 轮逐轮算 64 rank 的 min/max，再各自平均。第 **31** 次真实 forward 打开 v4 timer，只采这一次，不计性能；提前做 JIT dry-run，不发真实 kernel。性能是完整 MegaMoE 融合 kernel 的 `Duration`，不是主机墙钟或整网时间。

## 1. 协调容器：提前 build 一次（不跑 NPU）

在推送的 `codex/deepgemm-ascend-dispatch-pair-timer` checkout 根下执行。CANN 9.3.0.P257，用已有成功 X 构建树里的 pinned 依赖和 `shim_compat`。`DONOR` 若实际路径不同，填该成功构建树，不填 wheel 路径。v4 的 buffer 长度编进了 host 扩展，不能照搬 v3 wheel 或只替换头文件。

```bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
TORCH_SITE=/usr/local/python3.12.13/lib/python3.12/site-packages
export LD_LIBRARY_PATH="$TORCH_SITE/torch/lib:$TORCH_SITE/torch_npu/lib:${LD_LIBRARY_PATH:-}"
SHARE=/mnt/share/ep64-flash-region-x
BUILD_PY=/usr/local/python3.12.13/bin/python
PY=/deepep-test/timer-env-main/bin/python
DONOR=/deepep-test/ds-timer-build/main-timer
ART="$SHARE/artifacts-timer/dispatch-pair-$(git rev-parse --short=12 HEAD)"
bash scripts/build_dispatch_pair_ep64_x.sh "$BUILD_PY" "$ART" "$DONOR"
```

如果同一提交已成功构建，复用该 `ART`。若 `ab5cfd5` 的候选 wheel 已成功构建，也可直接把 `ART` 指向那个产物目录；`prepare` 会核对提交间仅 runner/文档变更、wheel 回执与 v4 头文件，不需要为了改矩阵重编。它不会改 checkout，也不会给 8 台分别 pip install。首轮各节点只解包一次到本地，8 个 rank 共享本节点的 JIT 缓存。旧 `RUN` 封存的是旧矩阵，换新目录 `prepare`，不要复用旧 `RUN`。

## 2. 协调容器：封存本轮参数（不跑 NPU）

`HOSTS` 必须指向**本次已约的 8 台**的容器通信 IPv4 清单，一行一个，按节点编号排序。端口是本轮独占的示例值，确认没占用再填。

```bash
HOSTS="$SHARE/handoff/analysis/ep64-flash-region-x/hosts-region-x-ep64.txt"
RUN="$SHARE/dispatch-pair-runs/candidate-$(date -u +%Y%m%d-%H%M%S)"
mkdir -p -- "$(dirname -- "$RUN")"
WHEEL=$(< "$ART/wheel-name.txt")
"$PY" -I -B tests/run_dispatch_pair_ep64.py prepare "$RUN" \
  --hosts "$HOSTS" --wheel "$ART/$WHEEL" --port 29930
printf '%s\n' "$RUN"
```

## 3. 拿到独占：8 台容器各调用一次

通过已有 fanout 入口并行执行，不套 torchrun、不再单跑冒烟、不人工分成三个 job。同一个 `RUN`，`NODE` 分别为 0..7；保留现有节点接入和资源独占。timer buffer 额外约 217 MiB/卡。

```bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
TORCH_SITE=/usr/local/python3.12.13/lib/python3.12/site-packages
export LD_LIBRARY_PATH="$TORCH_SITE/torch/lib:$TORCH_SITE/torch_npu/lib:${LD_LIBRARY_PATH:-}"
PY=/deepep-test/timer-env-main/bin/python
"$PY" -I -B "$RUN/run_dispatch_pair_ep64.py" node "$RUN" "$NODE" \
  --python "$PY" --local-root /deepep-test/dispatch-pair-v4
```

脚本只做一次健康/空闲与 READY gate。失败不自动重跑；保留本地 `worker.log`、共享 `control/abort_*.json` 和 start-once。需要重跑先定位原因，再换新 RUN 和端口，不清理旧回执。

## 4. 审计并回报

```bash
set -o pipefail
"$PY" -I -B "$RUN/run_dispatch_pair_ep64.py" audit "$RUN" | tee "$RUN/summary.json"
```

看七档 balanced 和一档 skew 的 `rank_min_mean_us`、`rank_max_mean_us`。每组应有 **64 份 JSON + 64 份 cycle CSV**，共 512 份 JSON 和 512 份 cycle CSV。例如 `$RUN/nodes/node_0/bs96_balanced/rank0000_timer.json`。原始 profiler CSV 留在节点本地（见各节点 `receipt.json`）。

`tagged_dispatch_pairs` 是 trace 中带 `dispatch_rows=2` 的事件数，不是所有行的命中率。balanced 有 0 命中的档位时照实报告；skew 只有实际出现了双行记录才算验证覆盖。没有官方对照，不报“比官方快多少”。trace 只用于看 issue/等待，不用来算整核成绩。
