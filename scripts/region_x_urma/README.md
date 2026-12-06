# Region X EP64 Combine URMA 实验包

固定 Flash H5120 / I2304 / E384 / TopK6 / shared1 / LL，单跑 BS1024 balanced。
八个节点各八 rank。只测一窗 URMA，MTE 前向只做 BF16 和专家计数对照。
实发跨机行数、profiler timer-off rank-max/min、v4 热态 trace 和审计回执都在一个 RUN。

## 构建和封存

在匹配 X 的 Linux aarch64 构建容器中加载 CANN 环境，用有 PyTorch 和 torch-npu
构建依赖的 CPython 3.12。wheel 和实验包目录须是新路径。

```bash
bash scripts/region_x_urma/build_bundle.sh \
  /usr/local/python3.12.13/bin/python /deepep-test/ds-timer-build/main-timer \
  /mnt/share/ep64-flash-region-x/artifacts-timer/urma-ep64-<commit> \
  /mnt/share/ep64-flash-region-x/artifacts-timer/urma-ep64-<commit>-sealed
```

脚本复用仓库的 wheel 构建器，验证源码提交、wheel SHA 和包内 JIT 文件，再一次性发布
封存目录。若只改了允许复用 wheel 的 runner 文件，可以在源码 checkout 直接用
`python3 scripts/region_x_urma/run_once.py --seal-wheel <wheel> --output <新包目录>`。

## 交接与运行

交接前对封存目录实际运行一次下列命令，附加 `--prepare-only`。它核对 SHA，
封存一个新 RUN 和 manifest，返回 `PREPARED`。

```bash
python3 <封存目录>/run_once.py --hosts <预约的八节点文件> --port <预约端口>
```

正式运行需要八个既有可信 SSH 目标和各节点的 `deepep_test` 容器。
如 SSH 目标与容器 IP 不同，传同序的 `--ssh-hosts`。健康门禁默认八卡 OK
且八卡空闲。已获授权的单节点例外传 `--allow-alarm-node <0–7>`。
每次生成新 RUN。失败时看 `launcher-logs/node_*.log`、`control/abort_*.json`
和 abort 回执里的 node-local worker 路径。实机成功以 `summary.json` 完整审计为准。
