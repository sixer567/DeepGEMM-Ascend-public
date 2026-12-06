# MegaMoE 算子前时钟对齐

保持原生 MegaMoE kernel、打点位置和 v4 timer，仅为融合算子增加可选的设备时钟校准和定时放行。EP64 默认开启。

```bash
bash scripts/pull_and_run_megamoe_ep64.sh --timer 1
```

调用路径为入口脚本 → 集群 runner → `tests/test_mega_moe.py` → `fp8_fp4_mega_moe`。时钟对齐覆盖融合算子的性能采样、正确性主调用和 timer 采集。普通启动可用 `--clock-align 0` 关闭对齐。默认测试配置仍为 H/I=5120/2304、E384、top6、共享专家1、balanced、low-latency、FP8输入/FP4 routed权重/BF16输出。

## 放行位置与时间映射

独立的 HCCL SymmBuffer mailbox 用于校准，采用64组四时间戳样本中的有效最小RTT估计本卡到rank0偏移。所有rank使用共同reference，将放行时刻取整到rank0的1ms tick。默认预留200000 μs，可通过 `--clock-align-lead-us` 调整。

native 在JIT编译完成后调用 `before_launch`。回调先等待当前stream上的输入准备和timer清零完成，执行校准，再在当前stream排队sleep-until-tick，紧接融合launch。JIT冷编译及timer清零不会落在定时放行之后。组内所有rank必须以相同顺序调用；校准超时或错过deadline会报错，不把失效对齐当作成功。

沿用原 `allocate_timer(device)`、原生v4缓冲布局及逐事件GM打点。测试helper在每次timer-on调用前清零原buffer；timer-off传None，仍走原无打点编译特化。设备端timer不作修改。

CSV保留本地cycle，JSON根据校准偏移映射到共同rank0 tick参考系，并保存offset、估计误差界和release记录。校准后release时间戳极差不能直接解释成物理跨卡时钟精度。未开启clock时，trace保持原rank-relative坐标。

## 性能采样与统计

原 `--timer 1` 保留10次准备及第11次trace导出。显式追加 `--measure-timer` 后，再做10轮采样预热和30轮正式PMU采样：

```bash
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 0
bash scripts/pull_and_run_megamoe_ep64.sh \
  --timer 1 --measure-timer --clock-align 1
```

两组固定相同timer、输入、机器、barrier、L2 flush和PMU设置，仅切换clock；建议按off/on/on/off交叉运行，保留所有慢样本。timer=0同样支持 `--measure-timer` 和独立clock开关。PMU只选择 `mega_moe_impl` 的完整task duration，包含原timer尾部flush，排除校准、sleep及host等待；这不是含提前等待的端到端耗时。

每rank原始数据写入 `rankXXXX_msprof.csv`，正式采样的clock元数据写入 `rankXXXX_clock_samples.json`。`kernel_distributions.json` 保存同轮所有rank的max-min极差、最慢rank及全rank样本分布，包含min/max/P50/P95。开启clock时逐轮核对所有rank的reference一致。BS是每rank token数，总BS为其乘实际EP数。

## EP64 部署

180 部署对远端 worker 使用固定命令格式。所有 rank 从同一 Git 快照的 `tests/ep64-clock-align.default` 读取默认值，当前为 `1`。需要关闭对齐做对照时，使用将该文件设为 `0` 的测试快照。在测试 checkout 运行 `bash scripts/launch_megamoe_ep64.sh --timer 1 --routing balanced` 即可。该部署使用 LL 模式、200000 微秒提前量和原生 timer；自定义提前量与额外的 `--measure-timer` 采样需使用支持这些参数的部署。

本分支保留 URMA V5 的 timer v4、tile tag 和物理核轨道；校准只改变 JSON 的时间坐标，CSV 仍保留本地 cycle。
历史 v3 部署与本分支不能混用 timer buffer 或解码器，更新时须使用同版本的扩展、JIT 头文件和 Python 模块。
