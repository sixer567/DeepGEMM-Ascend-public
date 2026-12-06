#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
cd "$(dirname "$0")"
test "$(hostname -s)" = rack08os3
test ! -e start-once.txt
mode=${1:-graph}
[[ $mode == graph || $mode == litmus || $mode == perf ]]
sdk=/home/l30088483/Ascend930/cann-9.3.0
venv=/root/miniconda3/envs/deepep_ep8
unset PYTHONHOME PYTHONPATH ASCEND_LAUNCH_BLOCKING LD_PRELOAD HCCL_IF_IP
source "$sdk/set_env.sh"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$venv/lib:${LD_LIBRARY_PATH:-}"
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
include=$(find -L "$sdk" -maxdepth 6 -path '*/hccl/hccl_rank_graph.h' -print -quit)
lib=$(find -L "$sdk" -maxdepth 6 -name libhccl.so -print -quit)
test -n "$include" && test -n "$lib"
printf 'header=%s\nlibrary=%s\n' "$include" "$lib"
g++ -std=c++17 -Wall -Wextra -O2 -fPIC -shared -I"$(dirname "$(dirname "$include")")" \
    urma_combine_link_probe.cpp -L"$(dirname "$lib")" -lhccl_fwk -lhccl -lhcomm -Wl,-z,defs -o urma_combine_link_probe.so
sha256sum urma_combine_link_probe.so
args=()
if [[ $mode != graph ]]; then
    # Use the exact v4 source package staged with this probe.
    ds_include="$PWD/deep_gemm/include"
    test -f "$ds_include/deep_gemm/ascend.hpp"
    device_source=urma_combine_litmus.asc
    host_flags=()
    perf_flags=()
    if [[ $mode == perf ]]; then
        device_source=urma_ep8_perf.asc
        host_flags=(-DDS_URMA_TRANSPORT_PERF)
        perf_flags=(--transport-perf)
    fi
    nice -n 12 "$sdk/bin/bisheng" -O2 --npu-arch=dav-3510 --cce-aicore-only \
        -mllvm -enable-hiipu-vf-loop-unroll -mllvm -cce-aicore-dcpreload-args=false \
        --cce-disable-vf-stack-reserved-ubuf -std=c++17 -I"$ds_include" \
        -I"$sdk/aarch64-linux/asc/include/adv_api" -I"$sdk/aarch64-linux/include/ascendc/include/adv_api" \
        "$device_source" -o litmus.rel.o
    "$sdk/bin/ld.lld" -m aicorelinux -Ttext 0 --no-mmap-output-file -o litmus.o litmus.rel.o
    g++ -std=c++17 -Wall -Wextra -O2 -fPIC -shared -I"$(dirname "$(dirname "$include")")" \
        "${host_flags[@]}" urma_combine_litmus_host.cpp -L"$(dirname "$lib")" -lascendcl -lhccl_fwk -lhccl -lhcomm \
        -lc_sec -Wl,-z,defs -o urma_combine_litmus_host.so
    sha256sum litmus.o urma_combine_litmus_host.so
    args=(--litmus-host ./urma_combine_litmus_host.so --litmus-object ./litmus.o "${perf_flags[@]}")
fi

if [[ ${DS_URMA_IDLE_WAIT:-0} =~ ^[0-9]+$ && ${DS_URMA_IDLE_WAIT:-0} -gt 0 ]]; then
    # 编译完再等空窗，抢到锁后仍做一次完整准入。
    deadline=$((SECONDS + DS_URMA_IDLE_WAIT))
    while (( SECONDS < deadline )); do
        snapshot=$(npu-smi info)
        if [[ $(grep -c 'No running processes found in NPU' <<< "$snapshot") -eq 8 ]]; then
            break
        fi
        sleep 2
    done
fi
exec 8</home/codex-deepep
flock -n 8 || exit 75
for lock in /tmp/megamoe-eight-npu.lock /tmp/megamoe-npu-{0..7}.lock; do
    [[ -f $lock && ! -L $lock ]]
    exec {fd}<"$lock"
    flock -n "$fd" || exit 75
done
(set -o noclobber; npu-smi info > npu-before.txt)
locks=$(lslocks --notruncate -n -o PATH)
if [[ $(grep -Ec 'Ascend950DT[[:space:]|]+OK([[:space:]|]|$)' npu-before.txt) -ne 8 ||
      $(grep -c 'No running processes found in NPU' npu-before.txt) -ne 8 ]] ||
      grep -Eq '/tmp/codex-step-v1-npu' <<< "$locks"; then
    echo 'EP8 admission denied: unhealthy, busy or an external task lease'
    exit 75
fi
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 HCCL_SOCKET_IFNAME='=enp35s0f2'
export MASTER_ADDR=177.31.23.1
export MASTER_PORT=$("$venv/bin/python" -B -c 'from socket import socket; s=socket(); s.bind(("",0)); print(s.getsockname()[1])')
export ASCEND_PROCESS_LOG_PATH="$PWD/device-logs" ASCEND_WORK_PATH="$PWD/work"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$ASCEND_WORK_PATH"
(set -o noclobber; date -Is > start-once.txt)
timeout --kill-after=10s 145s "$venv/bin/python" -B -u probe_urma_combine_links.py ./urma_combine_link_probe.so "${args[@]}"
