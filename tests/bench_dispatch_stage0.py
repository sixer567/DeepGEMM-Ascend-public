"""Minimal benchmark for LL Dispatch Read stage-0 (pool_block_idx == 0) arrival latency.

Reuses PR #30's MegaMoECase / SymmBuffer / v10 timer decoder so the dispatch path
matches the real kernel 100%.

Metrics per launch & rank (cycles -> us at 1 GHz):
  - t_start_min: min start_cycle of AIV_DISPATCH_BLOCK (m_block == 0) across AIV1 cores
                 (with dispatch_stage0_probe.patch, this is right before the first MTE2 read)
  - t_end:       min end_cycle of AIC_GMM1_WAIT (m_block == 0, shared == False) across AIC cores
                 (exact hardware observation of all 32 AIV1 cores' kDispatched arrival)
  - latency_us = (t_end - t_start_min) / 1000.0

Usage (place under tests/ or pass --tests-dir pointing to DeepGEMM-Ascend-public/tests):
  1) Normal full-read mode (DEEP_GEMM_DISPATCH_ONLY_FIRST_BLOCK=0):
     python bench_dispatch_stage0.py --label full_read --out-csv full_read.csv
  2) Single-stage mode (DEEP_GEMM_DISPATCH_ONLY_FIRST_BLOCK=1):
     python bench_dispatch_stage0.py --label single_stage --out-csv single_stage.csv
  3) Offline comparison table (no NPU required):
     python bench_dispatch_stage0.py --compare single_stage.csv full_read.csv
"""

import argparse
import csv
from functools import partial
import math
from pathlib import Path
import statistics
import sys


def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float('nan')
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * (p / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize(vals: list[float]) -> dict[str, float]:
    s = sorted(vals)
    return {
        'n': len(s),
        'mean': statistics.fmean(s) if s else float('nan'),
        'p50': percentile(s, 50.0),
        'p95': percentile(s, 95.0),
        'p99': percentile(s, 99.0),
        'max': s[-1] if s else float('nan'),
    }


def extract_stage0_sample(raw_timer, rank: int, cycles_per_us: float = 1000.0) -> dict:
    from deep_gemm.mega.timer import _decode

    protocol, events = _decode(raw_timer, rank)
    if protocol != 10:
        raise RuntimeError(f'Expected PR #30 timer protocol v10, got v{protocol}')

    block0_starts = []
    block0_rows = 0
    block0_pairs = 0
    aic_waits = []

    for _, core, _, family, _, start, end, _, _, args in events:
        if family == 'AIV_DISPATCH_BLOCK' and args.get('m_block') == 0:
            block0_starts.append(start)
            block0_rows += int(args.get('rows', 0))
            block0_pairs += int(args.get('dispatch_pairs', 0))
        elif family == 'AIC_GMM1_WAIT' and args.get('m_block') == 0 and not args.get('shared', False):
            aic_waits.append((end, end - start, core))

    if not block0_starts or not aic_waits:
        raise RuntimeError(
            f'rank {rank}: missing stage-0 events (dispatch_blocks={len(block0_starts)}, aic_waits={len(aic_waits)})'
        )

    t_start_min = min(block0_starts)
    t_start_max = max(block0_starts)
    t_end, wait_cycles, obs_core = min(aic_waits, key=lambda x: x[0])

    return {
        'rank': rank,
        'latency_us': (t_end - t_start_min) / cycles_per_us,
        'start_skew_us': (t_start_max - t_start_min) / cycles_per_us,
        'aic_wait_us': wait_cycles / cycles_per_us,
        'masked': int(wait_cycles <= 50),  # <= 0.05 us hints AIC arrived after block 0 was already ready
        'obs_core': obs_core,
        'active_cores': len(block0_starts),
        'block0_rows': block0_rows,
        'block0_pairs': block0_pairs,
    }


def print_summary(label: str, bs: int, rows: list[dict]) -> None:
    all_lat = [r['latency_us'] for r in rows]
    by_iter: dict[int, list[float]] = {}
    for r in rows:
        by_iter.setdefault(r['iter'], []).append(r['latency_us'])
    iter_max_lat = [max(v) for v in by_iter.values()]
    masked_pct = 100.0 * sum(r['masked'] for r in rows) / max(len(rows), 1)
    avg_rows = statistics.fmean(r['block0_rows'] for r in rows)
    avg_pairs = statistics.fmean(r['block0_pairs'] for r in rows)

    s_all = summarize(all_lat)
    s_max = summarize(iter_max_lat)
    print(
        f'[{label}] bs={bs:3d} | block0 rows={avg_rows:5.1f} pairs={avg_pairs:4.1f} | '
        f'per-rank(n={s_all["n"]}): mean={s_all["mean"]:6.2f}us p50={s_all["p50"]:6.2f}us '
        f'p95={s_all["p95"]:6.2f}us p99={s_all["p99"]:6.2f}us max={s_all["max"]:6.2f}us | '
        f'rank-max(n={s_max["n"]}): mean={s_max["mean"]:6.2f}us p95={s_max["p95"]:6.2f}us p99={s_max["p99"]:6.2f}us | '
        f'masked={masked_pct:4.1f}%',
        flush=True,
    )


def compare_csvs(single_path: Path, full_path: Path) -> None:
    def load(path: Path) -> dict[int, list[dict]]:
        out: dict[int, list[dict]] = {}
        with path.open('r', encoding='utf-8', newline='') as f:
            for row in csv.DictReader(f):
                bs = int(row['bs'])
                out.setdefault(bs, []).append({
                    'iter': int(row['iter']),
                    'rank': int(row['rank']),
                    'latency_us': float(row['latency_us']),
                    'masked': int(row['masked']),
                    'block0_rows': int(row['block0_rows']),
                    'block0_pairs': int(row['block0_pairs']),
                })
        return out

    s_map, f_map = load(single_path), load(full_path)
    print(f'Compare single_stage ({single_path.name}) vs full_read ({full_path.name})')
    print(
        f'{"bs":>4} | {"single mean":>11} {"full mean":>10} {"delta":>8} | '
        f'{"single p95":>10} {"full p95":>9} {"delta":>8} | '
        f'{"single p99":>10} {"full p99":>9} {"delta":>8}'
    )
    print('-' * 104)
    for bs in sorted(set(s_map) & set(f_map)):
        ss = summarize([r['latency_us'] for r in s_map[bs]])
        fs = summarize([r['latency_us'] for r in f_map[bs]])
        print(
            f'{bs:4d} | {ss["mean"]:9.2f}us {fs["mean"]:8.2f}us {fs["mean"] - ss["mean"]:+7.2f} | '
            f'{ss["p95"]:8.2f}us {fs["p95"]:7.2f}us {fs["p95"] - ss["p95"]:+7.2f} | '
            f'{ss["p99"]:8.2f}us {fs["p99"]:7.2f}us {fs["p99"] - ss["p99"]:+7.2f}'
        )


def worker(local_rank: int, args) -> None:
    tests_dir = Path(args.tests_dir).resolve()
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))

    import torch.distributed as dist
    import deep_gemm
    from deep_gemm.mega.clock_align import ClockAlign
    from deep_gemm.mega.pod_union_policy import select_pod_union_flash_policy
    from deep_gemm.mega.timer import allocate_timer
    from deep_gemm.testing.envs import init_dist
    from test_mega_moe import MegaMoECase, sync_before_forward

    rank, num_ranks, group = init_dist(local_rank, args.num_processes)
    rank_hosts = [r // args.num_processes for r in range(num_ranks)]

    def get_policy(bs: int):
        return select_pod_union_flash_policy(
            bs, ep=num_ranks, local_ranks=args.num_processes,
            hidden=args.hidden, intermediate_hidden=args.intermediate_hidden,
            experts=args.num_experts, topk=args.num_topk, shared=args.num_shared_experts,
            low_latency=True, force_mte=args.combine_policy == 'mte',
        )

    policies = {bs: get_policy(bs) for bs in args.num_tokens}
    bases = {}
    group_capacity = {}
    for union_sync in (None, 'v5'):
        bs_list = [bs for bs in args.num_tokens if policies[bs].union_sync == union_sync]
        if not bs_list:
            continue
        cap = args.num_max_tokens_per_rank or max(bs_list)
        if cap < max(bs_list):
            raise ValueError(f'--num-max-tokens-per-rank ({cap}) must be >= max tokens ({max(bs_list)})')
        group_capacity[union_sync] = cap
        base = deep_gemm.SymmBuffer(
            group, args.num_experts, cap, args.num_topk,
            args.hidden, args.intermediate_hidden,
            num_shared_experts=args.num_shared_experts,
            union_sync=union_sync,
            union_port_ids=rank_hosts if union_sync else None,
        )
        if any(policies[bs].combine_urma for bs in bs_list):
            base.prepare_combine_urma(rank_hosts)
        bases[union_sync] = base

    timer = allocate_timer(next(iter(bases.values())).buffer.device)
    clock_align = ClockAlign(group, args.clock_align_lead_us) if args.clock_align else None

    first_bs = args.num_tokens[0]
    current_union_sync = policies[first_bs].union_sync
    case = MegaMoECase(
        group, args.hidden, args.intermediate_hidden, args.num_experts, args.num_topk,
        group_capacity[current_union_sync], args.num_shared_experts, activation_clamp=7.0,
        with_baseline=False, base=bases[current_union_sync], routing=args.routing, rms_norm=0,
    )

    def prepare(bs: int):
        nonlocal current_union_sync
        policy = policies[bs]
        case.combine_urma = policy.combine_urma
        # Reuse SymmBuffer per union_sync group (cap=256 for 32/64/128/256, cap=1024 for 512/1024)
        # so 64/128/256 share 1 JIT binary and 512/1024 share 1 JIT binary (only 3 compiles total).
        if policy.union_sync != current_union_sync:
            case.buffer.destroy()
            case.buffer = deep_gemm.SymmBuffer(
                group, args.num_experts, group_capacity[policy.union_sync], args.num_topk,
                args.hidden, args.intermediate_hidden,
                num_shared_experts=args.num_shared_experts,
                base=bases[policy.union_sync],
            )
            current_union_sync = policy.union_sync
        case.create_inputs(bs)

    all_rows_rank0 = []
    try:
        # Deduplicate JIT compile variants by (policy, interleave_nz = bs <= 32) and compile in parallel across local ranks
        compile_targets = []
        seen_keys = set()
        for bs in args.num_tokens:
            key = (policies[bs], bs <= 32)
            if key not in seen_keys:
                seen_keys.add(key)
                compile_targets.append(bs)

        deep_gemm._C.set_dry_run(True)
        try:
            for bs in compile_targets[local_rank::args.num_processes]:
                prepare(bs)
                case.run_fused(low_latency=True, timer=timer)
        finally:
            deep_gemm._C.set_dry_run(False)
            dist.barrier(group)

        for bs in args.num_tokens:
            prepare(bs)
            run_timed = partial(case.run_fused, use_rms_norm=False, low_latency=True, timer=timer)

            def launch_once(tag: str) -> None:
                sync_before_forward(group)
                if clock_align is not None:
                    with clock_align.launch(tag) as (_, before_launch):
                        run_timed(before_launch=before_launch)
                else:
                    run_timed()

            for i in range(args.warmups):
                launch_once(f'bs{bs}/warmup{i}')

            local_samples = []
            for it in range(args.iters):
                launch_once(f'bs{bs}/iter{it}')
                sample = extract_stage0_sample(timer.cpu().numpy(), rank)
                sample.update(label=args.label, bs=bs, iter=it)
                local_samples.append(sample)

            gathered = [None] * num_ranks if rank == 0 else None
            dist.gather_object(local_samples, gathered, dst=0, group=group)
            if rank == 0:
                bs_rows = [row for rank_rows in gathered for row in rank_rows]
                print_summary(args.label, bs, bs_rows)
                all_rows_rank0.extend(bs_rows)
            dist.barrier(group)

        if rank == 0 and args.out_csv is not None:
            out_path = Path(args.out_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            fields = [
                'label', 'bs', 'iter', 'rank', 'latency_us', 'start_skew_us',
                'aic_wait_us', 'masked', 'obs_core', 'active_cores', 'block0_rows', 'block0_pairs',
            ]
            with out_path.open('w', encoding='utf-8', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                w.writerows(all_rows_rank0)
            print(f'Saved {len(all_rows_rank0)} rows to {out_path}', flush=True)
    finally:
        case.destroy()
        for base in bases.values():
            base.destroy()
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description='Minimal LL Dispatch Read stage-0 arrival latency benchmark')
    parser.add_argument('--compare', nargs=2, type=Path, metavar=('SINGLE_CSV', 'FULL_CSV'),
                        help='Offline compare mode: print side-by-side mean/p95/p99 from two CSVs')
    parser.add_argument('--tests-dir', type=Path, default=Path(__file__).resolve().parent,
                        help='Path to DeepGEMM-Ascend-public/tests (default: script directory)')
    parser.add_argument('--num-processes', type=int, default=8)
    parser.add_argument('--hidden', type=int, default=5120)
    parser.add_argument('--intermediate-hidden', type=int, default=2304)
    parser.add_argument('--num-experts', type=int, default=384)
    parser.add_argument('--num-topk', type=int, default=6)
    parser.add_argument('--num-shared-experts', type=int, default=1)
    parser.add_argument('--num-tokens', type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument('--num-max-tokens-per-rank', type=int, default=None,
                        help='Optional fixed SymmBuffer capacity override (default: max tokens per union_sync group)')
    parser.add_argument('--routing', choices=['uniform', 'skew', 'balanced'], default='uniform')
    parser.add_argument('--combine-policy', choices=['auto', 'mte'], default='auto')
    parser.add_argument('--clock-align', type=int, choices=[0, 1], default=1)
    parser.add_argument('--clock-align-lead-us', type=int, default=200000)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--iters', type=int, default=20)
    parser.add_argument('--label', type=str, default='full_read')
    parser.add_argument('--out-csv', type=Path, default=None)
    args = parser.parse_args()

    if args.compare is not None:
        compare_csvs(args.compare[0], args.compare[1])
        return

    import torch.multiprocessing
    torch.multiprocessing.spawn(worker, args=(args,), nprocs=args.num_processes)


if __name__ == '__main__':
    main()
