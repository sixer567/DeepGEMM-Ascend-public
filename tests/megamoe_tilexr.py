# Copyright (c) 2026, DeepGEMM Ascend contributors.
# 使用 TileXR memory domain 执行完整 MegaMoE；Gloo 仅负责 CPU 控制与计数校验。
from datetime import timedelta
from functools import cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys


def check_install(source, prefix, configs):
    """拒绝拿旧版本 kernel 或不匹配配置冒充当前候选。"""
    digest = hashlib.sha256()
    include = source / 'deep_gemm/include'
    for path in sorted(include.rglob('*.hpp')):
        digest.update(path.relative_to(include).as_posix().encode() + b'\0')
        digest.update(path.read_bytes())
    matches = [prefix / lib / 'tilexr/kernels/mega_moe_manifest.json' for lib in ('lib64', 'lib')]
    manifest_path = next((p for p in matches if p.is_file()), None)
    if manifest_path is None:
        raise RuntimeError('TileXR 安装目录缺少 MegaMoE manifest')
    manifest = json.loads(manifest_path.read_text())
    if manifest['upstream']['include_sha256'] != digest.hexdigest():
        raise RuntimeError('TileXR 离线 kernel 与当前 DeepGEMM 全部 include 哈希不一致')
    for config in configs:
        record = next((r for r in manifest['variants'] if r['config'] == config), None)
        if record is None:
            raise RuntimeError(f'TileXR 未安装所需配置: {config}')
        binary = manifest_path.parent / record['file_name']
        if hashlib.sha256(binary.read_bytes()).hexdigest() != record['sha256']:
            raise RuntimeError(f'TileXR ELF 哈希不一致: {binary}')
    return manifest['upstream']


def test(local_rank, args):
    import torch
    import torch.distributed as dist
    import deep_gemm
    from test_mega_moe import check_output, make_npu_fp4, make_npu_fp8, make_topk

    sys.path.insert(0, str(args.tilexr_source / 'integrations/mega_moe_torch'))
    from tilexr_mega_moe import Config, MegaMoE

    world = int(os.environ.get('WORLD_SIZE', '1')) * args.num_processes
    rank = int(os.environ.get('RANK', '0')) * args.num_processes + local_rank
    torch.npu.set_device(local_rank)
    os.environ['TILEXR_COMM_ID'] = (f'{socket.gethostbyname(os.environ.get("MASTER_ADDR", "127.0.0.1"))}:'
                                   f'{os.environ.get("MASTER_PORT", "8361")}')
    configs = []
    for (hidden, intermediate), experts, topk, tokens, shared, capacity, _ in args.configs:
        config = Config(world, experts, max(tokens, 1) if capacity is None else capacity,
                        topk, hidden, intermediate, num_shared_experts=shared,
                        low_latency=args.low_latency)
        configs.append(config)
    provenance = check_install(Path(__file__).resolve().parents[1], args.tilexr_install,
                               [vars(c) for c in configs])
    dist.init_process_group('gloo', init_method=f'tcp://{os.environ.get("MASTER_ADDR", "127.0.0.1")}:'
                            f'{os.environ.get("MASTER_PORT", "8361")}',
                            rank=rank, world_size=world, timeout=timedelta(seconds=180))
    group = dist.group.WORLD
    records = []
    try:
        for index, (config, original) in enumerate(zip(configs, args.configs)):
            tokens, clamp = original[3], original[6]
            h, i, local_experts = config.hidden, config.intermediate_hidden, config.num_experts // world
            linear1, linear2 = deep_gemm.transform_weights_for_mega_moe(
                make_npu_fp4((local_experts, 2 * i, h), 20000 + rank),
                make_npu_fp4((local_experts, h, i), 21000 + rank))
            shared1 = shared2 = None
            if config.num_shared_experts:
                shared1, shared2 = deep_gemm.transform_weights_for_mega_moe(
                    make_npu_fp8((2 * config.num_shared_experts * i, h), 24000),
                    make_npu_fp8((h, config.num_shared_experts * i), 25000))
            stats = torch.zeros(local_experts, dtype=torch.int32, device='npu')
            expected_stats = torch.zeros(config.num_experts, dtype=torch.int32, device='cpu')
            # 同种子输入重复出现；中间更换输入，检查复用和陈旧数据污染。
            outputs = {}
            with MegaMoE(config, args.tilexr_install, group=group,
                         comm_domain=args.tilexr_domain + index) as operator:
                for iteration in range(args.tilexr_rounds):
                    seed = iteration % 2
                    x, sf = make_npu_fp8((tokens, h), 22000 + seed + rank)
                    indices, weights = make_topk(tokens, config.top_k, config.num_experts,
                        23000 + seed + rank, routing=args.routing, routing_seed=seed,
                        num_ranks=world, rank_idx=rank)
                    result = operator.run(x, sf, indices, weights, linear1, linear2,
                        shared_linear1=shared1, shared_linear2=shared2,
                        cumulative_expert_stats=stats, activation_clamp=clamp)
                    operator.synchronize()
                    actual = result.cpu()
                    if not torch.isfinite(actual.float()).all().item():
                        raise AssertionError('TileXR 完整输出含 NaN/Inf')
                    if seed in outputs:
                        check_output(actual, outputs[seed])
                    else:
                        outputs[seed] = actual
                    counts = torch.bincount(indices.cpu().flatten(), minlength=config.num_experts).to(torch.int32)
                    dist.all_reduce(counts, group=group)
                    expected_stats += counts
                    torch.testing.assert_close(stats.cpu(), expected_stats.reshape(world, -1)[rank], rtol=0, atol=0)
            record = dict(rank=rank, world_size=world, config=vars(config), tokens_per_rank=tokens,
                          comm_backend='tilexr', control_backend='gloo', data_backend='peer-memory-mte',
                          op_mode='full', rounds=args.tilexr_rounds, finite_output='PASS',
                          repeated_output='PASS', expert_counts='PASS', cleanup_completed=True,
                          reference='repeated_identical_input', numerical_reference=False,
                          upstream=provenance)
            records.append(record)
            print(json.dumps(record), flush=True)
        args.samples_dir.mkdir(parents=True, exist_ok=True)
        (args.samples_dir / f'rank{rank:04d}_tilexr.json').write_text(json.dumps(records, indent=2) + '\n')
    finally:
        dist.destroy_process_group(group)


def validate(args, parser):
    if dispatch_sentinel_policy(args) and (not args.dispatch_urma_write or args.op_mode != 'full'):
        parser.error('TileXR sentinel requires full URMA Dispatch')
    if not args.tilexr_source or not args.tilexr_install:
        parser.error('TileXR 后端需要 --tilexr-source 和 --tilexr-install')
    policies = ('auto', 'mte', 'urma-v0') if args.dispatch_urma_write else ('auto', 'mte')
    modes = ('full', 'dispatch', 'combine', 'no-combine', 'no-dispatch', 'dispatch-combine') if args.dispatch_urma_write else ('full',)
    if (args.op_mode not in modes or args.combine_policy not in policies or
            args.urma_ports != 'auto' or args.profile_timer or args.rms_norm or args.out_dtype != 'bfloat16'):
        parser.error('TileXR需要支持的op-mode/BF16；不支持profile-timer、端点选择或RMSNorm')
    if not args.dispatch_urma_write and (args.clock_align or args.timer_dir or args.measure_timer):
        parser.error('TileXR普通MTE adapter尚未接入timer/clock/正式计时；请显式使用Dispatch后端')
    if args.dispatch_urma_write and args.align_mode not in ('at-first', 'every'):
        parser.error('TileXR各op-mode是单次融合launch，clock仅支持at-first/every')
    if args.samples_dir is None:
        args.samples_dir = args.timer_dir
    if args.low_latency == 'auto' or args.tilexr_rounds < 3 or not args.samples_dir:
        parser.error('TileXR 需要显式 low-latency 0/1、至少3轮和 --samples-dir')
    if args.dispatch_urma_write and args.low_latency != '1':
        parser.error('临时TileXR Dispatch入口需要LL1')
    if not 1 <= args.tilexr_domain <= 65535:
        parser.error('--tilexr-domain 必须在1..65535，避免与Gloo控制端口冲突')


def verify(args, output):
    if getattr(args, 'dispatch_urma_write', False):
        return verify_dispatch_modes(args, output)
    world = len(args.hosts) * args.num_processes
    records = []
    for rank in range(world):
        path = output / f'node{rank // args.num_processes:02d}' / f'rank{rank:04d}_tilexr.json'
        cases = json.loads(path.read_text())
        if len(cases) != len(args.num_tokens):
            raise RuntimeError(f'TileXR配置数不完整: {path}')
        for record, tokens in zip(cases, args.num_tokens):
            if (record['rank'] != rank or record['world_size'] != world or
                    record['tokens_per_rank'] != tokens or record['comm_backend'] != 'tilexr' or
                    record['rounds'] != args.tilexr_rounds or not record['cleanup_completed'] or
                    any(record[k] != 'PASS' for k in ('finite_output', 'repeated_output', 'expert_counts'))):
                raise RuntimeError(f'TileXR校验记录不一致: {path}')
        records.extend(cases)
    (output / 'tilexr_summary.json').write_text(json.dumps(dict(
        comm_backend='tilexr', control_backend='gloo', data_backend='peer-memory-mte',
        op_mode='full', ranks=world, tokens=args.num_tokens, rounds=args.tilexr_rounds,
        checks='finite_output/repeated_output/expert_counts', numerical_reference=False,
        records=records), indent=2) + '\n')
    print(f'TileXR full: {world} ranks × {len(args.num_tokens)} configs verified; {output}', flush=True)


@cache
def _original_combine_policy():
    # 控制器可用无torch/_C的Python；直接加载当前仓库的纯策略文件，不触发包初始化。
    path = Path(__file__).resolve().parents[1] / 'deep_gemm/mega/pod_union_policy.py'
    spec = importlib.util.spec_from_file_location('_tilexr_original_combine_policy', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.select_pod_union_flash_policy


def dispatch_combine_policy(args, config, world):
    (hidden, intermediate), experts, topk, tokens, shared, _, _ = config
    policy = _original_combine_policy()(
        tokens, ep=world, local_ranks=args.num_processes, hidden=hidden,
        intermediate_hidden=intermediate, experts=experts, topk=topk, shared=shared,
        low_latency=args.low_latency, force_mte=args.combine_policy == 'mte',
        force_urma_v0=args.combine_policy == 'urma-v0')
    if policy.union_sync is not None:
        raise ValueError('TileXR Dispatch尚未支持原策略选中的POD Union/V5，不能静默改成URMA v0')
    return policy.combine_urma


def dispatch_sentinel_policy(args):
    # EP16 keeps its original default. Enable sentinel explicitly for A/B comparisons.
    return getattr(args, 'combine_sentinel', 'auto') == '1'


def verify_dispatch_modes(args, output):
    from megamoe_tilexr_modes import MODES
    world = len(args.hosts) * args.num_processes
    records = []
    for rank in range(world):
        path = output / f'node{rank // args.num_processes:02d}' / f'rank{rank:04d}_tilexr_dispatch.json'
        cases = json.loads(path.read_text())
        if len(cases) != len(args.num_tokens):
            raise RuntimeError(f'TileXR裁剪配置数不完整: {path}')
        for case_index, (record, tokens) in enumerate(zip(cases, args.num_tokens)):
            use_urma = dispatch_combine_policy(args, ((5120, 2304), 384, 6, tokens, 1, None, 10), world)
            if (record['rank'] != rank or record['world_size'] != world or record['tokens_per_rank'] != tokens or
                    record['op_mode'] != args.op_mode or record['rounds'] != args.tilexr_rounds or not record['cleanup_completed'] or
                    record.get('combine') != ('tilexr-urma-v0' if use_urma else 'mte') or
                    bool(record.get('combine_sentinel', False)) != dispatch_sentinel_policy(args)):
                raise RuntimeError(f'TileXR裁剪结果来源不一致: {path}')
            if args.op_mode == 'full':
                valid = all(record[k] == 'PASS' for k in ('finite_output', 'repeated_output', 'expert_counts'))
                if use_urma:
                    valid &= record['mte_combine_reference'] == 'PASS'
            else:
                samples = record['samples']
                valid = record['correctness'] == 'PASS' and len(samples) == args.tilexr_rounds and all(
                    row['op_mode'] == args.op_mode and row['executed_stages'] == list(MODES[args.op_mode]) and
                    row['correctness'] == 'PASS' and row['duration_us'] >= 0 for row in samples)
            if not valid:
                raise RuntimeError(f'TileXR阶段校验失败: {path}')
            if bool(record.get('clock_align')) != bool(getattr(args, 'clock_align', False)):
                raise RuntimeError(f'TileXR clock开关来源不一致: {path}')
            if getattr(args, 'clock_align', False):
                alignments = record.get('clock_alignment', [])
                if not alignments or any(not (row['reference_cycle'] > 0 and
                        row['release_cycle'] >= row['reference_cycle'] and row['error_bound_cycles'] >= 0 and
                        row['release_skew_cycles'] >= 0) for row in alignments):
                    raise RuntimeError(f'TileXR clock校准或放行记录不完整: {path}')
            if getattr(args, 'timer', False):
                timer = record.get('timer') or {}
                directory = path.parent / f'case{case_index:03d}_bs{tokens}'
                if (timer.get('protocol') != 4 or timer.get('events', 0) < 96 or
                        timer.get('warmups') != 10 or timer.get('trace_launch') != 11 or
                        timer.get('directory') != directory.name or
                        timer.get('csv') != f'rank{rank:04d}_timer.csv' or
                        timer.get('json') != f'rank{rank:04d}_timer.json' or
                        not (directory / timer['csv']).is_file() or not (directory / timer['json']).is_file()):
                    raise RuntimeError(f'TileXR原生GM timer产物不完整: {path}')
            if getattr(args, 'dispatch_phase_trace', False):
                trace = record.get('phase_trace') or {}
                trace_path = path.parent / 'phase-trace' / f'case{case_index:03d}_bs{tokens}' / f'rank{rank:04d}_dispatch_phase.npy'
                if (trace.get('op_mode') != args.op_mode or trace.get('stage_exclusion') != 'PASS' or
                        trace.get('complete') is not True or trace.get('dropped') != 0 or
                        trace.get('lanes') != 96 or trace.get('records', 0) <= 0 or
                        trace.get('file') != trace_path.name or not trace_path.is_file() or
                        not trace_path.with_suffix('.json').is_file() or
                        json.loads(trace_path.with_suffix('.json').read_text()) != trace):
                    raise RuntimeError(f'TileXR phase trace产物缺失、不完整或来源不一致: {path}')
        records.extend(cases)
    summary = dict(comm_backend='tilexr', control_backend='gloo', dispatch='tilexr-udma-write',
                   combine_policy=args.combine_policy, combine_sentinel=dispatch_sentinel_policy(args),
                   combine_backends=sorted({r['combine'] for r in records}),
                   op_mode=args.op_mode, executed_stages=list(MODES[args.op_mode]), ranks=world,
                   tokens=args.num_tokens, rounds=args.tilexr_rounds, records=records)
    (output / 'tilexr_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    if getattr(args, 'measure_timer', False):
        from megamoe_tilexr_measure import summarize_rank_samples
        distributions = []
        for tokens in args.num_tokens:
            selected = {row['rank']: row for row in records if row['tokens_per_rank'] == tokens}
            measured = {rank: row['measurement'] for rank, row in selected.items()}
            stats = summarize_rank_samples(measured, world)
            if any(row.get('timer') != bool(args.timer) or row.get('clock_align') != bool(args.clock_align)
                   for row in measured.values()):
                raise RuntimeError('TileXR正式计时timer/clock开关来源不一致')
            stats.update(tokens_per_rank=tokens, op_mode=args.op_mode, timer=bool(args.timer), clock_align=bool(args.clock_align),
                         combine_sentinel=dispatch_sentinel_policy(args))
            if getattr(args, 'measure_combine', False):
                stats['combine'] = summarize_rank_samples(
                    {rank: row['combine_measurement'] for rank, row in selected.items()}, world,
                    timing='native_gm_timer_combine_envelope')
            distributions.append(stats)
        (output / 'tilexr_distributions.json').write_text(json.dumps(distributions, indent=2) + '\n')
    if getattr(args, 'clock_align', False):
        for tokens in args.num_tokens:
            selected = [row for row in records if row['tokens_per_rank'] == tokens]
            reference = [row['reference_cycle'] for row in selected[0]['clock_alignment']]
            if any([v['reference_cycle'] for v in row['clock_alignment']] != reference for row in selected):
                raise RuntimeError('TileXR clock各rank共同参考时间或校准次数不一致')
    print(f'TileXR {args.op_mode}: {world} ranks × {len(args.num_tokens)} configs verified; {output}', flush=True)
