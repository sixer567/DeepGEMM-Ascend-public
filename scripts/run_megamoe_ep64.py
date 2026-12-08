# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""从首节点启动 MegaMoE 融合或分步测试，汇总各 rank 的耗时与对齐记录。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tests'))
from megamoe_steps import ALIGN_MODES, OP_MODES, FUSED_MODES


HOSTS = ['141.61.54.180', '141.61.54.176', '141.61.54.172', '141.61.54.168',
         '141.61.54.220', '141.61.54.216', '141.61.54.212', '141.61.54.208']
DEPLOYMENT = Path('/opt/deepgemm-ep64')
DEPLOYED_HOSTS = ['172.27.13.180', *HOSTS[1:]]
DEPLOYED_PYTHON = '/usr/local/python3.12.13/bin/python3.12'
# The deployed SSH handlers resolve snapshot names relative to this directory.
DEPLOYED_RUN_DIR = Path('/workspace/zzy/DeepGEMM-Ascend-public/.megamoe-runs')
SSH_OPTIONS = ['-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
               '-o', 'StrictHostKeyChecking=accept-new']


def shell(host, command, *, local):
    if local:
        return ['bash', '-lc', command]
    return ['ssh', *SSH_OPTIONS, host,
            shlex.join(['bash', '-lc', command])]


def code_shell(host, command, action, snapshot, *, local=False):
    if not local and os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') == '1':
        return ['ssh', *SSH_OPTIONS, host, shlex.join([f'ep64-code-{action}', snapshot.name])]
    return shell(host, command, local=local)


def prepare_code(args, output):
    repo = Path(args.repo)
    revision = subprocess.check_output(['git', '-C', args.repo, 'rev-parse', '--verify', 'HEAD^{commit}'],
                                       text=True).strip()
    cache = Path(args.run_dir) / 'code'
    package = shlex.join(['bash', str(repo / 'scripts/package_megamoe_run.sh'), args.repo, revision,
                          args.python, str(cache)])
    if args.env_file:
        package = f'source {shlex.quote(args.env_file)} && {package}'
    log = output / 'package.log'
    print(f'Preparing {revision[:12]} on node 0; build log: {log}', flush=True)
    with log.open('w') as f:
        rc = subprocess.run(shell(args.hosts[0], package, local=True), stdout=f, stderr=subprocess.STDOUT).returncode
    if rc:
        raise RuntimeError(f'Could not package {revision} on node 0; see {log}')
    snapshot = Path(log.read_text().splitlines()[-1])
    archive = Path(f'{snapshot}.tar.gz')
    if snapshot.parent != cache or not archive.is_file():
        raise RuntimeError(f'Missing packaged snapshot for {revision}; see {log}')

    def sync(host):
        target = shlex.quote(str(snapshot))
        probe = subprocess.run(code_shell(host, f'test -d {target}', 'exists', snapshot)).returncode
        if probe == 0:
            return host, 'cached'
        if probe != 1:
            raise RuntimeError(f'Could not check code on {host} (SSH exit {probe})')
        # Publish only a complete archive. Concurrent controllers may share this filesystem.
        install = '\n'.join(['set -eu', f'mkdir -p {shlex.quote(str(snapshot.parent))}',
                             f'tmp=$(mktemp -d {shlex.quote(str(snapshot.parent / ".receive.XXXXXXXX"))})',
                             """trap 'rm -rf -- "$tmp"' EXIT""", 'tar -xzf - -C "$tmp"',
                             f'mv -T "$tmp" {target} || test -d {target}'])
        with archive.open('rb') as f:
            subprocess.run(code_shell(host, install, 'receive', snapshot), stdin=f, check=True)
        return host, 'synced'

    with ThreadPoolExecutor(max_workers=len(args.hosts)) as pool:
        states = dict(pool.map(sync, args.hosts[1:]))
        # Catch a worker ABI/environment mismatch before any rank enters the collective.
        check_import = ('import pathlib, deep_gemm; '
                        'assert pathlib.Path(deep_gemm._C.__file__).resolve().parent == pathlib.Path.cwd() / "deep_gemm"')
        if args.comm_backend != 'tilexr' and args.op_mode not in FUSED_MODES:
            check_import += '; import deep_ep; assert hasattr(deep_ep, "EPBuffer"), "需要提供 EPBuffer 的 DeepEP-Ascend"'
        check = (f'cd {shlex.quote(str(snapshot))} && ' + 'export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" && '
                 + shlex.join([args.python, '-c', check_import]))
        if args.env_file:
            check = f'source {shlex.quote(args.env_file)} && {check}'

        def verify_node(item):
            node, host = item
            log = output / f'node{node:02d}_import.log'
            with log.open('w') as f:
                rc = subprocess.run(code_shell(host, check, 'import', snapshot, local=node == 0),
                                    stdout=f, stderr=subprocess.STDOUT).returncode
            if rc:
                raise RuntimeError(f'{host} could not import packaged DeepGEMM; see {log}')
        list(pool.map(verify_node, enumerate(args.hosts)))
    (output / 'code_sync.json').write_text(json.dumps(
        dict(commit=revision, snapshot=snapshot.name, nodes={args.hosts[0]: 'source', **states}), indent=2) + '\n')
    for host, state in states.items():
        print(f'{host}: {state} {revision[:12]}', flush=True)
    return snapshot


def launch(args, output, code):
    # Stage by node even on shared filesystems. Pull from successful workers over SSH.
    jobs = {}
    stages = {}
    logs = []
    try:
        for node, host in enumerate(args.hosts):
            stage = (output / f'node{node:02d}' if node == 0 else
                     Path(args.run_dir) / output.name / f'node{node:02d}')
            stages[node] = stage
            test = [args.python, 'tests/test_mega_moe.py', '--num-processes', str(args.num_processes),
                    '--hidden', '5120', '--intermediate-hidden', '2304', '--num-experts', '384',
                    '--num-topk', '6', '--num-shared-experts', '1', '--activation-clamp', '10',
                    '--routing', args.routing, '--low-latency', str(args.low_latency),
                    '--skip-baseline',
                    '--num-tokens', *map(str, args.num_tokens)]
            if args.combine_policy != 'auto':
                test += ['--combine-policy', args.combine_policy]
            if args.comm_backend == 'tilexr':
                test += ['--comm-backend', 'tilexr', '--tilexr-source', str(args.tilexr_source),
                         '--tilexr-install', str(args.tilexr_install),
                         '--tilexr-domain', str(args.tilexr_domain),
                         '--tilexr-rounds', str(args.tilexr_rounds), '--skip-prof']
                if args.dispatch_urma_write:
                    test.append('--dispatch-urma-write')
                if args.dispatch_phase_trace:
                    test += ['--dispatch-phase-dir', str(stage / 'phase-trace')]
            if args.urma_ports != 'auto':
                test += ['--urma-ports', args.urma_ports]
            if args.combine_sentinel != 'auto' and os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') != '1':
                test += ['--combine-sentinel', args.combine_sentinel]
            if os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') != '1':
                test += ['--clock-align', str(args.clock_align), '--clock-align-lead-us', str(args.clock_align_lead_us),
                         '--align-mode', args.align_mode, '--op-mode', args.op_mode]
            if args.measure_timer:
                test.append('--measure-timer')
            if args.measure_combine:
                test.append('--measure-combine')
            if args.timer or args.measure_timer:
                test.append('--skip-prof')
            # The deployed SSH wrapper checks the final worker argument as the output directory.
            test += ['--timer-dir' if args.timer else '--samples-dir', str(stage)]
            env = ['env', f'MASTER_ADDR={args.hosts[0]}', f'MASTER_PORT={args.port}',
                   f'WORLD_SIZE={len(args.hosts)}', f'RANK={node}', 'EP_DISABLE_BARRIER_PROFILING=0']
            setup = []
            if args.env_file:
                setup.append(f'source {shlex.quote(args.env_file)}')
            setup += [f'cd {shlex.quote(str(code))}',
                      'if compgen -G "deep_gemm/_C*.so" >/dev/null; then export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"; fi',
                      'mkdir -p ' + shlex.quote(str(stage.parent)),
                      'mkdir ' + shlex.quote(str(stage))]
            # Each node has a private process group and a time limit even on SSH loss.
            pidfile = shlex.quote(str(stage / 'worker.pid'))
            setup += [f'setsid timeout -k 20s {args.timeout}s {shlex.join(env + test)} & child=$!',
                      f'echo "$child" > {pidfile}', 'wait "$child"', f'rm -f {pidfile}']
            command = 'set -e\n' + '\n'.join(setup)
            log = (output / f'node{node:02d}.log').open('wb')
            logs.append(log)
            jobs[node] = subprocess.Popen(shell(host, command, local=node == 0), stdout=log, stderr=subprocess.STDOUT)
        pending = set(jobs)
        while pending:
            for node in list(pending):
                rc = jobs[node].poll()
                if rc is not None:
                    if rc:
                        raise RuntimeError(f'node {node} ({args.hosts[node]}) exited {rc}; see {output}/node{node:02d}.log')
                    pending.remove(node)
            if pending:
                time.sleep(1)
        for node, host in enumerate(args.hosts[1:], 1):
            subprocess.run(['scp', '-r', *SSH_OPTIONS,
                            f'{host}:{stages[node]}', str(output / f'node{node:02d}')], check=True)
    finally:
        for node, job in jobs.items():
            if job.poll() is None:
                pidfile = shlex.quote(str(stages[node] / 'worker.pid'))
                cmd = f'if read -r p < {pidfile}; then kill -TERM -- "-$p" 2>/dev/null || true; fi'
                try:
                    subprocess.run(shell(args.hosts[node], cmd, local=node == 0), timeout=15, check=False)
                except (OSError, subprocess.TimeoutExpired):
                    pass
                if job.poll() is None:
                    job.terminate()
        for job in jobs.values():
            job.wait()
        for log in logs:
            log.close()


def distribution(values):
    ordered = sorted(values)
    def percentile(q):
        x = q * (len(ordered) - 1)
        return ordered[math.floor(x)] + (x % 1) * (ordered[math.ceil(x)] - ordered[math.floor(x)])
    return dict(min=ordered[0], p50=percentile(.5), p95=percentile(.95), max=ordered[-1])


def summarize_rank_samples(samples):
    """按相同 iteration 计算 rank 极差，不能用 pooled 全局 max-min 代替。"""
    iterations = []
    for index, durations in enumerate(zip(*samples), 1):
        fastest, slowest = min(durations), max(durations)
        iterations.append(dict(iteration=index, min_us=fastest, max_us=slowest,
                               range_us=slowest-fastest,
                               fastest_rank=durations.index(fastest), slowest_rank=durations.index(slowest)))
    return dict(iterations=iterations, rank_range_us=distribution([r['range_us'] for r in iterations]),
                slowest_rank_us=distribution([r['max_us'] for r in iterations]),
                all_rank_duration_us=distribution([x for row in samples for x in row]))


def verify(args, output):
    if getattr(args, 'comm_backend', 'hccl') == 'tilexr':
        from megamoe_tilexr import verify
        return verify(args, output)
    op_mode = getattr(args, 'op_mode', 'full')
    if op_mode not in FUSED_MODES:
        return verify_steps(args, output)
    world = len(args.hosts) * args.num_processes
    summary, timings, percentiles, combine_timings = [], [], [], []
    print(f'EP{world}  LL={args.low_latency}  timer={args.timer}  routing={args.routing}', flush=True)
    if not args.timer and not args.measure_timer:
        print(' BS/rank   ranks   rounds     P50(us)     P95(us)     P99(us)', flush=True)
    for case, bs in enumerate(args.num_tokens, 1):
        maxima = [0.] * 30
        measured_ranks = []
        combine_ranks = []
        references = None
        for rank in range(world):
            directory = output / f'node{rank // args.num_processes:02d}' / f'case{case:03d}_bs{bs}_shared1'
            if op_mode == 'no-dispatch':
                record = json.loads((directory / f'rank{rank:04d}_no_dispatch.json').read_text())
                if (record['op_mode'] != op_mode or record['correctness'] != 'PASS' or
                        record['rank'] != rank or record['world_size'] != world or
                        record['tokens_per_rank'] != bs or record['reference'] != 'full' or record['repeated'] < 3):
                    raise RuntimeError(f'Invalid no-dispatch correctness record: {directory}, rank {rank}')
                if args.combine_policy == 'urma-v0' and record['combine_backend'] != 'v0':
                    raise RuntimeError(f'Expected URMA v0: {directory}, rank {rank}')
                if args.urma_ports != 'auto':
                    expected_widths = [6] if args.urma_ports == '6' else [6, 2]
                    if record['urma_ports'] != args.urma_ports or record['urma_info']['endpoint_widths'] != expected_widths:
                        raise RuntimeError(f'URMA endpoint width mismatch: {directory}, rank {rank}')
                if record['combine_backend'] == 'v0':
                    expected = record['urma_expected_rows']
                    rows = [record['full_urma_rows'], *record['no_dispatch_urma_rows']]
                    if (len(rows) != record['repeated'] + 1 or expected < 0 or
                            any(len(row) != 32 or min(row) < 0 or sum(row) != expected for row in rows)):
                        raise RuntimeError(f'URMA row count mismatch: {directory}, rank {rank}')
            if args.timer:
                for ext in ('csv', 'json'):
                    path = directory / f'rank{rank:04d}_timer.{ext}'
                    if path.stat().st_size == 0:
                        raise RuntimeError(f'Empty trace: {path}')
                with (directory / f'rank{rank:04d}_timer.json').open() as f:
                    trace = json.load(f)
                metadata = trace['metadata']
                if op_mode == 'no-dispatch' and any(e['name'].startswith(('AIV_METADATA', 'AIV_DISPATCH_'))
                                                       for e in trace['traceEvents']):
                    raise RuntimeError(f'Unexpected dispatch in no-dispatch trace: {directory}, rank {rank}')
                if metadata['timer_protocol'] != 4:
                    raise RuntimeError(f'Expected native timer protocol 4: {directory}, rank {rank}')
                alignment = metadata.get('clock_alignment')
                if args.clock_align and (not alignment or 'release_skew_cycles' not in alignment):
                    raise RuntimeError(f'Missing verified clock alignment: {directory}, rank {rank}')
                summary.append(dict(tokens_per_rank=bs, rank=rank,
                                    kernel_us=metadata['kernel_span_us'],
                                    clock_alignment=alignment))
            if args.measure_timer or not args.timer:
                path = directory / f'rank{rank:04d}_msprof.csv'
                with path.open(newline='') as f:
                    rows = list(csv.DictReader(f))
                if [int(r['iteration']) for r in rows] != list(range(1, 31)):
                    raise RuntimeError(f'Expected 30 ordered PMU samples: {path}')
                exported = path.with_suffix('')
                if not any(f.stat().st_size > 2 for f in exported.rglob('msprof_*.json')):
                    raise RuntimeError(f'Missing msprof timeline in {exported}')
                target = output / 'msprof_json' / directory.name / f'rank{rank:04d}'
                target.parent.mkdir(parents=True, exist_ok=True)
                exported.rename(target)
                durations = [float(r['duration_us']) for r in rows]
                if any(not math.isfinite(x) or x <= 0 for x in durations):
                    raise RuntimeError(f'Invalid PMU duration: {path}')
                if args.measure_timer:
                    measured_ranks.append(durations)
                    clocks = json.loads((directory / f'rank{rank:04d}_clock_samples.json').read_text())
                    if clocks['timer'] != args.timer or clocks['clock_align'] != bool(args.clock_align) or len(clocks['samples']) != 30:
                        raise RuntimeError(f'Measurement configuration mismatch: {directory}, rank {rank}')
                    if args.clock_align:
                        local = [r['reference_cycle'] for r in clocks['samples']]
                        if references is not None and references != local:
                            raise RuntimeError(f'Cross-rank clock reference mismatch: {directory}, rank {rank}')
                        references = local
                    if getattr(args, 'measure_combine', False):
                        records = json.loads((directory / f'rank{rank:04d}_combine_samples.json').read_text())
                        samples = records['samples']
                        if (records['rank'] != rank or records['world_size'] != world or
                                records['tokens_per_rank'] != bs or records['timer'] != 1 or
                                records['timing'] != 'native_combine_envelope' or
                                [x['iteration'] for x in samples] != list(range(1, 31))):
                            raise RuntimeError(f'Invalid combine samples: {directory}, rank {rank}')
                        combine_durations = [x['combine_envelope_us'] for x in samples]
                        if any(not math.isfinite(x) or x <= 0 for x in combine_durations):
                            raise RuntimeError(f'Invalid combine duration: {directory}, rank {rank}')
                        if [x['clock_alignment'] for x in samples] != clocks['samples']:
                            raise RuntimeError(f'Combine clock references differ: {directory}, rank {rank}')
                        combine_ranks.append(combine_durations)
                else:
                    maxima = [max(a, b) for a, b in zip(maxima, durations)]
        if args.timer:
            print(f'BS={bs}: {world}/{world} ranks exported timer CSV and JSON', flush=True)
        if args.measure_timer:
            timings.append(dict(tokens_per_rank=bs, ranks=world, samples_per_rank=30, op_mode=op_mode,
                                urma_ports=getattr(args, 'urma_ports', 'auto'),
                                clock_align=bool(args.clock_align), timer=args.timer,
                                **summarize_rank_samples(measured_ranks)))
            if combine_ranks:
                combine_timings.append(dict(tokens_per_rank=bs, ranks=world, samples_per_rank=30,
                    urma_ports=getattr(args, 'urma_ports', 'auto'),
                    timing='native_combine_envelope', timer=1, clock_align=bool(args.clock_align),
                    **summarize_rank_samples(combine_ranks)))
        elif not args.timer:
            values = distribution(maxima)
            # 保留原 timer=0 输出的 P99 列。
            ordered = sorted(maxima)
            x = .99 * (len(ordered) - 1)
            p99 = ordered[math.floor(x)] + (x % 1) * (ordered[math.ceil(x)] - ordered[math.floor(x)])
            percentiles.append([bs, world, len(maxima), values['p50'], values['p95'], p99])
            print('{:8d} {:7d} {:8d} {:11.3f} {:11.3f} {:11.3f}'.format(*percentiles[-1]), flush=True)
    if timings:
        (output / 'kernel_distributions.json').write_text(json.dumps(timings, indent=2) + '\n')
    if combine_timings:
        (output / 'combine_distributions.json').write_text(json.dumps(combine_timings, indent=2) + '\n')
    if args.timer:
        (output / 'timer_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    elif percentiles:
        with (output / 'rank_max_percentiles.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['tokens_per_rank', 'ranks', 'iterations', 'p50_us', 'p95_us', 'p99_us'])
            writer.writerows(percentiles)


def verify_steps(args, output):
    world = len(args.hosts) * args.num_processes
    summaries = []
    for case, bs in enumerate(args.num_tokens, 1):
        by_step = {}
        references = None
        for rank in range(world):
            path = (output / f'node{rank // args.num_processes:02d}' /
                    f'case{case:03d}_bs{bs}_shared1' / f'rank{rank:04d}_steps.json')
            data = json.loads(path.read_text())
            if (data['rank'] != rank or data['world_size'] != world or data['op_mode'] != args.op_mode or
                    data['align_mode'] != args.align_mode or data['clock_align'] != bool(args.clock_align) or
                    data['timing'] != 'npu_stream_event' or data['tokens_per_rank'] != bs or
                    data['warmups'] != 10 or data['measured'] != 30):
                raise RuntimeError(f'Step measurement configuration mismatch: {path}')
            if args.op_mode != 'baseline' and data['correctness'] != 'PASS':
                raise RuntimeError(f'Communication correctness failed: {path}')
            if args.op_mode == 'baseline':
                names = ['dispatch', 'routed-linear1', 'routed-swiglu', 'routed-linear2',
                         'shared-linear1', 'shared-swiglu', 'shared-linear2', 'combine']
            elif args.op_mode == 'dispatch-combine':
                names = ['dispatch', 'combine']
            else:
                names = [args.op_mode]
            samples = data['samples']
            if [row['iteration'] for row in samples] != list(range(1, 31)):
                raise RuntimeError(f'Expected 30 ordered step samples: {path}')
            rank_refs = []
            rank_steps = {name: [] for name in names + ['selected-step-sum']}
            for row in samples:
                if [step['step'] for step in row['steps']] != names:
                    raise RuntimeError(f'Step order mismatch: {path}')
                refs = []
                for index, step in enumerate(row['steps']):
                    name = step['step']
                    aligned = bool(args.clock_align) and (args.align_mode == 'every' or
                        args.align_mode == 'at-first' and index == 0 or args.align_mode == name or
                        args.align_mode == 'dispatch-combine' and name in ('dispatch', 'combine'))
                    info = step['clock_alignment']
                    if aligned:
                        if not info or 'release_skew_cycles' not in info:
                            raise RuntimeError(f'Missing step clock alignment: {path}, {name}')
                        refs.append((name, info['reference_cycle']))
                    elif info is not None:
                        raise RuntimeError(f'Unexpected step clock alignment: {path}, {name}')
                    duration = step['duration_us']
                    if not math.isfinite(duration) or duration <= 0:
                        raise RuntimeError(f'Invalid step duration: {path}, {name}')
                    rank_steps[name].append(duration)
                total = row['selected_step_sum_us']
                if not math.isclose(total, sum(step['duration_us'] for step in row['steps']), rel_tol=1e-9):
                    raise RuntimeError(f'Step sum mismatch: {path}')
                rank_steps['selected-step-sum'].append(total)
                rank_refs.append(refs)
            if references is not None and references != rank_refs:
                raise RuntimeError(f'Cross-rank step clock reference mismatch: {path}')
            references = rank_refs
            for name, durations in rank_steps.items():
                by_step.setdefault(name, []).append(durations)
        summaries.append(dict(tokens_per_rank=bs, ranks=world, timing='npu_stream_event',
            op_mode=args.op_mode, clock_align=bool(args.clock_align), align_mode=args.align_mode,
            steps={name: summarize_rank_samples(values) for name, values in by_step.items()}))
        print(f'{args.op_mode}: BS={bs}, {world}/{world} rank 的 30 轮分步结果核对通过', flush=True)
    (output / 'step_distributions.json').write_text(json.dumps(summaries, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timer', type=int, choices=[0, 1], default=0,
                        help='0关闭原生GM timer（默认）；1每档预热10次后导出第11次timer，TileXR六模式同样支持')
    parser.add_argument('--hosts', nargs='+', default=HOSTS, help='node 0 (this machine) first, then SSH hosts')
    parser.add_argument('--num-processes', type=int, default=8, help='NPUs per node')
    parser.add_argument('--LL', dest='low_latency', type=int, choices=(0, 1), default=1,
                        help='1: low-latency (default); 0: regular path')
    parser.add_argument('--num-tokens', '--bs', nargs='+', type=int, default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument('--routing', choices=['balanced', 'uniform', 'skew'], default='balanced')
    parser.add_argument('--combine-policy', choices=('auto', 'mte', 'urma-v0'), default='auto',
                        help='auto按EP64/BS选后端（默认）；mte固定MTE；urma-v0选择无POD的URMA，要求EP8/16/32/64、LL=1')
    parser.add_argument('--urma-ports', choices=('auto', '6', '6+2'), default='auto',
                        help='auto保持原策略（默认）；6仅用6口；6+2按3:1分配6口和2口，需urma-v0')
    parser.add_argument('--combine-sentinel', choices=('auto', '0', '1'), default='auto',
                        help='use barrier-free sentinel polling for LL Combine (auto: EP64 Flash LL BS<=4096 on for MTE and URMA; TileXR EP16 requires explicit 1)')
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]), help='same absolute checkout path on every node')
    parser.add_argument('--env-file', help='absolute shell environment file available on every node')
    parser.add_argument('--python', default='python3', help='worker interpreter after environment setup')
    parser.add_argument('--clock-align', type=int, choices=[0, 1], default=0,
                        help='0 关闭（默认）；1 按 align-mode 校准设备时钟并用 sleep-until-tick 定时放行')
    parser.add_argument('--align-mode', choices=ALIGN_MODES, default='at-first',
                        help='dispatch/combine 仅在对应 API 前，dispatch-combine 两处分别对齐，every 每步，at-first 每轮首步（默认）；clock-align=0 时全部关闭')
    parser.add_argument('--op-mode', choices=OP_MODES, default='full',
                        help='默认full；TileXR Dispatch支持dispatch/combine/no-combine/no-dispatch/dispatch-combine；原生通信模式调用DeepEP，baseline为非融合八步')
    parser.add_argument('--clock-align-lead-us', type=int, default=200000, help='对齐预留时间，默认 200000 us')
    parser.add_argument('--measure-timer', action='store_true',
                        help='默认关闭；10预热+30轮，原生采task PMU，TileXR六模式采stream event，汇总同轮rank极差，支持timer=0/1')
    parser.add_argument('--measure-combine', action='store_true',
                        help='记录融合combine的30轮原生timer包络；需 full/no-dispatch、timer=1、measure-timer，默认关闭')
    parser.add_argument('--port', type=int, default=8361)
    parser.add_argument('--timeout', type=int, default=3600, help='worker timeout in seconds')
    deployed_env = DEPLOYMENT / 'etc/worker-env.sh'
    deployed = (deployed_env.is_file() and os.access(DEPLOYMENT / 'bin/python3', os.X_OK)
                and os.access(DEPLOYED_PYTHON, os.X_OK))
    if deployed:
        parser.set_defaults(hosts=DEPLOYED_HOSTS, python=DEPLOYED_PYTHON, env_file=str(deployed_env), port=47731)
    restricted = os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') == '1'
    if restricted:
        clock_file = Path(__file__).resolve().parents[1] / 'tests/ep64-clock-align.default'
        default_clock = int(clock_file.read_text().strip())
        parser.set_defaults(clock_align=default_clock)
    parser.add_argument('--comm-backend', choices=('hccl', 'tilexr'), default='hccl',
                        help='通信域后端，默认hccl；tilexr使用TileXR memory domain运行完整融合算子')
    parser.add_argument('--dispatch-urma-write', action='store_true',
                        help='默认关闭；TileXR使用PR3 URMA WRITE Dispatch，并支持六种op-mode')
    parser.add_argument('--dispatch-phase-trace', action='store_true',
                        help='默认关闭；TileXR Dispatch六模式额外采集一次独立phase trace，保存在各node结果目录')
    parser.add_argument('--tilexr-source', type=Path, help='所有节点一致的TileXR PR268源码绝对路径')
    parser.add_argument('--tilexr-install', type=Path, help='与当前候选头文件匹配的TileXR安装绝对路径')
    parser.add_argument('--tilexr-domain', type=int, default=40, help='TileXR起始通信域，默认40')
    parser.add_argument('--tilexr-rounds', type=int, default=3, help='TileXR复用校验轮数，默认3，至少3')
    args = parser.parse_args()
    if args.dispatch_urma_write and args.comm_backend != 'tilexr':
        parser.error('此launcher的--dispatch-urma-write仅支持TileXR')
    if args.dispatch_phase_trace and not (args.comm_backend == 'tilexr' and args.dispatch_urma_write):
        parser.error('--dispatch-phase-trace需要TileXR Dispatch后端')
    if args.comm_backend == 'tilexr':
        if args.combine_sentinel == '1' and (not args.dispatch_urma_write or args.op_mode != 'full'):
            parser.error('TileXR sentinel requires full URMA Dispatch')
        modes = ('full', 'dispatch', 'combine', 'no-combine', 'no-dispatch', 'dispatch-combine') if args.dispatch_urma_write else ('full',)
        policies = ('auto', 'mte', 'urma-v0') if args.dispatch_urma_write else ('auto', 'mte')
        if (restricted or args.op_mode not in modes or args.combine_policy not in policies or args.urma_ports != 'auto'):
            parser.error('TileXR后端需要普通SSH入口、支持的op-mode和Combine策略')
        if not args.dispatch_urma_write and (args.timer or args.clock_align or args.measure_timer or args.measure_combine):
            parser.error('TileXR普通MTE adapter尚未接入timer/clock/正式计时，请显式使用Dispatch后端')
        if args.dispatch_urma_write and args.align_mode not in ('at-first', 'every'):
            parser.error('TileXR六模式都是单次融合launch，clock仅支持at-first/every')
        if args.dispatch_urma_write and args.low_latency != 1:
            parser.error('TileXR Dispatch六模式需要--LL 1')
        if (not args.tilexr_source or not args.tilexr_install or not args.tilexr_source.is_absolute() or
                not args.tilexr_install.is_absolute() or args.tilexr_rounds < 3 or
                not 1 <= args.tilexr_domain <= 65536 - len(args.num_tokens) - args.port):
            parser.error('TileXR需要源码/安装绝对路径、至少3轮和有效通信域')
    if args.urma_ports != 'auto' and (args.combine_policy != 'urma-v0' or args.op_mode not in FUSED_MODES):
        parser.error('--urma-ports 6/6+2 需要 full/no-dispatch 与 --combine-policy urma-v0')
    if args.combine_policy == 'urma-v0' and (args.low_latency != 1 or
            (args.op_mode not in FUSED_MODES and not (args.comm_backend == 'tilexr' and args.dispatch_urma_write))):
        parser.error('--combine-policy urma-v0 要求 full/no-dispatch 和 --LL 1')
    if args.measure_combine and (args.op_mode not in FUSED_MODES or args.timer != 1 or not args.measure_timer):
        parser.error('--measure-combine requires full/no-dispatch, --timer 1 and --measure-timer')
    if args.op_mode in FUSED_MODES and args.clock_align and args.align_mode not in ('at-first', 'every'):
        parser.error('融合 kernel 没有独立 dispatch/combine 边界；请使用 baseline 或通信 op-mode')
    if args.op_mode not in FUSED_MODES and (args.timer or args.measure_timer) and not (args.comm_backend == 'tilexr' and args.dispatch_urma_write):
        parser.error('分步模式使用 stream event 计时，不支持融合 timer/measure-timer')
    if restricted:
        if (args.clock_align != default_clock or args.clock_align_lead_us != 200000 or args.measure_timer or
                args.low_latency != 1 or args.op_mode != 'full' or args.align_mode != 'at-first' or args.measure_combine):
            parser.error(f'This restricted EP64 snapshot runs LL=1, clock-align={default_clock}, '
                         'lead=200000 us, without --measure-timer. Select the matching clock-on/off checkout.')
        print(f'Restricted EP64 test snapshot: clock-align={default_clock}, lead=200000 us', flush=True)
    if (len(set(args.hosts)) != len(args.hosts) or args.num_processes < 1 or args.timeout <= 0 or
            not 0 < args.port < 65536 or any(bs <= 0 or (args.low_latency and bs > 4096) for bs in args.num_tokens) or
            384 % (len(args.hosts) * args.num_processes) or not Path(args.repo).is_absolute()):
        parser.error('check host list, EP size, token count, port, timeout and absolute repo path')
    args.run_dir = str(Path(args.repo) / '.megamoe-runs')
    if deployed and os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') == '1':
        args.run_dir = str(DEPLOYED_RUN_DIR)
    # Stop peer workers if the controller receives SIGTERM as well as Ctrl-C.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    prefix = f'megamoe_ep{len(args.hosts) * args.num_processes}_timer{args.timer}'
    timestamp = time.strftime('%m%d%H%M')
    if args.comm_backend == 'tilexr':
        # 多控制器可在不同cwd并行启动；远端stage共用run_dir，必须有全局独立的运行名。
        timestamp += '_' + uuid.uuid4().hex[:12]
    attempt = 1
    while True:
        repeat = '' if attempt == 1 else f'_run{attempt}'
        output = Path.cwd() / f'{prefix}{repeat}_{timestamp}'
        try:
            output.mkdir()
            break
        except FileExistsError:
            attempt += 1
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2, default=str) + '\n')
    print(output, flush=True)
    code = prepare_code(args, output) if len(args.hosts) > 1 else Path(args.repo)
    launch(args, output, code)
    verify(args, output)
    print(f'All rank results verified in {output}', flush=True)


if __name__ == '__main__':
    main()
