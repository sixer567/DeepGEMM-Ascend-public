"""Launch the Flash LL benchmark from node 0 and collect every rank's results there."""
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
            if os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') != '1':
                test += ['--clock-align', str(args.clock_align), '--clock-align-lead-us', str(args.clock_align_lead_us)]
            if args.probe_db_bytes is not None:
                test += ['--probe-db-bytes', str(args.probe_db_bytes), '--probe-plan', args.probe_plan,
                         '--probe-arrival', args.probe_arrival,
                         '--probe-senders', str(args.probe_senders), '--probe-first-rows', str(args.probe_first_rows)]
            if args.measure_timer:
                test.append('--measure-timer')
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


def probe_sources(dst, world, local, plan):
    half = world // 2
    home = dst // local * local
    own = list(range(home, home + local))
    cross = [(dst // half ^ 1) * half + (dst - i) % half for i in range(half)]
    same = [dst // half * half + (dst // local - h) % (half // local) * local + (dst - i) % local
            for h in range(1, half // local) for i in range(local)]
    return own + cross + same


def probe_chunks(rows, first, size):
    if rows:
        yield 0, min(first, rows)
    for row in range(first, rows, size):
        yield row, min(size, rows - row)


def probe_blocks(rows, m, frac=16):
    # Same FRAC_MN balancing as layout::get_expert_block_rows.
    if not rows:
        return
    blocks = (rows + m - 1) // m
    small, larger = divmod((rows + frac - 1) // frac, blocks)
    begin = 0
    for i in range(blocks):
        end = min(rows, begin + (small + (i < larger)) * frac)
        yield begin, end
        begin = end


def verify_packets(args, output):
    world, local = len(args.hosts) * args.num_processes, args.num_processes
    half = world // 2
    for case, bs in enumerate(args.num_tokens, 1):
        paths = [output / f'node{r // local:02d}' / f'case{case:03d}_bs{bs}_shared1' for r in range(world)]
        traces = [json.loads((path / f'rank{r:04d}_packets.json').read_text()) for r, path in enumerate(paths)]
        plan = traces[0].get('plan', 'legacy')
        pipeline = plan != 'legacy'
        if pipeline:
            with (output / f'bs{bs}_rx_cores.csv').open('w', newline='') as stream:
                writer = csv.writer(stream)
                writer.writerow(['rank', 'core', 'scan_cycles', 'move_cycles', 'rounds', 'idle_rounds'])
                for rank, trace in enumerate(traces):
                    for core, summary in enumerate(trace['rx_cycles']):
                        if summary[2]:
                            writer.writerow([rank, core, *summary])
        if args.measure_timer:
            samples = {}
            for mode in (0, 1):
                ranks = []
                for rank, path in enumerate(paths):
                    with (path / f'rank{rank:04d}_probe{mode}.csv').open(newline='') as stream:
                        durations = [float(row['duration_us']) for row in csv.DictReader(stream)]
                    if len(durations) != 30:
                        raise ValueError(f'Incomplete PMU samples for {rank=} {mode=}')
                    ranks.append(durations)
                samples[mode] = summarize_rank_samples(ranks)
            (output / f'bs{bs}_probe_pmu.json').write_text(json.dumps(samples, indent=2))
        cols = ('src dst expert chunk rows bytes tx_core rx_core batch pack_begin pack_issue batch_pack_observed db '
                'first_poll tail last_miss check_begin complete polls elapsed clock_error').split()
        with (output / f'bs{bs}_packets.csv').open('w', newline='') as pf, (output / f'bs{bs}_blocks.csv').open('w', newline='') as bf:
            packets, blocks = csv.writer(pf), csv.writer(bf)
            packets.writerow(cols)
            blocks.writerow(['dst', 'pool_block', 'expert', 'm_block', 'rows', 'remote_complete'] +
                            (['copy_complete'] if pipeline else []))
            seen = 0
            for dst, recv in enumerate(traces):
                experts, chunks, size = recv['experts'], recv['chunks'], recv['chunk_rows']
                m = recv['block_m']
                clock = recv['clock']
                ref = clock['reference_cycle']
                # Fill the same expert continuously, including across both host-group boundaries.
                sources = sorted(range(world), key=lambda s: (0 if s // local == dst // local else
                                  1 if s // half != dst // half else 2, (dst - s) % half))
                if pipeline:
                    sources = probe_sources(dst, world, local, plan)
                first_rows = recv.get('first_rows', size)
                copied = 0
                pool = 0
                for expert in range(experts):
                    cursor, times, moves = 0, [], []
                    for src in sources:
                        send = traces[src]
                        target, origin = dst * experts + expert, src * experts + expert
                        rows = send['counts'][target]
                        remote = src // local != dst // local
                        if (remote or pipeline) and rows:
                            if send['expected'][str(target)] != recv['received'][str(origin)]:
                                raise ValueError(f'packet data mismatch {src=} {dst=} {expert=}')
                            tx_clock = send['clock']
                            if tx_clock['reference_cycle'] != ref:
                                raise ValueError('mismatched clock reference')
                            for chunk, (row, count) in enumerate(probe_chunks(rows, first_rows, size)):
                                if pipeline:
                                    length, offset, move, moved, _ = recv['copies'][str(origin * chunks + chunk)]
                                    if (length != count or offset != expert * recv['expert_stride'] + cursor + row or
                                            not 0 < move <= moved):
                                        raise ValueError(f'invalid copy {src=} {dst=} {expert=} {chunk=}')
                                    moves.append((cursor + row, cursor + row + count, moved + clock['offset_cycles'] - ref))
                                    copied += 1
                                if not remote:
                                    continue
                                n, tc, start, packed, db, length, batch, issue = send['tx'][str(target * chunks + chunk)]
                                nr, rc, first, tail, end, miss, polls, begin = recv['rx'][str(origin * chunks + chunk)]
                                if not (n == nr == count and 0 < start <= issue <= packed <= db and
                                        0 < first <= tail <= end and first <= begin <= end and polls > 0):
                                    raise ValueError(f'invalid trace {src=} {dst=} {expert=} {chunk=}')
                                start, issue, packed, db = [t + tx_clock['offset_cycles'] - ref for t in (start, issue, packed, db)]
                                first, tail, begin, end = [t + clock['offset_cycles'] - ref for t in (first, tail, begin, end)]
                                packets.writerow([src, dst, expert, chunk, n, length, tc, rc, batch, start, issue, packed, db,
                                                  first, tail, miss + clock['offset_cycles'] - ref if miss else '',
                                                  begin, end, polls, end - db,
                                                  clock['error_bound_cycles'] + tx_clock['error_bound_cycles']])
                                seen += 1
                                times.append((cursor + row, cursor + row + n, end))
                        cursor += rows
                    spans = probe_blocks(cursor, m, recv['frac']) if pipeline else ((r, min(cursor, r + m)) for r in range(0, cursor, m))
                    for block, (lo, hi) in enumerate(spans):
                        remote_end = max((t for a, b, t in times if a < hi and lo < b), default='')
                        copied_end = [max(t for a, b, t in moves if a < hi and lo < b)] if pipeline else []
                        blocks.writerow([dst, pool, expert, block, hi - lo, remote_end, *copied_end])
                        pool += 1
                if pipeline and copied != len(recv['copies']):
                    raise ValueError(f'unpaired copies at {dst=}')
            if seen != sum(len(t['tx']) for t in traces) or seen != sum(len(t['rx']) for t in traces):
                raise ValueError('unpaired packets')
            print(f'BS={bs} verified {seen} packets, system cycles relative to aligned release')


def verify(args, output):
    if getattr(args, 'probe_db_bytes', None) is not None:
        return verify_packets(args, output)
    world = len(args.hosts) * args.num_processes
    summary, timings, percentiles = [], [], []
    print(f'EP{world}  LL={args.low_latency}  timer={args.timer}  routing={args.routing}', flush=True)
    if not args.timer and not args.measure_timer:
        print(' BS/rank   ranks   rounds     P50(us)     P95(us)     P99(us)', flush=True)
    for case, bs in enumerate(args.num_tokens, 1):
        maxima = [0.] * 30
        measured_ranks = []
        references = None
        for rank in range(world):
            directory = output / f'node{rank // args.num_processes:02d}' / f'case{case:03d}_bs{bs}_shared1'
            if args.timer:
                for ext in ('csv', 'json'):
                    path = directory / f'rank{rank:04d}_timer.{ext}'
                    if path.stat().st_size == 0:
                        raise RuntimeError(f'Empty trace: {path}')
                with (directory / f'rank{rank:04d}_timer.json').open() as f:
                    trace = json.load(f)
                metadata = trace['metadata']
                if metadata['timer_protocol'] not in (4, 8, 9, 10):
                    raise RuntimeError(f'Expected timer protocol 4, 8, 9 or 10: {directory}, rank {rank}')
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
                else:
                    maxima = [max(a, b) for a, b in zip(maxima, durations)]
        if args.timer:
            print(f'BS={bs}: {world}/{world} ranks exported timer CSV and JSON', flush=True)
        if args.measure_timer:
            timings.append(dict(tokens_per_rank=bs, ranks=world, samples_per_rank=30,
                                clock_align=bool(args.clock_align), timer=args.timer,
                                **summarize_rank_samples(measured_ranks)))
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
    if args.timer:
        (output / 'timer_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    elif percentiles:
        with (output / 'rank_max_percentiles.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['tokens_per_rank', 'ranks', 'iterations', 'p50_us', 'p95_us', 'p99_us'])
            writer.writerows(percentiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timer', type=int, choices=[0, 1], default=0,
                        help='0: 30 uninstrumented msprof launches; 1: trace the 11th timer-on launch per case')
    parser.add_argument('--hosts', nargs='+', default=HOSTS, help='node 0 (this machine) first, then SSH hosts')
    parser.add_argument('--num-processes', type=int, default=8, help='NPUs per node')
    parser.add_argument('--LL', dest='low_latency', type=int, choices=(0, 1), default=1,
                        help='1: low-latency (default); 0: regular path')
    parser.add_argument('--num-tokens', '--bs', nargs='+', type=int, default=[32, 64, 128, 256, 512, 1024])
    parser.add_argument('--routing', choices=['balanced', 'uniform', 'skew'], default='balanced')
    parser.add_argument('--combine-policy', choices=('auto', 'mte'), default='auto',
                        help='select the EP64 Flash Combine backend automatically, or force MTE')
    parser.add_argument('--repo', default=str(Path(__file__).resolve().parents[1]), help='same absolute checkout path on every node')
    parser.add_argument('--env-file', help='absolute shell environment file available on every node')
    parser.add_argument('--python', default='python3', help='worker interpreter after environment setup')
    clock_file = Path(__file__).resolve().parents[1] / 'tests/ep64-clock-align.default'
    default_clock = int(clock_file.read_text().strip())
    parser.add_argument('--clock-align', type=int, choices=[0, 1], default=default_clock,
                        help=f'融合算子前对齐设备时钟，覆盖性能采样和 timer trace，默认 {default_clock}')
    parser.add_argument('--clock-align-lead-us', type=int, default=200000, help='对齐预留时间，默认 200000 us')
    parser.add_argument('--measure-timer', action='store_true',
                        help='额外采集 30 轮融合 task PMU 耗时与每轮 rank 极差，支持 timer=0/1，默认关闭')
    parser.add_argument('--port', type=int, default=8361)
    parser.add_argument('--timeout', type=int, default=3600, help='worker timeout in seconds')
    deployed_env = DEPLOYMENT / 'etc/worker-env.sh'
    deployed = (deployed_env.is_file() and os.access(DEPLOYMENT / 'bin/python3', os.X_OK)
                and os.access(DEPLOYED_PYTHON, os.X_OK))
    if deployed:
        parser.set_defaults(hosts=DEPLOYED_HOSTS, python=DEPLOYED_PYTHON, env_file=str(deployed_env), port=47731)
    restricted = os.environ.get('MEGAMOE_EP64_RESTRICTED_SSH') == '1'
    parser.add_argument('--probe-db-bytes', type=int, help='Dispatch only. 1 per packet, 0 per expert, N hybrid')
    parser.add_argument('--probe-plan', choices=('legacy', 'expert', 'group', 'block'), default='legacy')
    parser.add_argument('--probe-arrival', choices=('data-as-flag', 'so'), default='data-as-flag')
    parser.add_argument('--probe-senders', type=int, choices=(8, 16, 32), default=8)
    parser.add_argument('--probe-first-rows', type=int, choices=range(1, 17), default=16)
    args = parser.parse_args()
    if args.probe_plan != 'legacy' and args.probe_db_bytes is None:
        args.probe_db_bytes = 0
    if args.probe_db_bytes is not None:
        if (args.probe_db_bytes < 0 or not args.clock_align or args.low_latency != 1
                or args.combine_policy == 'mte' or len(args.hosts) % 2):
            parser.error('Use even host count with clock alignment, LL URMA and nonnegative DB bytes')
        args.timer = 1
    if restricted:
        # 受限 SSH 的 worker 从打包快照读取时钟默认值。
        if args.clock_align != default_clock or args.clock_align_lead_us != 200000 or args.measure_timer or args.low_latency != 1:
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
    attempt = 1
    while True:
        repeat = '' if attempt == 1 else f'_run{attempt}'
        output = Path.cwd() / f'{prefix}{repeat}_{timestamp}'
        try:
            output.mkdir()
            break
        except FileExistsError:
            attempt += 1
    (output / 'config.json').write_text(json.dumps(vars(args), indent=2) + '\n')
    print(output, flush=True)
    code = prepare_code(args, output) if len(args.hosts) > 1 else Path(args.repo)
    launch(args, output, code)
    verify(args, output)
    print(f'All rank results verified in {output}', flush=True)


if __name__ == '__main__':
    main()
