"""Seal and run the Region X EP64 Combine URMA experiment."""

import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import subprocess as sp
import sys
import tempfile
import time
from uuid import uuid4


RUNNER = 'run_dispatch_pair_ep64.py'
BUNDLE_FILES = ('run_once.py', RUNNER, 'test_mega_moe.py', 'utils.py')


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def seal(output, wheel):
    source = Path(__file__).resolve().parents[2]
    tests = source / 'tests'
    run('git', '-C', source, 'diff', '--quiet', 'HEAD', '--')
    runner = runpy.run_path(str(tests / RUNNER))
    receipt = runner['checked_wheel'](tests, wheel)
    if not expected_wheel(wheel.name):
        raise RuntimeError(f'Expected X CPython 3.12 aarch64 wheel, got {wheel.name}')
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.seal-') as tmp:
        stage = Path(tmp) / output.name
        stage.mkdir()
        shutil.copyfile(__file__, stage / 'run_once.py')
        for name in runner['FILES']:
            shutil.copyfile(tests / name, stage / name)
        shutil.copyfile(wheel, stage / wheel.name)
        if sha(stage / wheel.name) != receipt['wheel_sha']:
            raise RuntimeError('Wheel changed during sealing')
        receipt.update(files={name: sha(stage / name) for name in BUNDLE_FILES},
                       cases=[runner['case_name'](*case) for case in runner['MATRIX']],
                       trace_round=runner['TRACE_ROUND'], trace_lead_in=runner['TRACE_LEAD_IN'])
        write_json(stage / 'bundle.json', receipt)
        stage.rename(output)
    print(f'BUNDLE={output}', flush=True)


def write_json(path, payload):
    # 分发前写完再公开；其他节点不会读到未写完的回执。
    tmp = path.with_name(path.name + '.' + uuid4().hex + '.tmp')
    with tmp.open('x', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write('\n')
    os.link(tmp, path)
    tmp.unlink()


def run(*args):
    sp.run([str(a) for a in args], stdin=sp.DEVNULL, check=True)


def lines(path):
    return [line.strip() for line in path.read_text(encoding='utf-8-sig').splitlines() if line.strip()]


def expected_wheel(name):
    return Path(name).name == name and name.endswith('-cp312-cp312-linux_aarch64.whl')


def prepare(args, bundle, result, hosts):
    cfg = json.loads((bundle / 'bundle.json').read_text(encoding='utf-8'))
    if set(cfg['files']) != set(BUNDLE_FILES) or any(
            sha(bundle / name) != expected for name, expected in cfg['files'].items()):
        raise RuntimeError(f'Sealed scripts differ from bundle.json: {bundle}')
    wheel_name = cfg['wheel_name']
    if not expected_wheel(wheel_name):
        raise RuntimeError(f'Expected sealed X CPython 3.12 aarch64 wheel, got {wheel_name}')
    wheel = bundle / wheel_name
    if sha(wheel) != cfg['wheel_sha']:
        raise RuntimeError(f'Sealed wheel differs from bundle.json: {wheel}')
    cfg.update(wheel=str(wheel), hosts=hosts, port=args.port, timeout=args.timeout,
               allow_alarm_node=args.allow_alarm_node)
    # 先在私有目录验证和封存，一次性发布给八个节点。
    with tempfile.TemporaryDirectory(dir=result.parent, prefix='.prepare-') as tmp:
        stage = Path(tmp) / result.name
        stage.mkdir()
        for name, expected in cfg['files'].items():
            shutil.copyfile(bundle / name, stage / name)
            if sha(stage / name) != expected:
                raise RuntimeError(f'Sealed script changed during prepare: {name}')
        (stage / 'control').mkdir()
        (stage / 'nodes').mkdir()
        write_json(stage / 'manifest.json', cfg)
        stage.rename(result)
    return cfg


def remote_argv(args, target, argv):
    shell = (f'set -eo pipefail; source {shlex.quote(str(args.ascend_env))}; '
             f'export LD_LIBRARY_PATH={shlex.quote(str(args.torch_site / "torch/lib"))}:'
             f'{shlex.quote(str(args.torch_site / "torch_npu/lib"))}:${{LD_LIBRARY_PATH:-}}; '
             'export GIT_TERMINAL_PROMPT=0; exec ' + shlex.join([str(a) for a in argv]))
    remote = shlex.join(['docker', 'exec', args.container, 'bash', '-lc', shell])
    return ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes', '-o', 'ConnectTimeout=8',
            '-o', 'ServerAliveInterval=20', '-o', 'ServerAliveCountMax=3', '--', target, remote]


def fanout(args, result, targets):
    running, exits = {}, {}
    control, logs = result / 'control', result / 'launcher-logs'
    logs.mkdir()
    deadline = time.monotonic() + 2 * args.timeout + 120  # runner 有独立 READY 和 worker deadline。
    try:
        for node, host in enumerate(targets):
            command = [args.python, '-I', '-B', result / RUNNER, 'node', result, node,
                       '--python', args.python, '--local-root', args.local_root]
            with (logs / f'node_{node}.log').open('xb') as f:
                running[node] = sp.Popen(remote_argv(args, host, command), stdin=sp.DEVNULL,
                                        stdout=f, stderr=sp.STDOUT)
        while running:
            if time.monotonic() >= deadline:
                raise TimeoutError('one-shot fanout exceeded the runner deadline')
            for node, proc in tuple(running.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                exits[str(node)] = rc
                del running[node]
                if rc and not (control / f'abort_{node}.json').exists():
                    write_json(control / f'abort_ssh_{node}.json', dict(node=node, rc=rc, log=f'launcher-logs/node_{node}.log'))
            if running:
                time.sleep(1)
    except BaseException:
        write_json(control / 'abort_coordinator.json', dict(error='coordinator cancelled or failed'))
        # 只终止本次的 SSH 客户端；远端 worker 由原 runner 看到 abort 后清理。
        for proc in running.values():
            proc.terminate()
        raise
    finally:
        write_json(logs / 'exit.json', exits)
    if any(exits.values()) or len(exits) != 8:
        raise RuntimeError(f'node failed: {exits}; see {logs} and {control}. No retry was made.')


def audit(result, cfg):
    out = sp.check_output([sys.executable, '-I', '-B', str(result / RUNNER), 'audit', str(result)], text=True)
    summary = json.loads(out)
    if (list(summary['cases']) != cfg['cases'] or summary['timer_round'] != cfg['trace_round'] or
            summary['trace_lead_in'] != cfg['trace_lead_in'] or summary['wheel_sha'] != cfg['wheel_sha']):
        raise ValueError('Unexpected cases, trace capture or wheel receipt')
    write_json(result / 'summary.json', summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--share', type=Path, default=Path('/mnt/share/ep64-flash-region-x'))
    p.add_argument('--hosts', type=Path, help='This booking: eight ordered container IPv4 addresses')
    p.add_argument('--ssh-hosts', type=Path, help='Optional eight ordered trusted SSH aliases/targets; defaults to --hosts')
    p.add_argument('--port', type=int, help='Port reserved for this run')
    p.add_argument('--timeout', type=int, default=1800)
    p.add_argument('--seal-wheel', type=Path, help='Validate and seal this wheel with the current source checkout')
    p.add_argument('--output', type=Path, help='New bundle path for --seal-wheel')
    p.add_argument('--allow-alarm-node', type=int, choices=range(8),
                   help='One approved node may have seven healthy devices; all eight must be idle')
    p.add_argument('--container', default='deepep_test')
    p.add_argument('--python', type=Path, default=Path('/deepep-test/timer-env-main/bin/python'))
    p.add_argument('--torch-site', type=Path, default=Path('/usr/local/python3.12.13/lib/python3.12/site-packages'))
    p.add_argument('--ascend-env', type=Path, default=Path('/usr/local/Ascend/cann/set_env.sh'))
    p.add_argument('--local-root', type=Path, default=Path('/deepep-test/dispatch-pair-v4'))
    p.add_argument('--prepare-only', action='store_true', help='Prepare on coordinator without accessing remote NPUs')
    args = p.parse_args()
    if args.seal_wheel:
        if not args.output:
            p.error('--seal-wheel requires --output')
        seal(args.output.resolve(), args.seal_wheel.resolve(strict=True))
        return
    if args.hosts is None or args.port is None or args.output:
        p.error('a sealed run requires --hosts and --port')
    args.share = args.share.resolve(strict=True)
    args.hosts = args.hosts.resolve(strict=True)
    hosts = [str(ipaddress.IPv4Address(ip)) for ip in lines(args.hosts)]
    if len(hosts) != 8 or len(set(hosts)) != 8 or not 1024 <= args.port <= 65535 or args.timeout < 60:
        p.error('expected 8 distinct ordered IPv4 addresses, a valid port, and timeout >= 60s')
    bundle = Path(__file__).resolve().parent
    if not bundle.is_relative_to(args.share) or not args.hosts.is_relative_to(args.share):
        p.error('place the sealed bundle and --hosts on the Region X shared mount')
    targets = lines(args.ssh_hosts) if args.ssh_hosts else hosts
    if len(targets) != 8 or len(set(targets)) != 8 or any(not re.fullmatch(r'[\w.][\w.@%+-]*', t) for t in targets):
        p.error('expected 8 distinct ordered SSH aliases or user@host targets')
    parent = args.share / 'combine-urma-runs'
    parent.mkdir(parents=True, exist_ok=True)
    result = parent / f'ep64-urma-{time.strftime("%Y%m%d-%H%M%S", time.gmtime())}-{uuid4().hex[:8]}'
    print(f'RUN={result}', flush=True)
    cfg = prepare(args, bundle, result, hosts)
    print(f'PREPARED: {result / "manifest.json"}', flush=True)
    if not args.prepare_only:
        print('START: eight node launchers in parallel (runner owns READY)', flush=True)
        fanout(args, result, targets)
        audit(result, cfg)
        print(f'DONE: {result / "summary.json"}', flush=True)


if __name__ == '__main__':
    main()
