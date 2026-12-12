"""Region X: Flash EP64 Combine URMA with a BF16 check and one trace window."""

import argparse
import csv
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess as sp
import sys
import tempfile
import time
from zipfile import ZipFile


MATRIX = ((1024, "balanced"),)
WARMUP, SAMPLES, TIMER = 10, 20, 11
RETAINED, TRACE_LEAD_IN = 10, 4
TRACE_ROUND = WARMUP + SAMPLES + TRACE_LEAD_IN + 1
NODES, LOCAL = 8, 8
ROW_BYTES = 5120 * 2
FILES = ("run_dispatch_pair_ep64.py", "test_mega_moe.py", "utils.py")
SOURCE_PATHS = ("mega/timer.py", "mega/inference.py", *(f"include/deep_gemm/{name}.hpp" for name in
                 ("dispatch_pair", "mega_moe", "mega_moe_timer", "mega_moe_timer_device", "comm/urma")))


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    temp = path.with_suffix(".partial")
    with temp.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
    os.link(temp, path)
    temp.unlink()


def case_name(bs, routing):
    return f"bs{bs}_{routing}"


def checked_wheel(tests, wheel):
    head = sp.check_output(["git", "-C", str(tests), "rev-parse", "HEAD"], text=True).strip()
    wheel_hash = sha(wheel)
    built = (wheel.parent / "commit.txt").read_text().strip()
    need(len(built) == 40 and all(c in "0123456789abcdef" for c in built) and
         (wheel.parent / "wheel.sha256").read_text().split() == [wheel_hash, wheel.name],
         "Invalid wheel build receipt")
    if built != head:
        git = ["git", "-C", str(tests.parent)]
        runner_files = ("README.md", "tests/dispatch_pair_ep64_x.md", "tests/POD_UNION_4X4.md",
                        "tests/run_dispatch_pair_ep64.py", "tests/test_dispatch_pair_run_cpu.py",
                        "tests/test_region_x_urma_package_cpu.py", "scripts/region_x_urma")
        need(sp.run([*git, "merge-base", "--is-ancestor", built, head]).returncode == 0 and
             sp.run([*git, "diff", "--quiet", built, head, "--", ".",
                     *(f":(exclude){name}" for name in runner_files)]).returncode == 0,
             "The wheel came from different build/kernel sources; rebuild the current candidate")
    with ZipFile(wheel) as archive:
        members = {f"deep_gemm/{name}": sha(tests.parent / "deep_gemm" / name) for name in SOURCE_PATHS}
        native, = [name for name in archive.namelist()
                   if name.startswith("deep_gemm/_C.") and name.endswith(".so")]
        for path, expected in members.items():
            need(hashlib.sha256(archive.read(path)).hexdigest() == expected, f"Candidate wheel mismatch: {path}")
        members[native] = hashlib.sha256(archive.read(native)).hexdigest()
    return dict(commit=head, wheel_commit=built, wheel_name=wheel.name,
                wheel_sha=wheel_hash, members=members, native=native)


def union_options(sync, ports):
    if sync is None and ports is None:
        return {}
    need(sync in ("v2", "v3", "v4", "v5") and ports is not None and len(ports) == len(set(ports)) == NODES,
         "Provide --union-sync v2/v3/v4/v5 and eight distinct --union-port-order IDs in --hosts order")
    return dict(union_sync=sync, union_port_ids=[port for port in ports for _ in range(LOCAL)])


def prepare(args):
    run, wheel = args.run.resolve(), args.wheel.resolve()
    tests = Path(__file__).resolve().parent
    hosts = [str(ipaddress.IPv4Address(line.strip())) for line in
             args.hosts.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    need(len(hosts) == len(set(hosts)) == NODES, "Need 8 distinct ordered host IPv4 addresses")
    need(1024 <= args.port <= 65535 and args.timeout >= 60, "Bad port or timeout")
    union = union_options(args.union_sync, args.union_port_order)
    receipt = checked_wheel(tests, wheel)
    run.mkdir()
    for name in FILES:
        shutil.copyfile(tests / name, run / name)
    for name in ("control", "nodes"):
        (run / name).mkdir()
    save(run / "manifest.json", dict(**receipt, **union, hosts=hosts, port=args.port, timeout=args.timeout,
                                    wheel=str(wheel), allow_alarm_node=None,
                                    files={name: sha(run / name) for name in FILES}))
    print(f"Prepared {run}; no NPU work started")


def check_package(package, cfg):
    for name, expected in cfg["members"].items():
        need(sha(package / name) == expected, f"Loaded candidate file differs: {package / name}")


def stage(root, cfg):
    dest = root / "packages" / cfg["wheel_sha"]
    if not dest.exists():
        wheel = Path(cfg["wheel"])
        need(sha(wheel) == cfg["wheel_sha"], "Candidate wheel SHA changed")
        dest.parent.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(dir=dest.parent))
        with ZipFile(wheel) as archive:
            archive.extractall(temp)
        check_package(temp, cfg)
        temp.rename(dest)
    check_package(dest, cfg)
    return dest


def wait_ready(control, cfg):
    deadline = time.monotonic() + cfg["timeout"]
    paths = [control / f"ready_{i}.json" for i in range(NODES)]
    while not all(path.exists() for path in paths):
        need(not any(control.glob("abort_*.json")), "Peer aborted before launch")
        need(time.monotonic() < deadline, "Timed out waiting for 8 READY receipts")
        time.sleep(0.5)
    rows = [read(path) for path in paths]
    need(len({row["boot"] for row in rows}) == NODES and len({row["runtime"] for row in rows}) == 1,
         "Expected 8 distinct hosts with matching CANN/Python/PyTorch runtime")


def node(args):
    import fcntl
    import re

    run, root, n = args.run.resolve(), args.local_root.resolve(), args.node
    cfg, control = read(run / "manifest.json"), run / "control"
    need(Path(__file__).resolve() == run / FILES[0], "Use the sealed shared copy")
    need(all(sha(run / name) == want for name, want in cfg["files"].items()), "Sealed scripts changed")
    need(args.local_root.is_absolute() and not root.is_relative_to(run), "Use absolute node-local scratch")
    need(args.python.is_absolute() and args.python.is_file(), "Use absolute path to Region X Python")
    root.mkdir(parents=True, exist_ok=True)
    local = root / "runs" / run.name / f"node_{n}"
    with (root / "dispatch_pair.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (control / f"start_once_{n}").mkdir()
        try:
            local.mkdir(parents=True)
            package = stage(root, cfg)
            addresses = json.loads(sp.check_output(["ip", "-j", "-4", "addr", "show", "up"], timeout=10))
            nic, = [a["ifname"] for a in addresses
                    if any(addr.get("local") == cfg["hosts"][n] for addr in a["addr_info"])]
            health = sp.check_output(["npu-smi", "info"], text=True, timeout=20)
            (local / "npu-smi.txt").write_text(health, encoding="utf-8")
            healthy = len(re.findall(r"Ascend950DT[\s|]+OK(?:[\s|]|$)", health))
            minimum = LOCAL - int(n == cfg.get("allow_alarm_node"))
            need(minimum <= healthy <= LOCAL and health.count("No running processes found in NPU") == LOCAL,
                 f"Node {n}: expected at least {minimum} healthy and {LOCAL} idle 950DTs")
            if n == 0:
                need(not sp.check_output(["ss", "-Hlt", f"sport = :{cfg['port']}"], timeout=10).strip(),
                     "Master port busy")
            env = dict(os.environ)
            for key in ("PYTHONHOME", "PYTHONPATH", "ASCEND_LAUNCH_BLOCKING", "HCCL_IF_IP", "ASCEND_VISIBLE_DEVICES"):
                env.pop(key, None)
            versions = sp.check_output([str(args.python), "-I", "-c",
                "from importlib.metadata import version; import sys; "
                "print(sys.version.split()[0], *(version(p) for p in ('torch','torch-npu','numpy')))"],
                timeout=20, env=env)
            versions += sp.check_output(["bisheng", "--version"], timeout=20, stderr=sp.STDOUT)
            versions += str(Path(os.environ["ASCEND_HOME_PATH"]).resolve()).encode()
            runtime = hashlib.sha256(versions).hexdigest()
            (local / "runtime.txt").write_bytes(versions)
            (local / "ascend-logs").mkdir()
            cache = root / "jit" / cfg["wheel_sha"] / runtime
            cache.mkdir(parents=True, exist_ok=True)
            env.update(WORLD_SIZE=str(NODES), RANK=str(n), MASTER_ADDR=cfg["hosts"][0],
                       MASTER_PORT=str(cfg["port"]), HCCL_SOCKET_IFNAME=f"={nic}", HCCL_HOST_SOCKET_PORT_RANGE="auto",
                       GLOO_SOCKET_IFNAME=nic, ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7", OMP_NUM_THREADS="1",
                       ASCEND_PROCESS_LOG_PATH=str(local / "ascend-logs"), DG_JIT_CACHE_DIR=str(cache))
            save(control / f"ready_{n}.json", dict(runtime=runtime,
                boot=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))
            wait_ready(control, cfg)
            with (local / "worker.log").open("x", encoding="utf-8") as log:
                proc = sp.Popen([str(args.python), "-I", "-B", "-u", str(run / FILES[0]),
                                 "worker", str(run), str(package), str(local)],
                                env=env, cwd=local, stdout=log, stderr=sp.STDOUT, start_new_session=True)
                deadline = time.monotonic() + cfg["timeout"]
                try:
                    while proc.poll() is None:
                        need(not any(control.glob("abort_*.json")), "Peer aborted")
                        need(time.monotonic() < deadline, "Worker timeout")
                        time.sleep(0.5)
                    need(proc.returncode == 0, f"Worker exited {proc.returncode}; see {log.name}")
                finally:
                    if proc.poll() is None:
                        try:
                            os.killpg(proc.pid, signal.SIGTERM)
                            proc.wait(timeout=10)
                        except sp.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait(timeout=5)
                        except ProcessLookupError:
                            pass
            # All ranks are done with device timing before this node exits the worker.
            out = Path(tempfile.mkdtemp(dir=run / "nodes", prefix=".partial_"))
            for bs, routing in MATRIX:
                case = case_name(bs, routing)
                tmp = out / case
                tmp.mkdir()
                for rank in range(n * LOCAL, (n + 1) * LOCAL):
                    for suffix in ("perf.json", "timer.json", "timer.csv", "validation.json"):
                        name = f"rank{rank:04d}_{suffix}"
                        shutil.copyfile(local / case / name, tmp / name)
            shutil.copyfile(local / "worker.log", out / "worker.log")
            save(out / "receipt.json", {"local": str(local), "node": n})
            out.rename(run / "nodes" / f"node_{n}")
        except BaseException as exc:
            save(control / f"abort_{n}.json", {"error": str(exc), "local": str(local)})
            raise


def durations(profile):
    samples = []
    for path in profile.rglob("kernel_details*.csv"):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                row = {key.strip(): val for key, val in row.items() if key is not None}
                name = "".join(row.get(key) or "" for key in ("Name", "Type", "Kernel Name"))
                if "megamoeimpl" in "".join(ch for ch in name.lower() if ch.isalnum()):
                    start = float(row.get("Start Time(us)") or row.get("Task Start Time(us)"))
                    duration = float(row.get("Duration(us)") or row.get("Task Duration(us)"))
                    need(math.isfinite(start) and math.isfinite(duration) and duration > 0, f"Bad sample in {path}")
                    samples.append((start, duration))
    need(len(samples) == len({start for start, _ in samples}) == SAMPLES,
         f"{profile}: expected {SAMPLES} unique full-kernel samples, got {len(samples)}")
    return [duration for _, duration in sorted(samples)]


def rank_worker(local_rank, run, package, out):
    sys.path[:0] = [str(package), str(run)]
    import torch
    import torch_npu.profiler as profiler
    import torch.distributed as dist
    import deep_gemm as ds
    from deep_gemm.mega.timer import TIMER_PROTOCOL_VERSION, allocate_timer, export_trace
    from test_mega_moe import MegaMoECase, init_dist

    cfg = read(run / "manifest.json")
    need(Path(ds.__file__).resolve().parent == package / "deep_gemm" and
         Path(ds._C.__file__).resolve() == package / cfg["native"] and TIMER_PROTOCOL_VERSION == TIMER,
         f"Worker did not load the pinned v{TIMER} candidate package")
    torch.set_num_threads(1)
    rank, world, group = init_dist(local_rank, LOCAL)
    need(world == NODES * LOCAL, f"Expected EP64, got EP{world}")
    node_rank = int(os.environ["RANK"])
    need(rank == node_rank * LOCAL + local_rank, f"Rank {rank} does not match the verified node ordering")
    # READY verifies eight different boot IDs before these contiguous rank groups are used.
    rank_hosts = [r // LOCAL for r in range(world)]
    model = dict(hidden=5120, intermediate_hidden=2304, num_experts=384, num_topk=6, num_shared_experts=1)
    union_sync = cfg.get("union_sync")
    union = dict(union_sync=union_sync, union_port_ids=cfg["union_port_ids"]) if union_sync else {}
    try:
        with torch.inference_mode():
            base = ds.SymmBuffer(group, num_max_tokens_per_rank=1024, **model, **union)
            timer = allocate_timer(base.buffer.device)
            case = MegaMoECase(group, num_max_tokens_per_rank=1024, activation_clamp=10.0,
                               with_baseline=False, base=base, **model)
            for bs, routing in MATRIX:
                dest = out / case_name(bs, routing)
                if rank == 0:
                    print(f"{dest.name}: union_sync={union_sync or 'off'}, warmup={WARMUP}, "
                          f"perf={SAMPLES} timer-off, single v{TIMER} trace after perf",
                          flush=True)
                profile = dest / f"profile_{rank:04d}"
                profile.mkdir(parents=True)
                case.buffer.destroy()
                case.buffer = ds.SymmBuffer(group, num_max_tokens_per_rank=bs, base=base, **model)
                case.routing = routing
                case.create_inputs(bs)
                local_experts = model["num_experts"] // world
                peers = case.topk_idx.cpu().view(-1) // local_experts
                expected = torch.bincount(peers, minlength=world)
                expected[node_rank * LOCAL:(node_rank + 1) * LOCAL] = 0
                expected = expected.to(device=case.y.device, dtype=torch.int32)
                dist.all_reduce(expected, group=group)
                expected_rows = int(expected[rank].item())
                stats = torch.zeros(local_experts, dtype=torch.int32, device=case.y.device)

                case.run_fused(low_latency=True, cumulative_local_expert_recv_stats=stats)
                torch.npu.synchronize()
                before = case.y.view(torch.int16).cpu().clone()
                expected_counts = stats.cpu().tolist()
                print(f"Rank {rank}: MTE reference ready; preparing CTP channels", flush=True)
                ctp_rows = base.prepare_combine_urma(rank_hosts)
                if local_rank == 0:
                    ds._C.set_dry_run(True)
                    try:
                        case.run_fused(low_latency=True, combine_urma=True)
                        case.run_fused(low_latency=True, timer=timer, combine_urma=True)
                    finally:
                        ds._C.set_dry_run(False)
                torch.npu.synchronize()
                dist.barrier()
                print(f"Rank {rank}: starting URMA correctness", flush=True)
                stats.zero_()
                ctp_rows.fill_(-1)
                case.run_fused(low_latency=True, combine_urma=True, cumulative_local_expert_recv_stats=stats)
                torch.npu.synchronize()
                rows_by_owner = ctp_rows.cpu().tolist()
                counts = stats.cpu().tolist()
                need(torch.equal(before, case.y.view(torch.int16).cpu()) and torch.isfinite(case.y).all().item(),
                     f"Rank {rank}: MTE/URMA BF16 mismatch or nonfinite output")
                need(counts == expected_counts == [bs] * local_experts,
                     f"Rank {rank}: expert counts {counts}, MTE counts {expected_counts}")
                need(expected_rows > 0 and min(rows_by_owner) >= 0 and sum(rows_by_owner) == expected_rows,
                     f"Rank {rank}: CTP owner rows {rows_by_owner}, expected {expected_rows}")
                save(dest / f"rank{rank:04d}_validation.json",
                     dict(rank=rank, bf16_equal=True, expert_counts=counts, mte_expert_counts=expected_counts,
                          ctp_rows=rows_by_owner, expected_ctp_rows=expected_rows, ctp_bytes=expected_rows * ROW_BYTES))
                dist.barrier()
                for _ in range(WARMUP):
                    case.run_fused(low_latency=True, combine_urma=True)
                torch.npu.synchronize()
                dist.barrier()
                with profiler.profile(
                    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.NPU],
                    schedule=profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
                    on_trace_ready=profiler.tensorboard_trace_handler(str(profile)),
                    experimental_config=profiler._ExperimentalConfig(
                        export_type=profiler.ExportType.Text, profiler_level=profiler.ProfilerLevel.Level0,
                        aic_metrics=profiler.AiCMetrics.AiCoreNone, l2_cache=False, data_simplification=False),
                ) as ctx:
                    dist.barrier()
                    for _ in range(SAMPLES):
                        case.run_fused(low_latency=True, combine_urma=True)
                    torch.npu.synchronize()
                    dist.barrier()
                    ctx.step()
                samples = durations(profile)
                timer.zero_()
                torch.npu.synchronize()
                dist.barrier()
                for _ in range(TRACE_LEAD_IN):
                    case.run_fused(low_latency=True, combine_urma=True)
                case.run_fused(low_latency=True, timer=timer, combine_urma=True)
                torch.npu.synchronize()
                need(torch.isfinite(case.y).all().item() and
                     torch.equal(before, case.y.view(torch.int16).cpu()),
                     f"{dest.name}: rank {rank} timer output differed or was nonfinite")
                count = export_trace(timer.cpu().numpy(), dest, rank=rank)
                save(dest / f"rank{rank:04d}_perf.json", dict(rank=rank, commit=cfg["commit"],
                     bs=bs, routing=routing, backend="urma", union_sync=union_sync, timer=False, duration_us=samples,
                     trace_round=TRACE_ROUND, trace_lead_in=TRACE_LEAD_IN,
                     trace_events=count, warmup_output_matches_timer=True))
                dist.barrier()
            case.destroy()
            base.destroy()
            dist.barrier()
    finally:
        dist.destroy_process_group()


def audit(run):
    cfg = read(run / "manifest.json")
    need(not any((run / "control").glob("abort_*.json")), "Aborted run; not complete")
    result = {}
    for bs, routing in MATRIX:
        case = case_name(bs, routing)
        rows, pair_count, ctp_rows = [], 0, 0
        for rank in range(NODES * LOCAL):
            root = run / "nodes" / f"node_{rank // LOCAL}" / case
            name = f"rank{rank:04d}"
            perf = read(root / f"{name}_perf.json")
            samples = perf["duration_us"]
            need((perf["rank"], perf["bs"], perf["routing"], perf["commit"], perf["backend"], perf["timer"],
                  perf["trace_round"], perf["trace_lead_in"]) ==
                 (rank, bs, routing, cfg["commit"], "urma", False, TRACE_ROUND, TRACE_LEAD_IN) and
                 perf.get("union_sync") == cfg.get("union_sync") and
                 len(samples) == SAMPLES and all(math.isfinite(x) and x > 0 for x in samples) and
                 perf["warmup_output_matches_timer"], f"Invalid performance sample: {case} rank {rank}")
            rows.append(samples[-RETAINED:])
            validation = read(root / f"{name}_validation.json")
            owner_rows = validation["ctp_rows"]
            expected = bs * (NODES - 1) * LOCAL * 6 // (NODES * LOCAL)
            need(validation["rank"] == rank and validation["bf16_equal"] is True and
                 validation["mte_expert_counts"] == validation["expert_counts"] == [bs] * 6 and
                 len(owner_rows) == 32 and all(type(x) is int and x >= 0 for x in owner_rows) and
                 sum(owner_rows) == validation["expected_ctp_rows"] == expected and
                 validation["ctp_bytes"] == expected * ROW_BYTES, f"Invalid CTP receipt: {case} rank {rank}")
            ctp_rows += sum(owner_rows)
            trace = read(root / f"{name}_timer.json")
            events = [e for e in trace["traceEvents"] if e["ph"] in ("X", "i")]
            metadata = trace["metadata"]
            protocol = metadata["timer_protocol"]
            expected_visible = metadata.get("visible_event_count", perf["trace_events"])
            need(protocol in (4, 8, 9, 10, TIMER) and len(events) == expected_visible and
                 all(e["pid"] == rank for e in events), f"Invalid trace: {case} rank {rank}")
            with (root / f"{name}_timer.csv").open(encoding="utf-8", newline="") as stream:
                csv_events = list(csv.DictReader(stream))
            need(len(csv_events) == perf["trace_events"] >= 96, f"Invalid cycle CSV: {case} rank {rank}")
            if protocol == 4:
                pairs = sum(e["family"] == "AIV_DISPATCH_ISSUE" and e["dispatch_rows"] == "2" for e in csv_events)
                visible_pairs = sum(e["name"].startswith("AIV_DISPATCH_ISSUE_") and
                                    e.get("args", {}).get("dispatch_rows") == 2 for e in events)
            else:
                pairs = sum(int(e["dispatch_pairs"]) for e in csv_events if e["family"] == "AIV_DISPATCH_BLOCK")
                visible_pairs = sum(e["args"]["dispatch_pairs"] for e in events if e["name"].startswith("AIV_DISPATCH_BLOCK_"))
            need(pairs == visible_pairs, f"Dispatch tag mismatch: {case} rank {rank}")
            pair_count += pairs
        columns = list(zip(*rows))
        result[case] = dict(rank_min_mean_us=statistics.mean(map(min, columns)),
                            rank_max_mean_us=statistics.mean(map(max, columns)),
                            ranks=64, traces=64, ctp_rows=ctp_rows, ctp_bytes=ctp_rows * ROW_BYTES,
                            tagged_dispatch_pairs=pair_count,
                            paired_path_observed=bool(pair_count))
    print(json.dumps(dict(commit=cfg["commit"], wheel_commit=cfg.get("wheel_commit", cfg["commit"]),
                          wheel_sha=cfg["wheel_sha"], backend="urma", union_sync=cfg.get("union_sync"),
                          mte_reference="correctness only",
                          warmups=WARMUP, samples=SAMPLES, retained_samples=RETAINED,
                          metric="MegaMoE fused kernel Duration; timer off; last 10, per-iteration rank extrema",
                          timer_round=TRACE_ROUND, trace_lead_in=TRACE_LEAD_IN, cases=result), indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for name in ("prepare", "node", "worker", "audit"):
        sub.add_parser(name).add_argument("run", type=Path)
    init, launch, worker = (sub.choices[name] for name in ("prepare", "node", "worker"))
    init.add_argument("--hosts", type=Path, required=True)
    init.add_argument("--wheel", type=Path, required=True)
    init.add_argument("--port", type=int, required=True)
    init.add_argument("--timeout", type=int, default=2400)
    init.add_argument("--union-sync", choices=("v2", "v3", "v4", "v5"), help="POD Union 4x4 execution mode")
    init.add_argument("--union-port-order", type=int, nargs=NODES, metavar="PORT_ID",
                      help="eight physical Union port IDs in --hosts order")
    launch.add_argument("node", type=int, choices=range(NODES))
    launch.add_argument("--python", type=Path, required=True)
    launch.add_argument("--local-root", type=Path, required=True)
    worker.add_argument("package", type=Path)
    worker.add_argument("local", type=Path)
    args = p.parse_args()
    if args.action == "worker":
        from torch.multiprocessing import spawn
        spawn(rank_worker, args=(args.run, args.package, args.local), nprocs=LOCAL)
    elif args.action == "audit":
        audit(args.run)
    else:
        {"prepare": prepare, "node": node}[args.action](args)


if __name__ == "__main__":
    main()
