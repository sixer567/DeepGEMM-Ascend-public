#!/usr/bin/env python3
"""Dispatch URMA + MTE 最小消融实验矩阵启动与报告汇总脚本。"""
import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

DEFAULT_BS = [8, 16, 32, 64, 128, 256, 512, 1024]
DEFAULT_RATIOS = [100, 75, 50, 25, 0]
DEFAULT_HEAD_MTE = [1, 2]
DEFAULT_DIRECTIONS = ["read", "write"]
DEFAULT_PAUSES = [0, 10]


def build_case_specs(bs_list, directions, ratios, include_align4096, head_mte_list, pauses, head_mte_sync):
    specs = []
    for direction in directions:
        for pause in pauses:
            for bs in bs_list:
                for ratio in ratios:
                    specs.append(
                        f"bs={bs},mode=ratio,ratio={ratio},dir={direction},pause={pause}"
                    )
                if include_align4096:
                    specs.append(
                        f"bs={bs},mode=align4096,dir={direction},pause={pause}"
                    )
                for head in head_mte_list:
                    specs.append(
                        f"bs={bs},mode=head_mte,head={head},dir={direction},pause={pause},sync={head_mte_sync}"
                    )
    return specs


def parse_case_key(key):
    out = {"bs": 0, "mode": "", "ratio": "", "head": "", "dir": "", "pause": 0, "sync": 1}
    for part in key.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        if k in ("bs", "pause", "sync"):
            out[k] = int(v)
        else:
            out[k] = v
    return out


def parse_rank0_log(text, world=64):
    records = []
    current = None
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("ABLATION_CASE_BEGIN "):
            key = line.split(" ", 1)[1]
            current = {"key": key, "meta": parse_case_key(key), "ledger": None, "samples": [], "verifications": [], "status": "INCOMPLETE"}
        elif line.startswith("ABLATION_LEDGER ") and current is not None:
            current["ledger"] = json.loads(line.split(" ", 1)[1])
        elif line.startswith("ABLATION_SAMPLE ") and current is not None:
            current["samples"].append(json.loads(line.split(" ", 1)[1]))
        elif line.startswith("ABLATION_VERIFY ") and current is not None:
            verification = json.loads(line.split(" ", 1)[1])
            if verification.get("scope") == "full":
                current["verifications"].append(verification["sample"])
        elif line.startswith("ABLATION_CASE_END ") and current is not None:
            parts = line.split()
            current["status"] = parts[-1] if len(parts) >= 3 else "PASS"
            if current["status"] == "PASS" and (
                len(current["samples"]) != 10
                or not current["ledger"] or current["ledger"].get("total_bytes", 0) <= 0
                or any(len(s) != world or any(not math.isfinite(v) or v <= 0 for v in s) for s in current["samples"])
                or current["verifications"] != [5, 10]
            ):
                current["status"] = "INCOMPLETE"
            records.append(summarize_record(current, world))
            current = None
    return records


def summarize_record(item, world):
    meta = item["meta"]
    ledger = item["ledger"] or {}
    samples = item["samples"]
    slowest_us = [max(s) for s in samples] if samples else []
    mean_us = statistics.mean(slowest_us) if slowest_us else 0.0
    p50_us = statistics.median(slowest_us) if slowest_us else 0.0
    min_us = min(slowest_us) if slowest_us else 0.0
    max_us = max(slowest_us) if slowest_us else 0.0

    total_bytes = ledger.get("total_bytes", 0)
    per_rank_bytes = total_bytes / float(world) if world > 0 else 0.0
    eff_bw_gbs = (per_rank_bytes / (mean_us * 1e-6)) / 1e9 if mean_us > 0 else 0.0

    total_blocks = ledger.get("total_blocks", 0)
    pause_window_us = max(total_blocks - 1, 0) * meta["pause"]
    active_us = mean_us - pause_window_us
    act_bw_gbs = (per_rank_bytes / (active_us * 1e-6)) / 1e9 if active_us > 0 else 0.0

    urma_bytes = (
        ledger.get("urma_six_bytes", 0)
        + ledger.get("urma_two_bytes", 0)
        + ledger.get("urma_fullmesh_bytes", 0)
    )
    mte_bytes = ledger.get("mte_inter_bytes", 0) + ledger.get("mte_intra_bytes", 0)
    urma_pct = (100.0 * urma_bytes / total_bytes) if total_bytes > 0 else 0.0
    mte_pct = (100.0 * mte_bytes / total_bytes) if total_bytes > 0 else 0.0

    return {
        "key": item["key"],
        "dir": meta["dir"],
        "pause_us": meta["pause"],
        "bs": meta["bs"],
        "mode": meta["mode"],
        "ratio": meta["ratio"],
        "head": meta["head"],
        "total_blocks": total_blocks,
        "read_slots": ledger.get("read_slots", 1),
        "samples": len(samples),
        "full_verifications": len(item["verifications"]),
        "mean_us": round(mean_us, 3),
        "p50_us": round(p50_us, 3),
        "min_us": round(min_us, 3),
        "max_us": round(max_us, 3),
        "eff_bw_gbs": round(eff_bw_gbs, 2),
        "act_bw_gbs": round(act_bw_gbs, 2),
        "urma_pct": round(urma_pct, 2),
        "mte_pct": round(mte_pct, 2),
        "urma_six_bytes": ledger.get("urma_six_bytes", 0),
        "urma_two_bytes": ledger.get("urma_two_bytes", 0),
        "urma_fullmesh_bytes": ledger.get("urma_fullmesh_bytes", 0),
        "mte_inter_bytes": ledger.get("mte_inter_bytes", 0),
        "mte_intra_bytes": ledger.get("mte_intra_bytes", 0),
        "status": item["status"],
    }


def write_reports(records, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ablation_cases.csv"
    md_path = out_dir / "ablation_report.md"

    if records:
        fieldnames = list(records[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(records)

    lines = [
        "# Dispatch URMA + MTE 最小消融报告",
        "",
        "带宽使用每轮最慢 rank 耗时；Act BW 仅为扣除名义停顿的估算，比较时以 Eff BW 为准。",
        "每用例连续热身 10 轮、采样 10 轮，在第 5、10 个样本后全量校验该轮结果，校验在计时外。",
        "",
        "| Dir | Pause(us) | BS | Mode | Param | Blocks | URMA% | MTE% | Mean(us) | P50(us) | Eff BW(GB/s/卡) | Est. Act BW(GB/s/卡) | Status |",
        "| --- | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for r in records:
        param = f"ratio={r['ratio']}" if r["mode"] == "ratio" else (f"head={r['head']}" if r["mode"] == "head_mte" else "4096+1184")
        lines.append(
            f"| {r['dir']} | {r['pause_us']} | {r['bs']} | {r['mode']} | {param} | {r['total_blocks']} "
            f"| {r['urma_pct']:.1f}% | {r['mte_pct']:.1f}% | {r['mean_us']:.2f} | {r['p50_us']:.2f} "
            f"| {r['eff_bw_gbs']:.2f} | {r['act_bw_gbs']:.2f} | {r['status']} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def main():
    parser = argparse.ArgumentParser(description="运行 64P Dispatch URMA+MTE 最小消融实验（单节点 8 卡入口）")
    parser.add_argument("--build", type=Path, required=True, help="CMake 构建目录（含 dispatch_ablation_bench 与 kernel.o）")
    parser.add_argument("--output", type=Path, required=True, help="日志与报告输出目录")
    parser.add_argument("--node-rank", type=int, default=0, help="当前节点编号 [0..7]")
    parser.add_argument("--local-size", type=int, default=8, help="每节点卡数，默认 8")
    parser.add_argument("--world", type=int, default=64, help="总卡数，默认 64")
    parser.add_argument("--master-addr", type=str, required=True, help="Rank 0 IP 地址")
    parser.add_argument("--master-port", type=int, default=29660, help="TileXR bootstrap 端口")
    parser.add_argument("--bs", type=int, nargs="+", default=DEFAULT_BS)
    parser.add_argument("--directions", nargs="+", choices=["read", "write"], default=DEFAULT_DIRECTIONS)
    parser.add_argument("--ratios", type=int, nargs="+", default=DEFAULT_RATIOS)
    parser.add_argument("--no-align4096", action="store_true")
    parser.add_argument("--head-mte", type=int, nargs="+", default=DEFAULT_HEAD_MTE)
    parser.add_argument("--pauses", type=int, nargs="+", default=DEFAULT_PAUSES)
    parser.add_argument("--head-mte-sync", type=int, choices=[0, 1], default=1)
    parser.add_argument("--mte-mem-mib", type=int, default=1024, help="每卡 MTE 数据区 MiB；默认容纳 BS1024 的 20 个独立 READ 源槽")
    parser.add_argument("--sq-depth", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    specs = build_case_specs(
        args.bs, args.directions, args.ratios, not args.no_align4096,
        args.head_mte, args.pauses, args.head_mte_sync
    )
    bench_bin = args.build / "dispatch_ablation_bench"
    kernel_elf = args.build / "dispatch_ablation_kernel.o"

    env = {
        **os.environ,
        "TILEXR_ENABLE_UDMA": "1",
        "TILEXR_UDMA_USE_PEER_MEM": "0",
        "TILEXR_UDMA_SHARED_QP_COUNT": "32",
        "TILEXR_UDMA_SHARED_QP_SIX_PORT_COUNT": "24",
        "TILEXR_COMM_ID": f"{args.master_addr}:{args.master_port}",
    }

    commands = []
    for local_rank in range(args.local_size):
        global_rank = args.node_rank * args.local_size + local_rank
        cmd = [
            str(bench_bin),
            "--rank", str(global_rank),
            "--world", str(args.world),
            "--device", str(local_rank),
            "--elf", str(kernel_elf),
            "--mte-mem-mib", str(args.mte_mem_mib),
            "--sq-depth", str(args.sq_depth),
        ]
        for spec in specs:
            cmd.extend(["--case", spec])
        commands.append((global_rank, cmd))

    if args.dry_run:
        print(f"Total cases: {len(specs)}")
        print(f"TILEXR_COMM_ID={env['TILEXR_COMM_ID']} QP=24+8+7")
        print("Rank", commands[0][0], "cmd:", " ".join(commands[0][1][:16]), "... (+", len(specs), "cases)")
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    procs = []
    files = []
    for global_rank, cmd in commands:
        log_path = args.output / f"rank{global_rank:02d}.log"
        fp = log_path.open("w", encoding="utf-8")
        files.append((global_rank, log_path, fp))
        procs.append((global_rank, subprocess.Popen(cmd, env=env, stdout=fp, stderr=subprocess.STDOUT)))

    rc = 0
    for global_rank, proc in procs:
        code = proc.wait(timeout=args.timeout)
        if code != 0:
            print(f"[ERROR] rank {global_rank} exited with code {code}", file=sys.stderr)
            rc = code

    for _, _, fp in files:
        fp.close()

    if args.node_rank == 0 and rc == 0:
        rank0_log = (args.output / "rank00.log").read_text(encoding="utf-8", errors="replace")
        records = parse_rank0_log(rank0_log, world=args.world)
        csv_path, md_path = write_reports(records, args.output)
        print(f"Wrote {len(records)} cases to {csv_path} and {md_path}")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
