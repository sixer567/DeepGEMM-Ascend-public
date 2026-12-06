"""Audit/aggregate all EP8 native transport samples from a completed probe log."""

import argparse
import json
from pathlib import Path
import statistics


ROWS = (1, 16, 64)
WINDOWS = ("mte", "urma_auto", "urma_batch", "urma_batch", "urma_auto", "mte")
WORLD = 8
SAMPLES = 20
DISCARD = 10
ROW_BYTES = 10240
CYCLES_PER_US = 1000   # Ascend system counter, same source as DeepGEMM timer.


def summarize(lines):
    samples_by_rank = {}
    count = len(ROWS) * len(WINDOWS) * SAMPLES
    for line in lines:
        if not line.lstrip().startswith("{"):
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue  # other workers may write human-readable diagnostics
        if data.get("stage") != "transport_perf":
            continue
        rank = data.get("rank")
        if type(rank) is not int or rank < 0 or rank >= WORLD or rank in samples_by_rank:
            raise ValueError(f"unexpected rank receipt: {rank}")
        if data.get("host_rc") != 0 or data.get("device_status") != 0x600D or data.get("detail") != 0:
            raise ValueError(f"rank {rank}: transport or payload verification failed")
        cycles = data.get("cycles")
        if not isinstance(cycles, list) or len(cycles) != count or any(type(c) is not int or not 0 < c < 2**32 for c in cycles):
            raise ValueError(f"rank {rank}: incomplete native samples")
        samples_by_rank[rank] = cycles
    if set(samples_by_rank) != set(range(WORLD)):
        raise ValueError(f"missing ranks: {sorted(set(range(WORLD)) - samples_by_rank.keys())}")

    result = []
    for case, rows in enumerate(ROWS):
        values = {backend: [] for backend in dict.fromkeys(WINDOWS)}
        for window, backend in enumerate(WINDOWS):
            begin = (case * len(WINDOWS) + window) * SAMPLES
            rank_max = [max(cycles[begin + i] for cycles in samples_by_rank.values()) / CYCLES_PER_US
                        for i in range(DISCARD, SAMPLES)]
            values[backend].append(statistics.mean(rank_max))
        record = {"rows_per_rank": rows, "bytes_per_rank": rows * ROW_BYTES}
        for backend, means in values.items():
            usec = statistics.mean(means)
            record[backend] = {"rank_max_window_us": means, "rank_max_mean_us": usec,
                               "effective_per_rank_gb_s": rows * ROW_BYTES / (1000 * usec)}
        for backend in ("urma_auto", "urma_batch"):
            record[f"{backend}_relative_pct"] = 100 * (
                record[backend]["rank_max_mean_us"] / record["mte"]["rank_max_mean_us"] - 1)
        result.append(record)
    return {"ep": WORLD, "scope": "single_host_one_aiv_per_rank_transport_completion",
            "windows": WINDOWS, "cold_samples_discarded_per_window": DISCARD, "cases": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if (args.directory / "probe.rc").read_text(encoding="utf-8").strip() != "0":
        raise SystemExit("runner did not exit successfully; refusing to summarize incomplete data")
    with (args.directory / "probe.log").open(encoding="utf-8", errors="replace") as log:
        print(json.dumps(summarize(log), indent=2))
