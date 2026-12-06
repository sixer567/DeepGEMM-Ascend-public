"""8-rank HCCL admission and same-layer link probe; runs no MegaMoE kernel."""

import argparse
import ctypes as C
import json
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch_npu  # noqa: F401: register the HCCL backend in each spawned rank

from summarize_urma_ep8_perf import ROWS, SAMPLES, WINDOWS


WORLD = 8


def worker(rank, library, litmus_host, litmus_object, transport_perf):
    torch.set_num_threads(1)
    torch.npu.set_device(rank)
    dist.init_process_group("hccl", rank=rank, world_size=WORLD, timeout=timedelta(seconds=45))
    try:
        value = torch.tensor([rank], device=f"npu:{rank}", dtype=torch.int32)
        dist.all_reduce(value)
        if value.item() != sum(range(WORLD)):
            raise RuntimeError(f"rank={rank}, stage=all_reduce: incorrect HCCL result")
        group = dist.group.WORLD
        name = group._get_backend(torch.device("npu")).get_hccl_comm_name(rank).encode()
        native = C.CDLL(library).ds_urma_links
        native.argtypes = [C.c_char_p, C.c_uint32, C.c_uint32] + [C.POINTER(C.c_uint32)] * 3
        native.restype = C.c_int
        layer, ctp, ubmem = C.c_uint32(), (C.c_uint32 * WORLD)(), (C.c_uint32 * WORLD)()
        status = native(name, rank, WORLD, C.byref(layer), ctp, ubmem)
        if status:
            raise RuntimeError(f"rank={rank}, stage=rank_graph, status={status}")
        print(json.dumps({"rank": rank, "layer": layer.value, "ctp": list(ctp), "ubmem": list(ubmem)}), flush=True)
        if litmus_host is not None:
            peers_ok = all(ctp[peer] and ubmem[peer] for peer in range(WORLD) if peer != rank)
            admitted = torch.tensor([int(peers_ok)], device=f"npu:{rank}", dtype=torch.int32)
            dist.all_reduce(admitted, op=dist.ReduceOp.MIN)
            if admitted.item() != 1:
                raise RuntimeError(f"rank={rank}, stage=litmus_admission: missing CTP/UBMEM peer")
            host = C.CDLL(litmus_host)
            launch = host.ds_urma_litmus
            launch.argtypes = [C.c_char_p, C.c_uint32, C.c_uint32, C.c_char_p, C.c_uint64, C.POINTER(C.c_uint32)]
            launch.restype = C.c_int
            host.ds_urma_result_words.argtypes = []
            host.ds_urma_result_words.restype = C.c_uint32
            result_words = host.ds_urma_result_words()
            expected_words = 2 + len(ROWS) * len(WINDOWS) * SAMPLES if transport_perf else 2
            if result_words != expected_words:
                raise RuntimeError(f"rank={rank}, stage=host_schema: expected {expected_words}, got {result_words}")
            result = (C.c_uint32 * result_words)()
            stream = torch.npu.current_stream(rank).npu_stream
            status = launch(name, rank, WORLD, litmus_object.encode(), stream, result)
            receipt = {"rank": rank, "stage": "transport_perf" if transport_perf else "ctp_visibility_litmus",
                       "host_rc": status, "device_status": result[0],
                       ("detail" if transport_perf else "bad_word"): result[1]}
            if transport_perf:
                receipt["cycles"] = list(result)[2:]
            print(json.dumps(receipt), flush=True)
            if status or result[0] != 0x600D:
                raise RuntimeError(f"rank={rank}, stage=litmus: host={status}, device={result[0]}")
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--litmus-host", type=Path)
    parser.add_argument("--litmus-object", type=Path)
    parser.add_argument("--transport-perf", action="store_true")
    args = parser.parse_args()
    if (args.litmus_host is None) != (args.litmus_object is None):
        parser.error("supply both --litmus-host and --litmus-object")
    if args.transport_perf and args.litmus_object is None:
        parser.error("--transport-perf needs its native host and device objects")
    files = tuple(str(item.resolve(strict=True)) if item is not None else None
                  for item in (args.library, args.litmus_host, args.litmus_object))
    mp.spawn(worker, args=(*files, args.transport_perf), nprocs=WORLD)
