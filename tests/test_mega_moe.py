# Copyright (c) 2026, DeepGEMM Ascend contributors.
# 构造 MegaMoE 输入并验证融合/非融合路径；各 rank 在退出时释放自己的通信 buffer。
import argparse
from functools import partial
import importlib.util
import json
import os
from itertools import groupby, product
from pathlib import Path
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing

import deep_gemm
from deep_gemm.mega.pod_union_policy import select_pod_union_flash_policy
from deep_gemm.mega.timer import allocate_timer, export_trace, collect_combine_sample
from deep_gemm.mega.clock_align import ClockAlign
from deep_gemm.testing import bench_msprof
from deep_gemm.testing.envs import dist_print, init_dist
from utils import calc_diff
from megamoe_steps import ALIGN_MODES, OP_MODES, FUSED_MODES


# DeepEP rounds rank partials to BF16; MegaMoE keeps the full sum in FP32
REFERENCE_DIFF_THRESHOLD = 5e-6


def check_output(output, combined, rms_weight=None, rms_eps=None):
    actual, ref = output.float(), combined.float()
    if rms_weight is not None:
        ref = (ref * torch.rsqrt(ref.square().mean(dim=-1, keepdim=True) + rms_eps) * rms_weight.float()).to(output.dtype).float()
    if rms_weight is not None and combined.dtype == output.dtype == torch.float32:
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-6)
    diff = calc_diff(actual, ref)
    assert diff < REFERENCE_DIFF_THRESHOLD, f'end-to-end output: diff={diff:.2e}'
    token_diff = ((actual - ref).square().sum(dim=1) /
                  (actual.square() + ref.square()).sum(dim=1).clamp_min(1e-30))
    max_token_diff = token_diff.max().item() if output.size(0) else 0.0
    assert max_token_diff < REFERENCE_DIFF_THRESHOLD, f'per-token output: max_diff={max_token_diff:.2e}'


def make_npu_fp8(shape: tuple[int, ...], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.npu.manual_seed(seed)
    data = (torch.randn(shape, dtype=torch.bfloat16, device='npu') * 32).to(torch.float8_e4m3fn)
    sf_exponent = torch.randint(123, 131, (shape[0], shape[1] // 32),
                                dtype=torch.uint8, device='npu')
    return data, sf_exponent.view(torch.int16)


def make_npu_fp4(shape: tuple[int, int, int], seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.npu.manual_seed(seed)
    data = torch.randint(-128, 128, (*shape[:-1], shape[-1] // 2),
                         dtype=torch.int8, device='npu')
    sf_exponent = torch.randint(123, 131, (*shape[:-1], shape[-1] // 32),
                                dtype=torch.uint8, device='npu')
    return data, sf_exponent.view(torch.int16)


def balanced_route_ids(num_tokens, num_topk, num_experts, num_ranks, rank_idx):
    if not (0 <= rank_idx < num_ranks and num_experts > 0 and num_experts % num_ranks == 0 and
            0 < num_topk <= num_experts):
        raise ValueError('Balanced routing needs a valid rank, equal expert ownership and valid topk')
    local_experts = num_experts // num_ranks
    start = rank_idx * num_tokens * num_topk
    return [[(route % num_ranks) * local_experts + (route // num_ranks) % local_experts
             for route in range(token, token + num_topk)]
            for token in range(start, start + num_tokens * num_topk, num_topk)]


def make_topk(num_tokens: int,
              num_topk: int,
              num_experts: int,
              seed: int,
              routing: str = 'uniform',
              routing_seed: int = 0,
              num_ranks: int = 1,
              rank_idx: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device='npu').manual_seed(seed)
    if routing == 'balanced':
        ids = balanced_route_ids(num_tokens, num_topk, num_experts, num_ranks, rank_idx)
        topk_idx = torch.tensor(ids, dtype=torch.int64, device='npu').reshape(num_tokens, num_topk)
        topk_scores = torch.randn((num_tokens, num_topk), dtype=torch.float32, device='npu', generator=generator)
        return topk_idx, torch.softmax(topk_scores, dim=-1)
    elif routing == 'uniform':
        scores = torch.randn((num_tokens, num_experts), dtype=torch.float32,
                             device='npu', generator=generator)
    elif routing == 'skew':
        # Skewed expert popularity with balanced rank placement and mild rank drift
        u = (torch.arange(num_experts, dtype=torch.float32, device='npu') + 0.5) / num_experts
        weights = (-u.log()).pow(0.80)
        shared_gen = torch.Generator(device='npu').manual_seed(26000 + routing_seed)
        if num_ranks > 1 and num_experts % num_ranks == 0:
            grid = weights.view(num_experts // num_ranks, num_ranks).clone()
            grid[1::2] = grid[1::2].flip(1)
            rank_perm = torch.randn((num_ranks,), dtype=torch.float32, device='npu', generator=shared_gen).argsort()
            rank_drift = torch.randn((num_ranks, 1), dtype=torch.float32, device='npu', generator=shared_gen).mul(0.12).exp()
            weights = (grid.t()[rank_perm] * rank_drift).reshape(-1)
        else:
            perm = torch.randn((num_experts,), dtype=torch.float32, device='npu', generator=shared_gen).argsort()
            weights = weights[perm]
        log_weights = weights.clamp_min(1e-12).log()
        u_rand = torch.empty((num_tokens, num_experts), dtype=torch.float32, device='npu').uniform_(
            1e-7, 1.0 - 1e-7, generator=generator)
        scores = log_weights.unsqueeze(0) - (-u_rand.log()).log()
    else:
        raise ValueError(f'Unknown routing mode: {routing}')
    topk_scores, topk_idx = torch.topk(scores, num_topk, dim=-1, sorted=False)
    return topk_idx, torch.softmax(topk_scores, dim=-1)


class MegaMoECase:
    """Own one model's inputs and the fused/unfused runners used by tests and profiling."""

    def __init__(self, group, hidden, intermediate_hidden, num_experts, num_topk,
                 num_max_tokens_per_rank, num_shared_experts=0, activation_clamp=7.0,
                 with_baseline=True, base=None, rms_norm=False,
                 out_dtype=torch.bfloat16, rms_eps=None, routing='uniform'):
        assert not rms_norm or rms_eps is not None, 'rms_eps is required when rms_norm is enabled'
        self.routing = routing
        self.combine_urma = False
        self.clock_align = None
        self.no_dispatch = False
        rank_idx, num_ranks = group.rank(), group.size()
        num_experts_per_rank = num_experts // num_ranks
        self.buffer = deep_gemm.SymmBuffer(
            group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
            num_shared_experts=num_shared_experts, base=base)
        # Match the BF16 clamp consumed by the fused kernel
        self.activation_clamp = torch.tensor(activation_clamp, dtype=torch.bfloat16, device='cpu').item()
        self.rms_eps, self.out_dtype = rms_eps, out_dtype
        generator = torch.Generator(device='npu').manual_seed(26000)
        self.rms_weight = torch.randn((hidden,), dtype=out_dtype, device='npu', generator=generator) if rms_norm else None
        self.l1_weights = make_npu_fp4((num_experts_per_rank, 2 * intermediate_hidden, hidden), 20000 + rank_idx)
        self.l2_weights = make_npu_fp4((num_experts_per_rank, hidden, intermediate_hidden), 21000 + rank_idx)
        self.transformed_l1_weights, self.transformed_l2_weights = deep_gemm.transform_weights_for_mega_moe(
            self.l1_weights, self.l2_weights)
        self.shared_l1_weights = self.shared_l2_weights = None
        self.transformed_shared_l1_weights = self.transformed_shared_l2_weights = None
        if num_shared_experts:
            shared_intermediate_hidden = num_shared_experts * intermediate_hidden
            self.shared_l1_weights = make_npu_fp8((2 * shared_intermediate_hidden, hidden), 24000)
            self.shared_l2_weights = make_npu_fp8((hidden, shared_intermediate_hidden), 25000)
            self.transformed_shared_l1_weights, self.transformed_shared_l2_weights = deep_gemm.transform_weights_for_mega_moe(
                self.shared_l1_weights, self.shared_l2_weights)

        self.ep_buffer = None
        if with_baseline:
            import deep_ep
            import tilelang

            tilelang.set_log_level('ERROR')
            tilelang_ops = sys.modules.get('tilelang_ops')
            if tilelang_ops is None:
                ops_dir = Path(__file__).resolve().parents[1] / 'third-party/tilelang_ops'
                spec = importlib.util.spec_from_file_location(
                    'tilelang_ops', ops_dir / 'swiglu_apply_weight_to_fp8.py', submodule_search_locations=[str(ops_dir)])
                tilelang_ops = importlib.util.module_from_spec(spec)
                sys.modules['tilelang_ops'] = tilelang_ops
                spec.loader.exec_module(tilelang_ops)

            # Dispatch, grouped GEMMs and SwiGLU must agree on expert padding
            self.alignment = deep_gemm.get_theoretical_mk_alignment_for_contiguous_layout()
            self.swiglu = partial(tilelang_ops.swiglu_apply_weight_to_fp8,
                                   expert_alignment=self.alignment, clamp_value=self.activation_clamp)
            # Give the DeepEP buffer its own communicator
            self.reference_group = dist.new_group(backend='hccl')
            self.ep_buffer = deep_ep.EPBuffer(
                self.reference_group, num_max_tokens_per_rank=num_max_tokens_per_rank,
                hidden=hidden, num_topk=num_topk, use_fp8_dispatch=True,
                allow_multiple_reduction=True, explicitly_destroy=True)
        else:
            # Fused-only profiling needs only the transformed weight storage
            self.l1_weights = self.l2_weights = None
            self.shared_l1_weights = self.shared_l2_weights = None

    def create_inputs(self, num_tokens, seed_offset=0):
        buffer = self.buffer
        rank_idx = buffer.group.rank()
        self.x = make_npu_fp8((num_tokens, buffer.hidden), 22000 + seed_offset + rank_idx)
        self.topk_idx, self.topk_weights = make_topk(
            num_tokens, buffer.num_topk, buffer.num_experts, 23000 + seed_offset + rank_idx,
            routing=self.routing, routing_seed=seed_offset, num_ranks=buffer.group.size(), rank_idx=rank_idx)
        self.copy_inputs_to(buffer)
        self.y = torch.empty((num_tokens, buffer.hidden), dtype=self.out_dtype, device='npu')

    def copy_inputs_to(self, buffer):
        num_tokens = self.x[0].size(0)
        buffer.x[:num_tokens].copy_(self.x[0])
        buffer.x_sf[:num_tokens].copy_(self.x[1])
        buffer.topk_idx[:num_tokens].copy_(self.topk_idx)
        buffer.topk_weights[:num_tokens].copy_(self.topk_weights)

    def run_fused(self, cumulative_local_expert_recv_stats=None, out=None, use_rms_norm=True, low_latency=None, timer=None,
                  combine_urma=None, before_launch=None, no_dispatch=None, *, buffer=None, dispatch_phase_trace=None):
        no_dispatch = self.no_dispatch if no_dispatch is None else no_dispatch
        if combine_urma is None:
            combine_urma = self.combine_urma
        if combine_urma and low_latency is None:
            low_latency = True
        if self.clock_align is not None and before_launch is None:
            with self.clock_align.launch('MegaMoE') as (_, aligned_launch):
                return self.run_fused(cumulative_local_expert_recv_stats, out, use_rms_norm,
                                      low_latency, timer, combine_urma=combine_urma, before_launch=aligned_launch,
                                      buffer=buffer, dispatch_phase_trace=dispatch_phase_trace, no_dispatch=no_dispatch)
        if timer is not None:
            timer.zero_()
        out = self.y if out is None else out
        buffer = self.buffer if buffer is None else buffer
        rms_weight = self.rms_weight if use_rms_norm else None
        deep_gemm.fp8_fp4_mega_moe(
            out, self.transformed_l1_weights, self.transformed_l2_weights, buffer,
            shared_l1_weights=self.transformed_shared_l1_weights,
            shared_l2_weights=self.transformed_shared_l2_weights,
            cumulative_local_expert_recv_stats=cumulative_local_expert_recv_stats, activation_clamp=self.activation_clamp,
            rms_weight=rms_weight, rms_eps=self.rms_eps if rms_weight is not None else None,
            low_latency=low_latency, timer=timer, combine_urma=combine_urma, before_launch=before_launch, no_dispatch=no_dispatch, dispatch_phase_trace=dispatch_phase_trace)
        return out

    def run_baseline(self, synchronize_compile=False, step_runner=None):
        buffer = self.buffer
        step = step_runner.run if step_runner is not None else lambda name, fn, *a, **kw: fn(*a, **kw)
        # Dispatch -> Linear1 -> SwiGLU -> Linear2 -> combine, without communication overlap
        # Allocate actual padded receive rows instead of the EP-scaled worst-case capacity
        recv_x, _, recv_topk_weights, handle, _ = step('dispatch', self.ep_buffer.dispatch,
            self.x, topk_idx=self.topk_idx, topk_weights=self.topk_weights,
            num_experts=buffer.num_experts, expert_alignment=self.alignment,
            do_cpu_sync=True, do_expand=True, do_zero_padding=True, use_tma_aligned_col_major_sf=True)
        layout = handle.psum_num_recv_tokens_per_expert
        l1_y = torch.empty((recv_x[0].size(0), 2 * buffer.intermediate_hidden), dtype=torch.bfloat16, device='npu')
        step('routed-linear1', deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous,
            recv_x, self.l1_weights, l1_y, layout, recipe=(1, 1, 32), use_psum_layout=True)
        l2_x = step('routed-swiglu', self.swiglu, l1_y, psum_num_tokens_per_expert=layout, topk_weights=recv_topk_weights)
        l2_y = torch.empty((recv_x[0].size(0), buffer.hidden), dtype=torch.bfloat16, device='npu')
        step('routed-linear2', deep_gemm.m_grouped_fp8_fp4_gemm_nt_contiguous,
            l2_x, self.l2_weights, l2_y, layout, recipe=(1, 1, 32), use_psum_layout=True)

        shared_y = None
        if buffer.num_shared_experts:
            shared_l1_y = torch.empty((self.y.size(0), 2 * buffer.num_shared_experts * buffer.intermediate_hidden),
                                      dtype=torch.bfloat16, device='npu')
            shared_y = torch.empty_like(self.y, dtype=torch.bfloat16)
            step('shared-linear1', deep_gemm.fp8_gemm_nt, self.x, self.shared_l1_weights, shared_l1_y, recipe=(1, 1, 32))
            shared_l2_x = step('shared-swiglu', self.swiglu, shared_l1_y)
            step('shared-linear2', deep_gemm.fp8_gemm_nt, shared_l2_x, self.shared_l2_weights, shared_y, recipe=(1, 1, 32))
        # Join ranks after cold compilation before DeepEP combine
        if synchronize_compile:
            torch.npu.synchronize()
            dist.barrier(self.reference_group)
        # DeepEP adds shared output during its FP32 combine accumulation
        return step('combine', self.ep_buffer.combine, l2_y, handle=handle, bias=shared_y)[0]

    def destroy(self):
        if self.ep_buffer is not None:
            self.ep_buffer.destroy()
            dist.destroy_process_group(self.reference_group)
            self.ep_buffer = None
        self.buffer.destroy()


def check_rms_api(case):
    weight = case.rms_weight
    invalid_weights = (weight.to(torch.float32 if weight.dtype == torch.bfloat16 else torch.bfloat16),
                       weight.half(), weight.unsqueeze(0), weight[:-1],
                       weight.repeat_interleave(2)[::2], weight.cpu())
    invalid_cases = [(bad_weight, case.rms_eps, 'rms_weight') for bad_weight in invalid_weights]
    invalid_cases += [(weight, bad_eps, 'rms_eps') for bad_eps in (None, 0.0, -1.0, float('inf'), float('nan'))]
    for rms_weight, rms_eps, name in invalid_cases:
        try:
            deep_gemm.fp8_fp4_mega_moe(
                case.y, case.transformed_l1_weights, case.transformed_l2_weights, case.buffer,
                shared_l1_weights=case.transformed_shared_l1_weights,
                shared_l2_weights=case.transformed_shared_l2_weights,
                rms_weight=rms_weight, rms_eps=rms_eps, low_latency=True if case.combine_urma else None)
        except RuntimeError as error:
            assert name in str(error), str(error)
        else:
            raise AssertionError(f'Expected RuntimeError for invalid {name}')


def check_correctness(case, num_runs, low_latency=None, *, mte_reference=None):
    buffer = case.buffer
    stats = torch.arange(buffer.num_experts // buffer.group.size(), device=case.y.device, dtype=torch.int32) + 17
    expected_stats = stats.clone()
    references = {}
    for run_idx in range(num_runs + 2):
        # Alternate inputs, ending on the original seed for benchmarking
        seed_offset = run_idx % 2 if run_idx < num_runs + 1 else 0
        case.create_inputs(case.y.size(0), seed_offset=seed_offset)
        case.y.fill_(float('nan'))
        output = case.run_fused(stats, low_latency=low_latency)
        if seed_offset not in references:
            if mte_reference is not None:
                case.copy_inputs_to(mte_reference)
                mte_stats = torch.zeros_like(stats)
                mte_output = case.run_fused(
                    mte_stats, out=torch.full_like(output, float('nan')),
                    low_latency=True, combine_urma=False, buffer=mte_reference)
                assert torch.isfinite(output).all().item(), f'non-finite output for seed {seed_offset}'
                assert torch.equal(output.view(torch.int16), mte_output.view(torch.int16)), (
                    f'Dispatch URMA WRITE differs bitwise from MTE for seed {seed_offset}')
            if case.rms_weight is not None:
                unnormalized = case.run_fused(out=torch.full_like(output, float('nan')), use_rms_norm=False,
                                              low_latency=low_latency)
                check_output(output, unnormalized, case.rms_weight, case.rms_eps)
            if low_latency is None and not case.combine_urma and not case.buffer._combine_sentinel and seed_offset == 0:
                if case.y.size(0) <= 4096:
                    for mode in (True, False):
                        alt = case.run_fused(out=torch.full_like(output, float('nan')), low_latency=mode)
                        assert torch.equal(alt.view(torch.int16), output.view(torch.int16)), f'low_latency={mode} differs'
                else:
                    try:
                        case.run_fused(out=torch.full_like(output, float('nan')), low_latency=True)
                    except RuntimeError:
                        pass
                    else:
                        raise AssertionError('Expected RuntimeError for low_latency=True with num_tokens > 4096')
            if case.ep_buffer is not None:
                check_output(output, case.run_baseline(synchronize_compile=True), case.rms_weight, case.rms_eps)

            # Count routed selections independently, including duplicates
            topk_idx = case.topk_idx.cpu().flatten()
            topk_idx = topk_idx[(topk_idx >= 0) & (topk_idx < buffer.num_experts)]
            recv_counts = torch.bincount(topk_idx, minlength=buffer.num_experts).to(device=output.device, dtype=torch.int32)
            dist.all_reduce(recv_counts, group=buffer.group)
            recv_counts = recv_counts.reshape(buffer.group.size(), -1)[buffer.group.rank()]
            if mte_reference is not None:
                assert torch.equal(mte_stats, recv_counts), f'MTE expert counts differ for seed {seed_offset}'
            references[seed_offset] = output.view(torch.int16).clone(), recv_counts

        expected_bits, recv_counts = references[seed_offset]
        expected_stats += recv_counts
        assert torch.equal(output.view(torch.int16), expected_bits), f'output differs in run {run_idx + 1}'
        assert torch.equal(stats, expected_stats), 'cumulative expert counts differ'


def sync_before_forward(group):
    if not int(os.getenv('EP_DISABLE_BARRIER_PROFILING', '0')):
        dist.all_reduce(torch.ones(1, device='npu', dtype=torch.float32), group=group)


def benchmark(case, skip_baseline_timing=False, low_latency=None, timer=None, sample_csv=None):
    sync_before_forward(case.buffer.group)
    profile = partial(bench_msprof, kernel_names='mega_moe_impl', barrier_comm_profiling=True, backend='fast')
    prof = profile(partial(case.run_fused, use_rms_norm=False, low_latency=low_latency, timer=timer), sample_csv=sample_csv)
    on_us = profile(partial(case.run_fused, low_latency=low_latency, timer=timer)).dur_us if case.rms_weight is not None else 0.0
    baseline_us = 0.0
    if case.ep_buffer is not None and not skip_baseline_timing:
        kernel_names = ['dispatch_impl', 'dispatch_copy_epilogue_impl',
                        'fp8_dequant_gemm_impl', 'fp8_gemm_impl', 'swiglu_forward_kernel',
                        'combine_impl', 'combine_reduce_epilogue_impl']
        # Keep every GEMM specialization; list queries in bench_msprof select only the first match
        profiles = bench_msprof(case.run_baseline, return_all_kernels=True, barrier_comm_profiling=True, backend='fast')
        num_swiglu_calls = 1 + (case.buffer.num_shared_experts > 0 and case.y.size(0) > 0)
        baseline_us = sum(profile.dur_us * (num_swiglu_calls if 'swiglu' in name else 1)
                          for name, profile in profiles.items() if any(kernel in name for kernel in kernel_names))
    buffer = case.buffer
    hidden, intermediate = buffer.hidden, buffer.intermediate_hidden
    num_tokens, shared = case.y.size(0), buffer.num_shared_experts
    recv_counts = buffer.expert_recv_count.cpu()
    num_recv_tokens = int(recv_counts.sum())
    num_touched_experts = int((recv_counts.sum(dim=0) > 0).sum())
    flops = 6 * hidden * intermediate * (num_recv_tokens + num_tokens * shared)
    # CUDA's logical HBM model: weights once per active expert + activation reads/writes + output
    # Excludes SFs, metadata, reduction traffic and cache/reload effects; divide by full kernel time
    num_hbm_bytes = 3 * hidden * intermediate * num_touched_experts / 2
    num_hbm_bytes += num_recv_tokens * (3 * hidden + 2 * intermediate)
    if shared and num_tokens:
        num_hbm_bytes += 3 * hidden * intermediate * shared
        num_hbm_bytes += num_tokens * (3 * hidden + 2 * intermediate * shared)
    num_hbm_bytes += num_tokens * hidden * (case.y.element_size() - 2)
    # Remote FP8 pulls + BF16 pushes; exclude local routes, SFs, metadata and cache effects
    num_remote_tokens = num_recv_tokens - int(recv_counts[buffer.group.rank()].sum())
    num_comm_bytes = num_remote_tokens * hidden * 3
    local_stats = torch.tensor((prof.dur_us, baseline_us, flops, num_hbm_bytes, num_comm_bytes, on_us),
                               dtype=torch.float32, device='npu')
    rank_stats = [torch.empty_like(local_stats) for _ in range(buffer.group.size())]
    dist.all_gather(rank_stats, local_stats, group=buffer.group)
    rank_stats = torch.stack(rank_stats).cpu()
    fused_us, baseline_us = rank_stats[:, :2].amax(dim=0).tolist()
    averages = rank_stats.mean(dim=0).tolist()
    # Latency is the slowest rank; throughput uses mean work/bytes per rank over that time
    speedup = f'{baseline_us / fused_us:.3f}x' if baseline_us else 'N/A'
    on_us = rank_stats[:, 5].amax().item()
    rms_prefix = 'OFF ' if case.rms_weight is not None else ''
    rms_perf = f' | ON {on_us:.2f} us | ON/OFF {100 * (on_us / fused_us - 1):+.2f}%' if case.rms_weight is not None else ''
    return (f'timer={"on" if timer is not None else "off"} | '
            f'{rms_prefix}{fused_us:8.2f} us | speedup {speedup:>6} | {averages[2] / fused_us / 1e6:5.1f} TFLOPS/rank | '
            f'HBM {averages[3] / fused_us / 1e3:6.1f} GB/s/rank | '
            f'Comm {averages[4] / fused_us / 1e3:5.1f} GB/s/rank{rms_perf}')


def test(local_rank, args):
    if getattr(args, 'comm_backend', 'hccl') == 'tilexr':
        if args.dispatch_urma_write:
            from megamoe_tilexr_dispatch import test as test_tilexr
            return test_tilexr(local_rank, args)
        from megamoe_tilexr import test as test_tilexr
        return test_tilexr(local_rank, args)
    rank, num_ranks, group = init_dist(local_rank, args.num_processes)
    if args.op_mode not in FUSED_MODES:
        from megamoe_communication import test_steps
        return test_steps(rank, num_ranks, group, args, MegaMoECase, make_topk)
    dispatch_urma_write = getattr(args, 'dispatch_urma_write', False)
    dispatch_phase_dir = getattr(args, 'dispatch_phase_dir', None)
    dispatch_options = {'dispatch_urma_write': True} if dispatch_urma_write else {}

    def select_policy(config):
        (hidden, intermediate), experts, topk, tokens, shared, _, _ = config
        return select_pod_union_flash_policy(
            tokens, ep=num_ranks, local_ranks=args.num_processes, hidden=hidden,
            intermediate_hidden=intermediate, experts=experts, topk=topk, shared=shared,
            low_latency=args.low_latency, force_mte=args.combine_policy == 'mte' or dispatch_urma_write,
            force_urma_v0=args.combine_policy == 'urma-v0', rms_norm=args.rms_norm)

    def resolve_sentinel(policy):
        if dispatch_urma_write or args.op_mode != 'full':
            return False
        mode = getattr(args, 'combine_sentinel', 'auto')
        if mode == 'auto':
            return policy.combine_sentinel or (
                args.low_latency is not False and not args.rms_norm and not policy.combine_urma)
        return mode == '1' or mode is True

    def layout_key(config):
        policy = policies[config]
        return policy.union_sync, resolve_sentinel(policy)

    def buffer_key(config, *, use_dispatch=True):
        (hidden, intermediate), experts, topk, tokens, shared, capacity, _ = config
        capacity = max(tokens, 1) if capacity is None else capacity
        union_sync, use_sentinel = layout_key(config)
        num_bytes = deep_gemm._C.get_symm_buffer_size_for_mega_moe(
            num_ranks, experts, capacity, topk, hidden, intermediate, 'fp8xfp4', 'swiglu', shared,
            5 if union_sync == 'v5' else 0, dispatch_urma_write and use_dispatch, use_sentinel)[0]
        return num_bytes, capacity, experts, topk, shared

    if dispatch_urma_write and num_ranks != 64:
        raise ValueError('--dispatch-urma-write requires EP64')
    policies = {config: select_policy(config) for config in args.configs}
    if args.op_mode == 'no-dispatch' and any(policy.union_sync for policy in policies.values()):
        raise ValueError('no-dispatch 不支持POD Union/V5；请显式使用 --combine-policy mte 或 urma-v0，full对照使用相同配置')
    rank_hosts = [r // args.num_processes for r in range(num_ranks)]
    bases = {}
    urma_counters = {}
    # 按 (union_sync, combine_sentinel) 分别复用一块 GM。URMA 在分片 JIT 前由全 rank 一起建链。
    for key in dict.fromkeys(layout_key(config) for config in args.configs):
        union_sync, use_sentinel = key
        layout_configs = [config for config in args.configs if layout_key(config) == key]
        if not layout_configs:
            continue
        (hidden, intermediate), experts, topk, tokens, shared, capacity, _ = max(layout_configs, key=buffer_key)
        base = deep_gemm.SymmBuffer(
            group, experts, max(tokens, 1) if capacity is None else capacity, topk, hidden, intermediate,
            num_shared_experts=shared, union_sync=union_sync,
            union_port_ids=rank_hosts if union_sync else None, combine_sentinel=use_sentinel, **dispatch_options)
        if any(policies[config].combine_urma for config in layout_configs):
            urma_counters[key] = base.prepare_combine_urma(
                None if num_ranks == args.num_processes else rank_hosts, ports=args.urma_ports)
        bases[key] = base
    mte_base = None
    if dispatch_urma_write and not args.skip_correctness:
        config = max(args.configs, key=lambda cfg: buffer_key(cfg, use_dispatch=False))
        (hidden, intermediate), experts, topk, tokens, shared, capacity, _ = config
        mte_base = deep_gemm.SymmBuffer(
            group, experts, max(tokens, 1) if capacity is None else capacity, topk, hidden, intermediate,
            num_shared_experts=shared)
    timer = allocate_timer(next(iter(bases.values())).buffer.device) if args.profile_timer or args.timer_dir is not None else None
    dispatch_phase_trace = None
    if dispatch_phase_dir is not None:
        device = next(iter(bases.values())).buffer.device
        dispatch_phase_trace = torch.zeros(
            deep_gemm._C.get_dispatch_phase_trace_shape(4096), dtype=torch.int64, device=device)
    clock_align = ClockAlign(group, args.clock_align_lead_us) if args.clock_align else None
    case_width = len(str(len(args.configs)))
    case_idx = 0
    for model, configs in groupby(args.configs, key=lambda config: config[:3] + config[4:]):
        (hidden, intermediate_hidden), num_experts, num_topk, shared, capacity, clamp = model
        configs = list(configs)
        num_max_tokens = capacity if capacity is not None else max(1, max(config[3] for config in configs))
        initial_config = max(configs, key=buffer_key)
        # Reuse weights and the reference communicator; rebuild fused views for each token count
        case = MegaMoECase(group, hidden, intermediate_hidden, num_experts, num_topk, num_max_tokens, shared,
                           activation_clamp=clamp, with_baseline=args.op_mode == 'full' and not args.skip_baseline and num_ranks > 1,
                           base=bases[layout_key(initial_config)], routing=args.routing,
                           rms_norm=args.rms_norm, rms_eps=args.rms_eps,
                           out_dtype=getattr(torch, args.out_dtype))
        def make_mte_reference(num_tokens):
            return deep_gemm.SymmBuffer(
                group, num_experts, max(num_tokens, 1) if capacity is None else capacity, num_topk,
                hidden, intermediate_hidden, num_shared_experts=shared, base=mte_base)

        def prepare(config):
            num_tokens = config[3]
            policy = policies[config]
            case.no_dispatch = False
            case.buffer.destroy()
            case.combine_urma = policy.combine_urma
            case.buffer = deep_gemm.SymmBuffer(
                group, num_experts, max(num_tokens, 1) if capacity is None else capacity, num_topk,
                hidden, intermediate_hidden, num_shared_experts=shared, base=bases[layout_key(config)])
            case.create_inputs(num_tokens)

        try:
            # Distribute cold compilation across local workers
            deep_gemm._C.set_dry_run(True)
            try:
                for config in configs[local_rank::args.num_processes]:
                    prepare(config)
                    case.run_fused(low_latency=args.low_latency)
                    if args.op_mode == 'no-dispatch':
                        case.run_fused(low_latency=args.low_latency, no_dispatch=True, timer=timer)
                    if mte_base is not None:
                        reference = make_mte_reference(config[3])
                        try:
                            case.run_fused(low_latency=True, combine_urma=False, buffer=reference)
                        finally:
                            reference.destroy()
                    if dispatch_phase_trace is not None:
                        case.run_fused(low_latency=True, dispatch_phase_trace=dispatch_phase_trace)
                    if timer is not None:
                        # Compile timer-on before any rank enters the collective kernel.
                        case.run_fused(low_latency=args.low_latency, timer=timer)
                    if args.rms_norm:
                        case.run_fused(use_rms_norm=False, low_latency=args.low_latency)
                    if (not args.skip_correctness and args.low_latency is None
                            and not case.combine_urma and not case.buffer._combine_sentinel and config[3] <= 4096):
                        case.run_fused(low_latency=True)
                        case.run_fused(low_latency=False)
            finally:
                deep_gemm._C.set_dry_run(False)
            dist.barrier(group)
            case.clock_align = clock_align
            for case_config in configs:
                num_tokens = case_config[3]
                case_idx += 1
                routing_tag = f' | routing={args.routing}' if args.routing != 'uniform' else ''
                config = (f'[{case_idx:>{case_width}}/{len(args.configs)}] H/I={hidden:4}/{intermediate_hidden:4} | E={num_experts:3} | '
                          f'topk={num_topk:2} | shared={shared} | tokens={num_tokens:5} | RMSNorm={args.rms_norm}{routing_tag}')
                prepare(case_config)
                if local_rank == 0:
                    sentinel_tag = ' | Sentinel=1' if resolve_sentinel(policies[case_config]) else ''
                    print(f'{config}' + (' | Dispatch=URMA-WRITE' if dispatch_urma_write else '') + f' | Combine={policies[case_config].backend}{sentinel_tag} | ', end='', flush=True)
                if args.op_mode == 'no-dispatch':
                    sync_before_forward(group)
                    rows = urma_counters.get(layout_key(case_config)) if case.combine_urma else None
                    if rows is not None:
                        rows.fill_(-1)
                    reference = case.run_fused(low_latency=args.low_latency).clone()
                    reference_urma_rows = rows.cpu().tolist() if rows is not None else None
                    case.buffer.prepare_no_dispatch()
                    case.no_dispatch = True
                    stats = torch.zeros(num_experts // num_ranks, dtype=torch.int32, device=case.y.device)
                    repeats = max(3, args.num_correctness_tests)
                    urma_samples = []
                    if rows is not None:
                        counts = case.buffer.expert_recv_count.cpu()
                        remote = [i for i in range(num_ranks) if
                                  (i != rank if num_ranks == args.num_processes else rank_hosts[i] != rank_hosts[rank])]
                        expected_rows = int(counts[remote].sum())
                        assert min(reference_urma_rows) >= 0 and sum(reference_urma_rows) == expected_rows
                    for _ in range(repeats):
                        if rows is not None:
                            rows.fill_(-1)
                        actual = case.run_fused(stats, low_latency=args.low_latency)
                        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                        if rows is not None:
                            sent = rows.cpu().tolist()
                            assert min(sent) >= 0 and sum(sent) == expected_rows, (rank, sent, expected_rows)
                            urma_samples.append(sent)
                    torch.testing.assert_close(stats, case.buffer.expert_recv_count.sum(0).to(torch.int32) * repeats,
                                               rtol=0, atol=0)
                    if args.samples_dir or args.timer_dir:
                        result_root = args.timer_dir if args.timer_dir is not None else args.samples_dir
                        result_dir = result_root / f'case{case_idx:03d}_bs{num_tokens}_shared{shared}'
                        result_dir.mkdir(parents=True, exist_ok=True)
                        (result_dir / f'rank{rank:04d}_no_dispatch.json').write_text(json.dumps(dict(
                            op_mode=args.op_mode, correctness='PASS', reference='full', repeated=repeats,
                            rank=rank, world_size=num_ranks, tokens_per_rank=num_tokens,
                            routed_blocks=case.buffer._no_dispatch.blocks,
                            combine_backend=policies[case_config].backend,
                            urma_ports=args.urma_ports,
                            urma_info=case.buffer.handle.combine_urma_info if rows is not None else None,
                            clock_align=bool(clock_align), align_mode=args.align_mode,
                            urma_expected_rows=expected_rows if rows is not None else None,
                            full_urma_rows=reference_urma_rows, no_dispatch_urma_rows=urma_samples,
                            preparation='full_outside_measurement'), indent=2) + '\n')
                elif not args.skip_correctness:
                    sync_before_forward(group)
                    if case_idx == 1 and case.rms_weight is not None:
                        check_rms_api(case)
                    reference = make_mte_reference(num_tokens) if mte_base is not None else None
                    try:
                        check_correctness(case, args.num_correctness_tests, low_latency=args.low_latency, mte_reference=reference)
                    finally:
                        if reference is not None:
                            reference.destroy()
                    if mte_base is not None and local_rank == 0:
                        print('MTE parity=PASS | ', end='', flush=True)
                if not args.skip_prof:
                    sample_csv = (args.samples_dir / f'case{case_idx:03d}_bs{num_tokens}_shared{shared}' /
                                  f'rank{rank:04d}_msprof.csv') if args.samples_dir else None
                    dist_print(benchmark(case, args.skip_baseline_timing or args.op_mode == 'no-dispatch', low_latency=args.low_latency,
                                         timer=timer if args.profile_timer else None, sample_csv=sample_csv), once_in_node=True)
                else:
                    dist_print('PASS (full一致)' if args.op_mode == 'no-dispatch' else
                               ('SKIP' if args.skip_correctness else 'PASS'), once_in_node=True)
                if dispatch_phase_trace is not None:
                    trace_dir = dispatch_phase_dir / f'case{case_idx:03d}_bs{num_tokens}_shared{shared}'
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    dispatch_phase_trace.zero_()
                    sync_before_forward(group)
                    case.run_fused(low_latency=True, dispatch_phase_trace=dispatch_phase_trace)
                    with (trace_dir / f'rank{rank:04d}_dispatch_phase.npy').open('xb') as stream:
                        np.save(stream, dispatch_phase_trace.cpu().numpy(), allow_pickle=False)
                if args.timer_dir is not None or args.measure_timer:
                    run_timed = partial(case.run_fused, low_latency=args.low_latency, timer=timer)
                    sync_before_forward(group)
                    alignment = None
                    for iteration in range(args.timer_warmups + 1):
                        if clock_align is not None:
                            with clock_align.launch(f'case{case_idx}/launch{iteration}') as (alignment, before_launch):
                                run_timed(before_launch=before_launch)
                        else:
                            run_timed()
                    result_root = args.timer_dir if args.timer_dir is not None else args.samples_dir
                    trace_dir = result_root / f'case{case_idx:03d}_bs{num_tokens}_shared{shared}'
                    if timer is not None:
                        # copy 等待当前 stream 完成后解码原生 timer。
                        count = export_trace(timer.cpu().numpy(), trace_dir, rank=rank, clock_alignment=alignment)
                        if args.op_mode == 'no-dispatch':
                            trace = json.loads((trace_dir / f'rank{rank:04d}_timer.json').read_text())
                            assert not any(e['name'].startswith(('AIV_METADATA', 'AIV_DISPATCH_'))
                                           for e in trace['traceEvents']), 'no-dispatch 出现dispatch事件'
                        print(f'rank {rank}: {count} timer events in {trace_dir}', flush=True)
                    if args.measure_timer:
                        measured_clocks = []
                        combine_samples = []

                        def measured_forward():
                            sync_before_forward(group)
                            if clock_align is not None:
                                with clock_align.launch(f'case{case_idx}/measure') as (info, before_launch):
                                    run_timed(before_launch=before_launch)
                                measured_clocks.append(info)
                            else:
                                run_timed()
                                measured_clocks.append(None)
                            if args.measure_combine and len(measured_clocks) > 10:
                                combine_samples.append(dict(iteration=len(measured_clocks) - 10,
                                    clock_alignment=measured_clocks[-1],
                                    urma_rows=urma_counters[layout_key(case_config)].cpu().tolist()
                                        if case.combine_urma else None,
                                    **collect_combine_sample(timer, rank)))

                        # 同名融合 task 的主 PMU duration 包括尾部 flush，排除 sleep/校准。
                        sample = trace_dir / f'rank{rank:04d}_msprof.csv'
                        bench_msprof(measured_forward, kernel_names='mega_moe_impl',
                                     num_warmups=10, num_tests=30, backend='fast',
                                     barrier_comm_profiling=True, sample_csv=sample)
                        (trace_dir / f'rank{rank:04d}_clock_samples.json').write_text(json.dumps(
                            dict(clock_align=bool(clock_align), timer=int(timer is not None), warmups=10,
                                 measured=30, samples=measured_clocks[-30:]), indent=2) + '\n')
                        if args.measure_combine:
                            (trace_dir / f'rank{rank:04d}_combine_samples.json').write_text(json.dumps(
                                dict(rank=rank, world_size=num_ranks, tokens_per_rank=num_tokens,
                                     timing='native_combine_envelope', timer=1, samples=combine_samples), indent=2) + '\n')
                    dist.barrier(group)
        finally:
            case.destroy()
            del case
            # DeepEP allocates via ACL, which cannot reclaim PyTorch's cached memory
            torch.npu.empty_cache()
    for base in bases.values():
        base.destroy()
    if mte_base is not None:
        mte_base.destroy()
    dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare MegaMoE against DeepGEMM + DeepEP + TileLang SwiGLU')

    # Resource settings
    parser.add_argument('--num-processes', type=int, default=8)

    # H/I pair by position; singleton lists broadcast, other model lists form a Cartesian product
    parser.add_argument('--hidden', type=int, nargs='+', default=[5120, 7168])
    parser.add_argument('--intermediate-hidden', type=int, nargs='+', default=[2304, 3072])
    parser.add_argument('--num-experts', type=int, nargs='+', default=[384])
    parser.add_argument('--num-topk', type=int, nargs='+', default=[6])
    parser.add_argument('--num-tokens', type=int, nargs='+', default=[32, 64, 128, 256, 512, 1024], help='0 tests an empty input')
    parser.add_argument('--num-shared-experts', type=int, nargs='+', default=[1])
    parser.add_argument('--num-max-tokens-per-rank', type=int, nargs='+', default=[None],
                        help='default: actual token count, at least 1')
    parser.add_argument('--activation-clamp', type=float, nargs='+', default=[7.0])
    parser.add_argument('--rms-norm', type=int, choices=(0, 1), default=0)
    parser.add_argument('--rms-eps', type=float, default=None)
    parser.add_argument('--out-dtype', choices=('bfloat16', 'float32'), default='bfloat16')

    # Test settings
    parser.add_argument('--routing', choices=['uniform', 'skew', 'balanced'], default='uniform',
                        help='routing distribution: uniform (default), skew, or exact balanced routing')
    parser.add_argument('--low-latency', choices=('auto', '0', '1'), default='1',
                        help='default: low-latency path; use auto or 0 for other paths')
    parser.add_argument('--combine-policy', choices=('auto', 'mte', 'urma-v0'), default='auto',
                        help='auto按EP64/BS选后端（默认）；mte固定MTE；urma-v0显式选择无POD的URMA，要求EP8/16/32/64且LL=1或auto')
    parser.add_argument('--urma-ports', choices=('auto', '6', '6+2'), default='auto',
                        help='auto保留上游端点策略（默认）；6仅使用6口；6+2将AIV按3:1分配给6口与2口；仅用于URMA')
    parser.add_argument('--num-correctness-tests', type=int, default=10,
                        help='full重复校验次数，0跳过；no-dispatch在同一输入上重复，默认10且至少3轮')
    parser.add_argument('--dispatch-urma-write', action='store_true',
                        help='启用URMA WRITE Dispatch，默认关闭；原生EP64固定MTE Combine，TileXR EP16支持urma-v0')
    parser.add_argument('--dispatch-phase-dir', type=Path,
                        help='save rank-local raw URMA Dispatch phase records from a separate launch')
    parser.add_argument('--combine-sentinel', choices=('auto', '0', '1'), default='auto',
                        help='use barrier-free sentinel polling for LL Combine (auto: EP64 Flash LL BS<=4096 on for MTE and URMA; TileXR EP16 requires explicit 1)')
    parser.add_argument('--skip-correctness', action='store_true')
    parser.add_argument('--skip-prof', action='store_true')
    parser.add_argument('--samples-dir', type=Path, help='原生记录msprof逐launch耗时；TileXR记录逐rank功能校验与裁剪模式event样本')
    parser.add_argument('--measure-timer', action='store_true',
                        help='额外采集 10 轮预热、30 轮融合 task PMU 耗时，支持 timer 开关，默认关闭')
    parser.add_argument('--measure-combine', action='store_true',
                        help='记录融合 combine 的30轮原生timer包络；需 timer-dir 与 measure-timer，默认关闭')
    default_clock = int(Path(__file__).with_name('ep64-clock-align.default').read_text().strip())
    parser.add_argument('--clock-align', type=int, choices=[0, 1], default=default_clock,
                        help='算子前在当前 stream 调用 sleep-until-tick；默认值来自本测试快照')
    parser.add_argument('--align-mode', choices=ALIGN_MODES, default='at-first',
                        help='dispatch/combine 仅在对应 API 前，dispatch-combine 两处分别对齐，every 每步，at-first 每轮首步（默认）；clock-align=0 时不对齐')
    parser.add_argument('--op-mode', choices=OP_MODES, default='full',
                        help='默认full；TileXR Dispatch支持dispatch/combine/no-combine/no-dispatch/dispatch-combine；原生通信模式调用DeepEP，baseline为非融合八步')
    parser.add_argument('--clock-align-lead-us', type=int, default=200000,
                        help='时钟对齐预留时间，默认 200000 us')
    parser.add_argument('--timer-dir', type=Path,
                        help='warm up 10 timer-on forwards per case, then export the 11th to rank-local CSV and JSON')
    parser.add_argument('--timer-warmups', type=int, default=10,
                        help='timer-on warmups before the separate trace capture (default: 10)')
    parser.add_argument('--profile-timer', action='store_true',
                        help='enable device timer for every fused profiling sample; --timer-dir alone only exports a trace')
    parser.add_argument('--skip-baseline-timing', action='store_true', help='keep reference correctness but omit reference profiling')
    parser.add_argument('--skip-baseline', action='store_true', help='skip baseline profiling and correctness checks')
    parser.add_argument('--comm-backend', choices=('hccl', 'tilexr'), default='hccl',
                        help='通信域后端，默认 hccl；tilexr 执行完整融合算子')
    parser.add_argument('--tilexr-source', type=Path, help='TileXR PR268 源码目录，所有节点路径一致')
    parser.add_argument('--tilexr-install', type=Path, help='与当前 DeepGEMM 头文件匹配的 TileXR 安装目录')
    parser.add_argument('--tilexr-domain', type=int, default=40, help='TileXR 起始通信域，默认40，各配置递增')
    parser.add_argument('--tilexr-rounds', type=int, default=3, help='TileXR 复用校验轮数，默认3，至少3')
    args = parser.parse_args()
    if args.comm_backend == 'tilexr':
        from megamoe_tilexr import validate
        validate(args, parser)
    if args.urma_ports != 'auto' and (args.combine_policy != 'urma-v0' or args.op_mode not in FUSED_MODES):
        parser.error('--urma-ports 6/6+2 需要 full/no-dispatch 与 --combine-policy urma-v0')
    if args.combine_policy == 'urma-v0' and args.op_mode not in FUSED_MODES and args.comm_backend != 'tilexr':
        parser.error('--combine-policy urma-v0 仅用于 full/no-dispatch 融合路径')
    if args.measure_combine and (args.op_mode not in FUSED_MODES or not args.timer_dir or not args.measure_timer):
        parser.error('--measure-combine requires full/no-dispatch, --timer-dir and --measure-timer')
    if args.op_mode in FUSED_MODES and args.clock_align and args.align_mode not in ('at-first', 'every'):
        parser.error('融合 kernel 没有独立 dispatch/combine 边界；请使用 baseline 或通信 op-mode')
    if args.op_mode not in FUSED_MODES and (args.timer_dir or args.measure_timer) and not (args.comm_backend == 'tilexr' and args.dispatch_urma_write):
        parser.error('分步模式使用 stream event 计时，不支持融合 kernel 的 timer/measure-timer')
    if args.op_mode not in FUSED_MODES and (args.rms_norm or args.out_dtype != 'bfloat16'):
        parser.error('分步模式当前仅支持 BF16 输出，且不执行 RMSNorm')
    if args.measure_timer and args.timer_dir is None and args.samples_dir is None:
        parser.error('--measure-timer requires --timer-dir or --samples-dir')
    if args.profile_timer and args.skip_prof:
        parser.error('--profile-timer requires profiling (omit --skip-prof)')
    if args.timer_warmups < 0:
        parser.error('--timer-warmups must be non-negative')
    args.low_latency = None if args.low_latency == 'auto' else args.low_latency == '1'
    if args.op_mode == 'no-combine' and not (args.comm_backend == 'tilexr' and args.dispatch_urma_write):
        parser.error('no-combine需要TileXR Dispatch后端')
    if args.dispatch_urma_write:
        if args.low_latency is not True:
            parser.error('--dispatch-urma-write requires --low-latency 1')
        if args.profile_timer or (args.timer_dir is not None and args.comm_backend != 'tilexr'):
            parser.error('--dispatch-urma-write uses --dispatch-phase-dir in place of the native timer')
    elif args.dispatch_phase_dir is not None:
        parser.error('--dispatch-phase-dir requires --dispatch-urma-write')
    if args.combine_sentinel == '1' and (args.op_mode != 'full' or
            (args.comm_backend == 'tilexr') != args.dispatch_urma_write):
        parser.error('--combine-sentinel=1 requires the native full kernel or TileXR URMA Dispatch full kernel')
    if args.combine_sentinel == '1' and (args.low_latency is False or args.rms_norm):
        parser.error('--combine-sentinel=1 requires --low-latency=1 and --rms-norm=0')
    if args.rms_norm and args.rms_eps is None:
        parser.error('--rms-eps is required when --rms-norm=1')

    args.skip_correctness |= args.num_correctness_tests == 0 or (
        (args.skip_baseline or args.num_processes == 1) and not args.rms_norm and not args.dispatch_urma_write)
    hidden, intermediate_hidden = args.hidden, args.intermediate_hidden
    num_shapes = max(len(hidden), len(intermediate_hidden))
    assert len(hidden) in (1, num_shapes) and len(intermediate_hidden) in (1, num_shapes), \
        'H/I lists must have equal lengths, or one value for broadcasting'
    shapes = zip(hidden * num_shapes if len(hidden) == 1 else hidden,
                 intermediate_hidden * num_shapes if len(intermediate_hidden) == 1 else intermediate_hidden)
    args.configs = [(shape, experts, topk, tokens, shared, capacity, clamp)
                    for shared, shape, experts, topk, tokens, capacity, clamp in product(
                        args.num_shared_experts, shapes, args.num_experts, args.num_topk, args.num_tokens,
                        args.num_max_tokens_per_rank, args.activation_clamp)]

    if (args.comm_backend == 'tilexr' and
            int(os.environ.get('MASTER_PORT', '8361')) + args.tilexr_domain + len(args.configs) > 65536):
        parser.error('TileXR bootstrap 端口加通信域及配置索引后不能超过65535')

    print(f'Initializing {args.num_processes} ranks; {len(args.configs)} cases', flush=True)
    torch.multiprocessing.spawn(test, args=(args,), nprocs=args.num_processes)
