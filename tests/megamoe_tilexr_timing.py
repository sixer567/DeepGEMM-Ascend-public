# Copyright (c) 2026, DeepGEMM Ascend contributors.
"""TileXR六模式的独立clock、原生GM timer、phase trace与正式event采样。"""
from contextlib import nullcontext


class TileXRTiming:
    def __init__(self, domain, args, rank, config, weights, shared_weights, tokens):
        self.domain, self.args, self.rank = domain, args, rank
        self.config, self.weights, self.shared_weights, self.tokens = config, weights, shared_weights, tokens
        self.alignments = []
        self.timer = None
        if args.timer_dir is not None:
            from deep_gemm.mega.timer import allocate_timer
            self.timer = allocate_timer('npu')

    def raw_full(self, output, stats, urma, *, timer=None, phase=None, before=None):
        import deep_gemm
        e, capacity, k, h, i, shared, clamp = self.config
        deep_gemm._C.fp8_fp4_mega_moe(output, *self.weights, *self.shared_weights, stats, self.domain.handle,
            self.domain.handle.buffer_ptrs, self.rank, capacity, e, k, h, i, shared,
            (1, 1, 32), 'swiglu', clamp, True, None, None, True, timer, urma, 0, before, False, phase, 'full',
            self.domain.combine_sentinel)

    def clock_context(self):
        clock = self.domain.clock
        return clock.launch(self.args.op_mode) if clock else nullcontext(({}, lambda: None))

    def full(self, output, stats, urma, *, timer=None, phase=None):
        with self.clock_context() as (alignment, before):
            self.raw_full(output, stats, urma, timer=timer, phase=phase, before=before)
        if alignment:
            self.alignments.append(alignment)

    def partial(self, *, timer=None, phase=None, warmup=False, combine=False):
        from megamoe_tilexr_modes import run_mode
        result = run_mode(self.domain, self.domain.group, self.args, self.config, self.weights,
                          self.shared_weights, self.tokens, phase_trace=phase, native_timer=timer,
                          clock=self.domain.clock, warmup=warmup, measure_combine=combine)
        if result['clock_alignment']:
            self.alignments.append(result['clock_alignment'])
        return result

    def collect(self, index, reference):
        import torch
        import torch.distributed as dist
        import deep_gemm
        from megamoe_tilexr_measure import sample_launch, WARMUPS, ITERATIONS, TIMING
        e, capacity, k, h, i, shared, clamp = self.config
        args, rank = self.args, self.rank
        case = f'case{index:03d}_bs{self.tokens}'
        result = dict(clock_align=bool(self.domain.clock), clock_alignment=self.alignments,
                      timer=None, phase_trace=None, measurement=None)
        phase = (torch.zeros(deep_gemm._C.get_dispatch_phase_trace_shape(4096), dtype=torch.int64, device='npu')
                 if args.dispatch_phase_dir is not None else None)

        def capture(native, trace):
            if native is not None:
                native.zero_()
            if args.op_mode != 'full':
                return self.partial(timer=native, phase=trace)
            output = torch.empty((self.tokens, h), dtype=torch.bfloat16, device='npu')
            stats = torch.zeros(e // self.domain.group.size(), dtype=torch.int32, device='npu')
            self.full(output, stats, self.domain.combine_urma, timer=native, phase=trace)
            torch.npu.synchronize()
            torch.testing.assert_close(output.cpu(), reference, rtol=0, atol=0)
            return None

        if self.timer is not None or phase is not None:
            if self.timer is not None:
                for _ in range(args.timer_warmups):
                    capture(self.timer, None)
            capture(self.timer, phase)
            if self.timer is not None:
                from deep_gemm.mega.timer import export_trace, TIMER_PROTOCOL_VERSION
                directory = args.timer_dir / case
                alignment = self.alignments[-1] if self.domain.clock else None
                events = export_trace(self.timer.cpu().numpy(), directory, rank=rank, clock_alignment=alignment)
                result['timer'] = dict(protocol=TIMER_PROTOCOL_VERSION, events=events,
                    warmups=args.timer_warmups, trace_launch=args.timer_warmups + 1,
                    directory=case, csv=f'rank{rank:04d}_timer.csv', json=f'rank{rank:04d}_timer.json')
            if phase is not None:
                from megamoe_tilexr_trace import export_trace
                result['phase_trace'] = export_trace(phase,
                    args.dispatch_phase_dir / case / f'rank{rank:04d}_dispatch_phase.npy', args.op_mode,
                    clock_alignment=self.alignments[-1] if self.domain.clock else None)

        if args.measure_timer:
            combine_samples = []
            if args.op_mode == 'full':
                def prepare():
                    if self.timer is not None:
                        self.timer.zero_()
                    output = torch.empty((self.tokens, h), dtype=torch.bfloat16, device='npu')
                    stats = torch.zeros(e // self.domain.group.size(), dtype=torch.int32, device='npu')
                    dist.barrier(self.domain.group)
                    cm = self.clock_context()
                    alignment, before = cm.__enter__()
                    return output, stats, cm, alignment, before

                def launch(context, ready):
                    self.raw_full(context[0], context[1], self.domain.combine_urma, timer=self.timer, before=ready)

                def after(context, _):
                    context[2].__exit__(None, None, None)
                    if context[3]:
                        self.alignments.append(context[3])
                    torch.testing.assert_close(context[0].cpu(), reference, rtol=0, atol=0)
                    if args.measure_combine:
                        from deep_gemm.mega.timer import collect_combine_sample
                        combine_samples.append(collect_combine_sample(self.timer, rank))

                measurement = sample_launch(launch, prepare=prepare, before_launch=lambda context: context[4](),
                                            after_launch=after, defer_ready=True)
                if args.measure_combine:
                    combine_samples = combine_samples[WARMUPS:]
            else:
                samples = []
                for iteration in range(WARMUPS + ITERATIONS):
                    row = self.partial(timer=self.timer, combine=args.measure_combine)
                    if iteration >= WARMUPS:
                        samples.append(dict(iteration=iteration - WARMUPS + 1, duration_us=row['duration_us']))
                        if args.measure_combine:
                            combine_samples.append(row['combine'])
                measurement = dict(timing=TIMING, warmups=WARMUPS, measured=ITERATIONS, samples=samples)
            measurement.update(timer=bool(self.timer is not None), clock_align=bool(self.domain.clock))
            result['measurement'] = measurement
            if args.measure_combine:
                result['combine_measurement'] = dict(timing='native_gm_timer_combine_envelope', warmups=WARMUPS,
                    measured=ITERATIONS, samples=[dict(iteration=i + 1, duration_us=row['combine_envelope_us'])
                                                 for i, row in enumerate(combine_samples)])
        return result
