import ast
from collections import Counter
import csv
import importlib.util
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory


TIMER_MODULE = Path(__file__).resolve().parents[1] / 'deep_gemm' / 'mega' / 'timer.py'
spec = importlib.util.spec_from_file_location('megamoe_timer', TIMER_MODULE)
timer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(timer)


class Raw:
    """Sparse stand-in for the full device tensor."""

    def __init__(self):
        self.data = {}
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.COUNTERS_PER_CORE
            self.data.update({
                base: 1000,
                base + 1: 6000,
                base + timer.VERSION_OFFSET: timer.TIMER_PROTOCOL_VERSION,
            })

    def __len__(self):
        return timer.TOTAL_BUFFER_SIZE

    def __getitem__(self, index):
        return self.data.get(index, 0)

    def event(self, lane, family, start, end, count=1, tile=0, rows=1):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end
        if family in timer.TAG_FAMILIES:
            tag = timer.N_TIMING_COUNT_END + lane * timer.TAGS_PER_CORE + timer.TAG_FAMILIES.index(family) * timer.MAX_TAGGED_ITER
            self.data[tag] = (tile + 1) * 2 + rows - 1


class TimerTests(unittest.TestCase):
    def test_timer_off_measurement_requires_correct_mode_and_common_clock(self):
        import shutil
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_timer_off', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=0, measure_timer=True, clock_align=1, low_latency=1, routing='balanced')
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            case.mkdir(parents=True)
            for rank in range(2):
                with (case / f'rank{rank:04d}_msprof.csv').open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['iteration', 'duration_us'])
                    writer.writerows((i, 10. + i + rank) for i in range(1, 31))
                clocks = dict(timer=0, clock_align=True,
                              samples=[dict(reference_cycle=1000+i) for i in range(30)])
                (case / f'rank{rank:04d}_clock_samples.json').write_text(json.dumps(clocks))
            def verify():
                archived = output / 'msprof_json'
                if archived.exists():
                    shutil.rmtree(archived)
                for rank in range(2):
                    exported = case / f'rank{rank:04d}_msprof'
                    exported.mkdir(exist_ok=True)
                    (exported / 'msprof_fixture.json').write_text('{"traceEvents": []}')
                runner.verify(args, output)

            verify()
            measured = json.loads((output / 'kernel_distributions.json').read_text())[0]
            self.assertEqual(measured['timer'], 0)
            self.assertEqual(measured['rank_range_us']['p50'], 1.)
            path = case / 'rank0001_clock_samples.json'
            clocks['timer'] = 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'configuration mismatch'):
                verify()
            clocks['timer'] = 0
            clocks['samples'][0]['reference_cycle'] += 1
            path.write_text(json.dumps(clocks))
            with self.assertRaisesRegex(RuntimeError, 'clock reference mismatch'):
                verify()

    def test_rank_range_uses_matching_iterations(self):
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_runner', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        result = runner.summarize_rank_samples([[10., 100.], [20., 102.], [13., 99.]])
        self.assertEqual([r['range_us'] for r in result['iterations']], [10., 3.])
        self.assertEqual(result['rank_range_us']['p50'], 6.5)
        self.assertEqual(result['slowest_rank_us']['p50'], 61.)
        self.assertEqual([r['slowest_rank'] for r in result['iterations']], [1, 1])

    def test_fused_clock_callback_follows_timer_reset_without_double_alignment(self):
        from contextlib import contextmanager
        from types import MethodType, SimpleNamespace
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'MegaMoECase')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run_fused')
        events = []
        backends = []
        class Clock:
            @contextmanager
            def launch(self, _operation):
                events.append('context')
                yield {}, lambda: events.append('sleep')
                events.append('validated')
        def native(*_args, **kwargs):
            backends.append(kwargs['combine_urma'])
            if kwargs['before_launch'] is not None:
                kwargs['before_launch']()
            events.append('kernel')
        scope = dict(deep_gemm=SimpleNamespace(fp8_fp4_mega_moe=native))
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'run_fused', 'exec'), scope)
        case = SimpleNamespace(clock_align=Clock(), y=object(), rms_weight=None, rms_eps=None,
                               transformed_l1_weights=None, transformed_l2_weights=None,
                               transformed_shared_l1_weights=None, transformed_shared_l2_weights=None,
                               buffer=None, activation_clamp=10, combine_urma=False)
        case.run_fused = MethodType(scope['run_fused'], case)
        buffer = SimpleNamespace(zero_=lambda: events.append('zero'))
        self.assertIs(case.run_fused(timer=buffer, combine_urma=True), case.y)
        self.assertEqual(events, ['context', 'zero', 'sleep', 'kernel', 'validated'])
        events.clear()
        case.run_fused(before_launch=lambda: events.append('supplied'))
        self.assertEqual(events, ['supplied', 'kernel'])
        events.clear()
        case.clock_align = None
        case.run_fused()
        self.assertEqual(events, ['kernel'])
        self.assertEqual(backends, [True, False, False])

    def test_clock_offset_uses_minimum_valid_rtt(self):
        source = TIMER_MODULE.with_name('clock_align.py').read_text(encoding='utf-8')
        function = next(n for n in ast.parse(source).body
                        if isinstance(n, ast.FunctionDef) and n.name == 'estimate_offset')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'estimate_offset', 'exec'), scope)
        self.assertEqual(scope['estimate_offset']([(100, 220, 230, 120), (200, 306, 308, 210)]), (102, 4))
        self.assertEqual(scope['estimate_offset']([(200, 100, 104, 210)]), (-103, 3))
        self.assertIsNone(scope['estimate_offset']([(100, 200, 210, 120), (0, 0, 0, 0)]))

    def test_native_trace_supports_shared_clock_reference(self):
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(Raw(), directory, clock_alignment=alignment), 96)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], 4)
        self.assertEqual(trace['metadata']['clock_alignment'], alignment)
        first = next(e for e in trace['traceEvents'] if e['ph'] in ('X', 'i'))
        self.assertEqual((first['ts'], first['args']['duration_us']), (.2, 5.))

    def test_runner_accepts_v4_trace_with_clock_alignment(self):
        from types import SimpleNamespace
        runner_path = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        runner_spec = importlib.util.spec_from_file_location('ep64_v4', runner_path)
        runner = importlib.util.module_from_spec(runner_spec)
        runner_spec.loader.exec_module(runner)
        args = SimpleNamespace(hosts=['node0'], num_processes=2, num_tokens=[32],
                               timer=1, measure_timer=False, clock_align=1, low_latency=1, routing='balanced')
        alignment = dict(reference_cycle=900, offset_cycles=100, release_skew_cycles=1)
        with TemporaryDirectory() as directory:
            output = Path(directory)
            case = output / 'node00/case001_bs32_shared1'
            for rank in range(2):
                timer.export_trace(Raw(), case, rank=rank, clock_alignment=alignment)
            runner.verify(args, output)
            summary = json.loads((output / 'timer_summary.json').read_text())
            self.assertEqual([row['kernel_us'] for row in summary], [5., 5.])
            self.assertTrue(all(row['clock_alignment'] == alignment for row in summary))

    def test_flash_ep64_simulation_routes_balance_across_ep8(self):
        # Load just the pure routing function; the benchmark module imports torch_npu.
        source = Path(__file__).with_name('test_mega_moe.py').read_text(encoding='utf-8')
        function = next(node for node in ast.parse(source).body
                        if isinstance(node, ast.FunctionDef) and node.name == 'balanced_route_ids')
        scope = {}
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'balanced_route_ids', 'exec'), scope)
        generate = scope['balanced_route_ids']
        for bs in (32, 64, 94, 128, 256, 512, 1024, 4096):
            with self.subTest(bs=bs):
                counts = Counter()
                for rank in range(8):
                    rows = generate(bs, 6, 48, 8, rank)
                    self.assertEqual(len(rows), bs)
                    self.assertTrue(all(len(set(row)) == len(row) == 6 for row in rows))
                    counts.update(expert for row in rows for expert in row)
                self.assertEqual(counts, Counter({expert: bs for expert in range(48)}))

    def test_export_preserves_lanes_ranges_and_event_kinds(self):
        raw = Raw()
        raw.event(0, 'AIC_SHARED_GMM1_ISSUE', 1500, 2000)
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_DISPATCH_ISSUE', 3250, 3400, tile=7, rows=2)
        raw.event(2, 'AIV1_SCHED_POLL', 2150, 3050)
        with TemporaryDirectory() as directory:
            self.assertEqual(timer.export_trace(raw, directory, 12), 101)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            self.assertEqual(result['metadata']['timer_protocol'], timer.TIMER_PROTOCOL_VERSION)
            tracks = [event for event in result['traceEvents'] if event['name'] == 'thread_name']
            self.assertEqual([event['tid'] for event in tracks], list(range(timer.N_CORE_COUNT)))
            self.assertEqual([event['args']['name'] for event in tracks[:3]],
                             ['group_00_AIC_0', 'group_00_AIV_0', 'group_00_AIV_1'])
            track_order = [event for event in result['traceEvents'] if event['name'] == 'thread_sort_index']
            self.assertEqual([event['args']['sort_index'] for event in track_order], list(range(timer.N_CORE_COUNT)))
            self.assertEqual(result['metadata']['kernel_span_us'], 5)
            by_name = {event['name']: event for event in result['traceEvents'] if event['ph'] in ('X', 'i')}
            wait = by_name['AIV_SHARED_GMM2_WAIT_0']
            self.assertEqual((wait['cat'], wait['tid'], wait['ts'], wait['dur']), ('native_wait', 2, 3.5, .5))
            self.assertEqual(by_name['AIC_SHARED_GMM1_ISSUE_0']['cat'], 'issue')
            self.assertEqual(by_name['AIV_DISPATCH_ISSUE_0']['args'], {'routed_tile': 7, 'dispatch_rows': 2})
            poll = by_name['AIV1_SCHED_POLL_0']
            self.assertEqual((poll['ph'], poll['s'], poll['cat'], poll['tid'], poll['ts'], poll['args']['duration_us']),
                             ('i', 't', 'poll_envelope', 2, 1.15, 0.9))
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            self.assertIn(('AIV0', '2000', '3200'),
                          {(r['lane'], r['start_cycle'], r['end_cycle']) for r in rows})

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_ISSUE', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_ISSUE', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_ISSUE', 1600, 0)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)

    def test_dispatch_capture_rejects_missing_tile_tag(self):
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_WAIT', 1600, 1800)
        raw.data[timer.N_TIMING_COUNT_END + 2 * timer.TAGS_PER_CORE] = 0
        with self.assertRaisesRegex(ValueError, 'invalid .* tile tag'):
            timer.decode(raw)


if __name__ == '__main__':
    unittest.main()
