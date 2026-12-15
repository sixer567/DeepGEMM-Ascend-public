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

    def event(self, lane, family, start, end, count=1, tile=0, rows=1, n=0, phase=0, pairs=0, urma=False):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end
        if family in timer.WORK_FAMILIES:
            tag = timer.WORK_TAG_BASE + (lane // 3) * timer.WORK_TAGS_PER_CORE + timer.WORK_FAMILIES.index(family) * timer.MAX_DYNAMIC_ITER
            self.data[tag] = tile | n << 24 | rows << 40 | phase << 50 | pairs << 52 | int(urma) << 56
        if family in timer.TAG_FAMILIES:
            tag = timer.N_TIMING_COUNT_END + lane * timer.TAGS_PER_CORE + timer.TAG_FAMILIES.index(family) * timer.MAX_TAGGED_ITER
            self.data[tag] = (tile + 1) * 2 + rows - 1

    def send(self, core, family, start, end, expert=0, chunk=0, peer=0, rows=0, count=1):
        kind = timer.SEND_NAMES.index(family)
        self.data[timer.SEND_COUNTS_BASE + core * len(timer.SEND_NAMES) + kind] = count
        offset = timer.SEND_TIMING_BASE + core * timer.SEND_COUNTERS_PER_CORE + kind * timer.MAX_DYNAMIC_ITER * 2
        self.data[offset], self.data[offset + 1] = start, end
        tag = timer.SEND_TAG_BASE + core * timer.SEND_TAGS_PER_CORE + kind * timer.MAX_DYNAMIC_ITER
        self.data[tag] = expert | chunk << 16 | peer << 32 | rows << 48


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
        self.assertEqual(trace['metadata']['timer_protocol'], timer.TIMER_PROTOCOL_VERSION)
        self.assertEqual(trace['metadata']['clock_alignment'], alignment)
        first = next(e for e in trace['traceEvents'] if e['ph'] in ('X', 'i'))
        self.assertEqual((first['ts'], first['args']['duration_us']), (.2, 5.))

    def test_runner_accepts_trace_with_clock_alignment(self):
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
        raw.event(0, 'AIC_GMM1_WAIT', 1100, 1200)
        raw.event(3, 'AIC_GMM2_WAIT', 1200, 1500)
        raw.data[4], raw.data[5] = 1050, 1100  # Fixed AIC_METADATA_WAIT.
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_DISPATCH_BLOCK', 3250, 3900, tile=7, rows=8, pairs=2)
        raw.event(2, 'AIV_SWIGLU_TILE', 3300, 3700, tile=6, n=13, rows=256)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 1700, 2000, tile=0, n=1, rows=17)
        raw.event(2, 'AIV1_SCHED_POLL', 2150, 3050)
        raw.event(5, 'AIV_COMBINE_BLOCK', 3550, 5100, tile=4, phase=2, rows=3, urma=True)
        with TemporaryDirectory() as directory:
            count = timer.export_trace(raw, directory, 12)
            stem = Path(directory) / 'rank0012_timer'
            result = json.loads(stem.with_suffix('.json').read_text())
            with stem.with_suffix('.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
        self.assertEqual(count, len(rows))
        self.assertEqual(result['metadata']['raw_event_count'], count)
        self.assertEqual(result['metadata']['kernel_span_us'], 5)
        tracks = [e for e in result['traceEvents'] if e['name'] == 'thread_name']
        self.assertEqual([e['tid'] for e in tracks], list(range(192)))
        self.assertEqual([e['args']['name'] for e in tracks[:5]],
                         ['group_00_AIC_0', 'group_00_AIV_0', 'group_00_AIV_1_Dispatch_Recv',
                          'group_00_AIV_1_SwiGLU', 'group_00_AIV_1_Combine'])
        order = [e['args']['sort_index'] for e in result['traceEvents'] if e['name'] == 'thread_sort_index']
        self.assertEqual(order, list(range(192)))
        events = [e for e in result['traceEvents'] if e['ph'] in ('X', 'i')]
        self.assertEqual(result['metadata']['visible_event_count'], len(events))
        self.assertFalse(any('_WAIT' in e['name'] for e in events if e['tid'] % 6 == 0))
        self.assertEqual({r['family'] for r in rows if r['lane'] == 'AIC' and r['family'].endswith('_WAIT')},
                         {'AIC_METADATA_WAIT', 'AIC_GMM1_WAIT', 'AIC_GMM2_WAIT'})
        by_name = {e['name']: e for e in events}
        self.assertNotIn('AIV1_SCHED_POLL_0', by_name)
        dispatch = by_name['AIV_DISPATCH_BLOCK_0']
        self.assertEqual((dispatch['tid'], dispatch['ts'], dispatch['dur']), (2, 2.25, 0.65))
        self.assertEqual((dispatch['args']['m_block'], dispatch['args']['dispatch_pairs']), (7, 2))
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['args']['n_block'], 13)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['tid'], 3)
        combine = by_name['AIV_COMBINE_BLOCK_0']
        self.assertEqual((combine['tid'], combine['args']['pass_id'], combine['args']['completion']), (10, 2, 'CQ+MTE3'))

    def test_dispatch_batch_timing(self):
        raw = Raw()
        raw.send(0, 'AIV_DISPATCH_PACK', 1100, 1200, expert=0xffff, peer=1)
        raw.send(0, 'AIV_DISPATCH_WRITE_ISSUE', 1300, 1400, expert=0xffff, chunk=3, peer=1, rows=54)
        events = [event for event in timer._decode(raw, 0)[1] if event[3] in timer.SEND_NAMES]
        self.assertEqual(events[0][-1]['wqes'], 0)
        self.assertEqual(events[1][-1], dict(transport='urma', chunks=3, prefix=True, wqes=54))

    def test_send_phases_export_packet_identity_on_a_separate_track(self):
        raw = Raw()
        raw.send(1, 'AIV_DISPATCH_SEND_INIT', 1000, 1200)
        raw.send(1, 'AIV_DISPATCH_SOURCE_WAIT', 1200, 1800, expert=192, chunk=2, peer=8, rows=16)
        raw.send(1, 'AIV_DISPATCH_PEER_WAIT', 1800, 1900, expert=192, chunk=2, peer=8, rows=16)
        raw.send(1, 'AIV_DISPATCH_PACK', 1900, 3000, expert=192, chunk=2, peer=8, rows=16)
        raw.send(1, 'AIV_DISPATCH_WRITE_ISSUE', 3000, 3200, expert=192, chunk=2, peer=8, rows=16)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
            with (Path(directory) / 'rank0000_timer.csv').open(newline='') as stream:
                csv_rows = list(csv.DictReader(stream))
        events = [e for e in trace['traceEvents'] if e['name'].startswith('AIV_DISPATCH_')]
        self.assertEqual(len(events), 5)
        self.assertTrue(all(e['tid'] == 11 for e in events))
        ready = next(e for e in events if e['name'] == 'AIV_DISPATCH_SOURCE_WAIT_0')
        self.assertEqual(ready['args'], dict(expert=192, chunk=2, peer=8, rows=16, transport='urma'))
        self.assertAlmostEqual(ready['ts'] + ready['dur'], .8)
        packed = next(row for row in csv_rows if row['family'] == 'AIV_DISPATCH_PACK')
        self.assertEqual([packed[key] for key in ('expert', 'chunk', 'peer', 'rows')], ['192', '2', '8', '16'])
        raw.send(1, 'AIV_DISPATCH_PACK', 1900, 0, expert=192, rows=16)
        with self.assertRaisesRegex(ValueError, 'invalid .* range'):
            timer.decode(raw)
        raw.send(1, 'AIV_DISPATCH_PACK', 1900, 3000, count=timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)

    def test_v8_capture_keeps_its_original_layout(self):
        class V8(Raw):
            def __len__(self):
                return timer.V8_BUFFER_SIZE
        raw = V8()
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 8
        raw.event(5, 'AIV_COMBINE_BLOCK', 2000, 2500, tile=3, rows=16)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], 8)
        tracks = [e for e in trace['traceEvents'] if e['name'] == 'thread_name']
        self.assertEqual(len(tracks), 160)
        event = next(e for e in trace['traceEvents'] if e['name'] == 'AIV_COMBINE_BLOCK_0')
        self.assertEqual(event['tid'], 9)

    def test_legacy_dispatch_keeps_issue_semantics(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V4_BUFFER_SIZE
        raw = Legacy()
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 4
        raw.data[timer.N_TIMING_COUNTER + 2 * timer.DYNAMIC_ITER_PER_CORE + 1] = 1
        offset = 2 * timer.COUNTERS_PER_CORE + 2 * (len(timer.FIXED_NAMES) + timer.MAX_DYNAMIC_ITER)
        raw.data[offset], raw.data[offset + 1] = 1200, 1600
        raw.data[timer.N_TIMING_COUNT_END + 9 * timer.MAX_TAGGED_ITER] = 17
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            result = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(result['metadata']['timer_protocol'], 4)
        issue = next(e for e in result['traceEvents'] if e['name'] == 'AIV_DISPATCH_ISSUE_0')
        self.assertEqual((issue['tid'], issue['cat'], issue['args']['dispatch_rows']), (2, 'issue', 2))

    def test_mte_publish_is_distinct_and_v9_send_tags_still_decode(self):
        raw = Raw()
        raw.send(0, 'AIV_DISPATCH_WRITE_ISSUE', 1200, 1500, expert=192, peer=0x8008, rows=16, count=2)
        kind = timer.SEND_NAMES.index('AIV_DISPATCH_WRITE_ISSUE')
        offset = timer.SEND_TIMING_BASE + kind * timer.MAX_DYNAMIC_ITER * 2 + 2
        raw.data[offset], raw.data[offset + 1] = 1600, 1800
        raw.data[timer.SEND_TAG_BASE + kind * timer.MAX_DYNAMIC_ITER + 1] = 193 | (8 << 32) | (16 << 48)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        event = next(e for e in trace['traceEvents'] if e['name'] == 'AIV_DISPATCH_MTE_BARRIER_0')
        self.assertEqual(event['args']['transport'], 'mte')
        self.assertEqual(event['args']['peer'], 8)
        ordinary = next(e for e in trace['traceEvents'] if e['name'] == 'AIV_DISPATCH_WRITE_ISSUE_1')
        self.assertEqual(ordinary['args']['transport'], 'urma')
        raw.send(0, 'AIV_DISPATCH_PACK', 1200, 1400, expert=192, peer=0x8008, rows=16)
        self.assertTrue(any(e[3] == 'AIV_DISPATCH_MTE_TOKEN_SEND' for e in timer.decode(raw)))
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 10
        self.assertTrue(any(e[3] == 'AIV_DISPATCH_MTE_PUBLISH' for e in timer.decode(raw)))
        self.assertTrue(any(e[3] == 'AIV_DISPATCH_PACK' for e in timer.decode(raw)))

        raw = Raw()
        for lane in range(timer.N_CORE_COUNT):
            raw.data[lane * timer.COUNTERS_PER_CORE + timer.VERSION_OFFSET] = 9
        raw.send(0, 'AIV_DISPATCH_WRITE_ISSUE', 1200, 1500, expert=192, peer=8, rows=16)
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            trace = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(trace['metadata']['timer_protocol'], 9)
        event = next(e for e in trace['traceEvents'] if e['name'] == 'AIV_DISPATCH_WRITE_ISSUE_0')
        self.assertEqual(event['args']['transport'], 'urma')

    def test_wrong_protocol_or_truncated_capture_is_rejected(self):
        raw = Raw()
        raw.data[timer.VERSION_OFFSET] = 2
        with self.assertRaisesRegex(ValueError, 'timer version'):
            timer.decode(raw)
        raw.data[timer.VERSION_OFFSET] = timer.TIMER_PROTOCOL_VERSION
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 1800, timer.MAX_DYNAMIC_ITER + 1)
        with self.assertRaisesRegex(ValueError, 'truncated'):
            timer.decode(raw)
        with self.assertRaisesRegex(ValueError, 'int64 values'):
            timer.decode([])

    def test_wrong_lane_and_unpaired_events_are_rejected(self):
        raw = Raw()
        raw.event(0, 'AIV_DISPATCH_BLOCK', 1600, 1800)
        with self.assertRaisesRegex(ValueError, 'unexpected event'):
            timer.decode(raw)
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1600, 0)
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
