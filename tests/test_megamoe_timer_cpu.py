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

    def event(self, lane, family, start, end, count=1, tile=0, rows=1, n=0, phase=0, pairs=0, urma=False, shared=False):
        event_type = timer.DYNAMIC_NAMES.index(family)
        count_idx = timer.N_TIMING_COUNTER + lane * timer.DYNAMIC_ITER_PER_CORE + event_type
        self.data[count_idx] = count
        offset = lane * timer.COUNTERS_PER_CORE + (len(timer.FIXED_NAMES) + event_type * timer.MAX_DYNAMIC_ITER) * 2
        self.data[offset], self.data[offset + 1] = start, end
        if family in timer.WORK_FAMILIES:
            tag = timer.WORK_TAG_BASE + (lane // 3) * timer.WORK_TAGS_PER_CORE + timer.WORK_FAMILIES.index(family) * timer.MAX_DYNAMIC_ITER
            self.data[tag] = tile | n << 24 | rows << 40 | phase << 50 | pairs << 52 | int(urma) << 56
        if family in timer.OBS_FAMILIES:
            group = (lane // 3) * len(timer.OBS_FAMILIES) + timer.OBS_FAMILIES.index(family)
            self.data[timer.OBS_TAG_BASE + group * timer.MAX_DYNAMIC_ITER] = ((tile + 1) << 1) | shared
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
        raw.event(0, 'AIC_GMM1_WAIT', 3800, 4100, tile=7)
        raw.event(3, 'AIC_GMM1_WAIT', 3900, 4200, tile=7)
        raw.event(3, 'AIC_GMM2_WAIT', 3300, 4000, tile=6)
        raw.event(6, 'AIC_GMM2_WAIT', 2000, 2100, tile=0, shared=True)
        raw.data[4], raw.data[5] = 1050, 1100  # Fixed AIC_METADATA_WAIT.
        raw.event(1, 'AIV_GMM1_PROLOGUE_ISSUE', 2000, 3200)
        raw.event(2, 'AIV_SHARED_GMM2_WAIT', 4500, 5000)
        raw.event(2, 'AIV_DISPATCH_SYNC', 3800, 3870, tile=7)
        raw.event(2, 'AIV_DISPATCH_BLOCK', 3250, 3900, tile=7, rows=8, pairs=2)
        raw.event(2, 'AIV_SWIGLU_TILE', 3300, 3700, tile=6, n=13, rows=256)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 1700, 2000, tile=0, n=1, rows=17)
        raw.event(2, 'AIV1_SCHED_POLL', 2150, 3050)
        raw.event(5, 'AIV_COMBINE_BLOCK', 3550, 5100, tile=4, phase=2, rows=3)
        raw.event(5, 'AIV_COMBINE_MTE_DRAIN', 5100, 5200)
        raw.event(5, 'AIV_COMBINE_URMA_SEND', 3100, 3450)
        raw.event(5, 'AIV_COMBINE_CQE_WAIT', 5000, 5400)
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
                         ['group_00_AIC_0', 'group_00_AIV_0', 'group_00_AIV_1_Dispatch',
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
        self.assertEqual((dispatch['tid'], dispatch['ts'], dispatch['dur']), (2, 2.25, 0.62))
        self.assertEqual((dispatch['args']['m_block'], dispatch['args']['dispatch_pairs']), (7, 2))
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['args']['n_block'], 13)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['tid'], 3)
        combine = by_name['AIV_COMBINE_BLOCK_0']
        self.assertEqual((combine['tid'], combine['args']['pass_id'], combine['args']['completion']), (10, 2, 'AIV1_mte_row_stores_submitted'))

        self.assertEqual(combine['dur'], 1.55)
        self.assertEqual(dispatch['args']['producer_end_cycle'], 3900)
        self.assertEqual(by_name['AIV_SWIGLU_TILE_0']['dur'], 0.4)
        self.assertEqual(by_name['AIV_SHARED_SWIGLU_TILE_0']['dur'], 0.3)
        self.assertEqual(by_name['AIV_COMBINE_URMA_SEND_0']['dur'], 0.35)
        self.assertEqual(by_name['AIV_COMBINE_CQE_WAIT_0']['tid'], 11)

    def test_mte_uses_only_the_senders_own_covering_window(self):
        raw = Raw()
        for lane, end, local_progress in ((2, 4520, False), (5, 4200, False), (8, 4400, True)):
            raw.event(lane, 'AIV_COMBINE_MTE_PREFIX', 4000, end, tile=8, shared=local_progress)
            raw.event(lane, 'AIV_COMBINE_BLOCK', 3100, 3400, tile=4)
        raw.event(11, 'AIV_COMBINE_MTE_PREFIX', 2000, 2500, tile=4)
        raw.event(11, 'AIV_COMBINE_BLOCK', 3100, 3400, tile=4)
        blocks = [e for e in timer._decode(raw, 0)[1] if e[3] == 'AIV_COMBINE_BLOCK']
        self.assertEqual([e[6] for e in blocks], [4520, 4200, 4400, 3400])
        self.assertEqual(blocks[2][9]['completion'], 'AIV1_combine_sent_submitted')
        self.assertEqual(blocks[3][9]['completion'], 'AIV1_mte_row_stores_submitted')

    def test_tail_row_issue_slots_are_lane_specific(self):
        raw = Raw()
        for lane in (0, 2):
            raw.event(lane, 'AIC_SHARED_GMM1_ISSUE', 1200, 1310)
            raw.event(lane, 'AIC_SHARED_GMM2_ISSUE', 1380, 1700)
        events = [(e[2], e[3], e[5], e[6]) for e in timer.decode(raw) if e[4] == 0]
        self.assertEqual(events, [
            ('AIC', 'AIC_SHARED_GMM1_ISSUE', 1200, 1310),
            ('AIC', 'AIC_SHARED_GMM2_ISSUE', 1380, 1700),
            ('AIV1', 'AIV_COMBINE_MTE2_ISSUE', 1200, 1310),
            ('AIV1', 'AIV_COMBINE_MTE3_ISSUE', 1380, 1700),
        ])

    def test_swiglu_ends_on_its_own_lane_without_a_gmm2_observation(self):
        raw = Raw()
        raw.event(2, 'AIV_SWIGLU_TILE', 1500, 1800, tile=0, n=0)
        raw.event(5, 'AIV_SWIGLU_TILE', 1520, 1920, tile=0, n=1)
        raw.event(2, 'AIV_SHARED_SWIGLU_TILE', 2000, 2290, tile=0)
        events = [e for e in timer._decode(raw, 0)[1] if 'SWIGLU_TILE' in e[3]]
        self.assertEqual(sorted(e[6] for e in events), [1800, 1920, 2290])
        for event in events:
            self.assertEqual(event[6], event[9]['producer_end_cycle'])
            self.assertEqual(event[9]['completion'], 'AIV1_linear1_ready_submitted')

    def test_mixed_dispatch_passes_share_the_cores_publication_beyond_early_tags(self):
        args = dict(m_block=300)
        events = [(0, 0, 'AIV1', 'AIV_DISPATCH_BLOCK', 0, 1000, 1100, 300, 1, dict(args, pass_id=0)),
                  (0, 0, 'AIV1', 'AIV_DISPATCH_BLOCK', 1, 2100, 2310, 300, 1, dict(args, pass_id=1)),
                  (0, 0, 'AIV1', 'AIV_DISPATCH_SYNC', 300, 2260, 2300, None, None, {}),
                  (0, 1, 'AIV1', 'AIV_DISPATCH_SYNC', 300, 2560, 2600, None, None, {})]
        timer._resolve_publications(events)
        self.assertEqual([e[6] for e in events[:2]], [2300, 2300])

    def test_dispatch_requires_its_own_publication(self):
        raw = Raw()
        raw.event(2, 'AIV_DISPATCH_BLOCK', 1500, 1800, tile=0)
        raw.event(5, 'AIV_DISPATCH_SYNC', 1600, 1700, tile=0)
        raw.event(0, 'AIC_GMM1_WAIT', 1800, 2000, tile=0)
        with self.assertRaisesRegex(ValueError, 'AIV1_dispatched_submitted'):
            timer.decode(raw)

    def test_legacy_dispatch_keeps_issue_semantics(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V4_BUFFER_SIZE
        raw = Legacy()
        raw.data.clear()
        for lane in range(timer.N_CORE_COUNT):
            base = lane * timer.V8_COUNTERS_PER_CORE
            raw.data[base], raw.data[base + 1] = 1000, 6000
            raw.data[base + timer.V8_COUNTERS_PER_CORE - 1] = 4
        raw.data[timer.V8_COUNTERS_PER_CORE * timer.N_CORE_COUNT + 2 * timer.DYNAMIC_ITER_PER_CORE + 1] = 1
        offset = 2 * timer.V8_COUNTERS_PER_CORE + 2 * (len(timer.FIXED_NAMES) + timer.MAX_DYNAMIC_ITER)
        raw.data[offset], raw.data[offset + 1] = 1200, 1600
        raw.data[timer.OLD_COUNT_END + 9 * timer.MAX_TAGGED_ITER] = 17
        with TemporaryDirectory() as directory:
            timer.export_trace(raw, directory)
            result = json.loads((Path(directory) / 'rank0000_timer.json').read_text())
        self.assertEqual(result['metadata']['timer_protocol'], 4)
        issue = next(e for e in result['traceEvents'] if e['name'] == 'AIV_DISPATCH_ISSUE_0')
        self.assertEqual((issue['tid'], issue['cat'], issue['args']['dispatch_rows']), (2, 'issue', 2))

    def test_v8_combine_preserves_cq_completion(self):
        class Legacy(Raw):
            def __len__(self):
                return timer.V8_BUFFER_SIZE

        raw = Legacy()
        raw.data.clear()
        stride = timer.V8_COUNTERS_PER_CORE
        for lane in range(timer.N_CORE_COUNT):
            base = lane * stride
            raw.data[base], raw.data[base + 1], raw.data[base + stride - 1] = 1000, 6000, 8
        family = timer.DYNAMIC_NAMES_V8.index('AIV_COMBINE_BLOCK')
        raw.data[timer.N_CORE_COUNT * stride + 2 * timer.DYNAMIC_ITER_PER_CORE + family] = 1
        slot = 2 * stride + 2 * (len(timer.FIXED_NAMES) + family * timer.MAX_DYNAMIC_ITER)
        raw.data[slot], raw.data[slot + 1] = 1100, 1600
        tag = timer.OLD_COUNT_END + timer.N_CORE_COUNT * timer.TAGS_PER_CORE + 3 * timer.MAX_DYNAMIC_ITER
        raw.data[tag] = (1 << 56) | (2 << 40) | 5
        version, events = timer._decode(raw, 0)
        self.assertEqual(version, 8)
        self.assertEqual(next(e for e in events if e[3] == 'AIV_COMBINE_BLOCK')[9]['completion'], 'CQ+MTE3')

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
