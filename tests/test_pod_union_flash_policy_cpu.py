"""Exercise the EP64 batch sweep on CPU with the native launches stubbed."""

import ast
from contextlib import redirect_stdout
import importlib.util
from io import StringIO
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace
import unittest


TEST_DIR = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    'pod_union_policy', TEST_DIR.parent / 'deep_gemm/mega/pod_union_policy.py')
policy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(policy)


class FlashCombinePolicyTests(unittest.TestCase):
    def run_matrix(self, *, combine_policy='auto', combine_sentinel='auto', shape=(5120, 2304), op_mode='full'):
        source = (TEST_DIR / 'test_mega_moe.py').read_text(encoding='utf-8')
        main = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == 'test')
        roots, observed, prepared = [], [], []
        group = object()

        class Buffer:
            def __init__(self, group, experts, capacity, topk, hidden, intermediate,
                         num_shared_experts, base=None, *, union_sync=None, union_port_ids=None,
                         combine_sentinel=False):
                self.sync = base.sync if base else union_sync
                self._combine_sentinel = base._combine_sentinel if base else bool(combine_sentinel)
                self.capacity = capacity
                if base is None:
                    roots.append((self.sync, self._combine_sentinel, capacity))
                    self.port_ids = union_port_ids
                else:
                    assert base.capacity >= capacity

            def prepare_combine_urma(self, hosts, *, ports='auto'):
                prepared.append((self.sync, tuple(hosts)))
                if self.sync:
                    assert self.port_ids == hosts

            def destroy(self):
                pass

        class Case:
            def __init__(self, group, hidden, intermediate, experts, topk, capacity, shared, *, base, **kwargs):
                self.buffer = Buffer(group, experts, capacity, topk, hidden, intermediate, shared, base)
                self.combine_urma = False

            def create_inputs(self, tokens):
                self.tokens = tokens

            def run_fused(self, **kwargs):
                pass

            def destroy(self):
                self.buffer.destroy()

        native = SimpleNamespace(
            get_symm_buffer_size_for_mega_moe=lambda _ep, _experts, capacity, *args: (capacity, None),
            set_dry_run=lambda _: None)
        scope = dict(
            FUSED_MODES=('full', 'no-dispatch'),
            select_pod_union_flash_policy=policy.select_pod_union_flash_policy,
            init_dist=lambda *_: (0, 64, group),
            deep_gemm=SimpleNamespace(_C=native, SymmBuffer=Buffer),
            dist=SimpleNamespace(barrier=lambda _: None, destroy_process_group=lambda: None),
            torch=SimpleNamespace(npu=SimpleNamespace(empty_cache=lambda: None)),
            groupby=groupby, MegaMoECase=Case, dist_print=lambda *args, **kwargs: None,
            benchmark=lambda case, *args, **kwargs: observed.append(
                (case.tokens, case.buffer.sync, case.combine_urma, case.buffer._combine_sentinel)))
        exec(compile(ast.Module(body=[main], type_ignores=[]), 'test_mega_moe.py', 'exec'), scope)
        args = SimpleNamespace(
            num_processes=8, low_latency=True, combine_policy=combine_policy, combine_sentinel=combine_sentinel,
            urma_ports='auto', profile_timer=False, timer_dir=None, op_mode=op_mode,
            clock_align=False, skip_baseline=True, routing='uniform', rms_norm=False, rms_eps=None,
            out_dtype='bf16', skip_correctness=True, skip_prof=False, samples_dir=None,
            skip_baseline_timing=True, measure_timer=False,
            configs=[(shape, 384, 6, bs, 1, None, 10.0) for bs in (32, 64, 128, 256, 512, 1024, 2048, 4096)])
        scope['torch'].bf16 = object()
        with redirect_stdout(StringIO()):
            scope['test'](0, args)
        return roots, prepared, observed

    def test_no_dispatch_rejects_pod_union(self):
        with self.assertRaisesRegex(ValueError, 'POD Union/V5'):
            self.run_matrix(op_mode='no-dispatch')

    def test_matrix_allocates_and_prepares_each_workspace_once(self):
        roots, prepared, observed = self.run_matrix()
        self.assertEqual(roots, [(None, True, 4096), ('v5', True, 1024)])
        hosts = tuple(rank // 8 for rank in range(64))
        self.assertEqual(prepared, [(None, hosts), ('v5', hosts)])
        self.assertEqual(observed, [(32, None, False, True), (64, None, False, True), (128, None, False, True),
                                    (256, None, True, True), (512, 'v5', True, True), (1024, 'v5', True, True),
                                    (2048, None, False, True), (4096, None, False, True)])

    def test_sentinel_can_be_disabled_without_changing_backends(self):
        roots, prepared, observed = self.run_matrix(combine_sentinel='0')
        self.assertEqual(roots, [(None, False, 4096), ('v5', False, 1024)])
        hosts = tuple(rank // 8 for rank in range(64))
        self.assertEqual(prepared, [(None, hosts), ('v5', hosts)])
        self.assertEqual(observed, [(32, None, False, False), (64, None, False, False), (128, None, False, False),
                                    (256, None, True, False), (512, 'v5', True, False), (1024, 'v5', True, False),
                                    (2048, None, False, False), (4096, None, False, False)])

    def test_forced_mte_keeps_sentinel_enabled_by_default(self):
        roots, prepared, observed = self.run_matrix(combine_policy='mte')
        self.assertEqual(roots, [(None, True, 4096)])
        self.assertEqual(prepared, [])
        self.assertEqual(observed, [(bs, None, False, True) for bs in (32, 64, 128, 256, 512, 1024, 2048, 4096)])

    def test_non_flash_mte_keeps_existing_sentinel_default(self):
        roots, prepared, observed = self.run_matrix(shape=(7168, 3072))
        self.assertEqual(roots, [(None, True, 4096)])
        self.assertEqual(prepared, [])
        self.assertEqual(observed, [(bs, None, False, True) for bs in (32, 64, 128, 256, 512, 1024, 2048, 4096)])

    def test_default_is_limited_to_the_supported_shape(self):
        flash = dict(ep=64, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                     experts=384, topk=6, shared=1, low_latency=None)
        select = policy.select_pod_union_flash_policy
        self.assertEqual(select(1024, **flash).backend, 'v5')
        self.assertEqual(select(1024, **flash, force_mte=True).backend, 'mte')
        for bs in (1, 16, 32, 64, 127, 128, 129, 192, 256, 512, 768, 1024, 2048, 4096):
            with self.subTest(bs=bs):
                self.assertTrue(select(bs, **(flash | {'low_latency': True})).combine_sentinel)
        self.assertFalse(select(128, **(flash | {'low_latency': True, 'rms_norm': True})).combine_sentinel)
        self.assertTrue(select(128, **(flash | {'low_latency': True}), force_mte=True).combine_sentinel)
        for changes in ({'ep': 32}, {'local_ranks': 4}, {'hidden': 7168}, {'shared': 0}, {'low_latency': False}):
            with self.subTest(changes=changes):
                self.assertEqual(select(1024, **(flash | changes)).backend, 'mte')
                self.assertFalse(select(128, **(flash | changes)).combine_sentinel)
        for bs in (0, 4097):
            with self.subTest(bs=bs):
                self.assertEqual(select(bs, **flash).backend, 'mte')
                self.assertFalse(select(bs, **(flash | {'low_latency': True})).combine_sentinel)

    def test_explicit_urma_v0_does_not_enable_pod_union(self):
        for ep in (8, 16, 32, 64):
            for tokens in (0, 17, 32, 256, 512, 1024, 4096):
                selected = policy.select_pod_union_flash_policy(tokens, ep=ep, local_ranks=8,
                    hidden=5120, intermediate_hidden=2304, experts=384, topk=6, shared=1,
                    low_latency=True, force_urma_v0=True)
                self.assertTrue(selected.combine_urma)
                self.assertIsNone(selected.union_sync)

    def test_explicit_urma_v0_rejects_unsupported_calls(self):
        config = dict(ep=16, local_ranks=8, hidden=5120, intermediate_hidden=2304,
                      experts=384, topk=6, shared=1, low_latency=True, force_urma_v0=True)
        for changes, tokens in (({'ep': 4}, 32), ({'low_latency': False}, 32), ({}, 4097)):
            with self.subTest(changes=changes, tokens=tokens), self.assertRaises(ValueError):
                policy.select_pod_union_flash_policy(tokens, **(config | changes))


if __name__ == '__main__':
    unittest.main()
