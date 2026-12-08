# Copyright (c) 2026, DeepGEMM Ascend contributors.
# 无 NPU 的来源校验与入口拒绝测试，防止静默运行错误后端或旧 kernel。
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from megamoe_tilexr import check_install, verify_dispatch_modes, dispatch_combine_policy, dispatch_sentinel_policy


class TileXRContract(unittest.TestCase):
    def test_parallel_controllers_do_not_share_a_remote_stage_name(self):
        import os
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        spec = importlib.util.spec_from_file_location('tilexr_runner_cpu', runner)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = [str(runner), '--comm-backend', 'tilexr', '--dispatch-urma-write',
                    '--hosts', 'node0', 'node1', '--num-tokens', '32',
                    '--tilexr-source', str(root), '--tilexr-install', str(root)]
            previous = Path.cwd()
            names = []
            try:
                with patch.object(sys, 'argv', argv), patch.object(module.time, 'strftime', return_value='01011234'), \
                        patch.object(module.signal, 'signal'), patch.object(module, 'prepare_code', return_value=root), \
                        patch.object(module, 'launch'), patch.object(module, 'verify'), \
                        patch.dict(os.environ, {'MEGAMOE_EP64_RESTRICTED_SSH': '0'}):
                    for name in ('controller0', 'controller1'):
                        cwd = root / name
                        cwd.mkdir()
                        os.chdir(cwd)
                        module.main()
                        names.append(next(cwd.glob('megamoe*')).name)
            finally:
                os.chdir(previous)
            self.assertNotEqual(names[0], names[1])

    def test_auto_uses_the_original_shape_policy_and_never_forces_urma_v0(self):
        args = SimpleNamespace(num_processes=8, low_latency=True, combine_policy='auto')
        for tokens in (32, 64, 128, 256, 512, 1024):
            config = ((5120, 2304), 384, 6, tokens, 1, None, 10)
            self.assertFalse(dispatch_combine_policy(args, config, 16))
        config = ((5120, 2304), 384, 6, 256, 1, None, 10)
        self.assertTrue(dispatch_combine_policy(args, config, 64))
        with self.assertRaisesRegex(ValueError, 'POD Union/V5'):
            dispatch_combine_policy(args, ((5120, 2304), 384, 6, 512, 1, None, 10), 64)
        args.combine_policy = 'urma-v0'
        self.assertTrue(dispatch_combine_policy(args, config, 16))
    def test_sentinel_is_an_independent_ep16_opt_in(self):
        args = SimpleNamespace(num_processes=8, low_latency=True, combine_policy='mte', combine_sentinel='auto')
        config = ((5120, 2304), 384, 6, 64, 1, None, 10)
        self.assertFalse(dispatch_sentinel_policy(args))
        for policy, expected_urma in (('mte', False), ('urma-v0', True)):
            args.combine_policy = policy
            args.combine_sentinel = '1'
            self.assertTrue(dispatch_sentinel_policy(args))
            self.assertEqual(dispatch_combine_policy(args, config, 16), expected_urma)
            args.combine_sentinel = '0'
            self.assertFalse(dispatch_sentinel_policy(args))

    def test_full_worker_forwards_the_sentinel_mode(self):
        from megamoe_tilexr_timing import TileXRTiming
        from unittest.mock import Mock
        native = SimpleNamespace(fp8_fp4_mega_moe=Mock())
        domain = SimpleNamespace(handle=SimpleNamespace(buffer_ptrs=[0] * 16), combine_sentinel=True)
        args = SimpleNamespace(timer_dir=None)
        timing = TileXRTiming(domain, args, 0, (384, 64, 6, 5120, 2304, 1, 10),
                              ((), ()), ((), ()), 64)
        with patch.dict(sys.modules, {'deep_gemm': SimpleNamespace(_C=native)}):
            for urma in (False, True):
                timing.raw_full(object(), object(), urma)
                self.assertEqual(native.fp8_fp4_mega_moe.call_args.args[-2:], ('full', True))
                self.assertEqual(native.fp8_fp4_mega_moe.call_args.args[-7], urma)

    def test_phase_trace_rejects_events_from_an_excluded_stage(self):
        import numpy as np
        from megamoe_tilexr_trace import export_trace
        class Trace:
            def __init__(self, array): self.array = array
            def cpu(self): return self
            def numpy(self): return self.array
        array = np.zeros((2, 6, 8), dtype=np.int64)
        array[:, 0, :6] = (1, 0, 100, 200, 1, 0x44474D4D54524333)
        array[:, 1, :3] = (110, 120, 13)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = export_trace(Trace(array), root / 'combine.npy', 'combine')
            self.assertTrue(record['complete'])
            self.assertEqual(record['stage_exclusion'], 'PASS')
            array[0, 1, 2] = 5
            with self.assertRaisesRegex(AssertionError, '被裁剪阶段'):
                export_trace(Trace(array), root / 'invalid.npy', 'combine')

    def test_mode_results_cannot_claim_a_different_stage_or_skip_a_rank(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(hosts=['node0', 'node1'], num_processes=1, num_tokens=[32],
                                   tilexr_rounds=3, op_mode='dispatch', combine_policy='mte', low_latency=True)
            for rank in range(2):
                folder = root / f'node{rank:02d}'
                folder.mkdir()
                record = dict(rank=rank, world_size=2, tokens_per_rank=32, op_mode='dispatch',
                              rounds=3, cleanup_completed=True, correctness='PASS', combine='mte', samples=[
                                  dict(op_mode='dispatch', executed_stages=['dispatch'], correctness='PASS', duration_us=1)
                                  for _ in range(3)])
                (folder / f'rank{rank:04d}_tilexr_dispatch.json').write_text(json.dumps([record]))
            verify_dispatch_modes(args, root)
            args.combine_sentinel = '1'
            with self.assertRaisesRegex(RuntimeError, '结果来源不一致'):
                verify_dispatch_modes(args, root)
            args.combine_sentinel = '0'
            target = root / 'node01/rank0001_tilexr_dispatch.json'
            records = json.loads(target.read_text())
            records[0]['samples'][0]['executed_stages'] = ['dispatch', 'gmm']
            target.write_text(json.dumps(records))
            with self.assertRaisesRegex(RuntimeError, '阶段校验失败'):
                verify_dispatch_modes(args, root)
            target.unlink()
            with self.assertRaises(FileNotFoundError):
                verify_dispatch_modes(args, root)

    def test_source_config_and_binary_must_all_match(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            include = root / 'source/deep_gemm/include'
            include.mkdir(parents=True)
            header = include / 'kernel.hpp'
            header.write_bytes(b'candidate')
            digest = hashlib.sha256(b'kernel.hpp\0candidate').hexdigest()
            kernels = root / 'install/lib64/tilexr/kernels'
            kernels.mkdir(parents=True)
            binary = kernels / 'kernel.o'
            binary.write_bytes(b'elf')
            config = {'num_ranks': 16}
            manifest = {'upstream': {'include_sha256': digest}, 'variants': [
                {'config': config, 'file_name': binary.name,
                 'sha256': hashlib.sha256(binary.read_bytes()).hexdigest()}]}
            (kernels / 'mega_moe_manifest.json').write_text(json.dumps(manifest))
            check_install(root / 'source', root / 'install', [config])
            with self.assertRaisesRegex(RuntimeError, '未安装'):
                check_install(root / 'source', root / 'install', [{'num_ranks': 8}])
            binary.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'ELF'):
                check_install(root / 'source', root / 'install', [config])
            header.write_bytes(b'changed')
            with self.assertRaisesRegex(RuntimeError, 'include'):
                check_install(root / 'source', root / 'install', [config])

    def test_requested_phase_trace_cannot_be_missing_or_dropped(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            node = root / 'node00'
            node.mkdir()
            args = SimpleNamespace(hosts=['node0'], num_processes=1, num_tokens=[32], tilexr_rounds=1,
                                   op_mode='dispatch', combine_policy='mte', low_latency=True, dispatch_phase_trace=True)
            trace = dict(op_mode='dispatch', stage_exclusion='PASS', complete=True, dropped=0,
                         lanes=96, records=1, file='rank0000_dispatch_phase.npy')
            record = dict(rank=0, world_size=1, tokens_per_rank=32, op_mode='dispatch', rounds=1,
                          cleanup_completed=True, correctness='PASS', combine='mte', phase_trace=trace, samples=[
                              dict(op_mode='dispatch', executed_stages=['dispatch'], correctness='PASS', duration_us=1)])
            path = node / 'rank0000_tilexr_dispatch.json'
            path.write_text(json.dumps([record]))
            with self.assertRaisesRegex(RuntimeError, 'phase trace'):
                verify_dispatch_modes(args, root)
            destination = node / 'phase-trace/case000_bs32' / trace['file']
            destination.parent.mkdir(parents=True)
            destination.write_bytes(b'raw-trace')
            destination.with_suffix('.json').write_text(json.dumps(trace))
            verify_dispatch_modes(args, root)
            trace.update(dropped=1, complete=False)
            path.write_text(json.dumps([record]))
            destination.with_suffix('.json').write_text(json.dumps(trace))
            with self.assertRaisesRegex(RuntimeError, 'phase trace'):
                verify_dispatch_modes(args, root)

    def test_incompatible_options_fail_before_packaging_or_launch(self):
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        for extra in (['--timer', '1'], ['--clock-align', '1'], ['--op-mode', 'no-dispatch'],
                      ['--combine-policy', 'urma-v0'], ['--tilexr-domain', '0']):
            with self.subTest(extra=extra):
                result = subprocess.run([sys.executable, str(runner), '--comm-backend', 'tilexr', *extra],
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('TileXR', result.stderr)

    def test_six_dispatch_modes_accept_independent_timing_flags_before_resource_checks(self):
        runner = Path(__file__).resolve().parents[1] / 'scripts/run_megamoe_ep64.py'
        for mode in ('full', 'dispatch', 'combine', 'no-combine', 'no-dispatch', 'dispatch-combine'):
            with self.subTest(mode=mode):
                result = subprocess.run([sys.executable, str(runner), '--comm-backend', 'tilexr',
                    '--dispatch-urma-write', '--op-mode', mode, '--timer', '1', '--clock-align', '1',
                    '--measure-timer', '--dispatch-phase-trace', '--num-tokens', '32',
                    '--tilexr-source', str(runner.parent.resolve()), '--tilexr-install', str(runner.parent.resolve()),
                    '--hosts', 'same-node', 'same-node'], text=True, capture_output=True)
                self.assertEqual(result.returncode, 2)
                self.assertIn('check host list', result.stderr)


if __name__ == '__main__':
    unittest.main()
