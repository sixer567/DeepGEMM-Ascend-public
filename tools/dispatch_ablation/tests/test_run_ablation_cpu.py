#!/usr/bin/env python3
"""纯 CPU 单元测试：验证 run_ablation.py 矩阵生成与日志解析报告汇总。"""
import importlib.util
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

MODULE_PATH = Path(__file__).resolve().parents[1] / "run_ablation.py"
spec = importlib.util.spec_from_file_location("run_ablation", MODULE_PATH)
run_ablation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_ablation)


def test_matrix_and_report():
    specs = run_ablation.build_case_specs(
        bs_list=[8, 256, 512, 1024],
        directions=["read", "write"],
        ratios=[100, 50, 0],
        include_align4096=True,
        head_mte_list=[1, 2],
        pauses=[0, 10],
        head_mte_sync=1,
    )
    # 4 bs * (3 ratio + 1 align4096 + 2 head_mte) * 2 dir * 2 pause = 96
    assert len(specs) == 96, f"unexpected count: {len(specs)}"

    sample_log = "\n".join([
        "ABLATION_CASE_BEGIN bs=256,mode=align4096,dir=read,pause=10",
        'ABLATION_LEDGER {"urma_six_bytes":24000000,"urma_two_bytes":8000000,"urma_fullmesh_bytes":4000000,"mte_inter_bytes":9250000,"mte_intra_bytes":1150000,"total_bytes":46400000,"read_slots":4,"total_blocks":6}',
        "ABLATION_SAMPLE [70.0, 72.0, 75.0]",
        "ABLATION_SAMPLE [68.0, 71.0, 73.0]",
        "ABLATION_CASE_END bs=256,mode=align4096,dir=read,pause=10 PASS",
    ])
    records = run_ablation.parse_rank0_log(sample_log, world=64)
    assert len(records) == 1
    r = records[0]
    assert r["status"] == "INCOMPLETE"
    assert r["mean_us"] == 74.0
    assert r["total_blocks"] == 6
    assert r["eff_bw_gbs"] > 0 and r["act_bw_gbs"] > r["eff_bw_gbs"]

    with tempfile.TemporaryDirectory() as td:
        csv_path, md_path = run_ablation.write_reports(records, Path(td))
        assert csv_path.is_file() and md_path.is_file()
        assert "align4096" in md_path.read_text(encoding="utf-8")

    full_log = sample_log.split("ABLATION_SAMPLE", 1)[0]
    for sample in range(1, 11):
        full_log += 'ABLATION_SAMPLE [70.0, 72.0, 75.0]\n'
        if sample % 5 == 0:
            full_log += f'ABLATION_VERIFY {{"sample":{sample},"scope":"full"}}\n'
    full_log += "ABLATION_CASE_END bs=256,mode=align4096,dir=read,pause=10 PASS\n"
    assert run_ablation.parse_rank0_log(full_log, world=3)[0]["status"] == "PASS"
    assert run_ablation.parse_rank0_log(full_log, world=3)[0]["full_verifications"] == 2
    assert run_ablation.parse_rank0_log(full_log.replace('"sample":5', '"sample":4'), world=3)[0]["status"] == "INCOMPLETE"


def test_one_process_per_rank_for_all_cases():
    with tempfile.TemporaryDirectory() as td:
        argv = ["run_ablation.py", "--build", td, "--output", td,
                "--node-rank", "1", "--local-size", "2", "--master-addr", "localhost",
                "--bs", "8", "--directions", "read", "--ratios", "100", "0",
                "--head-mte", "1", "--pauses", "0"]
        process = MagicMock()
        process.wait.return_value = 0
        with patch.object(run_ablation.sys, "argv", argv), patch.object(run_ablation.subprocess, "Popen", return_value=process) as popen:
            assert run_ablation.main() == 0
        assert popen.call_count == 2
        for call in popen.call_args_list:
            assert call.args[0].count("--case") == 4


if __name__ == "__main__":
    test_matrix_and_report()
    test_one_process_per_rank_for_all_cases()
    print("ALL PYTHON ABLATION TESTS PASSED")
