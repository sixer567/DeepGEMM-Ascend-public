import contextlib
import hashlib
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import run_dispatch_pair_ep64 as runner


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/region_x_urma/run_once.py"


class RegionXPackage(unittest.TestCase):
    def test_sealed_prepare_does_not_launch_workers_and_rejects_changes(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            wheel = root / "deep_gemm-0.1.6-cp312-cp312-linux_aarch64.whl"
            with ZipFile(wheel, "w") as archive:
                for member in runner.SOURCE_PATHS:
                    archive.write(ROOT / "deep_gemm" / member, f"deep_gemm/{member}")
                archive.writestr("deep_gemm/_C.synthetic.so", "fixture for provenance, not a runtime")
            commit = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
            (root / "commit.txt").write_text(commit, encoding="utf-8")
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            (root / "wheel.sha256").write_text(f"{digest}  {wheel.name}\n", encoding="utf-8")
            bundle = root / "bundle"
            driver = runpy.run_path(str(LAUNCHER))
            with patch.dict(driver["seal"].__globals__, {"run": lambda *args: None}):
                driver["seal"](bundle, wheel)
            hosts = root / "hosts.txt"
            hosts.write_text("".join(f"192.0.2.{i}\n" for i in range(1, 9)), encoding="utf-8")
            cmd = [sys.executable, str(bundle / "run_once.py"), "--share", str(root),
                   "--hosts", str(hosts), "--port", "29930", "--prepare-only"]
            first = subprocess.run(cmd, text=True, capture_output=True, check=True)
            result = Path(first.stdout.splitlines()[0].removeprefix("RUN="))
            manifest = json.loads((result / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["wheel_sha"], digest)
            self.assertEqual(manifest["cases"], ["bs1024_balanced"])
            self.assertEqual((manifest["trace_lead_in"], manifest["trace_round"]), (4, 35))
            self.assertEqual(list((result / "control").iterdir()), [])
            self.assertFalse((result / "launcher-logs").exists())
            with (bundle / wheel.name).open("ab") as stream:
                stream.write(b"changed")
            failure = subprocess.run(cmd, text=True, capture_output=True)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("Sealed wheel differs", failure.stderr)
            self.assertEqual(len(list(result.parent.iterdir())), 1)
