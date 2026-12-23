"""Exercise the active single-curve engine in isolation from older project modules."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
VERIFY = ROOT / "standard_experiment" / "vfa_shared_20261203" / "validation" / "verify_micro.py"


class FirstQuarterDemandValueTests(unittest.TestCase):
    def test_q1_pairs_with_rollout_and_affects_the_stage_objective(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("ADP_", "AEV_"))}
        env.update(AEV_VFA_VARIANT="single_demand", ADP_WOM_FEEDBACK_ENABLED="1", P_O="10",
                   ADP_GUROBI_THREADS="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory(prefix="q1_mu_") as tmp:
            child = subprocess.run([sys.executable, "-B", str(VERIFY), "--child", "single_demand",
                                    "--scratch", tmp], cwd=tmp, env=env, capture_output=True,
                                   text=True, encoding="utf-8", timeout=100)
            self.assertEqual(child.returncode, 0, child.stdout[-2000:] + child.stderr)
            report = json.loads((Path(tmp) / "out.json").read_text(encoding="utf-8"))
            self.assertEqual(report["forward_coefficients"][0], 0.)
            self.assertGreater(report["q1_first_local_coefficient"], 0.)
            self.assertGreater(report["q1_paired_B_coefficient"], 0.)
            self.assertEqual(report["forward_coefficients_after_B"][0], report["q1_paired_B_coefficient"])
            self.assertEqual(report["forward_coefficients_after_B"][-1], 0.)
            self.assertTrue(any(abs(r) > 1e-7 for r in report["local_q1_rewards"]))


if __name__ == "__main__":
    unittest.main()
