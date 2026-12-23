"""Exercise the regional runner and its rejection of old inputs without running a solver."""
import importlib.util
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


ENTRY = Path(__file__).resolve().parents[1] / "run.py"
SPEC = importlib.util.spec_from_file_location("regional_runner", ENTRY)
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class TestRegionalFreeze(unittest.TestCase):
    def test_q1_version_rejects_old_single_demand_record(self):
        with patch.dict(os.environ, runner.group_env("single_demand")):
            cfg = runpy.run_path(str(ENTRY.parent / "engine" / "config.py"))
        current = cfg["vfa_model_profile"]()
        self.assertEqual(current["vfa_version"], runner.VERSION)
        cfg["validate_vfa_model_profile"](current)
        for old_version in ("shared_rollout_v2_20261203", "shared_rollout_v3_q1_demand_20261204",
                            "shared_rollout_v4_q1_gap_20261204"):
            with self.subTest(old_version=old_version), self.assertRaisesRegex(ValueError, "training version"):
                cfg["validate_vfa_model_profile"](dict(current, vfa_version=old_version))

    def test_prepare_verify_and_reject_old_inputs(self):
        archived = runner.ROOT / "ParaTestResult" / "vfs261203"
        with tempfile.TemporaryDirectory(dir=runner.BATCH.parent) as directory:
            batch = Path(directory) / runner.BATCH_ID
            with patch.object(runner, "BATCH", batch):
                runner.prepare(True)
                new = runner.verify()
                self.assertEqual([(s["group"], s["vfa_variant"]) for s in new["scenarios"]],
                                 [(5, "single_demand"), (2, "single_no_linear")])
                self.assertEqual(new["greedy_reference"],
                                 dict(group=1, source_group=5, phase_label="greedy_init", iteration=0))
                self.assertEqual({p.name for p in batch.glob("g[0-9]*")}, {"g5", "g2"})
                manifest_file = batch / "batch_manifest.json"
                for extra in (dict(scenarios=[*new["scenarios"], dict(group=6, vfa_variant="indexed_full")]),
                              dict(run_manifest_sha256={**new["run_manifest_sha256"], "g3": "extra"})):
                    runner.record(manifest_file, {**new, **extra})
                    with self.assertRaisesRegex(ValueError, "Unexpected batch scenario roster"):
                        runner.verify()
                runner.record(manifest_file, new)
                old = runner.read(archived / "batch_manifest.json")
                self.assertEqual(
                    {k for k in new["source_sha256"] if new["source_sha256"][k] != old["source_sha256"][k]},
                    {"adp_trainer.py", "model.py", "config.py"})
                self.assertEqual(set(new["source_sha256"]), set(old["source_sha256"]))
                self.assertEqual(new["data_sha256"], old["data_sha256"])
                for group in runner.GROUPS:
                    rel = f"g{group}/run_manifest.json"
                    expected = runner.read(archived / rel)
                    actual = runner.read(batch / rel)
                    self.assertEqual(actual["daily_fleet_balance_version"], runner.DAILY_FLEET_BALANCE_VERSION)
                    self.assertNotEqual(actual["vfa_version"], expected["vfa_version"])
                    self.assertEqual(actual["configuration"], {
                        **expected["configuration"], "LAMBDA_1": 3, "LAMBDA_2": 17,
                        "ADP_CONVERGENCE_TOL": 0.005,
                        "GUROBI_TIME_LIMIT": None, "MIP_GAP": 0.005,
                        "ROLLOUT_TIME_LIMIT": None, "ROLLOUT_MIP_GAP": 0.01,
                        "VFA_VERSION": runner.VERSION,
                    })
                    for key in ("financing", "model_profile", "vfa_variant"):
                        self.assertEqual(actual[key], expected[key])
                with self.assertRaisesRegex(ValueError, "Wrong batch"):
                    runner._verify_files(archived)

                # Duplicate an old engine under the new batch name and update its
                # checksums. Even internally consistent hashes must not admit it.
                model = batch / "c/model.py"
                model.write_bytes((archived / "c/model.py").read_bytes())
                old_hash = runner.sha(model)
                new["source_sha256"]["model.py"] = old_hash
                new["frozen_sha256"]["c/model.py"] = old_hash
                new["overlays"]["model.py"]["variant_sha256"] = old_hash
                for group in runner.GROUPS:
                    folder = f"g{group}"
                    run_file = batch / folder / "run_manifest.json"
                    item = runner.read(run_file)
                    item["source_sha256"]["model.py"] = old_hash
                    runner.record(run_file, item)
                    new["run_manifest_sha256"][folder] = runner.sha(run_file)
                runner.record(batch / "batch_manifest.json", new)
                with self.assertRaisesRegex(ValueError, "lacks the required regional daily fleet balance"):
                    runner.verify()


if __name__ == "__main__":
    unittest.main()
