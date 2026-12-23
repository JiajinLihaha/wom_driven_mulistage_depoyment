"""Fresh-mode real micro trajectories recover complete evidence without solving."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts/run_baseline_budgeted.py"
CORE = ("config.py", "adp_trainer.py", "demand.py", "model.py", "network.py",
        "value_function.py", "funding.py", "load_data.py")


CREATE_CHECKPOINT = r"""
import json, pickle, runpy, sys
from pathlib import Path
import numpy as np
directory, runner, tamper = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
manifest_path=directory/'run_manifest.json'
manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
sys.path.insert(0,manifest['source_dir'])
import config
from adp_trainer import ADPTrainer
from demand import DemandModel
from load_data import load_data
from network import TSEN
helpers=runpy.run_path(str(runner),run_name='recovery_test_helpers')
manifest['configuration']={name:value for name,value in vars(config).items()
    if name.isupper() and isinstance(value,(str,int,float,bool,list,tuple,type(None)))}
manifest_path.write_text(json.dumps(manifest),encoding='utf-8')
data=load_data(manifest['data_file'])
trainer=ADPTrainer(TSEN(data['tau']),DemandModel(data),output_dir=str(directory),
                   file_prefix='micro',credit_limit=50000)
trainer.experiment_identity=helpers['experiment_identity'](manifest)
records=trainer._forward_pass({'time_limit':5,'mip_gap':0},False,'micro_complete')
assert len(records)==3
trainer._remember_best_policy(records,0,'micro_complete')
arc_ids=np.asarray(sorted(records[0].flows),dtype=np.int64)
np.savez_compressed(directory/'expected_arrays.npz',arc_ids=arc_ids,
    flows=np.asarray([[r.flows[int(aid)] for aid in arc_ids] for r in records]),
    prices=np.asarray([r.prices for r in records]),od=np.asarray([r.od for r in records]))
expected={'stage_profit_sum':sum(r.objective for r in records),
          'model_profile':config.wom_model_profile(),
          'scalars':helpers['scalar_records'](records)}
(directory/'expected.json').write_text(json.dumps(expected),encoding='utf-8')
if tamper:
    path=directory/'micro_best_policy.pkl'
    with path.open('rb') as stream: best=pickle.load(stream)
    if tamper=='mode':
        best['wom_feedback_enabled']=not config.WOM_FEEDBACK_ENABLED
        best['model_variant']='wom_feedback_off_v1' if config.WOM_FEEDBACK_ENABLED else 'wom_feedback_on_v1'
    elif tamper=='source_identity':
        best['experiment_identity']['source_sha256']['model.py']='wrong_saved_source_hash'
    elif tamper=='finance':
        best['financing']['loan_annual_interest_rate']=.03
    else: raise AssertionError('unknown tamper mode')
    with path.open('wb') as stream: pickle.dump(best,stream,protocol=pickle.HIGHEST_PROTOCOL)
"""


class WOMAblationRecoveryTests(unittest.TestCase):
    def environment(self, enabled, forbid=False):
        env = os.environ.copy()
        env.update(ADP_WOM_FEEDBACK_ENABLED="1" if enabled else "0", P_O="10",
                   ADP_CREDIT_LIMIT="50000", PYTHONIOENCODING="utf-8", PYTHONUTF8="1",
                   WOM_RECOVERY_TEST_FORBID_SOLVE="1" if forbid else "0")
        for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR"):
            env.pop(key, None)
        return env

    def fixture(self, directory, enabled, tamper=""):
        directory = Path(directory)
        code = directory / "c"
        code.mkdir()
        for name in CORE:
            shutil.copy2(ROOT / name, code / name)
        with (code / "config.py").open("a", encoding="utf-8") as stream:
            stream.write("\n# Isolated real micro model, no research experiment.\n"
                         "N_REGIONS=1\nT_PERIODS=2\nN_STAGES=3\nE_GIVE=[50000]*3\n"
                         "ROLLOUT_STAGE_MAX_FLEET=ROLLOUT_STAGE_MAX_FLEET[:2]\n"
                         "ROLLOUT_STAGE_STEPS=ROLLOUT_STAGE_STEPS[:2]\n")
        with (code / "model.py").open("a", encoding="utf-8") as stream:
            stream.write("\nif os.environ.get('WOM_RECOVERY_TEST_FORBID_SOLVE') == '1':\n"
                         "    def _forbid_recovery_solve(*args, **kwargs):\n"
                         "        raise RuntimeError('recovery must not call any optimizer')\n"
                         "    StageOptimizer.solve = _forbid_recovery_solve\n"
                         "    StageOptimizer.solve_lp_relaxation = _forbid_recovery_solve\n")
        data = directory / "micro_data.npz"
        np.savez(data, tau=np.zeros((1, 1)), M=np.zeros((1, 1, 2)))
        profile = {"wom_feedback_enabled": enabled,
                   "model_variant": "wom_feedback_on_v1" if enabled else "wom_feedback_off_v1"}
        finance = {"funding_timing_version": "lease_upfront_no_interest_v1",
                   "loan_annual_interest_rate": 0., "loan_period_interest_rate": 0.,
                   "loan_periods_per_year": 4, "gamma": .99}
        manifest = {"batch_id": "fresh_micro_on" if enabled else "fresh_micro_off",
                    "source_dir": str(code), "source_sha256": {
                        name: hashlib.sha256((code / name).read_bytes()).hexdigest() for name in CORE},
                    "data_file": str(data), "data_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
                    "scenario": {"name": "micro", "credit_limit": 50000., "p_o": 10.},
                    "model_profile": profile, **profile, "financing": finance,
                    "configuration": {"N_REGIONS": 1, "T_PERIODS": 2, "N_STAGES": 3},
                    "file_prefix": "micro", "save_selected_capsules": True}
        (directory / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        result = subprocess.run([sys.executable, "-B", "-c", textwrap.dedent(CREATE_CHECKPOINT),
                                 str(directory), str(RUNNER), tamper],
                                env=self.environment(enabled), cwd=directory,
                                capture_output=True, text=True, encoding="utf-8", timeout=45)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return json.loads((directory / "expected.json").read_text(encoding="utf-8"))

    def recover(self, directory, enabled):
        return subprocess.run([sys.executable, "-B", str(RUNNER), "--recover", "--run-dir", str(directory),
                               "--recovery-reason", "micro_no_solver_recovery"],
                              env=self.environment(enabled, forbid=True), cwd=directory,
                              capture_output=True, text=True, encoding="utf-8", timeout=45)

    def test_on_and_off_real_micro_checkpoints_export_full_capsules_without_solving(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                expected = self.fixture(directory, enabled)
                result = self.recover(directory, enabled)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                recovered = directory / "recovery"
                payload = json.loads((recovered / "run_stage_records.json").read_text(encoding="utf-8"))
                selected = payload["final_selected"]
                self.assertEqual(selected, expected["scalars"])
                self.assertAlmostEqual(sum(r["objective"] for r in selected), expected["stage_profit_sum"])
                profile = json.loads((recovered / "micro_model_variant.json").read_text(encoding="utf-8"))
                self.assertEqual(profile, expected["model_profile"])
                index = json.loads((recovered / "selected_capsules/index.json").read_text(encoding="utf-8"))
                self.assertEqual(index["model_profile"], profile)
                self.assertEqual(len(index["stages"]), 3)
                self.assertTrue(index["no_solver_called"])
                with np.load(directory / "expected_arrays.npz", allow_pickle=False) as original:
                    for stage, entry in enumerate(index["stages"]):
                        capsule_path = recovered / entry["capsule_file"]
                        self.assertEqual(hashlib.sha256(capsule_path.read_bytes()).hexdigest(), entry["sha256"])
                        with np.load(capsule_path, allow_pickle=False) as saved:
                            self.assertEqual(saved["wom_feedback_enabled"].item(), enabled)
                            self.assertEqual(saved["model_variant"].item(), profile["model_variant"])
                            np.testing.assert_array_equal(saved["arc_ids"], original["arc_ids"])
                            for field in ("flows", "prices", "od"):
                                np.testing.assert_array_equal(saved[field], original[field][stage])
                            np.testing.assert_array_equal(saved["potential_demand"], np.zeros((1, 1, 2)))
                funding = json.loads((recovered / "micro_funding_summary.json").read_text(encoding="utf-8"))
                self.assertEqual(funding["total_interest"], 0.)
                self.assertEqual(funding["loan_period_interest_rate"], 0.)

    def test_wrong_mode_source_identity_and_finance_fail_before_recovery_directory(self):
        for enabled in (False, True):
            for tamper, message in (("mode", "WOM mode"), ("source_identity", "identity differs"),
                                    ("finance", "financing differs")):
                with self.subTest(enabled=enabled, tamper=tamper), tempfile.TemporaryDirectory() as temporary:
                    directory = Path(temporary)
                    self.fixture(directory, enabled, tamper)
                    result = self.recover(directory, enabled)
                    self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertIn(message, result.stdout + result.stderr)
                    self.assertFalse((directory / "recovery").exists())
                    self.assertNotIn("recovery must not call any optimizer", result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
