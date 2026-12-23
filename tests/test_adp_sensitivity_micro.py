"""Real tiny trajectories test new credit/price identities, never full training."""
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

try:
    from .test_wom_ablation_recovery import CORE, CREATE_CHECKPOINT, ROOT, RUNNER
except ImportError:  # unittest discover imports test modules without a package.
    from test_wom_ablation_recovery import CORE, CREATE_CHECKPOINT, ROOT, RUNNER


class SensitivityMicroTests(unittest.TestCase):
    def test_new_credit_and_rival_price_survive_solver_free_recovery(self):
        for credit, rival in ((5_000_000, 10), (50_000_000, 6), (50_000_000, 14)):
            with self.subTest(credit=credit, rival=rival), tempfile.TemporaryDirectory() as temp:
                run = Path(temp)
                code = run / 'c'
                code.mkdir()
                for name in CORE:
                    shutil.copy2(ROOT / name, code / name)
                with (code / 'config.py').open('a', encoding='utf-8') as stream:
                    stream.write('\n# Isolated micro model only.\n'
                                 'N_REGIONS=1\nT_PERIODS=2\nN_STAGES=3\n'
                                 'ROLLOUT_STAGE_MAX_FLEET=ROLLOUT_STAGE_MAX_FLEET[:2]\n'
                                 'ROLLOUT_STAGE_STEPS=ROLLOUT_STAGE_STEPS[:2]\n')
                with (code / 'model.py').open('a', encoding='utf-8') as stream:
                    stream.write("\nif os.environ.get('WOM_RECOVERY_TEST_FORBID_SOLVE') == '1':\n"
                                 "    def _forbid(*a, **k):\n"
                                 "        raise RuntimeError('recovery must not solve')\n"
                                 "    StageOptimizer.solve = _forbid\n"
                                 "    StageOptimizer.solve_lp_relaxation = _forbid\n")
                data = run / 'micro.npz'
                np.savez(data, tau=np.zeros((1, 1)), M=np.zeros((1, 1, 2)))
                profile = {'wom_feedback_enabled': True, 'model_variant': 'wom_feedback_on_v1'}
                manifest = {'batch_id': f'micro_{credit}_{rival}',
                            'source_dir': str(code), 'source_sha256': {
                                name: hashlib.sha256((code / name).read_bytes()).hexdigest() for name in CORE},
                            'data_file': str(data), 'data_sha256': hashlib.sha256(data.read_bytes()).hexdigest(),
                            'scenario': {'name': 'micro', 'credit_limit': credit, 'p_o': rival},
                            'model_profile': profile, **profile,
                            'financing': {'funding_timing_version': 'lease_upfront_no_interest_v1',
                                          'loan_annual_interest_rate': 0., 'loan_period_interest_rate': 0.,
                                          'loan_periods_per_year': 4, 'gamma': .99},
                            'configuration': {'N_REGIONS': 1, 'T_PERIODS': 2, 'N_STAGES': 3},
                            'file_prefix': 'micro', 'save_selected_capsules': True}
                (run / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
                env = os.environ.copy()
                for key in ('ADP_OUTPUT_DIR', 'ADP_FILE_PREFIX', 'IIS_OUTPUT_DIR'):
                    env.pop(key, None)
                env.update(ADP_WOM_FEEDBACK_ENABLED='1', ADP_CREDIT_LIMIT=str(credit), P_O=str(rival),
                           ADP_GUROBI_THREADS='1', PYTHONIOENCODING='utf-8', PYTHONUTF8='1',
                           WOM_RECOVERY_TEST_FORBID_SOLVE='0')
                self.assertEqual(CREATE_CHECKPOINT.count('credit_limit=50000'), 1)
                script = CREATE_CHECKPOINT.replace('credit_limit=50000',
                                                   "credit_limit=manifest['scenario']['credit_limit']")
                script += r'''
import copy
with (directory/'micro_best_policy.pkl').open('rb') as stream:
    saved_best=pickle.load(stream)
helpers['verify_model_checkpoint'](saved_best,manifest)
for changed in ('p_o','credit_limit'):
    another=copy.deepcopy(saved_best)
    another[changed]+=1
    try:
        helpers['verify_model_checkpoint'](another,manifest)
    except ValueError:
        pass
    else:
        raise AssertionError('cross-case checkpoint was accepted: '+changed)
'''
                result = subprocess.run([sys.executable, '-B', '-c', textwrap.dedent(script),
                                         str(run), str(RUNNER), ''], env=env, cwd=run,
                                        capture_output=True, text=True, encoding='utf-8', timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                frozen = json.loads((run / 'run_manifest.json').read_text('utf-8'))
                self.assertEqual(frozen['configuration']['P_O'], rival)
                self.assertEqual(frozen['configuration']['GAMMA'], .99)
                self.assertEqual(frozen['configuration']['LOAN_ANNUAL_INTEREST_RATE'], 0.)
                env['WOM_RECOVERY_TEST_FORBID_SOLVE'] = '1'
                result = subprocess.run([sys.executable, '-B', str(RUNNER), '--recover', '--run-dir',
                                         str(run), '--recovery-reason', 'micro_no_solver_recovery'],
                                        env=env, cwd=run, capture_output=True, text=True,
                                        encoding='utf-8', timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                index = json.loads((run / 'recovery/selected_capsules/index.json').read_text('utf-8'))
                self.assertEqual(index['experiment_identity']['scenario'], manifest['scenario'])
                self.assertEqual(index['model_profile'], profile)
                self.assertEqual(len(index['stages']), 3)
                expected = json.loads((run / 'expected.json').read_text('utf-8'))
                self.assertAlmostEqual(index['selected_total_profit'], expected['stage_profit_sum'])
                self.assertTrue(index['no_solver_called'])
                with np.load(run / 'expected_arrays.npz', allow_pickle=False) as original:
                    for stage, entry in enumerate(index['stages']):
                        with np.load(run / 'recovery' / entry['capsule_file'], allow_pickle=False) as saved:
                            for field in ('flows', 'prices', 'od'):
                                np.testing.assert_array_equal(saved[field], original[field][stage])


if __name__ == '__main__':
    unittest.main()
