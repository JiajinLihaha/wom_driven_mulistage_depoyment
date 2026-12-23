"""新版融资检查点离线恢复；仅先求一个三季度微型轨迹。"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import network
from adp_trainer import ADPTrainer

ROOT = Path(__file__).resolve().parents[1]


class FinancingRecoveryTests(unittest.TestCase):
    def test_zero_interest_checkpoint_recovers_cash_and_principal_without_solver(self):
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(network, 'N_REGIONS', 1), patch.object(network, 'T_PERIODS', 2), \
                contextlib.redirect_stdout(io.StringIO()):
            run_dir = Path(temp)
            tsen = network.TSEN(np.zeros((1, 1)))
            data = SimpleNamespace(tau=np.zeros((1, 1)), M=np.zeros((1, 1, 2)))
            trainer = ADPTrainer(tsen, data, output_dir=temp, file_prefix='micro', credit_limit=50_000)
            trainer.n_stages = 3
            trainer.family_vfs = [None] * 3
            trainer._get_bass_un = Mock(return_value=np.zeros((1, 1, 2)))
            records = trainer._forward_pass({'time_limit': 5, 'mip_gap': 0}, False, 'micro')
            self.assertEqual(len(records), 3)
            trainer._remember_best_policy(records, 0, 'micro_complete')
            source_dir = run_dir / 'code_snapshot'
            source_dir.mkdir()
            hashes = {}
            for source in ROOT.glob('*.py'):
                target = source_dir / source.name
                shutil.copy2(source, target)
                hashes[source.name] = hashlib.sha256(target.read_bytes()).hexdigest()
            # recover路径若误调用求解器，明确失败；更新独立测试冻结副本的哈希。
            model_file = source_dir / 'model.py'
            with model_file.open('a', encoding='utf-8') as stream:
                stream.write('\nStageOptimizer.solve = lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("recovery must not solve"))\n')
            hashes['model.py'] = hashlib.sha256(model_file.read_bytes()).hexdigest()
            data_path = run_dir / 'micro_data.npz'
            np.savez(data_path, tau=data.tau, M=data.M)
            manifest = {'source_dir': str(source_dir), 'source_sha256': hashes,
                        'data_file': str(data_path),
                        'data_sha256': hashlib.sha256(data_path.read_bytes()).hexdigest(),
                        'scenario': {'credit_limit': 50_000, 'p_o': 10}, 'file_prefix': 'micro'}
            (run_dir / 'run_manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
            process = subprocess.run(
                [sys.executable, '-B', str(ROOT / 'scripts/run_baseline_budgeted.py'),
                 '--recover', '--run-dir', str(run_dir), '--recovery-reason', 'micro_recovery_check'],
                capture_output=True, text=True, encoding='utf-8', timeout=30, cwd=ROOT)
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
            recovered = json.loads((run_dir / 'recovery/micro_funding_summary.json').read_text('utf-8'))
            self.assertEqual(recovered['annual_interest_rate'], 0.)
            self.assertEqual(recovered['loan_period_interest_rate'], 0.)
            self.assertEqual(recovered['total_interest'], 0.)
            self.assertEqual(recovered['funding_timing_version'], 'lease_upfront_no_interest_v1')
            self.assertAlmostEqual(recovered['outstanding_principal'], trainer.last_funding_account.outstanding_principal)
            selected = json.loads((run_dir / 'recovery/run_stage_records.json').read_text('utf-8'))['final_selected']
            self.assertEqual(len(selected), 3)
            self.assertAlmostEqual(sum(row['objective'] for row in selected), sum(row.objective for row in records))
            self.assertAlmostEqual(selected[-1]['cumulative_credit_draw'], recovered['total_draw'])


if __name__ == '__main__':
    unittest.main()
