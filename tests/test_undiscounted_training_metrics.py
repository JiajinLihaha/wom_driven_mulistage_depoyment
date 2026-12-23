"""总利润直接累加，但完整Rollout的VF训练目标继续折扣；不启动场景实验。"""
import contextlib
import io
import pickle
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import adp_trainer as module
from adp_trainer import ADPTrainer, StageRecord


class UndiscountedTrainingMetricsTests(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.TemporaryDirectory()
        self.addCleanup(self.output.cleanup)
        data = SimpleNamespace(tau=np.ones((1, 1)), M=np.ones((1, 1, 1)))
        self.trainer = ADPTrainer(SimpleNamespace(tau=data.tau), data,
                                  output_dir=self.output.name, credit_limit=1000)
        self.trainer.n_stages = 12

    def test_best_policy_prefers_larger_twelve_stage_sum_despite_later_profit(self):
        early = [StageRecord(stage, objective=200. if stage == 0 else 0.)
                 for stage in range(12)]
        later = [StageRecord(stage, objective=201. if stage == 11 else 0.)
                 for stage in range(12)]
        self.assertLess(module.GAMMA ** 11 * 201., 200.)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(self.trainer._remember_best_policy(early, 1, "train"))
            self.assertTrue(self.trainer._remember_best_policy(later, 2, "train"))
        with (Path(self.output.name) / "best_policy.pkl").open("rb") as stream:
            saved = pickle.load(stream)
        self.assertEqual(saved["iteration"], 2)
        self.assertEqual(saved["total_profit"], 201.)
        self.assertNotIn("discounted_profit", saved)
        with patch.object(module, "GAMMA", .5):
            self.assertEqual(self.trainer._compute_total_profit(later), 201.)

    def test_rollout_keeps_discounted_continuation_and_wom_residual(self):
        records = [StageRecord(stage, objective=10. * (stage + 1),
                               budget=1000., remaining_credit_before=1000.)
                   for stage in range(12)]
        self.trainer._new_demand_model_at_stage = Mock(return_value=SimpleNamespace(
            UN=np.ones((1, 1, 1)), wom=0., wom_o=0.,
        ))
        self.trainer._get_bass_un = Mock(return_value=np.ones((1, 1, 1)))
        outcomes = [dict(current_profit=record.objective,
                         objective=record.objective + (3. if record.stage == 0 else 0.),
                         wom_post=0., wom_o_post=0., fleet_size=1)
                    for record in records]
        with patch.object(module, "GAMMA", .5), \
                patch.object(module, "StageOptimizer") as optimizer:
            optimizer.return_value.solve.side_effect = outcomes
            sample = self.trainer._rollout_stage_sample(0, 1, records, False)
        expected_continuation = sum(.5 ** (stage - 1) * 10. * (stage + 1)
                                    for stage in range(1, 12))
        self.assertAlmostEqual(sample["continuation_value"], expected_continuation)
        self.assertAlmostEqual(sample["vf_continuation_value"], expected_continuation - 6.)
        self.assertAlmostEqual(sample["full_rollout_value"], 10. + .5 * expected_continuation)
        self.assertEqual(self.trainer._compute_total_profit(records), 780.)


if __name__ == "__main__":
    unittest.main()
