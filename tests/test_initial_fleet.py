"""首季度最小部署约束：微型真实求解及Rollout候选边界验证。"""
import contextlib
import io
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import adp_trainer
import model
import network
from adp_trainer import ADPTrainer, StageRecord
from value_function import FamilyPWLValueFunction, PiecewiseLinearVF


class InitialFleetTests(unittest.TestCase):
    def setUp(self):
        self.patches = [
            patch.object(network, "N_REGIONS", 1),
            patch.object(network, "T_PERIODS", 2),
            patch.object(model, "MIN_INITIAL_FLEET", 1),
        ]
        for item in self.patches:
            item.start()
            self.addCleanup(item.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            self.tsen = network.TSEN(np.zeros((1, 1)))
        self.od = np.zeros((1, 1, 2))
        self.rent = model.DAYS_PER_STAGE * model.C_LEASE_BASE

    def optimizer(self, stage):
        return model.StageOptimizer(self.tsen, stage, self.rent, time_limit=5)

    def test_first_stage_operates_even_without_demand(self):
        for fixed in (None, 1):
            with self.subTest(fixed_fleet=fixed):
                opt = self.optimizer(0)
                result = opt.solve(self.od, fixed_fleet=fixed)
                self.assertIsNotNone(result)
                self.assertEqual(result["fleet_size"], 1)
                self.assertAlmostEqual(result["current_profit"], -self.rent)
                self.assertAlmostEqual(
                    opt.solve_lp_relaxation(self.od, fixed_fleet=fixed), -self.rent
                )

    def test_fixed_zero_cannot_bypass_first_stage_minimum(self):
        opt = self.optimizer(0)
        with patch.object(model.gp, "Model") as build_model:
            self.assertIsNone(opt.solve(self.od, fixed_fleet=0))
            self.assertIsNone(opt.solve_lp_relaxation(self.od, fixed_fleet=0))
            build_model.assert_not_called()

    def test_later_stage_can_still_deploy_zero(self):
        for fixed in (None, 0):
            with self.subTest(fixed_fleet=fixed):
                opt = self.optimizer(1)
                result = opt.solve(self.od, fixed_fleet=fixed)
                self.assertIsNotNone(result)
                self.assertEqual(result["fleet_size"], 0)
                self.assertAlmostEqual(result["current_profit"], 0)
                self.assertAlmostEqual(
                    opt.solve_lp_relaxation(self.od, fixed_fleet=fixed), 0
                )

    def test_phase_b_does_not_reintroduce_zero_in_first_stage(self):
        trainer = object.__new__(ADPTrainer)
        trainer.n_stages = 3
        trainer.credit_limit = None
        trainer.annual_interest_rate = 0
        trainer.file_prefix = "case"
        trainer._bass_un_cache = {}
        trainer.reference_records = None
        trainer.family_vfs = [
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 100])]),
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 100])]),
            None,
        ]
        trainer._get_wom_marginal_value = Mock(return_value=None)
        trainer._rollout_stage_sample = Mock(return_value=None)
        records = [StageRecord(0, fleet_size=63), StageRecord(1), StageRecord(2)]
        with tempfile.TemporaryDirectory() as output:
            trainer.output_dir = output
            with (patch.object(adp_trainer, "ROLLOUT_VF_BOOTSTRAP_ENABLED", True),
                  patch.object(adp_trainer, "MIN_INITIAL_FLEET", 1),
                  patch.object(adp_trainer, "ROLLOUT_STAGE0_FLEET_POINTS", [1, 50, 100]),
                  contextlib.redirect_stdout(io.StringIO())):
                trainer._bootstrap_all_vfs_by_rollout(
                    records, use_vf_policy=True, stage_indices=[0, 1], round_label="B"
                )
        calls = trainer._rollout_stage_sample.call_args_list
        first = [c.kwargs["candidate_fleet"] for c in calls if c.kwargs["stage_idx"] == 0]
        later = [c.kwargs["candidate_fleet"] for c in calls if c.kwargs["stage_idx"] == 1]
        self.assertEqual(first, [1, 50, 63, 100])
        self.assertIn(0, later)


if __name__ == "__main__":
    unittest.main()
