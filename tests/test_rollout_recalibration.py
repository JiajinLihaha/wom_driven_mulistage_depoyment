"""校准收益、奖励系数及有限刷新成本验证，不启动完整实验。"""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import adp_trainer as module
from adp_trainer import ADPTrainer, StageRecord, WOMMarginalBreakdown
from value_function import FamilyPWLValueFunction, PiecewiseLinearVF


class RolloutRecalibrationTests(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.TemporaryDirectory()
        data = SimpleNamespace(tau=np.ones((1, 1)), M=np.ones((1, 1, 1)))
        self.trainer = ADPTrainer(SimpleNamespace(tau=data.tau), data,
                                  output_dir=self.output.name, credit_limit=1000, annual_interest_rate=0)
        self.trainer.n_stages = 3
        self.trainer.family_vfs = [None] * 3
        self.trainer._get_bass_un = Mock(return_value=np.ones((1, 1, 1)))

    def tearDown(self):
        self.output.cleanup()

    def test_rollout_counts_only_real_profits_and_removes_current_reward(self):
        records = [StageRecord(z, budget=1000, remaining_credit_before=1000)
                   for z in range(3)]
        outcomes = [
            dict(current_profit=100, objective=130, wom_post=1, wom_o_post=0, fleet_size=10),
            dict(current_profit=200, objective=9999, wom_post=2, wom_o_post=0, fleet_size=20),
            dict(current_profit=300, objective=8888, wom_post=3, wom_o_post=0, fleet_size=30),
        ]
        with patch.object(module, "StageOptimizer") as optimizer:
            optimizer.return_value.solve.side_effect = outcomes
            sample = self.trainer._rollout_stage_sample(
                0, 10, records, use_vf_policy=True, current_wom_marginal_value=11)
            self.assertEqual(optimizer.return_value.solve.call_args_list[0].kwargs["wom_marginal_value"], 11)
        expected_future = 200 + module.GAMMA * 300
        self.assertAlmostEqual(sample["continuation_value"], expected_future)
        self.assertAlmostEqual(sample["full_rollout_value"], 100 + module.GAMMA * expected_future)
        self.assertAlmostEqual(sample["vf_continuation_value"], expected_future - 30 / module.GAMMA)
        self.assertAlmostEqual(100 + module.GAMMA * sample["vf_continuation_value"] + 30,
                               sample["full_rollout_value"])

    def test_slope_fit_uses_reward_adjusted_values(self):
        vf = PiecewiseLinearVF([0, 10, 20])
        samples = {}
        for fleet, future, reward in [(0, 500, 30), (10, 600, 50), (20, 700, 70)]:
            samples[fleet] = {"continuation_value": future,
                              "vf_continuation_value": future - reward / module.GAMMA}
        slopes = self.trainer._rollout_target_on_vf_grid(vf, samples)
        expected_slope = 10 - 2 / module.GAMMA
        self.assertTrue(all(abs(s - expected_slope) < 1e-9 for s in slopes))
        # 价值增量加回WOM奖励后，应还原完整回放的收益增量。
        self.assertAlmostEqual(module.GAMMA * slopes[0] * 10 + 20, module.GAMMA * 100)

    def test_legacy_samples_without_reward_field_still_fit(self):
        vf = PiecewiseLinearVF([0, 10, 20])
        samples = {0: {"continuation_value": 500}, 10: {"continuation_value": 600}}
        self.assertEqual(self.trainer._rollout_target_on_vf_grid(vf, samples), [10, 10])

    def test_new_run_rebuilds_old_csv_header_and_phase_b_appends(self):
        path = Path(self.output.name) / "rollout_all_stages.csv"
        path.write_text("round,continuation_value\nA,123\n", encoding="utf-8-sig")
        records = [StageRecord(z) for z in range(3)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.trainer._bootstrap_all_vfs_by_rollout(records)
            with path.open(encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                self.assertIn("vf_continuation_value", reader.fieldnames)
                self.assertIn("current_wom_reward", reader.fieldnames)
                self.assertEqual(list(reader), [])
            self.trainer._bootstrap_all_vfs_by_rollout(records, use_vf_policy=True, round_label="B")
        with path.open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.reader(stream))), 1)

    def test_forward_reuses_the_coefficient_subtracted_during_calibration(self):
        fvf = FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 20])])
        self.trainer.family_vfs[1] = fvf
        original = WOMMarginalBreakdown(stage=1, scaled_total=123.0)
        self.trainer.rollout_targets = [{}, {0: {"wom_breakdown": original}}, {}]
        result = self.trainer._get_wom_marginal_value(1, 0, 10, return_breakdown=True)
        self.assertEqual(result.scaled_total, 123)
        self.assertTrue(result.rollout_calibrated)
        self.assertFalse(original.rollout_calibrated)
        self.assertIsNot(result, original)

    def test_phase_b_runs_once_and_new_bin_uses_local_refresh(self):
        self.trainer.family_vfs = [
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 20])]),
            FamilyPWLValueFunction([-1, 1], [PiecewiseLinearVF([0, 20]) for _ in range(3)]),
            None,
        ]
        trajectories = []
        for wom in [0, 0, 2, 2, 2, 2]:
            trajectories.append([StageRecord(0, objective=100),
                                 StageRecord(1, wom_pre=wom, objective=100),
                                 StageRecord(2, objective=100)])
        self.trainer._forward_pass = Mock(side_effect=trajectories)
        self.trainer._print_iteration_summary = Mock()
        self.trainer._maybe_extend_ranges = Mock()
        self.trainer._backward_update = Mock()
        self.trainer._append_iteration_log = Mock()
        self.trainer._save_vf_snapshot = Mock()
        self.trainer.rollout_targets = [{} for _ in range(3)]

        def calibrate(records, stage_indices, **kwargs):
            for z in stage_indices:
                omega = self.trainer.family_vfs[z].get_wom_bin(records[z].wom_pre)
                self.trainer.rollout_targets[z][omega] = {"policy_mode": "downstream_vf"}

        self.trainer._bootstrap_all_vfs_by_rollout = Mock(side_effect=calibrate)
        settings = dict(N_ADP_ITER=6, ADP_MIN_ITER=3, ADP_CONVERGENCE_PATIENCE=2,
                        ROLLOUT_VF_BOOTSTRAP_ENABLED=True, ROLLOUT_BOOTSTRAP_STAGES=2)
        with patch.multiple(module, **settings), contextlib.redirect_stdout(io.StringIO()):
            self.trainer.train()
        calls = self.trainer._bootstrap_all_vfs_by_rollout.call_args_list
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].kwargs["stage_indices"], [0, 1])
        self.assertEqual(calls[0].kwargs["round_label"], "B")
        # 新分箱不再触发昂贵的全网格B补校准，而是正常局部刷新。
        local_calls = self.trainer._backward_update.call_args_list
        self.assertEqual([c.kwargs["iteration"] for c in local_calls], [1, 3, 4, 5, 6])
        self.assertTrue(all(c.kwargs["stage_indices"] == [0, 1] for c in local_calls))
        self.assertEqual(calls[0].kwargs["frozen_sampler"]._rollout_policy_version, "train_iter2")
        self.assertEqual(len(self.trainer.iteration_logs), 6)

    def _mock_training_for_stop(self, profits, covered_stages):
        self.trainer.family_vfs = [
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 20])]),
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 20])]),
            None,
        ]
        self.trainer.rollout_targets = [
            {0: {"policy_mode": "downstream_vf"}},
            {0: {"policy_mode": "downstream_vf"}}, {},
        ]
        self.trainer._forward_pass = Mock(side_effect=[
            [StageRecord(0, objective=profit), StageRecord(1), StageRecord(2)]
            for profit in profits
        ])
        self.trainer._print_iteration_summary = Mock()
        self.trainer._maybe_extend_ranges = Mock()
        self.trainer._append_iteration_log = Mock()
        self.trainer._save_vf_snapshot = Mock()

        def refresh(*args, **kwargs):
            self.trainer._rollout_refresh_coverage.update(covered_stages)

        self.trainer._backward_update = Mock(side_effect=refresh)
        output = io.StringIO()
        with (contextlib.redirect_stdout(output),
              patch.multiple(module, N_ADP_ITER=len(profits), ADP_MIN_ITER=3,
                             ADP_CONVERGENCE_PATIENCE=2, ADP_CONVERGENCE_TOL=.01,
                             ROLLOUT_VF_BOOTSTRAP_ENABLED=False,
                             VF_ENABLE_FINAL_REFINEMENT=False)):
            self.trainer.train()
        return output.getvalue()

    def test_historical_decline_stops_as_decline_without_claiming_convergence(self):
        output = self._mock_training_for_stop(
            [120585984.9749942, 120936673.7999963, 122374667.4749958,
             120857865.5249963, 120598627.7249964, 120185257.4999956], {0, 1})
        self.assertEqual(self.trainer.training_stop_diagnostic["reason"], "declining_plateau")
        self.assertFalse(self.trainer.training_stop_diagnostic["bellman_convergence_claimed"])
        self.assertIn("下降平台停止", output)
        self.assertNotIn("[ADP] 已收敛", output)
        self.assertEqual(self.trainer._best_policy["iteration"], 3)

    def test_profit_plateau_cannot_stop_before_successful_rotation(self):
        self._mock_training_for_stop([100.0] * 6, {0})
        self.assertEqual(len(self.trainer.iteration_logs), 6)
        self.assertEqual(self.trainer.training_stop_diagnostic["reason"], "iteration_limit")
        self.assertFalse(self.trainer.training_stop_diagnostic["rotation_complete"])


if __name__ == "__main__":
    unittest.main()
