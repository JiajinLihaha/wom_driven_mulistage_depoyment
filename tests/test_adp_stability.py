"""验证完整Rollout步长、最佳方案保存和最终输出一致性，不运行完整实验。"""
import contextlib
import io
import json
import pickle
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import adp_trainer as module
from adp_trainer import ADPTrainer, IterationLog, StageRecord, WOMMarginalBreakdown
from funding import FundingAccount
from value_function import FamilyPWLValueFunction, PiecewiseLinearVF


class ADPStabilityTests(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.TemporaryDirectory()
        self.addCleanup(self.output.cleanup)
        data = SimpleNamespace(tau=np.ones((1, 1)), M=np.ones((1, 1, 1)))
        self.trainer = ADPTrainer(SimpleNamespace(tau=data.tau), data,
                                  output_dir=self.output.name, file_prefix="case", credit_limit=1000,
                                  annual_interest_rate=0)
        self.trainer.n_stages = 3
        self.trainer.family_vfs = [
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 20])]),
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 20])]),
            None,
        ]
        self.trainer.vf_bin_initialized = [[True], [True], None]
        self.trainer.rollout_targets = [{} for _ in range(3)]
        self.trainer.reference_records = [StageRecord(z, avg_price=0.5) for z in range(3)]
        self.trainer._get_bass_un = Mock(return_value=np.ones((1, 1, 1)))
        self.trainer._print_evaluation_summary = Mock()
        self.checkpoint_path = Path(self.output.name) / "case_best_policy.pkl"

    def _evaluated_case(self, profit, marker):
        """为不同候选方案提供可区分的VF、口碑参数、定价和融资记录。"""
        for stage in range(2):
            vf = self.trainer.family_vfs[stage].fleet_vfs[0]
            vf.slopes = [100.0 * marker]
            vf.lp_slopes = [7.0 * marker]
            vf.visit_counts = [marker]
            self.trainer.vf_bin_initialized[stage] = [True]
            self.trainer.rollout_targets[stage] = {
                0: {"wom_breakdown": WOMMarginalBreakdown(stage, scaled_total=10.0 * marker)}
            }
        records = [
            StageRecord(z, objective=value, fleet_size=10 * marker,
                        avg_price=float(marker), prices=np.full((1, 1, 1), float(marker)),
                        od=np.full((1, 1, 1), float(marker)))
            for z, value in enumerate([-10.0 * marker, profit + 10.0 * marker, 0.0])
        ]
        account = FundingAccount.new(1000, annual_interest_rate=0)
        for record in records:
            account.settle(record.objective, stage_idx=record.stage)
        self.trainer.last_funding_account = account
        return records

    def _save_training_best(self):
        records = self._evaluated_case(120.0, 2)
        self.trainer._remember_best_policy(records, 2, "train")
        self.trainer.iteration_logs = [IterationLog(2, "train", records, 120.0)]
        return records

    def test_full_rollout_uses_existing_learning_rate_without_local_lp_dilution(self):
        old_slopes = [22507.9322, 10000.0, 9000.0]
        vf = PiecewiseLinearVF([0, 10, 20, 30], old_slopes, alpha_init=0.5)
        vf.lp_slopes = [5400.0] * 3
        vf.visit_counts = [3, 2, 3]
        self.trainer.family_vfs = [FamilyPWLValueFunction([], [vf]), None, None]
        self.trainer.vf_bin_initialized = [None] * 3
        self.trainer._compute_fleet_slopes_by_milp = Mock()
        self.trainer._get_rollout_target_for_vf = Mock()
        self.trainer._local_rollout_endpoints = Mock(return_value=(0, [1, 10]))
        target = 15808.646030395772
        self.trainer._rollout_stage_sample = Mock(side_effect=[
            dict(continuation_value=value, current_wom_reward=0.0,
                 vf_continuation_value=value, current_profit=0.0, wom_post=0.0,
                 full_rollout_value=module.GAMMA * value)
            for value in (100.0, 100.0 + 9.0 * target)
        ])
        records = [StageRecord(z, fleet_size=10, budget=1000) for z in range(3)]

        with contextlib.redirect_stdout(io.StringIO()):
            self.trainer._backward_update(records)
        self.assertAlmostEqual(vf.slopes[0], 0.875 * old_slopes[0] + 0.125 * target)
        self.assertEqual(vf.slopes[1], old_slopes[1])
        self.assertEqual(vf.slopes[2], old_slopes[2])
        self.assertEqual(vf.visit_counts, [4, 2, 3])
        self.assertEqual(vf.lp_slopes, [5400.0] * 3)
        self.trainer._compute_fleet_slopes_by_milp.assert_not_called()
        self.trainer._get_rollout_target_for_vf.assert_not_called()

    def test_training_saves_best_before_backward_update_and_preserves_reference_prices(self):
        profits = iter([100.0, 120.0, 110.0])
        persisted_sources = []

        def forward(**kwargs):
            iteration = int(kwargs["label"].split("iter")[-1])
            return self._evaluated_case(next(profits), iteration)

        def backward(records, **kwargs):
            with self.checkpoint_path.open("rb") as stream:
                persisted = pickle.load(stream)
            persisted_sources.append(persisted["iteration"])
            best_marker = min(records[0].fleet_size // 10, 2)
            self.assertEqual(persisted["state"]["family_vfs"][0].fleet_vfs[0].slopes,
                             [100.0 * best_marker])
            self.trainer.family_vfs[0].fleet_vfs[0].slopes[0] = 99999.0
            self.trainer.family_vfs[0].fleet_vfs[0].lp_slopes[0] = 99999.0
            self.trainer.rollout_targets[0][0]["wom_breakdown"].scaled_total = -1.0

        self.trainer._forward_pass = Mock(side_effect=forward)
        self.trainer._backward_update = Mock(side_effect=backward)
        self.trainer._maybe_extend_ranges = Mock()
        self.trainer._print_iteration_summary = Mock()
        self.trainer._append_iteration_log = Mock()
        self.trainer._save_vf_snapshot = Mock()
        with patch.multiple(module, N_ADP_ITER=3, ADP_MIN_ITER=100,
                            ROLLOUT_VF_BOOTSTRAP_ENABLED=False, VF_ENABLE_FINAL_REFINEMENT=False), \
                contextlib.redirect_stdout(io.StringIO()):
            self.trainer.train()

        self.assertEqual(persisted_sources, [1, 2, 2])
        self.assertEqual([log.total_profit for log in self.trainer.iteration_logs], [100, 120, 110])
        best = self.trainer._best_policy
        self.assertEqual(best["iteration"], 2)
        self.assertEqual(best["total_profit"], 120)
        self.assertEqual(best["state"]["reference_records"][0].avg_price, 1.0)
        self.assertEqual(best["state"]["family_vfs"][0].fleet_vfs[0].lp_slopes, [14.0])
        self.assertEqual(best["state"]["rollout_targets"][0][0]["wom_breakdown"].scaled_total, 20)
        self.assertEqual(best["state"]["last_funding_account"].total_draw, 20)
        self.assertEqual(best["stage_records"][0].prices.item(), 2)

    def test_lower_reevaluation_keeps_best_and_exports_matching_records_and_funding(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self._save_training_best()
        # 模拟训练结束后VF已经被较差的更新覆盖。
        self.trainer.family_vfs[0].fleet_vfs[0].slopes = [-1.0]

        def forward(**kwargs):
            self.assertEqual(self.trainer.family_vfs[0].fleet_vfs[0].slopes, [200.0])
            self.assertEqual(self.trainer.reference_records[0].avg_price, 0.5)
            return self._evaluated_case(90.0, 9)

        self.trainer._forward_pass = Mock(side_effect=forward)
        with contextlib.redirect_stdout(output):
            records = self.trainer.evaluate()
            self.trainer.save_results()

        self.assertEqual(self.trainer._compute_total_profit(records), 120)
        self.assertEqual(records[0].fleet_size, 20)
        self.assertEqual(records[0].prices.item(), 2)
        self.assertEqual(self.trainer.family_vfs[0].fleet_vfs[0].slopes, [200.0])
        self.assertEqual(self.trainer.last_funding_account.total_draw, 20)
        log_path = Path(self.output.name) / "case_training_log.xlsx"
        summary = pd.read_excel(log_path, sheet_name="训练汇总")
        self.assertEqual(summary.iloc[-2, 1], "final_eval_candidate")
        self.assertEqual(summary.iloc[-2, 2], 90)
        self.assertEqual(summary.iloc[-1, 1], "final_eval")
        self.assertEqual(summary.iloc[-1, 2], 120)
        selection = json.loads((Path(self.output.name) / "case_policy_selection.json").read_text("utf-8"))
        self.assertEqual(selection["selected_iteration"], 2)
        self.assertEqual(selection["selected_phase"], "train")
        self.assertEqual(selection["reevaluated_total_profit"], 90)
        self.assertEqual(selection["selected_total_profit"], 120)
        funding = json.loads((Path(self.output.name) / "case_funding_summary.json").read_text("utf-8"))
        self.assertEqual(funding["total_draw"], 20)
        # 返回轨迹和恢复后的VF也不能与最佳快照共享可变对象。
        records[0].prices.fill(-1)
        self.trainer.family_vfs[0].fleet_vfs[0].slopes[0] = -1
        self.assertEqual(self.trainer._best_policy["stage_records"][0].prices.item(), 2)
        self.assertEqual(self.trainer._best_policy["state"]["family_vfs"][0].fleet_vfs[0].slopes, [200])

    def test_improved_reevaluation_becomes_best_with_its_own_funding_and_policy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self._save_training_best()
            self.trainer._forward_pass = Mock(side_effect=lambda **kwargs: self._evaluated_case(130, 3))
            records = self.trainer.evaluate()
        self.assertEqual(self.trainer._compute_total_profit(records), 130)
        self.assertEqual(self.trainer._best_policy["phase_label"], "final_eval_candidate")
        self.assertEqual(self.trainer.family_vfs[0].fleet_vfs[0].slopes, [300.0])
        self.assertEqual(self.trainer.last_funding_account.total_draw, 30)
        with self.checkpoint_path.open("rb") as stream:
            persisted = pickle.load(stream)
        self.assertEqual(persisted["total_profit"], 130)
        self.assertEqual(persisted["stage_records"][0].prices.item(), 3)

    def test_failed_reevaluation_retains_complete_best_instead_of_partial_state(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self._save_training_best()

            def forward(**kwargs):
                self.trainer.family_vfs[0].fleet_vfs[0].slopes = [-1.0]
                self.trainer.last_funding_account = FundingAccount.new(1, annual_interest_rate=0)
                return None

            self.trainer._forward_pass = Mock(side_effect=forward)
            records = self.trainer.evaluate()
        self.assertEqual(self.trainer._compute_total_profit(records), 120)
        self.assertEqual(self.trainer.family_vfs[0].fleet_vfs[0].slopes, [200.0])
        self.assertEqual(self.trainer.last_funding_account.total_draw, 20)
        self.assertEqual(self.trainer.final_policy_selection["reevaluation_status"], "failed")
        self.assertIsNone(self.trainer.final_policy_selection["reevaluated_total_profit"])
        self.assertFalse(any(log.phase_label == "final_eval_candidate" for log in self.trainer.iteration_logs))

    def test_repeated_reevaluation_preserves_each_raw_result_and_best_source(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self._save_training_best()
            self.trainer._forward_pass = Mock(side_effect=lambda **kwargs: self._evaluated_case(130, 3))
            self.trainer.evaluate()
            source_iteration = self.trainer._best_policy["iteration"]
            self.trainer._forward_pass = Mock(side_effect=lambda **kwargs: self._evaluated_case(90, 9))
            records = self.trainer.evaluate()
        candidates = [log for log in self.trainer.iteration_logs if log.phase_label == "final_eval_candidate"]
        self.assertEqual([log.total_profit for log in candidates], [130, 90])
        self.assertEqual(candidates[0].iteration, source_iteration)
        self.assertNotEqual(candidates[1].iteration, source_iteration)
        self.assertEqual(self.trainer.final_policy_selection["selected_iteration"], source_iteration)
        self.assertEqual(self.trainer._compute_total_profit(records), 130)
        self.assertEqual(self.trainer.last_funding_account.total_draw, 30)
        self.assertEqual(sum(log.phase_label == "final_eval" for log in self.trainer.iteration_logs), 1)

    def test_negative_profits_and_incomplete_trajectories_do_not_break_best_selection(self):
        with contextlib.redirect_stdout(io.StringIO()):
            incomplete = self._evaluated_case(1000, 1)[:-1]
            self.assertFalse(self.trainer._remember_best_policy(incomplete, 1, "train"))
            self.assertFalse(self.checkpoint_path.exists())
            self.assertTrue(self.trainer._remember_best_policy(self._evaluated_case(-100, 1), 1, "train"))
            self.assertTrue(self.trainer._remember_best_policy(self._evaluated_case(-50, 2), 2, "train"))
            self.assertFalse(self.trainer._remember_best_policy(self._evaluated_case(-80, 3), 3, "train"))
        self.assertEqual(self.trainer._best_policy["total_profit"], -50)


if __name__ == "__main__":
    unittest.main()
