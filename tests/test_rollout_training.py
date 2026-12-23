"""冻结完整回放训练的信号、更新顺序及成本验证；不运行大网络MILP。"""
import contextlib
import copy
import io
import math
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

import adp_trainer as module
from adp_trainer import ADPTrainer, StageRecord, WOMMarginalBreakdown
from value_function import FamilyPWLValueFunction, PiecewiseLinearVF


class RolloutTrainingTests(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.TemporaryDirectory()
        self.addCleanup(self.output.cleanup)
        data = SimpleNamespace(tau=np.ones((1, 1)), M=np.ones((1, 1, 1)))
        self.trainer = ADPTrainer(data, data, output_dir=self.output.name)
        self.trainer.credit_limit = None
        self.trainer.n_stages = 4
        self.trainer.family_vfs = [
            FamilyPWLValueFunction([], [PiecewiseLinearVF([0, 10, 20, 30], [300, 200, 100])])
            for _ in range(3)
        ] + [None]
        self.trainer.vf_bin_initialized = [[True], [True], [True], None]
        self.trainer.rollout_targets = [
            {0: {"policy_mode": "downstream_vf",
                 "wom_breakdown": WOMMarginalBreakdown(stage, scaled_total=90),
                 "samples": {999: {"old": True}}}}
            for stage in range(3)
        ] + [{}]
        self.trainer.reference_records = [StageRecord(stage, avg_price=13) for stage in range(4)]
        for fvf in self.trainer.family_vfs[:-1]:
            fvf.fleet_vfs[0].lp_slopes = [7, 7, 7]
        self.records = [
            StageRecord(stage, fleet_size=15, budget=2_000_000,
                        wom_pre=stage + .25, wom_o_pre=stage + .5,
                        wom_marginal_value=0 if stage == 0 else 11,
                        wom_breakdown=WOMMarginalBreakdown(stage, scaled_total=999))
            for stage in range(4)
        ]
        self.trainer._compute_fleet_slopes_by_milp = Mock(side_effect=AssertionError("旧Local不能被调用"))
        self.trainer._compute_fleet_slopes_by_lp = Mock(side_effect=AssertionError("更新不能重跑LP"))

    @staticmethod
    def sample(stage, fleet, coefficient, marginal=150):
        reward = coefficient * fleet
        continuation = 1000 + marginal * fleet + reward / module.GAMMA
        return {
            "stage_idx": stage, "candidate_fleet": fleet, "current_profit": 7 * fleet,
            "wom_post": 1, "continuation_value": continuation,
            "current_wom_reward": reward,
            "vf_continuation_value": continuation - reward / module.GAMMA,
            "full_rollout_value": 7 * fleet + module.GAMMA * continuation,
            "policy_mode": "downstream_vf", "stage_rows": [],
            "current_quality": {"status": "OPTIMAL", "absolute_gap": 0,
                                "objective_offset": 123, "mip_gap_basis": "variable_objective"},
        }

    def update(self, callback=None, **kwargs):
        def default(sampler, **call):
            return self.sample(call["stage_idx"], call["candidate_fleet"],
                               call["current_wom_marginal_value"])
        with contextlib.redirect_stdout(io.StringIO()), patch.object(
            ADPTrainer, "_rollout_stage_sample", new=callback or default
        ):
            return self.trainer._backward_update(self.records, **kwargs)

    def test_capsule_deep_copies_all_policy_fields(self):
        sampler = self.trainer._frozen_rollout_sampler("test_policy")
        self.trainer.family_vfs[1].fleet_vfs[0].slopes[0] = 999
        self.trainer.vf_bin_initialized[1][0] = False
        self.trainer.rollout_targets[1][0]["wom_breakdown"].scaled_total = 888
        self.trainer.reference_records[1].avg_price = 777
        self.assertEqual(sampler.family_vfs[1].fleet_vfs[0].slopes[0], 300)
        self.assertTrue(sampler.vf_bin_initialized[1][0])
        self.assertEqual(sampler.rollout_targets[1][0]["wom_breakdown"].scaled_total, 90)
        self.assertEqual(sampler.reference_records[1].avg_price, 13)
        self.assertIs(sampler._bass_un_cache, self.trainer._bass_un_cache)

    def test_collects_all_stages_before_commit_and_uses_record_reward(self):
        observed = []
        def collect(sampler, **call):
            self.assertEqual(self.trainer.family_vfs[0].fleet_vfs[0].slopes[1], 200)
            self.assertEqual(sampler.family_vfs[0].fleet_vfs[0].slopes[1], 200)
            self.assertEqual(sampler.reference_records[0].avg_price, 13)
            expected = self.records[call["stage_idx"]].wom_marginal_value
            self.assertEqual(call["current_wom_marginal_value"], expected)
            observed.append((call["stage_idx"], call["candidate_fleet"]))
            return self.sample(call["stage_idx"], call["candidate_fleet"], expected)
        diagnostic = self.update(collect, iteration=1)
        self.assertEqual(observed, [(0, 10), (0, 20), (1, 10), (1, 20)])
        self.assertEqual(diagnostic["applied_stages"], [0, 1])
        for stage in (0, 1):
            vf = self.trainer.family_vfs[stage].fleet_vfs[0]
            self.assertEqual(vf.slopes, [300, 187.5, 100])
            self.assertEqual(vf.visit_counts, [1, 2, 1])
            self.assertEqual(vf.lp_slopes, [7, 7, 7])
        self.assertEqual(self.trainer.family_vfs[2].fleet_vfs[0].slopes, [300, 200, 100])
        self.assertEqual(self.trainer.family_vfs[2].fleet_vfs[0].visit_counts, [1, 1, 1])
        self.trainer._compute_fleet_slopes_by_milp.assert_not_called()
        self.trainer._compute_fleet_slopes_by_lp.assert_not_called()

    def test_residual_restores_real_return_and_replaces_old_context(self):
        self.update(iteration=1)
        first = copy.deepcopy(self.trainer.rollout_targets[0][0])
        self.records[0].budget = 3_000_000
        self.records[0].wom_pre = 5
        self.records[0].wom_o_pre = 6
        self.update(iteration=2)
        target = self.trainer.rollout_targets[0][0]
        self.assertEqual(target["context"]["budget"], 3_000_000)
        self.assertEqual(target["context"]["wom"], 5)
        self.assertEqual(target["context"]["wom_o"], 6)
        self.assertEqual(target["context"]["iteration"], 2)
        self.assertEqual(target["context"]["policy_version"], "train_iter2")
        self.assertEqual(first["context"]["iteration"], 1)
        self.assertNotIn(999, target["samples"])
        self.assertEqual(target["sample_points"], [10, 20])
        paired = self.trainer.rollout_targets[1][0]
        low, high = (paired["samples"][fleet] for fleet in paired["sample_points"])
        delta_value = high["vf_continuation_value"] - low["vf_continuation_value"]
        delta_reward = high["current_wom_reward"] - low["current_wom_reward"]
        self.assertAlmostEqual(module.GAMMA * delta_value + delta_reward,
                               module.GAMMA * (high["continuation_value"] - low["continuation_value"]))
        self.assertEqual(paired["wom_breakdown"].scaled_total, 11)

    def test_failed_or_nonfinite_pair_preserves_target_reward_and_counts(self):
        for failure in (None, float("nan")):
            with self.subTest(failure=failure):
                before = copy.deepcopy(self.trainer.rollout_targets[0][0])
                vf = self.trainer.family_vfs[0].fleet_vfs[0]
                def sample(sampler, **call):
                    if call["candidate_fleet"] == 20:
                        if failure is None:
                            return None
                        bad = self.sample(0, 20, 0)
                        bad["continuation_value"] = failure
                        return bad
                    return self.sample(0, call["candidate_fleet"], 0)
                diagnostic = self.update(sample, stage_indices=[0])
                self.assertEqual(diagnostic["applied_stages"], [])
                self.assertNotIn(0, self.trainer._rollout_refresh_coverage)
                self.assertEqual(vf.slopes, [300, 200, 100])
                self.assertEqual(vf.visit_counts, [1, 1, 1])
                self.assertEqual(self.trainer.rollout_targets[0][0], before)

    def test_budget_fallback_uses_operating_point_without_third_sample(self):
        self.records[0].budget = 500_000
        diagnostic = self.update(stage_indices=[0])
        self.assertEqual(diagnostic["attempted_rollouts"], 2)
        self.assertEqual(self.trainer.rollout_targets[0][0]["sample_points"], [10, 15])

    def test_first_stage_points_are_positive_including_first_segment(self):
        self.records[0].fleet_size = 5
        with patch.object(module, "MIN_INITIAL_FLEET", 1):
            self.update(stage_indices=[0])
        self.assertEqual(self.trainer.rollout_targets[0][0]["sample_points"], [1, 10])

    def test_projection_can_move_unprobed_slopes_without_counting_them(self):
        vf = self.trainer.family_vfs[0].fleet_vfs[0]
        vf.slopes = [30, 20, 10]
        def sample(sampler, **call):
            return self.sample(0, call["candidate_fleet"], 0, marginal=500)
        self.update(sample, stage_indices=[0])
        self.assertEqual(vf.visit_counts, [1, 2, 1])
        self.assertNotEqual(vf.slopes[0], 30)
        self.assertGreater(self.trainer.rollout_targets[0][0]["projection_max_slope_change"], 0)

    def test_fixed_schedule_caps_cost_and_covers_every_following_stage(self):
        self.trainer.n_stages = 12
        selected = [self.trainer._training_refresh_stages(it) for it in range(1, 11)]
        self.assertEqual([stages[1] for stages in selected], list(range(1, 11)))
        self.assertEqual(self.trainer._training_refresh_stages(11), [0, 1])
        caps = [sum(2 * (12 - stage) for stage in stages) for stages in selected]
        self.assertEqual(min(caps), 28)
        self.assertEqual(max(caps), 46)

    def test_bootstrap_collects_frozen_full_batch_and_does_not_dilute_target(self):
        def sample(sampler, **call):
            self.assertEqual(self.trainer.family_vfs[0].fleet_vfs[0].slopes, [300, 200, 100])
            self.assertEqual(self.trainer.family_vfs[1].fleet_vfs[0].slopes, [300, 200, 100])
            return self.sample(call["stage_idx"], call["candidate_fleet"],
                               call["current_wom_marginal_value"])
        self.trainer._rollout_candidate_points = Mock(return_value=[1, 10, 20])
        with (contextlib.redirect_stdout(io.StringIO()),
              patch.object(ADPTrainer, "_rollout_stage_sample", new=sample)):
            self.trainer._bootstrap_all_vfs_by_rollout(
                self.records, use_vf_policy=True, stage_indices=[0, 1], round_label="B")
        for stage in (0, 1):
            self.assertTrue(all(math.isclose(slope, 150) for slope in
                                self.trainer.family_vfs[stage].fleet_vfs[0].slopes))
            target = self.trainer.rollout_targets[stage][0]
            self.assertIn("raw_values", target["fit_diagnostic"])
            self.assertIn("projected_values", target["fit_diagnostic"])
            self.assertAlmostEqual(target["fit_diagnostic"]["max_value_distortion"], 0)

    def test_training_freezes_reference_before_replacing_it_with_current_records(self):
        for record in self.records:
            record.avg_price = 19
        self.trainer._forward_pass = Mock(return_value=self.records)
        self.trainer._print_iteration_summary = Mock()
        self.trainer._append_iteration_log = Mock()
        self.trainer._save_vf_snapshot = Mock()
        captured = []
        def update(records, **kwargs):
            captured.append(kwargs["frozen_sampler"].reference_records[0].avg_price)
            self.assertEqual(self.trainer.reference_records[0].avg_price, 19)
        self.trainer._backward_update = Mock(side_effect=update)
        with (contextlib.redirect_stdout(io.StringIO()),
              patch.multiple(module, N_ADP_ITER=1, ROLLOUT_VF_BOOTSTRAP_ENABLED=False,
                             VF_ENABLE_FINAL_REFINEMENT=False)):
            self.trainer.train()
        self.assertEqual(captured, [13])

    def test_after_phase_b_rotation_restarts_with_early_quarters(self):
        self.trainer._forward_pass = Mock(return_value=self.records)
        self.trainer._print_iteration_summary = Mock()
        self.trainer._append_iteration_log = Mock()
        self.trainer._save_vf_snapshot = Mock()
        self.trainer._maybe_extend_ranges = Mock()
        self.trainer._backward_update = Mock()
        self.trainer._bootstrap_all_vfs_by_rollout = Mock()
        with (contextlib.redirect_stdout(io.StringIO()),
              patch.multiple(module, N_ADP_ITER=4, ADP_MIN_ITER=100,
                             ROLLOUT_VF_BOOTSTRAP_ENABLED=True,
                             ROLLOUT_BOOTSTRAP_STAGES=3,
                             VF_ENABLE_FINAL_REFINEMENT=False)):
            self.trainer.train()
        calls = self.trainer._backward_update.call_args_list
        self.assertEqual([(c.kwargs['iteration'], c.kwargs['stage_indices']) for c in calls],
                         [(1, [0, 1]), (3, [0, 1]), (4, [0, 2])])
        self.assertEqual(self.trainer._bootstrap_all_vfs_by_rollout.call_count, 1)

    def test_local_samples_are_not_returned_as_a_complete_curve_target(self):
        self.update(stage_indices=[0])
        vf = self.trainer.family_vfs[0].fleet_vfs[0]
        vf.extend_range(60)
        self.assertIsNone(self.trainer._get_rollout_target_for_vf(0, 0, vf))


if __name__ == "__main__":
    unittest.main()
