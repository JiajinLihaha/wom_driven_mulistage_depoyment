"""固定车队融资集成与缓存隔离，不调用完整场景求解器。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

import run_fixed_fleet as fixed
import search_optimal_fixed_fleet as search
import run_search_all_scenarios as batch


class FixedFinancingTests(unittest.TestCase):
    def source(self, profile=None):
        return {
            "fixed_fleet": 3, "p_o": search.P_O, "credit_limit": 100.0,
            "market_profile": search.fixed_market_profile(),
            "feasible": True, "three_year_profit": -40.0, "mean_mip_gap": 0.0,
            "stage_metrics": [
                {"stage": 1, "current_profit": -50.0, "total_lease_cost": 60.0},
                {"stage": 2, "current_profit": 10.0, "total_lease_cost": 20.0},
            ],
            **({"financing_profile": profile} if profile is not None else {}),
        }

    def test_replay_upfront_draw_interest_and_no_repayment(self):
        source = self.source()
        original = copy.deepcopy(source)
        result = search.replay_funding(source, 100.0, annual_interest_rate=.03)
        self.assertEqual(source, original)
        first, second = result["stage_metrics"]
        self.assertAlmostEqual(first["lease_draw"], 60.0)
        self.assertAlmostEqual(first["interest_paid"], 0.45)
        self.assertAlmostEqual(first["cash_after"], 9.55)
        self.assertAlmostEqual(second["lease_draw"], 10.45)
        self.assertAlmostEqual(second["interest_paid"], 0.528375)
        self.assertAlmostEqual(second["outstanding_principal_after"], 70.45)
        self.assertAlmostEqual(second["remaining_credit_after"], 29.55)
        self.assertAlmostEqual(result["three_year_profit"], -40.978375)
        self.assertEqual(result["evaluation_type"], "frozen_policy_funding_replay")
        self.assertFalse(result["optimized_under_replay_parameters"])
        self.assertFalse(result["reused_without_rerun"])

    def test_old_policy_can_fail_after_cash_interest(self):
        source = self.source()
        source["stage_metrics"][1]["total_lease_cost"] = 49.7
        # 无息预算第二季50；付息后49.55，首租已不能支付。
        self.assertIsNotNone(search.replay_funding(source, 100, annual_interest_rate=0))
        self.assertIsNone(search.replay_funding(source, 100, annual_interest_rate=.03))

    def test_interest_minimum_credit_shortcut_refused(self):
        with self.assertRaisesRegex(ValueError, "计息轨迹"):
            search.infer_minimum_credit(self.source()["stage_metrics"], annual_interest_rate=.03)
        self.assertEqual(
            search.infer_minimum_credit(self.source()["stage_metrics"], annual_interest_rate=0),
            70.0,
        )

    def test_profile_rejects_missing_or_changed_rate_version_and_source(self):
        profile = search.financing_profile()
        self.assertEqual(profile, fixed.financing_profile())
        self.assertTrue(search.has_current_financing_profile({"financing_profile": profile}))
        self.assertFalse(search.has_current_financing_profile({}))
        for key, value in (
            ("loan_annual_interest_rate", .03),
            ("loan_annual_interest_rate", float("nan")),
            ("funding_timing_version", "old_net_deficit"),
            ("source_sha256", {}),
        ):
            candidate = {**profile, key: value}
            self.assertFalse(search.has_current_financing_profile({"financing_profile": candidate}))

    def test_cache_rejects_old_and_cross_credit_and_replay_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixed_fleet_summary.json"
            with patch.object(search, "CREDIT_LIMIT", 100.0), patch.object(search, "N_STAGES", 2), patch.object(
                search, "candidate_summary_paths", return_value=[path]
            ):
                path.write_text(json.dumps(self.source()), encoding="utf-8")
                self.assertIsNone(search.load_reusable_result(3))
                source = search.replay_funding(self.source(), 100.0)
                source["evaluation_type"] = "solver_result"
                source["optimized_under_replay_parameters"] = True
                path.write_text(json.dumps(source), encoding="utf-8")
                result = search.load_reusable_result(3)
                self.assertIsNotNone(result)
                self.assertEqual(result[0]["three_year_profit"], source["three_year_profit"])
                source["stage_metrics"][0]["cash_after"] += 1.0
                path.write_text(json.dumps(source), encoding="utf-8")
                self.assertIsNone(search.load_reusable_result(3))
                source["stage_metrics"][0]["cash_after"] -= 1.0
                source["credit_limit"] = 101.0
                path.write_text(json.dumps(source), encoding="utf-8")
                self.assertIsNone(search.load_reusable_result(3))
                source["credit_limit"] = 100.0
                source["evaluation_type"] = "frozen_policy_funding_replay"
                path.write_text(json.dumps(source), encoding="utf-8")
                self.assertIsNone(search.load_reusable_result(3))

    def test_fixed_run_passes_financing_state_and_exports_both_nodes(self):
        dm = Mock()
        dm.UN = np.zeros((1, 1, 1))
        dm.wom = dm.wom_o = 0.0
        base = {
            "fleet_size": 3, "od": dm.UN, "total_served": 0.0, "total_unmet": 0.0,
            "avg_choice_prob": 0.0, "wom_post": 0.0, "wom_o_post": 0.0,
            "mip_gap": 0.0, "solve_time_sec": 0.0,
        }
        outputs = [
            {**base, "total_lease_cost": 60.0, "profit_before_interest": -50.0, "current_profit": -50.45},
            {**base, "total_lease_cost": 20.0, "profit_before_interest": 10.0, "current_profit": 9.471625},
        ]
        optimizer = Mock()
        optimizer.solve.side_effect = outputs
        with tempfile.TemporaryDirectory() as tmp, patch.multiple(
            fixed, LOAN_ANNUAL_INTEREST_RATE=.03, LOAN_PERIOD_INTEREST_RATE=.0075,
            FUNDING_TIMING_VERSION="lease_upfront_interest_v1",
        ), patch.object(fixed, "N_STAGES", 2), patch.object(
            fixed, "load_data", return_value={"tau": np.zeros((1, 1))}
        ), patch.object(fixed, "TSEN"), patch.object(fixed, "DemandModel", return_value=dm), patch.object(
            fixed, "StageOptimizer", return_value=optimizer
        ) as constructor, contextlib.redirect_stdout(io.StringIO()):
            summary = fixed.run_one(3, Path(tmp), 100.0, search.P_O)
            self.assertTrue(summary["feasible"])
            self.assertAlmostEqual(summary["three_year_profit"], -40.978375)
            self.assertAlmostEqual(summary["total_interest_paid"], 0.978375)
            self.assertAlmostEqual(summary["stage_metrics"][1]["lease_draw"], 10.45)
            calls = constructor.call_args_list
            self.assertEqual(calls[0].kwargs["cash_before"], 0.0)
            self.assertEqual(calls[0].kwargs["outstanding_principal"], 0.0)
            self.assertAlmostEqual(calls[1].kwargs["cash_before"], 9.55)
            self.assertAlmostEqual(calls[1].kwargs["outstanding_principal"], 60.0)
            self.assertAlmostEqual(calls[1].kwargs["loan_period_interest_rate"], 0.0075)
            self.assertEqual(optimizer.solve.call_args.kwargs["gamma"], 0.99)

    def test_completed_solver_failure_is_reused_without_overwrite(self):
        source = self.source(search.financing_profile())
        source.update({"feasible": False, "failed_stage": 1, "three_year_profit": None, "stage_metrics": []})
        source["funding"] = search.FundingAccount.new(
            100.0, annual_interest_rate=search.LOAN_ANNUAL_INTEREST_RATE,
            periods_per_year=search.LOAN_PERIODS_PER_YEAR,
        ).summary()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixed_fleet_summary.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            original = path.read_bytes()
            with patch.object(search, "CREDIT_LIMIT", 100.0), patch.object(
                search, "candidate_summary_paths", return_value=[path]
            ):
                reusable = search.load_reusable_result(3)
            self.assertIsNotNone(reusable)
            self.assertFalse(reusable[0]["feasible"])
            self.assertEqual(path.read_bytes(), original)

    def test_output_guard_precedes_solver_or_data_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "F0003"
            run_dir.mkdir()
            marker = run_dir / "old.txt"
            marker.write_text("preserved", encoding="utf-8")
            with patch.object(fixed, "load_data") as loader:
                with self.assertRaises(FileExistsError):
                    fixed.run_one(3, Path(tmp), 100.0, search.P_O)
                loader.assert_not_called()
            self.assertEqual(marker.read_text(encoding="utf-8"), "preserved")

    def test_batch_reads_only_current_profile_price_and_credit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch, "BASE_DIR", Path(tmp)):
            run_dir = batch.scenario_output_dir(6.0, 100.0)
            expected_name = (
                f"po6_c100_{search.FUNDING_TIMING_VERSION}_"
                f"annual{search.LOAN_ANNUAL_INTEREST_RATE:g}"
            )
            self.assertEqual(run_dir.name, expected_name)
            self.assertEqual(run_dir.parent.name, "wom85")
            run_dir.mkdir(parents=True)
            path = run_dir / "optimal_fixed_fleet.json"
            source = {"p_o": 6.0, "credit_limit": 100.0, "best_profit": 1.0}
            path.write_text(json.dumps(source), encoding="utf-8")
            self.assertIsNone(batch.load_scenario_result(6.0, 100.0))
            source["financing_profile"] = search.financing_profile()
            path.write_text(json.dumps(source), encoding="utf-8")
            self.assertIsNone(batch.load_scenario_result(6.0, 100.0))  # Old search without the version/steps.
            source.update(search.search_configuration(100.0, 6.0))
            path.write_text(json.dumps(source), encoding="utf-8")
            self.assertIsNotNone(batch.load_scenario_result(6.0, 100.0))
            old_threshold = copy.deepcopy(source)
            old_threshold["market_profile"].update(lambda_1=5, lambda_2=15, operating_feedback_break_even_fraction=.75)
            path.write_text(json.dumps(old_threshold), encoding="utf-8")
            self.assertIsNone(batch.load_scenario_result(6.0, 100.0))
            source["credit_limit"] = 101.0
            path.write_text(json.dumps(source), encoding="utf-8")
            self.assertIsNone(batch.load_scenario_result(6.0, 100.0))

    def test_search_resume_preserves_config_and_refuses_changed_grid(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(search, "OUTPUT_ROOT", Path(tmp)):
            search.prepare_output_config()
            path = Path(tmp) / "experiment_config.json"
            original = path.read_bytes()
            search.prepare_output_config()
            self.assertEqual(path.read_bytes(), original)
            with patch.object(search, "COARSE_STEP", search.COARSE_STEP + 1):
                with self.assertRaises(FileExistsError):
                    search.prepare_output_config()
            self.assertEqual(path.read_bytes(), original)

    def test_batch_log_does_not_create_solver_directory_or_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch, "BASE_DIR", Path(tmp)), patch.object(
            batch.subprocess, "run", return_value=Mock(returncode=0)
        ) as runner:
            log_path = Path(tmp) / "new_batch" / "po6.log"
            batch.run_one_scenario(6.0, 100.0, log_path)
            self.assertFalse(batch.scenario_output_dir(6.0, 100.0).exists())
            self.assertEqual(runner.call_args.kwargs["env"]["P_O"], "6")
            with self.assertRaises(FileExistsError):
                batch.run_one_scenario(6.0, 100.0, log_path)
            self.assertEqual(runner.call_count, 1)

    def test_batch_preserves_existing_summary_and_marks_failed_process(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(batch, "SUMMARY_CSV", Path(tmp) / "summary.csv"), patch.object(
            batch, "SUMMARY_JSON", Path(tmp) / "summary.json"
        ), patch.object(batch, "load_scenario_result", return_value={
            "p_o": 6.0, "credit_limit": 100.0, "best_profit": 1.0,
            "financing_profile": search.financing_profile(),
        }):
            records = [{"p_o": 6.0, "returncode": 1, "elapsed_sec": 0.0, "log": "log"}]
            rows = batch.summarize_and_save(100.0, records)
            self.assertEqual(rows[0]["status"], "本次失败，已有同口径历史结果")
            original = batch.SUMMARY_JSON.read_bytes()
            with self.assertRaises(FileExistsError):
                batch.summarize_and_save(100.0, records)
            self.assertEqual(batch.SUMMARY_JSON.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
