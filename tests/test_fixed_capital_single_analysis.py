"""Saved 70m search schemas, strict read-only validation and frozen entry loading."""
import copy
import csv
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import fixed_capital_common as common
import fixed_capital_worker as worker
import run_fixed_capital_experiment as experiment
from scripts import analyze_fixed_capital_single as analysis
from tests import test_fixed_capital_worker as worker_tests


ROOT = Path(__file__).resolve().parents[1]


class FixedCapitalSingleAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.batch = Path(self.temporary.name) / "batch"
        self.run = self.batch / "capital_7000"
        self.code, self.tools = self.batch / "code", self.batch / "tools"
        for path in (self.run, self.code / "data", self.tools):
            path.mkdir(parents=True)
        for name in experiment.CORE_FILES + experiment.CONTROL_FILES:
            shutil.copy2(ROOT / name, self.code / name)
        shutil.copy2(ROOT / "scripts/analyze_fixed_capital_single.py", self.tools / "analyze_fixed_capital_experiment.py")
        shutil.copy2(ROOT / "scripts/analyze_fixed_capital_experiment.py", self.tools / "fixed_analysis_reference.py")
        (self.code / "data/real_data.npz").write_bytes(b"offline fixture data never passed to a real optimizer")
        self.fixture = worker_tests.FixedCapitalWorkerTests(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.runtime = self.fixture.runtime()
        self.runtime.config.N_STAGES = 12
        finance = {"funding_timing_version": "lease_upfront_interest_v1", "loan_annual_interest_rate": .03,
                   "loan_period_interest_rate": .0075, "loan_periods_per_year": 4, "gamma": .99,
                   "principal_repayment": False, "revolving_credit": False}
        expected = copy.deepcopy(self.fixture.expected)
        expected.update(n_stages=12, credit_limit=70_000_000., financing_profile=finance,
                        source_sha256={name: common.sha256(self.code / name) for name in experiment.CORE_FILES + experiment.CONTROL_FILES},
                        data_file=str(self.code / "data/real_data.npz"), data_sha256=common.sha256(self.code / "data/real_data.npz"),
                        lease_composition_rule="first_quarter_all_new_then_all_renewed")
        expected["configuration"].update(N_STAGES=12, P_O=10, GAMMA=.99)
        self.expected = expected
        self.case = {"expected": expected, "scenario": {"name": "capital_7000", "credit_limit": 70_000_000., "initial_upper_bound": 2592},
                     "code_directory": str(self.code), "coarse_step": 2592, "near_fraction": .02}
        common.write_json(self.run / "run_manifest.json", self.case)
        candidates = []
        self.summaries = {}
        for fleet in (1, 2, 2592):
            directory = self.run / "candidates" / f"F{fleet:04d}"
            runtime = self.runtime if fleet != 2592 else self.fixture.runtime(return_none=True)
            runtime.config.N_STAGES = 12
            with patch.object(worker, "load_runtime", return_value=runtime):
                summary = worker.run_candidate(fleet, 70_000_000., directory, expected)
            self.summaries[fleet] = summary
            candidates.append({"fixed_fleet": fleet, "feasible": summary["feasible"], "status_tag": summary["status_tag"],
                               "three_year_profit": summary["three_year_profit"], "discounted_profit": summary["discounted_profit"],
                               "candidate_dir": str(directory), "n_stages": len(summary["stage_metrics"]), "phase": "fixture"})
        self.search = experiment.publish_search(self.run, self.case, candidates, {"coarse": [1, 2592], "refine": [2], "edge": []}, "completed_with_unresolved", 0.)
        self.selected = self.run / "candidates" / f"F{self.search['best_fleet']:04d}"
        self.plan = {"scenarios": [{"name": "capital_7000", "credit_limit": 70_000_000., "run_directory": str(self.run)}],
                     "adp_sources": [], "source_sha256": expected["source_sha256"], "data_file": expected["data_file"],
                     "data_sha256": expected["data_sha256"], "code_directory": str(self.code), "configuration": expected["configuration"],
                     "financing_profile": finance, "analysis_script_sha256": common.sha256(self.tools / "analyze_fixed_capital_experiment.py"),
                     "dependencies_sha256": {"tools/fixed_analysis_reference.py": common.sha256(self.tools / "fixed_analysis_reference.py")},
                     "coarse_step": 2592}
        common.write_json(self.batch / "batch_manifest.json", self.plan)

    def test_one_scene_report_has_12_quarters_3_years_no_fabricated_adp(self):
        calls = list(self.fixture.calls)
        result = analysis.analyze(self.batch)
        self.assertEqual(self.fixture.calls, calls)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["adp_comparison_available"])
        self.assertEqual(result["fixed"]["best_fleet"], 1)
        self.assertEqual(result["fixed"]["actual_total_profit_yuan"], self.summaries[1]["three_year_profit"])
        self.assertEqual(result["search_cost"]["solve_attempt_count"], 25)
        self.assertEqual(result["search_cost"]["no_result_attempt_count"], 1)
        self.assertEqual(result["search_cost"]["unresolved_candidate_count"], 1)
        self.assertEqual(sum(row["actual_profit_yuan"] for row in result["annual_metrics"]), result["fixed"]["actual_total_profit_yuan"])
        for filename, count in (("fixed_totals.csv", 1), ("quarterly_metrics.csv", 12), ("annual_metrics.csv", 3), ("search_scan.csv", 3)):
            with common.fs_path(self.batch / "analysis" / filename).open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        audit = common.read_json(self.batch / "analysis/analysis_manifest.json")
        self.assertTrue(audit["no_solver_called"])
        self.assertIn("capital_7000" + os.sep + "candidates" + os.sep + "F0001" + os.sep + "q01.npz", audit["source_files_sha256"])
        report = common.fs_path(self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8")
        for phrase in ("7000万元", "季度0.75%", "最小期初租金预算余量", "近优", "没有7000万元ADP结果", "未搜", "调用墙钟"):
            self.assertIn(phrase, report)
        self.assertFalse((self.batch / "analysis/adp_fixed_comparison.csv").exists())

    def test_frozen_entry_uses_own_helpers_with_foreign_cwd(self):
        foreign = self.batch.parent / "foreign"
        foreign.mkdir()
        for name in ("config.py", "model.py", "gurobipy.py", "fixed_capital_common.py"):
            (foreign / name).write_text("raise AssertionError('foreign core/solver/helper imported')\n", encoding="utf-8")
        process = subprocess.run([sys.executable, "-B", str(self.tools / "analyze_fixed_capital_experiment.py"), "--batch-dir", str(self.batch)],
                                 cwd=foreign, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                                 capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        self.assertTrue((self.batch / "analysis/scenario_summary.json").exists())

    def test_existing_analysis_and_outside_output_are_refused(self):
        analysis.analyze(self.batch)
        before = common.sha256(self.batch / "analysis/brief_report_zh.md")
        with self.assertRaises(FileExistsError):
            analysis.analyze(self.batch)
        self.assertEqual(before, common.sha256(self.batch / "analysis/brief_report_zh.md"))
        with self.assertRaisesRegex(ValueError, "new subdirectory"):
            analysis.analyze(self.batch, self.batch.parent / "elsewhere")

    def test_frozen_core_dependency_and_data_tampering_fail_before_publication(self):
        path = self.code / "model.py"
        original = path.read_bytes()
        path.write_bytes(original + b"\n# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen source"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())
        path.write_bytes(original)
        reference_path = self.tools / "fixed_analysis_reference.py"
        original = reference_path.read_bytes()
        reference_path.write_bytes(original + b"\n# changed\n")
        with self.assertRaisesRegex(ValueError, "Frozen dependency"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_nonselected_candidate_summary_or_quarter_tamper_is_rejected(self):
        directory = self.run / "candidates/F0002"
        summary = copy.deepcopy(self.summaries[2])
        summary["stage_metrics"][0]["interest_paid"] += 10
        common.write_json(directory / "fixed_fleet_summary.json", summary)
        with self.assertRaisesRegex(ValueError, "interest"):
            analysis.analyze(self.batch)
        common.write_json(directory / "fixed_fleet_summary.json", self.summaries[2])
        quarter = common.read_json(directory / "q01.json")
        quarter["wom_o_post"] += .123456
        common.write_json(directory / "q01.json", quarter)
        with self.assertRaisesRegex(ValueError, "committed quarter"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_nonselected_capsule_and_attempt_tamper_are_rejected(self):
        directory = self.run / "candidates/F0002"
        capsule = directory / "q01.npz"
        original = capsule.read_bytes()
        capsule.write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "capsule fingerprint"):
            analysis.analyze(self.batch)
        capsule.write_bytes(original)
        attempt = directory / self.summaries[2]["stage_metrics"][0]["solve_attempt_file"]
        item = common.read_json(attempt)
        item["wall_seconds"] += 7
        common.write_json(attempt, item)
        with self.assertRaisesRegex(ValueError, "attempt fingerprint"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_wrong_credit_or_adp_invention_is_rejected(self):
        changed = copy.deepcopy(self.plan)
        changed["scenarios"][0]["credit_limit"] = 30_000_000
        common.write_json(self.batch / "batch_manifest.json", changed)
        with self.assertRaisesRegex(ValueError, "7000"):
            analysis.analyze(self.batch)
        changed = copy.deepcopy(self.plan)
        changed["adp_sources"] = [{"name": "fabricated_70m"}]
        common.write_json(self.batch / "batch_manifest.json", changed)
        with self.assertRaisesRegex(ValueError, "fabricated ADP"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_scan_coverage_and_ranking_cannot_be_published_from_flat_profits(self):
        changed = copy.deepcopy(self.search)
        changed["evaluated_candidates"][1]["three_year_profit"] += 1_000_000
        common.write_json(self.run / "search_result.json", changed)
        with self.assertRaisesRegex(ValueError, "authenticated scan"):
            analysis.analyze(self.batch)
        changed = copy.deepcopy(self.search)
        changed["search_scope"]["unsearched_fleets"] = []
        common.write_json(self.run / "search_result.json", changed)
        with self.assertRaisesRegex(ValueError, "coverage"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_partial_requires_explicit_flag_and_reports_actual_status(self):
        changed = copy.deepcopy(self.search)
        changed["status"] = "error"
        common.write_json(self.run / "search_result.json", changed)
        with self.assertRaisesRegex(ValueError, "explicit --partial"):
            analysis.analyze(self.batch)
        result = analysis.analyze(self.batch, allow_partial=True)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["fixed"]["search_status"], "error")
        self.assertIn("当前中断，搜索未完成", common.fs_path(self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8"))

    def test_incomplete_attempt_cost_is_a_lower_bound_not_zero_cost_success(self):
        directory = self.run / "candidates/F2592"
        common.write_json(directory / "attempt_interrupted.json", {
            "status": "started", "stage": 1, "fixed_fleet": 2592, "credit_limit": 70_000_000.,
            "provenance": self.expected, "outcome_unknown_if_interrupted": True})
        summary = copy.deepcopy(self.summaries[2592])
        summary.update(worker._attempt_statistics(directory, [], self.expected, 2592, 70_000_000.))
        common.write_json(directory / "fixed_fleet_summary.json", summary)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["search_cost"]["solve_attempt_count"], 26)
        self.assertEqual(result["search_cost"]["incomplete_attempt_count"], 1)
        self.assertTrue(result["search_cost"]["wall_time_is_lower_bound"])
        self.assertIn("未完调用时长未知", common.fs_path(self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8"))

    def test_unaffordability_cannot_be_claimed_for_an_affordable_empty_prefix(self):
        directory = self.run / "candidates/F2592"
        summary = copy.deepcopy(self.summaries[2592])
        summary.update(status_tag="budget_precheck_infeasible", feasible=False,
                       failure={"stage": 1, "reason": "canonical_lease_exceeds_available_budget",
                                "proof_scope": "lease_unaffordable_given_committed_myopic_prefix",
                                "minimum_lease_cost": 2592 * 27000, "available_budget": 70_000_000.})
        common.write_json(directory / "fixed_fleet_summary.json", summary)
        search = copy.deepcopy(self.search)
        search["evaluated_candidates"][2].update(status_tag="budget_precheck_infeasible", feasible=False)
        search["search_scope"]["unresolved_fleets"] = []
        common.write_json(self.run / "search_result.json", search)
        with self.assertRaisesRegex(ValueError, "does not prove unaffordability"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_completed_search_requires_all_its_declared_scan_points(self):
        search = copy.deepcopy(self.search)
        search["search_scope"]["refinement_grid"].append(3)
        common.write_json(self.run / "search_result.json", search)
        with self.assertRaisesRegex(ValueError, "declared scan/refinement"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_unindexed_interrupted_candidate_cost_is_included_in_explicit_partial(self):
        directory = self.run / "candidates/F0003"
        runtime = self.fixture.runtime(return_none=True)
        runtime.config.N_STAGES = 12
        with patch.object(worker, "load_runtime", return_value=runtime):
            worker.run_candidate(3, 70_000_000., directory, self.expected)
        with self.assertRaisesRegex(ValueError, "Unindexed candidate"):
            analysis.analyze(self.batch)
        result = analysis.analyze(self.batch, allow_partial=True)
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["search_cost"]["solve_attempt_count"], 26)
        self.assertEqual(result["search_cost"]["unindexed_candidate_count"], 1)
        self.assertTrue(result["search_cost"]["declared_search_coverage_is_partial"])
        self.assertEqual(result["fixed"]["search_status"], "completed_with_unresolved")

    def test_worker_unresolved_and_parent_error_are_retained_separately(self):
        directory = self.run / "candidates/F0003"
        runtime = self.fixture.runtime()
        runtime.config.N_STAGES = 12

        def fail(*args, **kwargs):
            raise RuntimeError("mock optimizer failure after attempt was recorded")

        runtime.optimizer_class.solve = fail
        with patch.object(worker, "load_runtime", return_value=runtime):
            with self.assertRaisesRegex(RuntimeError, "mock optimizer failure"):
                worker.run_candidate(3, 70_000_000., directory, self.expected)
        search = copy.deepcopy(self.search)
        search["evaluated_candidates"].append({"fixed_fleet": 3, "status_tag": "error", "feasible": False,
            "three_year_profit": None, "discounted_profit": None, "candidate_dir": str(directory), "n_stages": 0})
        search["search_scope"]["evaluated_fleets"].insert(2, 3)
        search["search_scope"]["unsearched_fleets"].remove(3)
        search["search_scope"]["unresolved_fleets"].append(3)
        search["search_scope"]["refinement_grid"].append(3)
        common.write_json(self.run / "search_result.json", search)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["search_cost"]["exception_attempt_count"], 1)
        with common.fs_path(self.batch / "analysis/search_scan.csv").open(encoding="utf-8-sig", newline="") as stream:
            failed = next(row for row in csv.DictReader(stream) if int(row["fixed_fleet"]) == 3)
        self.assertEqual(failed["status_tag"], "error")
        self.assertEqual(failed["candidate_summary_status_tag"], "unresolved")


if __name__ == "__main__":
    unittest.main()
