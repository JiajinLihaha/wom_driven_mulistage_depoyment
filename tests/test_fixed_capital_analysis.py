"""Offline analysis of the actual new worker/search schemas; no real optimizer."""
import copy
import csv
import importlib.util
import json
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
from scripts import analyze_fixed_capital_experiment as analysis
from tests import test_fixed_capital_worker as worker_tests


ROOT = Path(__file__).resolve().parents[1]


class FixedCapitalAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.batch = self.root / "batch"
        self.run = self.batch / "capital_500"
        self.run.mkdir(parents=True)
        self.fixture = worker_tests.FixedCapitalWorkerTests(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.runtime = self.fixture.runtime()
        self.runtime.config.N_STAGES = 12
        self.finance = {"funding_timing_version": "lease_upfront_interest_v1", "loan_annual_interest_rate": .03,
                        "loan_period_interest_rate": .0075, "loan_periods_per_year": 4, "gamma": .99,
                        "principal_repayment": False, "revolving_credit": False}
        self.expected = copy.deepcopy(self.fixture.expected)
        self.expected.update(n_stages=12, financing_profile=self.finance,
                             lease_composition_rule="first_quarter_all_new_then_all_renewed")
        self.expected["configuration"]["N_STAGES"] = 12
        self.expected["credit_limit"] = 5_000_000
        common.write_json(self.run / "run_manifest.json", {"expected": self.expected, "scenario": {
            "name": "capital_500", "credit_limit": 5_000_000, "initial_upper_bound": 185}, "coarse_step": 50, "near_fraction": .02})
        self.candidate_dir = self.run / "candidates" / "F0002"
        with patch.object(worker, "load_runtime", return_value=self.runtime):
            self.summary = worker.run_candidate(2, 5_000_000, self.candidate_dir, self.expected)
        candidate = {"fixed_fleet": 2, "feasible": True, "status_tag": "completed_feasible",
                     "three_year_profit": self.summary["three_year_profit"], "discounted_profit": self.summary["discounted_profit"],
                     "candidate_dir": str(self.candidate_dir), "n_stages": 12}
        unresolved = {"fixed_fleet": 50, "feasible": None, "status_tag": "unresolved", "three_year_profit": None,
                      "candidate_dir": str(self.run / "candidates/F0050"), "n_stages": 3}
        manifest = common.read_json(self.run / "run_manifest.json")
        self.search = experiment.publish_search(self.run, manifest, [candidate, unresolved],
                                                {"coarse": [1, 50, 100, 150, 185], "refine": [2]}, "completed_with_unresolved", 0.)
        self.adp = self.root / "saved_adp"
        self.adp.mkdir()
        rows = []
        for i, r in enumerate(self.summary["stage_metrics"]):
            row = copy.deepcopy(r)
            row.update(stage=i, objective=r["current_profit"], fleet_size=r["fleet"], budget=r["budget_before"],
                       proxy_objective=1e12, solve_time=r["solve_time_sec"])
            rows.append(row)
        selection = {"selected_phase": "train", "selected_iteration": 13, "selected_total_profit": self.summary["three_year_profit"],
                     "reevaluation_status": "completed", "financing": {**self.finance, "credit_limit": 5_000_000}}
        self.adp_manifest = {"scenario": {"credit_limit": 5_000_000, "p_o": 10.}, "financing": self.finance,
                             "data_sha256": "fixture-data", "source_sha256": {key: "fixture-"+key for key in analysis.CORE},
                             "resources": {"gurobi_threads_per_scenario": 6}}
        common.write_json(self.adp / "run_manifest.json", self.adp_manifest)
        common.write_json(self.adp / "run_state.json", {"status": "completed", "selected_results_dir": str(self.adp)})
        common.write_json(self.adp / "adp_policy_selection.json", selection)
        common.write_json(self.adp / "run_stage_records.json", {"forwards": [{"phase_label": "train", "iteration": 13, "stage_records": rows}],
                         "final_selected": rows, "selection": selection})
        common.write_json(self.adp / "adp_funding_summary.json", self.summary["funding"])
        self.source = {"name": "capital_500", "credit_limit": 5_000_000, "run_directory": str(self.adp), "prefix": "adp",
                       "source_files_sha256": {name: common.sha256(self.adp/name) for name in (
                           "run_manifest.json", "run_stage_records.json", "adp_policy_selection.json", "adp_funding_summary.json")}}
        self.plan = {"scenarios": [{"name": "capital_500", "credit_limit": 5_000_000, "run_directory": str(self.run)}],
                     "adp_sources": [self.source], "source_sha256": self.adp_manifest["source_sha256"], "data_sha256": "fixture-data"}
        common.write_json(self.batch / "batch_manifest.json", self.plan)

    def test_actual_worker_and_search_schema_analyze_without_solving(self):
        calls = list(self.fixture.calls)
        result = analysis.analyze(self.batch)
        self.assertEqual(self.fixture.calls, calls)
        self.assertEqual(result["status"], "completed")
        fixed = result["scenarios"][0]["fixed"]
        self.assertEqual(fixed["actual_total_profit_yuan"], self.summary["three_year_profit"])
        self.assertEqual(fixed["discounted_total_profit_yuan"], self.summary["discounted_profit"])
        self.assertEqual(fixed["search_status"], "completed_with_unresolved")
        self.assertEqual(fixed["selected_candidate_solve_attempt_count"], self.summary["solve_attempt_count"])
        self.assertEqual(fixed["selected_candidate_total_solve_wall_time_sec"], self.summary["total_solver_wall_time_sec"])
        self.assertEqual(fixed["selected_candidate_wall_time_is_lower_bound"], self.summary["total_solve_time_is_lower_bound"])
        self.assertEqual(fixed["selected_path_gurobi_runtime_sec"], self.summary["selected_path_gurobi_runtime_sec"])
        self.assertEqual(result["scenarios"][0]["comparison"]["unresolved_fleet_count"], 1)
        self.assertTrue(result["scenarios"][0]["comparison"]["research_core_hashes_match"])
        self.assertFalse(result["scenarios"][0]["comparison"]["same_lease_composition_restriction"])
        with common.fs_path(self.batch / "analysis/quarterly_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 24)
        self.assertEqual(float(rows[0]["wom_o_post"]), self.summary["stage_metrics"][0]["wom_o_post"])
        self.assertEqual(float(rows[0]["total_served_representative_day"]), 1.)
        self.assertEqual(fixed["sum_representative_day_served"], 12.)
        self.assertNotEqual(result["scenarios"][0]["adp"]["actual_total_profit_yuan"], 12e12)
        report = common.fs_path(self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8")
        self.assertIn("全续租", report)
        self.assertIn("未解决", report)
        self.assertIn("累计实际提款", report)
        self.assertIn("期末未提额度", report)
        self.assertIn("累计付息", report)
        self.assertIn("最小期初租金预算余量", report)
        self.assertIn("折扣利润", report)
        self.assertIn("服务率", report)
        self.assertIn("调用墙钟", report)
        self.assertIn("Gurobi Runtime", report)

    def test_frozen_tools_use_batch_code_helper_with_foreign_cwd(self):
        tools, code, foreign = self.batch / "tools", self.batch / "code", self.root / "foreign"
        tools.mkdir(); code.mkdir(); foreign.mkdir()
        shutil.copy2(ROOT / "scripts/analyze_fixed_capital_experiment.py", tools)
        shutil.copy2(ROOT / "fixed_capital_common.py", code)
        (foreign / "fixed_capital_common.py").write_text("raise AssertionError('foreign helper must never load')\n", encoding="utf-8")
        (foreign / "config.py").write_text("raise AssertionError('config must never import')\n", encoding="utf-8")
        command = [sys.executable, "-B", str(tools / "analyze_fixed_capital_experiment.py"), "--batch-dir", str(self.batch)]
        env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
        result = subprocess.run(command, cwd=foreign, env=env, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(common.read_json(self.batch / "analysis/analysis_manifest.json")["no_solver_called"])
        self.assertEqual(common.sha256(code / "fixed_capital_common.py"), common.sha256(ROOT / "fixed_capital_common.py"))

    def test_frozen_tools_missing_own_helper_fail_closed(self):
        tools = self.batch / "tools"
        tools.mkdir()
        shutil.copy2(ROOT / "scripts/analyze_fixed_capital_experiment.py", tools)
        result = subprocess.run([sys.executable, "-B", str(tools / "analyze_fixed_capital_experiment.py"), "--batch-dir", str(self.batch)],
                                cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                                capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing experiment-owned read-only helper", result.stderr)
        self.assertFalse((self.batch / "analysis").exists())

    def test_interest_tamper_prevents_pair_publication(self):
        summary = copy.deepcopy(self.summary)
        summary["stage_metrics"][1]["interest_paid"] += 10.
        common.write_json(self.candidate_dir / "fixed_fleet_summary.json", summary)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed_with_validation_errors")
        self.assertFalse(result["scenarios"][0]["valid"])
        self.assertNotIn("fixed", result["scenarios"][0])

    def test_capsule_hash_or_metadata_alias_tamper_rejected(self):
        summary = copy.deepcopy(self.summary)
        summary["stage_metrics"][0]["stage_capsule_sha256"] = "conflicting-alias"
        common.write_json(self.candidate_dir / "fixed_fleet_summary.json", summary)
        with self.assertRaisesRegex(ValueError, "aliases"):
            analysis.read_fixed(self.plan["scenarios"][0])
        common.write_json(self.candidate_dir / "fixed_fleet_summary.json", self.summary)
        common.fs_path(self.candidate_dir / "q01.npz").write_bytes(b"corrupted")
        with self.assertRaisesRegex(ValueError, "hash"):
            analysis.read_fixed(self.plan["scenarios"][0])

    def test_changed_captured_adp_and_existing_analysis_are_preserved(self):
        source = self.adp / "adp_funding_summary.json"
        original = common.fs_path(source).read_bytes()
        common.write_json(source, {"different": True})
        with self.assertRaisesRegex(ValueError, "Captured ADP source changed"):
            analysis.read_adp(self.plan["adp_sources"][0])
        common.fs_path(source).write_bytes(original)
        analysis.analyze(self.batch)
        report = common.fs_path(self.batch / "analysis/brief_report_zh.md").read_bytes()
        with self.assertRaises(FileExistsError):
            analysis.analyze(self.batch)
        self.assertEqual(common.fs_path(self.batch / "analysis/brief_report_zh.md").read_bytes(), report)

    def test_wrong_selected_fleet_or_higher_completed_scan_record_is_rejected(self):
        search = copy.deepcopy(self.search)
        search["evaluated_candidates"].append({"fixed_fleet": 3, "status_tag": "completed_feasible", "feasible": True,
                                               "three_year_profit": self.summary["three_year_profit"] + 1000.})
        common.write_json(self.run / "search_result.json", search)
        with self.assertRaisesRegex(ValueError, "highest"):
            analysis.read_fixed(self.plan["scenarios"][0])


if __name__ == "__main__":
    unittest.main()
