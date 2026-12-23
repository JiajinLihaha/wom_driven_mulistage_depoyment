"""Four saved ADP price scenes; entirely offline fixtures, no research imports."""
import copy
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from scripts import analyze_po_parallel_experiment as analysis

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    analysis._fs(path).parent.mkdir(parents=True, exist_ok=True)
    analysis._fs(path).write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def trajectory(price, iteration):
    cash, remaining, debt, interest_total, own, rival = 0., analysis.CREDIT, 0., 0., 0., 0.
    rows = []
    improvement = min(iteration, 9) * 10 - max(iteration - 9, 0) * 50
    for stage in range(12):
        renewed, new = (0, 1) if stage == 0 else (1, 0)
        lease = 90 * (240 * renewed + 300 * new)
        lease_draw = max(lease - cash, 0.)
        interest = (debt + lease_draw) * .0075
        operating = 60000. + price * 500 + improvement
        before_interest = operating - lease
        profit = before_interest - interest
        opening = cash + remaining
        row = {"stage": stage, "fleet_size": 1, "r_cont": renewed, "r_new": new, "total_lease_cost": lease,
               "wom_pre": own, "wom_o_pre": rival, "wom_post": own + .11111111111, "wom_o_post": rival + price * .0123456789,
               "cash_before": cash, "remaining_credit_before": remaining, "outstanding_principal_before": debt,
               "budget": opening, "cash_after_lease": cash + lease_draw - lease, "lease_draw": lease_draw,
               "operating_draw": 0., "credit_draw": lease_draw, "interest_paid": interest,
               "objective": profit, "profit_before_interest": before_interest, "operating_profit_before_lease": operating,
               "cash_after": cash + lease_draw + profit, "remaining_credit_after": remaining - lease_draw,
               "outstanding_principal_after": debt + lease_draw, "cumulative_credit_draw": debt + lease_draw,
               "cumulative_interest_paid": interest_total + interest,
               "total_demand": 95. + price, "total_served": 90. + price, "total_unmet": 5., "avg_price": 6. + price * .1,
               "status": "OPTIMAL", "mip_gap": .01, "proxy_objective": profit + 50000., "obj_bound": profit + 50100.,
               "absolute_gap": 100., "objective_offset": 100000., "mip_gap_basis": "variable_objective", "solve_time": .1,
               "wom_bin": 0, "wom_marginal_value": 0.}
        rows.append(row)
        cash, remaining, debt = row["cash_after"], row["remaining_credit_after"], row["outstanding_principal_after"]
        own, rival, interest_total = row["wom_post"], row["wom_o_post"], row["cumulative_interest_paid"]
    funding = {"funding_timing_version": "lease_upfront_interest_v1", "annual_interest_rate": .03, "periods_per_year": 4,
               "loan_period_interest_rate": .0075, "credit_limit_total": analysis.CREDIT, "total_draw": debt,
               "outstanding_principal": debt, "total_interest": interest_total, "final_cash": cash,
               "final_remaining_credit": remaining}
    return rows, funding


class PoParallelAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.batch = Path(self.temporary.name) / "batch"
        self.code, self.tools = self.batch / "code_snapshot", self.batch / "tool_snapshot"
        self.code.mkdir(parents=True); self.tools.mkdir()
        for name in ("config.py", "model.py", "value_function.py"):
            (self.code / name).write_text("# offline frozen source, never imported\n", encoding="utf-8")
        (self.batch / "data_snapshot").mkdir()
        data = self.batch / "data_snapshot/real_data.npz"
        data.write_bytes(b"offline fixture data, never loaded by analysis")
        shutil.copy2(ROOT / "scripts/analyze_baseline_run.py", self.tools / "baseline_analysis_reference.py")
        shutil.copy2(ROOT / "scripts/analyze_po_parallel_experiment.py", self.tools)
        source_hashes = {path.name: analysis._sha(path) for path in self.code.iterdir()}
        self.plan = {"batch_id": "offline_po_four", "source_dir": str(self.code), "source_sha256": source_hashes,
                     "data_file": str(data), "data_sha256": analysis._sha(data), "financing": analysis.FINANCING,
                     "dependencies_sha256": {"tool_snapshot/baseline_analysis_reference.py": analysis._sha(self.tools / "baseline_analysis_reference.py"),
                                              "tool_snapshot/analyze_po_parallel_experiment.py": analysis._sha(self.tools / "analyze_po_parallel_experiment.py")},
                     "scenario_configuration": {}, "scenarios": []}
        self.scene_records = {}
        for price in analysis.PRICES:
            name, run = f"po_{price}", self.batch / f"po_{price}"
            run.mkdir()
            config = {"P_O": float(price), "ADP_CREDIT_LIMIT": analysis.CREDIT, "N_STAGES": 12, "GAMMA": .99,
                      "LOAN_ANNUAL_INTEREST_RATE": .03, "LOAN_PERIOD_INTEREST_RATE": .0075, "LOAN_PERIODS_PER_YEAR": 4,
                      "FUNDING_TIMING_VERSION": "lease_upfront_interest_v1", "DAYS_PER_STAGE": 90, "C_LEASE_BASE": 300.,
                      "LEASE_RENEWAL_RATE": .8, "GUROBI_THREADS": 6, "N_ADP_ITER": 30, "WOM_DECAY_RATE": .1,
                      "VF_PROJECTION_WEIGHTING": "width_weighted"}
            self.plan["scenario_configuration"][name] = config
            self.plan["scenarios"].append({"name": name, "p_o": float(price), "credit_limit": analysis.CREDIT, "configuration": config})
            write(run / "run_manifest.json", {"scenario": {"name": name, "p_o": float(price), "credit_limit": analysis.CREDIT},
                  "configuration": config, "source_dir": str(self.code), "source_sha256": source_hashes,
                  "data_file": str(data), "data_sha256": self.plan["data_sha256"], "financing": analysis.FINANCING, "file_prefix": "adp"})
            (run / "adp_config.txt").write_text("".join(f"{key} = {value!r}\n" for key, value in config.items()), encoding="utf-8")
            actual_finance = {**analysis.FINANCING, "credit_limit": analysis.CREDIT, "principal_repayment": "none", "credit_revolving": False}
            write(run / "adp_financing_config.json", actual_finance)
            forwards = []
            for iteration in range(1, 14):
                rows, funding = trajectory(price, iteration)
                forwards.append({"iteration": iteration, "phase_label": "train", "total_profit": sum(r["objective"] for r in rows),
                                 "stage_records": rows, "wall_time": 1.})
            selected = forwards[8]
            rows, funding = trajectory(price, 9)
            self.scene_records[name] = rows
            selection = {"selected_iteration": 9, "selected_phase": "train", "selected_total_profit": selected["total_profit"],
                         "reevaluation_status": "skipped_mock", "financing": actual_finance}
            stop = {"iteration": 13, "reason": "declining_plateau", "rotation_complete": True, "active_bins_ready": True,
                    "bellman_convergence_claimed": False}
            write(run / "run_stage_records.json", {"forwards": forwards, "logs": [], "final_selected": rows, "selection": selection})
            write(run / "adp_policy_selection.json", selection)
            write(run / "adp_funding_summary.json", funding)
            write(run / "run_state.json", {"status": "completed", "selected_results_dir": str(run), "training_stop_diagnostic": stop,
                                            "solve_count": 1000 + price, "elapsed_seconds": 100. + price})
            write(run / "adp_rollout_training_diagnostics.json", {"stop": stop, "updates": [{"iteration": 1,
                  "updates": [{"stage": 0, "omega": 0, "raw_target_slope": -10., "smoothed_slope": 5., "projected_slope": 8.}]}]})
            vf_lines = []
            for stage in range(12):
                vf_lines += [f"=== 阶段 {stage} Family VFA ===", f"  [ω=0] 断点范围: [0, {'.5' if stage == 0 else '100'}], 段数: 1, 已真实初始化: True"]
            (run / "adp_value_functions_final.txt").write_text("\n".join(vf_lines), encoding="utf-8")
            with (run / "adp_rollout_all_stages.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                fields = ["round", "policy_mode", "stage_idx", "candidate_fleet", "continuation_value", "vf_continuation_value", "current_wom_reward", "current_profit", "full_rollout_value"]
                writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
                for label in ("A", "B"):
                    for fleet, value in ((1, 10.), (2, 12.), (3, 20.)):
                        writer.writerow({"round": label, "policy_mode": "frozen", "stage_idx": 0, "candidate_fleet": fleet,
                            "continuation_value": value, "vf_continuation_value": value, "current_wom_reward": 0.,
                            "current_profit": 100., "full_rollout_value": 100. + .99 * value})
            write(run / "scenario_result.json", {"scenario": name, "p_o": float(price), "credit_limit_yuan": analysis.CREDIT,
                  "status": "completed_ADP", "integrity_error": None, "successful_training_forwards": 13,
                  "selected_phase": "train", "selected_iteration": 9, "actual_total_profit_yuan": selected["total_profit"],
                  "discounted_total_profit_yuan": sum(.99**r["stage"] * r["objective"] for r in rows),
                  "total_credit_draw_yuan": funding["total_draw"], "total_interest_yuan": funding["total_interest"],
                  "final_cash_yuan": funding["final_cash"], "final_remaining_credit_yuan": funding["final_remaining_credit"]})
        self.plan["configuration"] = self.plan["scenarios"][0]["configuration"]
        write(self.batch / "batch_manifest.json", self.plan)

    def test_four_prices_exact_finance_best_last_and_scientific_diagnostics(self):
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed")
        self.assertFalse(result["historical_po10_is_controlled_pair"])
        self.assertTrue(result["no_solver_or_pickle_loaded"])
        for filename, count in (("scenario_metrics.csv", 4), ("quarterly_metrics.csv", 48), ("annual_metrics.csv", 12), ("training_iterations.csv", 52)):
            with analysis._fs(self.batch / "analysis" / filename).open(encoding="utf-8-sig", newline="") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), count)
        for row in result["results"]:
            self.assertEqual(row["credit_limit_yuan"], analysis.CREDIT)
            self.assertEqual(row["selected_iteration"], 9)
            self.assertEqual(row["complete_train_count"], 13)
            self.assertGreater(row["last_below_best_yuan"], 0)
            self.assertEqual(row["stop_reason"], "declining_plateau")
            self.assertTrue(row["selected_tail_extrapolation_observed"])
            detail = result["scenario_diagnostics"][row["scenario"]]
            self.assertEqual(detail["A_B_projection_distortion"]["A"]["positive_domain_raw_nonconcave_curve_count"], 1)
            self.assertEqual(detail["local_slope_updates"][0]["raw_target_slope"], -10.)
            self.assertFalse(detail["selected_VF_evidence"]["selected_active_bins_full_samples_certified"])
        brief = (self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8")
        self.assertIn("5000万元", brief)
        self.assertIn("名义年利率3%", brief)
        self.assertIn("历史po10", brief)
        self.assertIn("不是Bellman收敛", brief)

    def test_one_failed_or_tampered_scene_preserves_other_three(self):
        path = self.batch / "po_8/run_manifest.json"
        changed = analysis._read(path)
        changed["scenario"]["credit_limit"] = 5_000_000
        write(path, changed)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["errors"][0]["scenario"], "po_8")
        with (self.batch / "analysis/quarterly_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 36)
        self.assertNotIn("po_8", {row["scenario"] for row in rows})

    def test_illegal_selected_results_directory_never_reads_another_scene(self):
        path = self.batch / "po_6/run_state.json"
        state = analysis._read(path)
        state["selected_results_dir"] = str(self.batch / "po_8")
        write(path, state)
        result = analysis.analyze(self.batch)
        self.assertFalse(result["results"][0]["valid"])
        self.assertIn("escaped", result["errors"][0]["error"])
        self.assertEqual(sum(row["valid"] for row in result["results"]), 3)

    def test_all_training_forward_finance_is_checked_not_only_selected(self):
        path = self.batch / "po_12/run_stage_records.json"
        payload = analysis._read(path)
        payload["forwards"][0]["stage_records"][3]["interest_paid"] += 10.
        write(path, payload)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertEqual(result["errors"][0]["scenario"], "po_12")

    def test_saved_wom_or_selection_source_tamper_cannot_publish_profit(self):
        path = self.batch / "po_14/run_stage_records.json"
        payload = analysis._read(path)
        payload["final_selected"][0]["wom_o_post"] += 1.
        write(path, payload)
        result = analysis.analyze(self.batch)
        self.assertFalse(next(row for row in result["results"] if row["scenario"] == "po_14")["valid"])
        self.assertEqual(len(result["errors"]), 1)

    def test_changed_shared_source_or_reference_fails_before_outputs(self):
        path = self.code / "model.py"
        original = path.read_bytes(); path.write_bytes(original + b"# changed\n")
        with self.assertRaisesRegex(ValueError, "Shared frozen source hash"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())
        path.write_bytes(original)
        reference = self.tools / "baseline_analysis_reference.py"
        reference.write_bytes(reference.read_bytes() + b"\n# changed\n")
        with self.assertRaisesRegex(ValueError, "dependency differs"):
            analysis.analyze(self.batch)

    def test_configuration_difference_beyond_competitor_price_is_rejected(self):
        changed = copy.deepcopy(self.plan)
        changed["scenario_configuration"]["po_8"]["GUROBI_THREADS"] = 7
        changed["scenarios"][1]["configuration"]["GUROBI_THREADS"] = 7
        write(self.batch / "batch_manifest.json", changed)
        with self.assertRaisesRegex(ValueError, "beyond competitor price"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_frozen_reference_loading_has_no_foreign_research_imports(self):
        foreign = self.batch.parent / "foreign"
        foreign.mkdir()
        for name in ("config.py", "model.py", "gurobipy.py", "pickle.py"):
            (foreign / name).write_text("raise AssertionError('no research/solver/pickle imports')\n", encoding="utf-8")
        result = subprocess.run([sys.executable, "-B", str(self.tools / "analyze_po_parallel_experiment.py"), "--batch-dir", str(self.batch)],
                                cwd=foreign, env={**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                                capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue((self.batch / "analysis/scenario_summary.json").exists())

    def test_existing_analysis_is_preserved_and_outputs_cannot_escape_batch(self):
        analysis.analyze(self.batch)
        digest = analysis._sha(self.batch / "analysis/brief_report_zh.md")
        with self.assertRaises(FileExistsError):
            analysis.analyze(self.batch)
        self.assertEqual(analysis._sha(self.batch / "analysis/brief_report_zh.md"), digest)
        with self.assertRaisesRegex(ValueError, "new subdirectory"):
            analysis.analyze(self.batch, self.batch.parent / "outside")

    def test_verified_recovery_reads_owned_selected_directory_and_marks_partial(self):
        run = self.batch / "po_6"
        recovery = run / "recovery"
        recovery.mkdir()
        for filename in ("adp_config.txt", "adp_financing_config.json", "adp_policy_selection.json", "adp_funding_summary.json", "adp_value_functions_final.txt"):
            shutil.copy2(run / filename, recovery / filename)
        payload = analysis._read(run / "run_stage_records.json")
        write(recovery / "run_stage_records.json", {"forwards": [], "final_selected": payload["final_selected"]})
        state = analysis._read(run / "run_state.json")
        state.update(status="error_recovered", selected_results_dir=str(recovery))
        write(run / "run_state.json", state)
        collected = analysis._read(run / "scenario_result.json")
        collected.update(status="failed_recovered", worker_status="error_recovered")
        write(run / "scenario_result.json", collected)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        recovered = result["results"][0]
        self.assertTrue(recovered["valid"])
        self.assertFalse(recovered["complete_ADP_training"])
        self.assertEqual(recovered["selected_results_directory"], str(recovery.resolve()))
        self.assertIn("训练未正常完成", (self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8"))

    def test_greedy_only_is_never_labeled_completed_adp(self):
        run = self.batch / "po_8"
        payload = analysis._read(run / "run_stage_records.json")
        best = copy.deepcopy(payload["forwards"][8])
        best.update(iteration=0, phase_label="greedy_init")
        selection = analysis._read(run / "adp_policy_selection.json")
        selection.update(selected_iteration=0, selected_phase="greedy_init")
        write(run / "adp_policy_selection.json", selection)
        write(run / "run_stage_records.json", {"forwards": [best], "final_selected": best["stage_records"], "selection": selection})
        collected = analysis._read(run / "scenario_result.json")
        collected.update(status="baseline_only", successful_training_forwards=0, selected_iteration=0, selected_phase="greedy_init")
        write(run / "scenario_result.json", collected)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        row = next(r for r in result["results"] if r["scenario"] == "po_8")
        self.assertTrue(row["valid"])
        self.assertTrue(row["baseline_only"])
        self.assertFalse(row["complete_ADP_training"])
        self.assertEqual(row["complete_train_count"], 0)
        self.assertIn("只有完整贪心兜底", (self.batch / "analysis/brief_report_zh.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
