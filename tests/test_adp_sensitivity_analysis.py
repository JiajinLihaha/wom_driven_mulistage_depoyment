"""Offline saved-result fixtures; no optimizer, research import, or policy pickle."""
import copy
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

from scripts import analyze_adp_sensitivity_experiment as analysis
from scripts import analyze_wom_ablation_experiment as reference

_spec = importlib.util.spec_from_file_location("_wom_analysis_fixture_helpers",
    Path(__file__).with_name("test_wom_ablation_analysis.py"))
fixture = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fixture)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


class AdpSensitivityAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.batch = self.root / "new"
        self.old = self.root / "old"
        self.batch.mkdir(); self.old.mkdir()
        self.configuration = {**fixture.CONFIGURATION, "ADP_CREDIT_LIMIT": 30000000,
            "GUROBI_THREADS": 6, "N_ADP_ITER": 30, "MIN_INITIAL_FLEET": 1}
        self.finance = {**fixture.PROFILE, "principal_repayment": False, "revolving_credit": False,
                        "gamma_usage": "value_function_training_only", "value_function_gamma": .99}
        for batch in (self.batch, self.old):
            (batch / "c").mkdir(); (batch / "t").mkdir()
            for filename in analysis.RESEARCH_FILES:
                (batch / "c" / filename).write_text("# saved fixture: never imported\n", encoding="utf-8")
            (batch / "c/model.py").write_text("class StageOptimizer:\n    OD_ACTIVE_THRESHOLD = 0.5\n", encoding="utf-8")
            (batch / "c/data.npz").write_bytes(b"Dataset fingerprint only; never loaded")
            (batch / "t/worker.py").write_text("# saved worker fingerprint only\n", encoding="utf-8")
        shutil.copyfile(reference.__file__, self.batch / "t/wom_analysis_reference.py")
        shutil.copyfile(analysis.__file__, self.batch / "t/analyzer.py")
        self.plan = self.common(self.batch)
        self.plan.update(batch_id="offline_ten", max_parallel=2, threads_per_worker=6,
            blas_threads_per_worker=1, analysis_script=str(self.batch / "t/analyzer.py"),
            analysis_sha256=analysis.sha256(analysis.__file__),
            analysis_dependencies_sha256={"wom_analysis_reference.py": analysis.REFERENCE_ANALYSIS_SHA256}, scenarios=[])
        for name, (series, credit, po) in analysis.CASES.items():
            scene = self.scene(self.batch / name, name, credit, po, series)
            self.plan["scenarios"].append(scene)
            self.save_run(self.batch, self.plan, scene)
        old_plan = self.common(self.old)
        old_plan["batch_id"] = "offline_reference"
        old_scene = self.scene(self.old / "ao", "adp_wom_on", 30000000, 10., "capital")
        old_plan["scenarios"] = [old_scene]
        self.save_run(self.old, old_plan, old_scene)
        write(self.old / "batch_manifest.json", old_plan)
        run = self.old / "ao"
        self.plan["baseline_reference"] = {"run_directory": str(run), "batch_manifest": str(self.old / "batch_manifest.json"),
            "batch_manifest_sha256": analysis.sha256(self.old / "batch_manifest.json"),
            "source_sha256": old_plan["source_sha256"], "data_sha256": old_plan["data_sha256"],
            "selected_checkpoint": "adp_best_policy.pkl", "selected_capsule_index": "selected_capsules/index.json",
            "selected_phase": "train", "selected_iteration": 1,
            "actual_total_profit_yuan": reference.read_json(run / "scenario_result.json")["actual_total_profit_yuan"]}
        for filename, key in (("run_manifest.json", "run_manifest_sha256"), ("scenario_result.json", "scenario_result_sha256"),
                ("run_stage_records.json", "stage_records_sha256"), ("adp_best_policy.pkl", "selected_checkpoint_sha256"),
                ("selected_capsules/index.json", "selected_capsule_index_sha256")):
            self.plan["baseline_reference"][key] = analysis.sha256(run / filename)
        patcher = mock.patch.object(analysis, "BASELINE_BATCH_SHA256", self.plan["baseline_reference"]["batch_manifest_sha256"])
        patcher.start(); self.addCleanup(patcher.stop)
        self.save_plan()

    def common(self, batch):
        return {"source_dir": str(batch / "c"), "code_directory": str(batch / "c"),
            "source_sha256": {filename: analysis.sha256(batch / "c" / filename) for filename in analysis.RESEARCH_FILES},
            "data_file": str(batch / "c/data.npz"), "data_sha256": analysis.sha256(batch / "c/data.npz"),
            "worker_script": str(batch / "t/worker.py"), "runner_sha256": analysis.sha256(batch / "t/worker.py"),
            "configuration": self.configuration, "financing_profile": self.finance}

    def scene(self, run, name, credit, po, series):
        return {"name": name, "series": series, "kind": "adp", "credit_limit": credit, "p_o": po,
            "run_directory": str(run), "wom_feedback_enabled": True, "model_variant": "wom_feedback_on_v1"}

    def save_run(self, batch, plan, scene):
        run = Path(scene["run_directory"]); run.mkdir()
        mode = {"wom_feedback_enabled": True, "model_variant": "wom_feedback_on_v1"}
        cfg = {**self.configuration, "ADP_CREDIT_LIMIT": scene["credit_limit"], "P_O": scene["p_o"]}
        manifest = {**plan, **mode, "scenario": scene, "model_profile": mode, "configuration": cfg}
        write(run / "run_manifest.json", manifest)
        rows, funding = fixture.trajectory("adp", True, scene["credit_limit"], 20.)
        later, _ = fixture.trajectory("adp", True, scene["credit_limit"], 10.)
        total = sum(row["objective"] for row in rows)
        selection = {"selected_phase": "train", "selected_iteration": 1, "selected_total_profit": total}
        fixture.capsules(run, rows, indexed=True, enabled=True)
        index = reference.read_json(run / "selected_capsules/index.json")
        for entry in index["stages"]:
            path = run / entry["capsule_file"]
            with np.load(path, allow_pickle=False) as arrays:
                contents = {key: arrays[key].copy() for key in arrays.files}
            np.savez_compressed(path, **contents, potential_demand=np.full((1, 1, 1), 100.))
            entry["sha256"] = analysis.sha256(path)
        identity = {"batch_id": manifest["batch_id"], "scenario": scene, "configuration": cfg,
            "source_sha256": manifest["source_sha256"], "data_sha256": manifest["data_sha256"], "model_profile": mode}
        write(run / "selected_capsules/index.json", {**index, **selection, "data_sha256": plan["data_sha256"], "experiment_identity": identity})
        write(run / "run_stage_records.json", {**mode, "final_selected": rows, "forwards": [
            {"iteration": 1, "phase_label": "train", "stage_records": rows, "total_profit": total},
            {"iteration": 2, "phase_label": "train", "stage_records": later, "total_profit": sum(row["objective"] for row in later)}]})
        write(run / "adp_policy_selection.json", selection)
        write(run / "adp_funding_summary.json", funding)
        write(run / "run_state.json", {**mode, "status": "completed", "selected_results_dir": str(run),
            "solve_count": 3, "solve_entry_attempt_count": 3, "elapsed_seconds": 10.})
        write(run / "scenario_result.json", {**mode, "status": "completed_ADP", "worker_returncode": 0,
            "credit_limit_yuan": scene["credit_limit"], "p_o": scene["p_o"], **selection,
            "actual_total_profit_yuan": total, "selected_checkpoint": "adp_best_policy.pkl"})
        (run / "adp_best_policy.pkl").write_bytes(b"Not a valid pickle; must never be deserialized")
        quality = {"status": "OPTIMAL", "mip_gap": .01, "obj_bound": total + 1., "absolute_gap": 1.,
                   "objective": total, "objective_offset": 0., "solve_time_sec": .5}
        entries = []
        for identity, kind in ((1, "MILP"), (2, "LP"), (3, "MILP")):
            start = {"call_id": identity, "kind": kind, "stage": 1, "phase": "train", "budget": scene["credit_limit"], "fixed_fleet": None}
            if identity == 3:
                start.update(budget_precheck_would_skip=True, fixed_fleet=1000000)
            entries.append({**start, "event": "started"})
            entries.append({**start, "event": "no_result" if identity == 3 else "returned_result",
                "quality": quality if identity == 1 else {}, "wall_seconds": 1.})
        self.ledger(run, entries)

    def ledger(self, run, entries):
        (run / "solve_calls.jsonl").write_text("\n".join(json.dumps(row) for row in entries) + "\n", encoding="utf-8")

    def save_plan(self):
        write(self.batch / "batch_manifest.json", self.plan)

    def test_eleven_points_exact_counts_and_reference_cost_separate(self):
        before = {str(path): analysis.sha256(path) for path in self.root.rglob("*") if path.is_file()}
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["row_counts"], {"scenario_metrics": 11, "quarterly_metrics": 132, "annual_metrics": 33,
            "new_training_iterations": 20, "reused_reference_training_iterations": 2})
        self.assertEqual([row["credit_limit_yuan"] for row in result["curves"]["capital"]], [5000000, 10000000, 15000000, 20000000, 25000000, 30000000])
        self.assertEqual([row["p_o"] for row in result["curves"]["price"]], [6., 8., 10., 12., 14.])
        self.assertEqual(result["costs"]["new_experiments"]["invocation_entries"], 30)
        self.assertEqual(result["costs"]["reused_reference"]["invocation_entries"], 3)
        self.assertFalse(result["costs"]["reused_reference"]["included_in_new_experiment_cost"])
        for path, digest in before.items():
            self.assertEqual(analysis.sha256(path), digest)
        for path in (self.batch / "analysis").glob("*.csv"):
            with path.open(encoding="utf-8-sig", newline="") as stream:
                self.assertFalse(any("discount" in key.lower() for key in csv.DictReader(stream).fieldnames))
        self.assertTrue(result["no_solver_or_pickle_loaded"])

    def test_bad_scene_does_not_publish_profit_or_cancel_other_scenes(self):
        path = self.batch / "po_6/run_manifest.json"
        manifest = reference.read_json(path); manifest["configuration"]["P_O"] = 8
        write(path, manifest)
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertEqual(len(result["errors"]), 1)
        self.assertNotIn("actual_total_profit_yuan", result["errors"][0])
        self.assertEqual(sum(row["valid"] for row in result["results"]), 10)

    def test_tampered_reference_preserves_ten_new_scenes(self):
        (self.old / "ao/adp_best_policy.pkl").write_bytes(b"changed")
        result = analysis.analyze(self.batch)
        self.assertEqual(len(result["errors"]), 1)
        self.assertEqual(result["errors"][0]["scenario"], "capital_3000")
        self.assertEqual(result["costs"]["new_experiments"]["scene_count"], 10)
        self.assertEqual(result["costs"]["reused_reference"]["scene_count"], 0)

    def test_nonfinite_quality_original_position_and_missing_LP_runtime(self):
        run = self.batch / "po_14"
        entries = [json.loads(line) for line in (run / "solve_calls.jsonl").read_text(encoding="utf-8").splitlines()]
        entries[1]["quality"].update(status="TIME_LIMIT", mip_gap=float("inf"))
        self.ledger(run, entries)
        result = analysis.analyze(self.batch)
        ledger = result["scenario_diagnostics"]["po_14"]["solve_invocation_cost"]
        item = ledger["quality"]["nonfinite_fields"][0]
        self.assertEqual((item["original_literal"], item["original_type"], item["source_line"], item["source_json_pointer"]),
                         ("Infinity", "float", 2, "/quality/mip_gap"))
        self.assertEqual(ledger["classifications"]["known_no_model_precheck"], 1)
        self.assertEqual(ledger["classifications"]["source_attested_LP_optimization_return"], 1)
        lp = next(item for item in ledger["calls"] if item["kind"] == "LP")
        self.assertIsNone(lp["reported_Gurobi_runtime_seconds"])
        self.assertEqual(lp["Gurobi_runtime_availability"], "not_recorded")
        self.assertEqual(ledger["finite_reported_Gurobi_runtime_seconds"], .5)
        self.assertIn('"Infinity"', (self.batch / "analysis/po_14_diagnostics.json").read_text(encoding="utf-8"))

    def test_unmatched_started_is_unknown_not_model_activity_or_zero_cost(self):
        run = self.batch / "capital_500"
        with (run / "solve_calls.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"call_id": 4, "kind": "MILP", "stage": 2, "phase": "train", "event": "started"}) + "\n")
        state = reference.read_json(run / "run_state.json"); state["solve_entry_attempt_count"] = 4
        write(run / "run_state.json", state)
        result = analysis.analyze(self.batch)
        ledger = result["scenario_diagnostics"]["capital_500"]["solve_invocation_cost"]
        self.assertEqual(ledger["unmatched_start_ids"], [4])
        self.assertFalse(ledger["is_complete_cost_accounting"])
        self.assertEqual(ledger["calls"][-1]["classification"], "optimization_outcome_unknown")
        self.assertIsNone(ledger["calls"][-1]["wall_seconds"])

    def test_frozen_dependency_tamper_stops_before_output(self):
        (self.batch / "t/wom_analysis_reference.py").write_text("raise RuntimeError('must never execute')", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "dependency fingerprint"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_source_tamper_stops_before_output(self):
        (self.batch / "c/model.py").write_text("# changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen source"):
            analysis.analyze(self.batch)
        self.assertFalse((self.batch / "analysis").exists())

    def test_wrong_credit_resource_or_mode_cannot_start_analysis(self):
        for key, value in (("credit_limit", 50000000), ("wom_feedback_enabled", False)):
            plan = copy.deepcopy(self.plan); plan["scenarios"][0][key] = value
            write(self.batch / "batch_manifest.json", plan)
            with self.assertRaises(ValueError):
                analysis.analyze(self.batch)
        self.save_plan(); self.plan["max_parallel"] = 4; self.save_plan()
        with self.assertRaisesRegex(ValueError, "two workers"):
            analysis.analyze(self.batch)

    def test_partial_no_overwrite_and_output_escape(self):
        result = analysis.analyze(self.batch, partial=True)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertTrue(result["explicit_partial"])
        with self.assertRaises(FileExistsError):
            analysis.analyze(self.batch)
        with self.assertRaisesRegex(ValueError, "inside this batch"):
            analysis.analyze(self.batch, self.old / "analysis")

    def test_failed_collected_status_stays_partial_with_saved_policy(self):
        path = self.batch / "capital_1000/scenario_result.json"
        saved = reference.read_json(path); saved.update(status="failed", worker_returncode=1)
        write(path, saved)
        result = analysis.analyze(self.batch)
        row = next(item for item in result["results"] if item["scenario"] == "capital_1000")
        self.assertTrue(row["valid"])
        self.assertFalse(row["complete_training"])
        self.assertEqual(result["status"], "partial_or_validation_errors")

    def test_selected_capsule_tamper_blocks_only_its_case(self):
        (self.batch / "po_8/selected_capsules/q01.npz").write_bytes(b"tampered")
        result = analysis.analyze(self.batch)
        self.assertEqual([item["scenario"] for item in result["errors"]], ["po_8"])
        self.assertNotIn("actual_total_profit_yuan", result["errors"][0])

    def test_failed_missing_policy_retains_cost_without_fabricating_curve_point(self):
        (self.batch / "po_12/run_stage_records.json").unlink()
        result = analysis.analyze(self.batch)
        self.assertEqual(result["status"], "partial_or_validation_errors")
        self.assertEqual([row["scenario"] for row in result["errors"]], ["po_12"])
        self.assertNotIn("actual_total_profit_yuan", result["errors"][0])
        self.assertEqual(result["costs"]["new_experiments"]["invocation_entries"], 30)
        evidence = result["scenario_diagnostics"]["po_12"]
        self.assertTrue(evidence["cost_only_no_verified_policy"])
        self.assertEqual(evidence["solve_invocation_cost"]["invocation_entries"], 3)

    def test_foreign_capsule_identity_cannot_publish_policy(self):
        path = self.batch / "capital_1500/selected_capsules/index.json"
        saved = reference.read_json(path)
        saved["experiment_identity"]["scenario"]["name"] = "capital_1000"
        write(path, saved)
        result = analysis.analyze(self.batch)
        self.assertEqual([row["scenario"] for row in result["errors"]], ["capital_1500"])
        self.assertIn("experiment identity", result["errors"][0]["error"])

    def test_no_research_module_imported(self):
        names = set(sys.modules)
        analysis.analyze(self.batch)
        newly_imported = set(sys.modules) - names
        self.assertFalse(newly_imported.intersection({"gurobipy", "adp_trainer", "model", "config", "value_function", "funding"}))

    def test_kappa_uses_service_OD_threshold_and_floor_of_sum(self):
        potential = np.asarray([[[1500.2, 2000.2, 1562.2, 500., .4, 36.74]]])
        meta = np.asarray([[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 1, 2],
            [2, 0, 0, 0, 2, 3], [3, 0, 0, 0, 4, 5], [4, 0, 0, 0, 0, 1],
            [5, 1, 0, 0, 3, 4]])
        result = analysis.potential_demand_normalization(potential, meta, .5)
        self.assertAlmostEqual(float(potential.sum()), 5599.74)
        self.assertEqual(result["kappa"], 5062)
        self.assertEqual(result["active_service_OD_count"], 3)
        self.assertNotEqual(result["kappa"], int(np.floor(potential).sum()))
        self.assertNotEqual(result["kappa"], int(np.floor(potential.sum())))

    def test_kappa_strict_threshold_and_empty_active_fallback(self):
        potential = np.asarray([[[.5, .4]]])
        meta = np.asarray([[0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 1, 2]])
        result = analysis.potential_demand_normalization(potential, meta, .5)
        self.assertEqual(result["kappa"], 1.)
        self.assertEqual(result["active_service_OD_count"], 0)

    def test_kappa_sums_python_float_in_original_service_arc_order(self):
        potential = np.asarray([[[1e16, 1., 1.]]])
        shuffled_meta = np.asarray([[2, 0, 0, 0, 2, 3], [0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 1, 2]])
        result = analysis.potential_demand_normalization(potential, shuffled_meta, .5)
        self.assertEqual(result["kappa"], int(sum([1e16, 1., 1.])))
        self.assertNotEqual(result["kappa"], int(sum([1., 1., 1e16])))


if __name__ == "__main__":
    unittest.main()
