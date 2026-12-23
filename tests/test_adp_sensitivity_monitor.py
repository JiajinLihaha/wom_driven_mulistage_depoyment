"""Read-only sensitivity monitor contracts; no research or solver imports."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import monitor_adp_sensitivity_experiment as monitor


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def records(value):
    return [{"stage": stage, "objective": value} for stage in range(12)]


class TrainingTests(unittest.TestCase):
    def test_counts_complete_train_only_and_reports_real_drawdown(self):
        payload = {"forwards": [
            {"phase_label": "greedy_init", "iteration": 0, "stage_records": records(1)},
            *[{"phase_label": "train", "iteration": i, "stage_records": records(v)} for i, v in [(1, 10), (2, 9), (3, 9.5)]],
            {"phase_label": "final_eval_candidate", "iteration": None, "stage_records": records(11)}],
            "final_selected": records(10)}
        result = monitor.training_snapshot(payload)
        self.assertEqual(result["complete_train_count"], 3)
        self.assertEqual(result["best_train"]["iteration"], 1)
        self.assertEqual(result["last_below_best_yuan"], 6)
        self.assertEqual(result["max_train_drawdown_yuan"], 12)
        self.assertEqual(result["selected_actual_stage_sum_yuan"], 120)
        self.assertFalse(result["bellman_convergence_claimed"])

    def test_partial_duplicate_nonfinite_and_malformed_forwards_are_not_training(self):
        forward = {"phase_label": "train", "iteration": 1, "stage_records": records(1)}
        bad = copy.deepcopy(forward)
        bad["iteration"] = 2
        bad["stage_records"][0]["objective"] = float("nan")
        result = monitor.training_snapshot({"forwards": [forward, forward, bad, None,
            {"phase_label": "train", "iteration": 3, "stage_records": records(2)[:3]}]})
        self.assertEqual(result["complete_train_count"], 1)
        self.assertEqual(len(result["invalid_train_records"]), 4)


class LifecycleTests(unittest.TestCase):
    def test_prepared_and_collected_completion_do_not_need_live_worker(self):
        self.assertEqual(monitor.classify_case({"status": "prepared"}, {}, {}, {"exists": False}, False, False, False), "prepared_not_launched")
        receipt = {"status": "exited", "returncode": 0}
        result = {"status": "completed_ADP"}
        self.assertEqual(monitor.classify_case({}, result, receipt, {"exists": False}, True, False, True), "normal_completed_collected")
        self.assertEqual(monitor.classify_case({}, result, receipt, {"exists": True, "identity_matches": False}, True, False, True), "normal_completed_collected")

    def test_unknown_identity_and_start_in_flight_need_review_not_failure_inference(self):
        self.assertIn("review", monitor.classify_case({}, {}, {}, {"identity_read_error": "denied"}, True, True, False))
        self.assertIn("pending", monitor.classify_case({}, {}, {}, {"exists": False}, True, True, False))

    def test_command_missing_argument_is_safe(self):
        self.assertIsNone(monitor.command_option(["python", "--run-dir"], "--run-dir"))
        self.assertIsNone(monitor.command_option(None, "--run-dir"))

    def test_nonboolean_mode_rejected(self):
        self.assertFalse(monitor.valid_profile({"wom_feedback_enabled": 1, "model_variant": "wom_feedback_on_v1"}))


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.batch = self.root / "new_batch"
        self.code, self.tools = self.batch / "c", self.batch / "t"
        self.code.mkdir(parents=True)
        self.tools.mkdir()
        for i in range(24):
            (self.code / ("research%02d.py" % i)).write_text("# frozen\n", encoding="utf-8")
        research = {p.name: monitor.digest(p) for p in self.code.iterdir()}
        data = self.code / "data.npz"
        data.write_bytes(b"opaque data; never deserialize")
        control = self.code / "run_adp_sensitivity_experiment.py"
        control.write_text("# control only\n", encoding="utf-8")
        for name in ["run_baseline_budgeted.py", "analyze_adp_sensitivity_experiment.py", "run_wom_ablation_experiment.py"]:
            (self.tools / name).write_text("# dependency only\n", encoding="utf-8")
        mon = self.tools / "monitor_adp_sensitivity_experiment.py"
        mon.write_bytes(Path(monitor.__file__).read_bytes())
        old = self.root / "baseline"
        ao = old / "ao"
        ao.mkdir(parents=True)
        baseplan = {"source_sha256": research, "data_sha256": monitor.digest(data)}
        save(old / "batch_manifest.json", baseplan)
        baserun = {**baseplan, "scenario": {"credit_limit": 30000000, "p_o": 10}, "model_profile": monitor.PROFILE}
        save(ao / "run_manifest.json", baserun)
        for name in ["scenario_result.json", "run_stage_records.json", "selected_capsules/index.json"]:
            save(ao / name, {})
        (ao / "adp_best_policy.pkl").write_bytes(b"opaque checkpoint; never deserialize")
        reference = {"run_directory": str(ao), "batch_manifest": str(old / "batch_manifest.json"),
            "batch_manifest_sha256": monitor.digest(old / "batch_manifest.json"),
            "run_manifest_sha256": monitor.digest(ao / "run_manifest.json"),
            "scenario_result_sha256": monitor.digest(ao / "scenario_result.json"),
            "stage_records_sha256": monitor.digest(ao / "run_stage_records.json"),
            "selected_checkpoint": "adp_best_policy.pkl", "selected_checkpoint_sha256": monitor.digest(ao / "adp_best_policy.pkl"),
            "selected_capsule_index": "selected_capsules/index.json", "selected_capsule_index_sha256": monitor.digest(ao / "selected_capsules/index.json"),
            **baseplan, "selected_phase": "train", "selected_iteration": 12, "actual_total_profit_yuan": 134759462.17499548}
        self.plan = {"batch_id": "new_batch", "batch_directory": str(self.batch), "source_dir": str(self.code),
            **baseplan, "data_file": str(data), "control_source_sha256": {control.name: monitor.digest(control)},
            "worker_script": str(self.tools / "run_baseline_budgeted.py"), "runner_sha256": monitor.digest(self.tools / "run_baseline_budgeted.py"),
            "analysis_script": str(self.tools / "analyze_adp_sensitivity_experiment.py"), "analysis_sha256": monitor.digest(self.tools / "analyze_adp_sensitivity_experiment.py"),
            "monitor_script": str(mon), "monitor_sha256": monitor.digest(mon), "max_parallel": 2, "threads_per_worker": 6,
            "control_dependencies_sha256": {"run_wom_ablation_experiment.py": monitor.digest(self.tools / "run_wom_ablation_experiment.py")},
            "analysis_dependencies_sha256": {"analyze_adp_sensitivity_experiment.py": monitor.digest(self.tools / "analyze_adp_sensitivity_experiment.py")},
            "launcher_script": str(control), "baseline_reference": reference, "scenarios": []}
        for name, series, credit, po in monitor.EXPECTED_CASES:
            scene = {"name": name, "series": series, "kind": "adp", "credit_limit": credit, "p_o": po,
                "run_directory": str(self.batch / name), **monitor.PROFILE}
            cfg = {"ADP_CREDIT_LIMIT": credit, "P_O": po, "N_STAGES": 12, "GAMMA": .99,
                "LOAN_ANNUAL_INTEREST_RATE": 0., "LOAN_PERIOD_INTEREST_RATE": 0., "WOM_FEEDBACK_ENABLED": True,
                "MODEL_VARIANT": "wom_feedback_on_v1", "GUROBI_THREADS": 6,
                "FUNDING_TIMING_VERSION": "lease_upfront_no_interest_v1", "PROFIT_REPORTING_VERSION": "undiscounted_stage_sum_v1"}
            save(self.batch / name / "run_manifest.json", {**self.plan, "scenario": scene, "configuration": cfg,
                **monitor.PROFILE, "model_profile": monitor.PROFILE, "save_selected_capsules": True})
            save(self.batch / name / "run_state.json", {"status": "prepared"})
            self.plan["scenarios"].append(scene)
        save(self.batch / "batch_manifest.json", self.plan)
        save(self.batch / "batch_state.json", {"status": "prepared"})
        self.pin = mock.patch.object(monitor, "BASELINE_MANIFEST_SHA256", reference["batch_manifest_sha256"])
        self.pin.start()

    def tearDown(self):
        self.pin.stop()
        self.temp.cleanup()

    def snapshot(self):
        return monitor.audit_snapshot(self.batch, process_inspector=lambda saved: {"exists": False}, resources_reader=lambda batch: {})

    def test_all_prepared_passes_without_parent_or_receipts_or_arrays(self):
        result = self.snapshot()
        self.assertTrue(result["passed"], result["failed_checks"])
        self.assertEqual(result["parent_classification"], "prepared_parent_not_launched")
        self.assertEqual(result["exact_live_worker_count"], 0)
        self.assertEqual(len(result["scenes"]), 10)

    def test_frozen_control_dependency_mutation_and_baseline_mutation_detected(self):
        (self.tools / "run_wom_ablation_experiment.py").write_text("# changed", encoding="utf-8")
        Path(self.plan["baseline_reference"]["run_directory"], "adp_best_policy.pkl").write_bytes(b"changed")
        result = self.snapshot()
        self.assertFalse(result["passed"])
        bad = [row for row in result["frozen_and_static_baseline_fingerprints"] if not row["matches"]]
        self.assertEqual(len(bad), 2)

    def test_wrong_case_po_and_seed_are_detected(self):
        path = self.batch / "po_6/run_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["configuration"]["P_O"] = 10
        manifest["resume_greedy_seed"] = {"path": "baseline.pkl"}
        save(path, manifest)
        result = self.snapshot()
        failed = {row["name"] for row in result["failed_checks"]}
        self.assertIn("po_6:effective_frozen_configuration", failed)
        self.assertIn("po_6:exact_scene_source_mode_no_seed", failed)

    def test_actual_live_worker_environment_parent_and_nonce_checked(self):
        scene = self.plan["scenarios"][0]
        directory = Path(scene["run_directory"])
        token = "a" * 32
        command = ["python", self.plan["launcher_script"], "--scenario-worker", "--run-dir", str(directory), "--launch-token", token]
        identity = {"pid": 2, "create_time": 12., "parent_pid": 1, "command": command}
        binding = {"scenario": scene["name"], "batch_id": self.plan["batch_id"], "launch_token": token}
        save(directory / "launch_intent.json", {**binding, "command": command, "launch_count": 1})
        save(directory / "launch_receipt.json", {**identity, "status": "spawned"})
        save(directory / "launch_claim.json", {**binding, **identity})
        save(directory / "worker_start_identity.json", {**binding, **identity})
        parent_command = ["python", self.plan["launcher_script"], "--resume-batch", str(self.batch)]
        parent_identity = {"pid": 1, "create_time": 11., "parent_pid": 0, "command": parent_command}
        save(self.batch / "parent_identity.json", parent_identity)
        operator = {"batch_id": self.plan["batch_id"], "batch_manifest_sha256": monitor.digest(self.batch / "batch_manifest.json"),
                    "command": parent_command, "launch_token": "b" * 32}
        save(self.batch / "operator_launch_intent.json", operator)
        save(self.batch / "operator_launch_receipt.json", {**operator, **parent_identity, "status": "spawned"})
        save(self.batch / "authorization_receipt.json", {"approved": True, "scope": "ten_fresh_ADP_sensitivities", "executor": "Codex", "max_parallel": 2, "time_budget": None})
        save(self.batch / "preflight_result.json", {"status": "passed"})
        save(self.batch / "batch_state.json", {"status": "running", "active": [{"scenario": scene["name"], "pid": 2}], "pending": []})
        environment = {"ADP_OPERATOR_LAUNCH_TOKEN": "b" * 32, "ADP_WOM_FEEDBACK_ENABLED": "1", "ADP_CREDIT_LIMIT": "5000000", "P_O": "10", "ADP_GUROBI_THREADS": "6", **{key: "1" for key in monitor.BLAS_KEYS}}
        def process(saved):
            return {"exists": True, "identity_matches": True, "parent_pid": 1, "environment": environment}
        result = monitor.audit_snapshot(self.batch, process_inspector=process, resources_reader=lambda batch: {})
        self.assertTrue(result["passed"], result["failed_checks"])
        environment["P_O"] = "6"
        result = monitor.audit_snapshot(self.batch, process_inspector=process, resources_reader=lambda batch: {})
        self.assertIn(scene["name"] + ":actual_worker_environment", {row["name"] for row in result["failed_checks"]})
        claim = json.loads((directory / "launch_claim.json").read_text(encoding="utf-8"))
        claim["launch_token"] = "wrong"
        save(directory / "launch_claim.json", claim)
        result = monitor.audit_snapshot(self.batch, process_inspector=process, resources_reader=lambda batch: {})
        self.assertIn(scene["name"] + ":one_use_launch_nonce_identity", {row["name"] for row in result["failed_checks"]})

    def test_partial_json_read_is_unknown_and_does_not_abort_other_scenes(self):
        (self.batch / "capital_500/run_state.json").write_text('{"status":', encoding="utf-8")
        result = self.snapshot()
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["scenes"]), 10)
        self.assertTrue(result["read_errors"][0]["unknown_not_solver_failure"])

    def test_completed_parent_can_be_absent_without_active_key(self):
        save(self.batch / "batch_state.json", {"status": "completed", "results": []})
        result = self.snapshot()
        self.assertEqual(result["parent_classification"], "normal_terminal_parent_absent_or_PID_reused")
        self.assertNotIn("parent_identity_or_normal_lifecycle", {row["name"] for row in result["failed_checks"]})

    def test_unique_strict_json_outputs_and_no_frozen_or_scenario_writes(self):
        report = self.snapshot()
        first = monitor.write_snapshot(report)
        second = monitor.write_snapshot(report)
        self.assertNotEqual(first, second)
        self.assertTrue(first.exists())
        json.loads(first.read_text(encoding="utf-8"), parse_constant=lambda value: self.fail(value))
        with self.assertRaises(ValueError):
            monitor.write_snapshot(report, self.code)
        with self.assertRaises(ValueError):
            monitor.write_snapshot(report, self.batch / "po_6")
        with self.assertRaises(ValueError):
            monitor.write_snapshot(report, Path(self.plan["baseline_reference"]["run_directory"]))


if __name__ == "__main__":
    unittest.main()
