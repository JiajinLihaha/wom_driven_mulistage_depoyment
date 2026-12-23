"""Offline launch/freeze/mode/nonce checks. These tests never call a solver."""
from __future__ import annotations
import contextlib
import copy
import io
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import fixed_capital_common as common
import run_wom_ablation_experiment as launcher


class Child:
    def __init__(self, pid, code=0):
        self.pid, self.code, self.polls = pid, code, 0
        self.terminate = mock.Mock()
        self.wait = mock.Mock(return_value=code)

    def poll(self):
        self.polls += 1
        return None if self.polls <= 4 else self.code


class ModeTests(unittest.TestCase):
    def test_exact_boolean_and_variant(self):
        for enabled in (True, False):
            expected = launcher.model_profile(enabled)
            common.verify_model_profile(dict(expected), expected)
            for bad in ({}, {**expected, "wom_feedback_enabled": int(enabled)},
                        launcher.model_profile(not enabled)):
                with self.assertRaises(ValueError):
                    common.verify_model_profile(bad, expected)

    def test_legacy_undeclared_profile_stays_readable(self):
        common.verify_model_profile({}, {})

    def test_profile_rejects_truthy_non_boolean(self):
        for value in (0, 1, "0", "1", None):
            with self.assertRaises(ValueError):
                launcher.model_profile(value)

    def test_child_environments_have_exact_mode_credit_and_threads(self):
        for _, kind, credit, enabled, _ in launcher.SCENARIOS:
            env = launcher.child_environment({"wom_feedback_enabled": enabled, "credit_limit": credit})
            self.assertEqual(env["ADP_WOM_FEEDBACK_ENABLED"], str(int(enabled)))
            self.assertEqual(float(env["ADP_CREDIT_LIMIT"]), 30_000_000 if kind == "adp" else 80_000_000)
            self.assertEqual(env["ADP_GUROBI_THREADS"], "6")
            self.assertEqual(env["OMP_NUM_THREADS"], "1")

    def test_child_environment_clears_inherited_output_paths(self):
        with mock.patch.dict(os.environ, {"ADP_OUTPUT_DIR": "old", "ADP_FILE_PREFIX": "old", "IIS_OUTPUT_DIR": "old"}):
            env = launcher.child_environment({"wom_feedback_enabled": False, "credit_limit": 30_000_000})
        self.assertFalse({"ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR"} & env.keys())

    def test_capture_restores_environment(self):
        with mock.patch.dict(os.environ, {"ADP_WOM_FEEDBACK_ENABLED": "1", "ADP_CREDIT_LIMIT": "7"}):
            cfg = launcher.captured_configuration(launcher.ROOT, False, 80_000_000)
            self.assertFalse(cfg["WOM_FEEDBACK_ENABLED"])
            self.assertEqual(cfg["GUROBI_THREADS"], 6)
            self.assertEqual(os.environ["ADP_WOM_FEEDBACK_ENABLED"], "1")
            self.assertEqual(os.environ["ADP_CREDIT_LIMIT"], "7")


class FrozenPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        source = self.root / "source"
        (source / "scripts").mkdir(parents=True)
        (source / "data").mkdir()
        (source / "config.py").write_bytes((launcher.ROOT / "config.py").read_bytes())
        (source / "run_wom_ablation_experiment.py").write_text("# frozen placeholder\n", encoding="utf-8")
        (source / "scripts/run_baseline_budgeted.py").write_text("# no solve\n", encoding="utf-8")
        (source / "scripts" / launcher.ANALYSIS_NAME).write_text("# read only\n", encoding="utf-8")
        (source / "data/real_data.npz").write_bytes((launcher.ROOT / "data/real_data.npz").read_bytes())
        with mock.patch.object(launcher, "ROOT", source):
            self.batch, self.plan = launcher.prepare_batch(self.root / "out", sys.executable)

    def tearDown(self):
        self.temp.cleanup()

    def test_four_scenes_share_frozen_data_and_keep_mode_identity(self):
        plan = launcher.verify_batch(self.batch)
        self.assertEqual(len(plan["scenarios"]), 4)
        self.assertEqual(plan["max_parallel"], 2)
        self.assertFalse(plan["same_capital_comparison_ready"])
        self.assertIsNone(plan["time_budget"])
        for scene in plan["scenarios"]:
            manifest = common.read_json(Path(scene["run_directory"]) / "run_manifest.json")
            self.assertEqual(manifest["data_sha256"], plan["data_sha256"])
            self.assertEqual(manifest["source_sha256"], plan["source_sha256"])
            self.assertEqual(manifest["configuration"]["WOM_FEEDBACK_ENABLED"], scene["wom_feedback_enabled"])
            self.assertEqual(manifest["model_profile"], launcher.model_profile(scene["wom_feedback_enabled"]))
            self.assertEqual(manifest["save_selected_capsules"], scene["kind"] == "adp")
            self.assertIsNone(manifest["soft_stop_utc"])
            self.assertEqual(manifest["financing"]["loan_annual_interest_rate"], 0.)

    def test_fixed_first_lease_bound_and_coarse_grid(self):
        from run_fixed_capital_experiment import initial_grid
        for scene in self.plan["scenarios"][2:]:
            self.assertEqual(scene["initial_upper_bound"], 2962)
            grid = initial_grid(scene["initial_upper_bound"])
            self.assertEqual((len(grid), grid[0], grid[-1]), (61, 1, 2962))

    def test_mutated_frozen_file_is_rejected(self):
        common.fs_path(Path(self.plan["source_dir"]) / "config.py").write_text("# tampered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Frozen source changed"):
            launcher.verify_batch(self.batch)

    def test_wrong_top_level_scene_mode_is_rejected(self):
        path = Path(self.plan["scenarios"][1]["run_directory"]) / "run_manifest.json"
        manifest = common.read_json(path)
        manifest.update(launcher.model_profile(True))
        common.write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "WOM model identity"):
            launcher.verify_batch(self.batch)

    def test_wrong_nested_mode_is_rejected(self):
        path = Path(self.plan["scenarios"][1]["run_directory"]) / "run_manifest.json"
        manifest = common.read_json(path)
        manifest["model_profile"] = launcher.model_profile(True)
        common.write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "Nested scene"):
            launcher.verify_batch(self.batch)

    def test_escaped_scene_is_rejected(self):
        plan = copy.deepcopy(self.plan)
        plan["scenarios"][0]["run_directory"] = str(self.root / "outside")
        with self.assertRaisesRegex(ValueError, "escaped"):
            launcher.verify_batch(self.batch, plan)

    def test_cross_mode_fixed_cache_is_rejected(self):
        path = Path(self.plan["scenarios"][3]["run_directory"]) / "run_manifest.json"
        manifest = common.read_json(path)
        manifest["expected"].update(launcher.model_profile(True))
        common.write_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "WOM model identity"):
            launcher.verify_batch(self.batch)

    def test_worker_wrong_directory_rejects_before_creating_identity(self):
        scene = self.plan["scenarios"][0]
        outside = self.root / "wrong"
        outside.mkdir()
        manifest = common.read_json(Path(scene["run_directory"]) / "run_manifest.json")
        common.write_json(outside / "run_manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "run-dir"):
            launcher.scenario_worker(outside, launch_token="x" * 32)
        self.assertFalse((outside / "worker_start_identity.json").exists())

    def test_duplicate_child_cannot_overwrite_worker_identity(self):
        scene = self.plan["scenarios"][0]
        directory = Path(scene["run_directory"])
        token = "a" * 32
        common.write_json(directory / "launch_intent.json", {
            "batch_id": self.plan["batch_id"], "scenario": scene["name"], "launch_token": token})
        original = launcher.runpy.run_path
        callback = mock.Mock(return_value=0)
        def run_path(path, *args, **kwargs):
            if Path(path).name == "run_baseline_budgeted.py":
                return {"worker": callback}
            return original(path, *args, **kwargs)
        cfg = SimpleNamespace(wom_model_profile=lambda: launcher.model_profile(True))
        with mock.patch.object(launcher.runpy, "run_path", side_effect=run_path), \
             mock.patch.dict(sys.modules, {"config": cfg}), mock.patch.object(sys, "path", list(sys.path)):
            self.assertEqual(launcher.scenario_worker(directory, launch_token=token), 0)
            before = common.sha256(directory / "worker_start_identity.json")
            with self.assertRaises(FileExistsError):
                launcher.scenario_worker(directory, launch_token=token)
            self.assertEqual(common.sha256(directory / "worker_start_identity.json"), before)
        callback.assert_called_once()

    def test_child_cannot_write_identity_while_scene_lock_is_owned(self):
        scene = self.plan["scenarios"][0]
        directory = Path(scene["run_directory"])
        with common.ExperimentLock(directory / "scenario.lock"):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                launcher.scenario_worker(directory, launch_token="a" * 32)
        self.assertFalse((directory / "worker_start_identity.json").exists())


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp.name)
        self.manifest = {"batch_id": "offline", "scenario": {"name": "adp_wom_off"}}
        self.token = "a" * 32
        common.write_json(self.directory / "launch_intent.json", {
            "batch_id": "offline", "scenario": "adp_wom_off", "launch_token": self.token})

    def tearDown(self):
        self.temp.cleanup()

    def claim(self, token=None, recover=False):
        with mock.patch.object(launcher, "process_identity", return_value={"pid": 123, "create_time": 2., "command": ["offline"]}):
            return launcher.consume_launch_claim(self.directory, self.manifest, self.token if token is None else token, recover)

    def test_claim_is_consumed_exactly_once(self):
        self.claim()
        with self.assertRaises(FileExistsError):
            self.claim()
        self.assertEqual(common.read_json(self.directory / "launch_claim.json")["launch_token"], self.token)

    def test_missing_wrong_and_stale_token_reject_before_claim(self):
        for token in ("", "b" * 32, "short"):
            with self.assertRaisesRegex(ValueError, "token"):
                self.claim(token)
            self.assertFalse((self.directory / "launch_claim.json").exists())

    def test_recovery_requires_independent_intent(self):
        self.claim()
        with self.assertRaises(ValueError):
            self.claim(recover=True)
        common.write_json(self.directory / "recovery_intent.json", {
            "batch_id": "offline", "scenario": "adp_wom_off", "launch_token": "b" * 32})
        self.claim("b" * 32, recover=True)
        self.assertTrue((self.directory / "recovery_claim.json").exists())


class UnknownLaunchTests(unittest.TestCase):
    def test_intent_without_receipt_and_claim_blocks_new_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            common.write_json(directory / "launch_intent.json", {"launch_token": "a" * 32})
            with self.assertRaisesRegex(RuntimeError, "outcome is unknown"):
                launcher.assert_prior_launch_inactive(directory)

    def test_missing_creation_time_is_unknown_not_exit(self):
        self.assertEqual(launcher.identity_state({"pid": 123, "command": ["python"]}), "unknown")

    def test_exact_live_identity_blocks_new_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            common.write_json(directory / "launch_intent.json", {"launch_token": "a" * 32})
            common.write_json(directory / "launch_receipt.json", launcher.process_identity())
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                launcher.assert_prior_launch_inactive(directory)

    def test_terminal_owned_handle_receipt_allows_offline_collection(self):
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            common.write_json(directory / "launch_intent.json", {"launch_token": "a" * 32})
            common.write_json(directory / "launch_receipt.json", {"returncode": 1})
            launcher.assert_prior_launch_inactive(directory)


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.batch = Path(self.temp.name)
        scenes = []
        for name, kind, credit, enabled, folder in launcher.SCENARIOS:
            directory = self.batch / folder
            directory.mkdir()
            scenes.append({"name": name, "kind": kind, "credit_limit": credit,
                           "run_directory": str(directory), **launcher.model_profile(enabled)})
        self.plan = {"batch_id": "offline", "scenarios": scenes, "python_executable": "never", "launcher_script": "never.py"}

    def tearDown(self):
        self.temp.cleanup()

    def collect(self, directory, scene, plan, code):
        return {"scenario": scene["name"], "status": ("completed_ADP" if scene["kind"] == "adp" else "completed_fixed") if code == 0 else "failed"}

    def queue(self, children):
        with mock.patch.object(launcher.subprocess, "Popen", side_effect=children) as popen, \
             mock.patch.object(launcher, "process_identity", return_value={"pid": 123}), \
             mock.patch.object(launcher, "collect_result", side_effect=self.collect), \
             mock.patch.object(launcher.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            code = launcher.run_scenarios(self.batch, self.plan)
        return code, popen

    def test_queue_never_exceeds_two_active_children(self):
        children = [Child(100 + i) for i in range(4)]
        spawned = []
        def spawn(*args, **kwargs):
            self.assertLess(sum(child.polls <= 4 for child in spawned), 2)
            child = children[len(spawned)]
            spawned.append(child)
            return child
        with mock.patch.object(launcher.subprocess, "Popen", side_effect=spawn) as popen, \
             mock.patch.object(launcher, "process_identity", return_value={"pid": 123}), \
             mock.patch.object(launcher, "collect_result", side_effect=self.collect), \
             mock.patch.object(launcher.time, "sleep"), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.run_scenarios(self.batch, self.plan), 0)
        self.assertEqual(popen.call_count, 4)
        for child in children:
            child.terminate.assert_not_called()

    def test_one_failed_child_does_not_cancel_other_three(self):
        with mock.patch.object(launcher, "request_stop") as stop:
            code, popen = self.queue([Child(100, 1), Child(101), Child(102), Child(103)])
        self.assertEqual(code, 1)
        self.assertEqual(popen.call_count, 4)
        stop.assert_not_called()

    def test_spawn_failure_keeps_remaining_queue_running(self):
        code, popen = self.queue([OSError("spawn failure"), Child(101), Child(102), Child(103)])
        self.assertEqual(code, 1)
        self.assertEqual(popen.call_count, 4)

    def test_existing_launch_intents_are_never_relaunched(self):
        for scene in self.plan["scenarios"]:
            directory = Path(scene["run_directory"])
            common.write_json(directory / "launch_intent.json", {"unknown_outcome": True})
            common.write_json(directory / "launch_receipt.json", {"returncode": 0})
        code, popen = self.queue([])
        self.assertEqual(code, 0)
        popen.assert_not_called()

    def test_no_progress_file_reads(self):
        original = launcher.read_json
        reads = []
        def read(path, default=None):
            reads.append(Path(path).name)
            if Path(path).name in ("run_state.json", "search_state.json"):
                raise PermissionError("progress locked")
            return original(path, default)
        with mock.patch.object(launcher, "read_json", side_effect=read):
            code, _ = self.queue([Child(100 + i) for i in range(4)])
        self.assertEqual(code, 0)
        self.assertNotIn("run_state.json", reads)
        self.assertNotIn("search_state.json", reads)

    def test_optional_status_sharing_failure_does_not_stop_workers(self):
        original = launcher.write_json
        def write(path, value):
            if Path(path).name == "batch_state.json" and value["status"] == "running":
                raise PermissionError("display locked")
            return original(path, value)
        with mock.patch.object(launcher, "write_json", side_effect=write), mock.patch.object(launcher, "request_stop") as stop:
            code, _ = self.queue([Child(100 + i) for i in range(4)])
        self.assertEqual(code, 0)
        stop.assert_not_called()

    def test_batch_stop_starts_no_queued_scene(self):
        common.write_json(self.batch / "stop_requested.json", {"reason": "user_cancelled"})
        code, popen = self.queue([])
        self.assertEqual(code, 130)
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
