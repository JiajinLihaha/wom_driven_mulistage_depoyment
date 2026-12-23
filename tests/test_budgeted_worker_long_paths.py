"""Windows path acceptance with the real worker wrapper and real artifact I/O.

Forward profits and optimizer results are synthetic; no Gurobi model is built.
Production checkpoint, config, Excel, VF and financing-output methods are used.
"""
from __future__ import annotations

import contextlib
import csv
import io
import os
from pathlib import Path
import pickle
import runpy
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

import adp_trainer as production_engine
import config as production_config
import load_data as production_data
from funding import FundingAccount
from scripts import run_baseline_budgeted as runner


ROOT = Path(__file__).resolve().parents[1]
BEFORE_LONGPATH_FIXTURE = Path(__file__).with_name("fixtures") / "budgeted_json_writer_before_longpath.py"


def io_engine(events, *, fail_lp=False):
    """Only solve/training work is mocked; artifact writers stay production."""
    engine = ModuleType("adp_trainer")
    engine.StageRecord = production_engine.StageRecord
    engine.IterationLog = production_engine.IterationLog

    class Optimizer:
        def __init__(self, stage):
            self.stage, self.initial_budget = stage, 50_000_000.

        def solve(self):
            events.append(("MILP", self.stage))
            return {"synthetic_result": True}

        def solve_lp_relaxation(self):
            events.append(("LP", self.stage))
            if fail_lp:
                raise RuntimeError("injected LP failure after saved complete greedy")
            return {"synthetic_result": True}

    class Trainer:
        _compute_total_profit = production_engine.ADPTrainer._compute_total_profit
        _financing_config = production_engine.ADPTrainer._financing_config
        _remember_best_policy = production_engine.ADPTrainer._remember_best_policy
        _restore_best_policy = production_engine.ADPTrainer._restore_best_policy
        _append_iteration_log = production_engine.ADPTrainer._append_iteration_log
        _save_vf_snapshot = production_engine.ADPTrainer._save_vf_snapshot
        _save_rollout_training_diagnostics = production_engine.ADPTrainer._save_rollout_training_diagnostics

        def __init__(self, tsen, dm, output_dir, file_prefix, credit_limit):
            self.n_stages, self.credit_limit = 12, credit_limit
            self.output_dir, self.file_prefix = output_dir, file_prefix
            self.annual_interest_rate = .03
            self.family_vfs, self.vf_bin_initialized = [None] * 12, [None] * 12
            self.rollout_targets, self.reference_records = [{} for _ in range(12)], None
            self.last_funding_account = FundingAccount.new(credit_limit=credit_limit)
            self._best_policy, self.final_policy_selection = None, None
            self.iteration_logs, self.rollout_training_diagnostics = [], []
            self.training_stop_diagnostic = None
            events.append(("output_dir", output_dir))

        def _forward_pass(self, *args, label="forward", **kwargs):
            records = []
            for stage in range(self.n_stages):
                engine.StageOptimizer(stage).solve()
                records.append(engine.StageRecord(
                    stage=stage, fleet_size=1, objective=float(stage + (2 if label.startswith("train_iter") else 1)),
                    prices=np.ones((1, 1, 1)), od=np.zeros((1, 1, 1)), status="MOCK_NO_SOLVER",
                ))
            return records

        def greedy_init(self):
            records = self._forward_pass(label="greedy_init")
            self.iteration_logs.append(engine.IterationLog(0, "greedy_init", records, sum(r.objective for r in records)))
            self._append_iteration_log(self.iteration_logs[-1])
            self._init_slopes_from_lp(records)

        def _init_slopes_from_lp(self, records):
            checkpoint = Path(self.output_dir) / (self.file_prefix + "_best_policy.pkl")
            if not checkpoint.is_file():
                raise AssertionError("LP started without the completed greedy checkpoint")
            with checkpoint.open("rb") as stream:
                saved = pickle.load(stream)
            payload = runner.read_json(Path(self.output_dir) / "run_stage_records.json")
            events.append(("greedy_checkpoint_before_lp", saved["phase_label"], len(saved["stage_records"]),
                           len(payload["forwards"][0]["stage_records"])))
            engine.StageOptimizer(0).solve_lp_relaxation()

        def train(self):
            records = self._forward_pass(label="train_iter1")
            self._remember_best_policy(records, 1, "train")
            self.iteration_logs.append(engine.IterationLog(1, "train", records, sum(r.objective for r in records)))
            self._append_iteration_log(self.iteration_logs[-1])
            self.training_stop_diagnostic = {"reason": "mock_iteration_limit", "bellman_convergence_claimed": False}

        def evaluate(self):
            records = self._restore_best_policy()
            self.final_policy_selection = {"selected_iteration": self._best_policy["iteration"],
                                           "selected_phase": self._best_policy["phase_label"],
                                           "selected_total_profit": self._best_policy["total_profit"],
                                           "reevaluation_status": "mock_completed"}
            return records

        def save_results(self):
            production_engine.ADPTrainer.save_results(self)
            self._save_rollout_training_diagnostics()
            # Exercise the same extended output directory through standard
            # NumPy and CSV writers, without computing research observations.
            np.savez_compressed(os.path.join(self.output_dir, "adp_path_acceptance_arrays.npz"),
                                prices=np.ones((1, 1, 1)), od=np.zeros((1, 1, 1)))
            with open(os.path.join(self.output_dir, "adp_path_acceptance_rows.csv"), "w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["fixture", "no_solver"])
                writer.writerow(["long_path", True])

    engine.StageOptimizer, engine.ADPTrainer = Optimizer, Trainer
    return engine


@unittest.skipUnless(os.name == "nt", "Real Windows extended-path acceptance")
class BudgetedWorkerLongPathTests(unittest.TestCase):
    def setUp(self):
        owned = ROOT / "tests"
        temporary = tempfile.TemporaryDirectory(prefix="_baseline_path_", dir=owned)
        normal = Path(temporary.name).resolve()
        if not normal.is_relative_to(owned):
            raise ValueError("Owned path acceptance escaped workspace")
        temporary.name = str(runner.fs_path(normal))
        self.addCleanup(temporary.cleanup)
        self.temporary, self.root = temporary, normal

    def directory_for_target_length(self, length):
        filename = "run_stage_records.json"
        count = length - len(str(self.root)) - len(filename) - 2
        self.assertGreater(count, 0)
        self.assertLessEqual(count, 255)
        directory = self.root / ("d" * count)
        runner.fs_path(directory).mkdir()
        self.assertEqual(len(str(directory / filename)), length)
        return directory

    def test_real_failed_worker_temp_suffix_exceeds_260_and_new_writer_succeeds(self):
        directory = self.directory_for_target_length(230)
        target = directory / "run_stage_records.json"
        wanted = {"status": "完整贪心记录", "forwards": [{"phase_label": "greedy_init"}]}
        self.assertLess(len(str(target)), 260)
        self.assertGreater(len(str(target)) + len(f".{os.getpid()}.{'0' * 32}.tmp"), 260)
        original = runpy.run_path(str(runner.fs_path(BEFORE_LONGPATH_FIXTURE)), run_name="original_control_writer_fixture")
        with self.assertRaises(OSError):
            original["write_json"](target, wanted)
        calls = []
        real_replace = os.replace
        def replace(source, destination):
            calls.append((str(source), str(destination)))
            return real_replace(source, destination)
        with mock.patch.object(runner.os, "replace", side_effect=replace):
            runner.write_json(target, wanted)
        self.assertEqual(runner.read_json(target), wanted)
        self.assertTrue(all(src.startswith("\\\\?\\") and dst.startswith("\\\\?\\") for src, dst in calls))
        self.assertFalse(list(runner.fs_path(directory).glob("*.tmp")))

    def test_real_target_longer_than_260_reads_hashes_and_preserves_unc_conversion(self):
        directory = self.directory_for_target_length(310)
        target = directory / "run_stage_records.json"
        runner.write_json(target, {"unicode": "长路径"})
        self.assertEqual(runner.read_json(target), {"unicode": "长路径"})
        self.assertEqual(len(runner.digest(target)), 64)
        value = runner.fs_path(r"\\host\share\folder\result.json")
        self.assertEqual(str(value), r"\\?\UNC\host\share\folder\result.json")
        self.assertEqual(runner.fs_path(value), value)

    def run_worker(self, *, fail_lp=False, fail_final_records=False, fail_final_state=False):
        directory = self.directory_for_target_length(310)
        events = []
        engine = io_engine(events, fail_lp=fail_lp)
        data_module, demand_module, network_module = [ModuleType(name) for name in ("load_data", "demand", "network")]
        data_file = directory / "fixture_data.npz"
        np.savez(runner.fs_path(data_file), tau=np.zeros((1, 1)), M=np.zeros((1, 1, 1)))
        def load_fixture(path):
            events.append(("data_file", path))
            return production_data.load_data(path)
        data_module.load_data = load_fixture
        demand_module.DemandModel = lambda data: data
        network_module.TSEN = lambda tau: tau
        modules = {"adp_trainer": engine, "config": production_config, "load_data": data_module,
                   "demand": demand_module, "network": network_module}
        manifest = {"soft_stop_utc": None, "file_prefix": "adp", "scenario": {"credit_limit": 50_000_000}, "data_file": str(data_file)}
        stdout = io.StringIO()
        original_writer = runner.write_json
        def writer(path, payload):
            frame = sys._getframe(1)
            if (fail_final_records and Path(path).name == "run_stage_records.json" and frame.f_code.co_name == "worker"
                    and frame.f_locals.get("outcome") == "error" and payload.get("final_selected")):
                raise OSError("injected final records persistence failure")
            if fail_final_state and Path(path).name == "run_state.json" and payload.get("phase") == "finished":
                raise OSError("injected final state persistence failure")
            return original_writer(path, payload)
        with mock.patch.object(runner, "load_engine", return_value=(manifest, engine)), \
             mock.patch.dict(sys.modules, modules), \
             mock.patch.object(runner, "write_json", new=writer), \
             mock.patch("ctypes.windll.kernel32.SetThreadExecutionState", return_value=1) as awake, \
             contextlib.redirect_stdout(stdout):
            code = runner.worker(SimpleNamespace(run_dir=directory))
        self.assertIn(mock.call(0x80000000), awake.call_args_list)
        return directory, code, events, stdout.getvalue()

    def test_actual_wrapper_full_12_quarter_greedy_saves_best_then_lp_and_artifacts(self):
        directory, code, events, _ = self.run_worker()
        self.assertEqual(code, 0)
        self.assertIn(("greedy_checkpoint_before_lp", "greedy_init", 12, 12), events)
        self.assertEqual([event for event in events if event[0] == "LP"], [("LP", 0)])
        self.assertTrue(next(event[1] for event in events if event[0] == "output_dir").startswith("\\\\?\\"))
        self.assertTrue(next(event[1] for event in events if event[0] == "data_file").startswith("\\\\?\\"))
        state = runner.read_json(directory / "run_state.json")
        self.assertEqual((state["status"], state["solve_count"], state["successful_train_forward_count"]), ("completed", 25, 1))
        self.assertEqual(state["selected_results_dir"], str(directory))
        payload = runner.read_json(directory / "run_stage_records.json")
        self.assertEqual(len(payload["final_selected"]), 12)
        for filename in ("adp_best_policy.pkl", "adp_training_log.xlsx", "adp_config.txt", "adp_value_functions_final.txt",
                         "adp_financing_config.json", "adp_funding_summary.json", "adp_rollout_training_diagnostics.json",
                         "adp_path_acceptance_arrays.npz", "adp_path_acceptance_rows.csv"):
            self.assertTrue(runner.fs_path(directory / filename).is_file(), filename)
        with runner.fs_path(directory / "adp_best_policy.pkl").open("rb") as stream:
            checkpoint = pickle.load(stream)
        self.assertEqual((checkpoint["phase_label"], len(checkpoint["stage_records"])), ("train", 12))
        with np.load(runner.fs_path(directory / "adp_path_acceptance_arrays.npz")) as arrays:
            self.assertEqual(arrays["prices"].shape, (1, 1, 1))

    def test_lp_exception_persists_original_error_and_complete_greedy_fallback(self):
        directory, code, events, stdout = self.run_worker(fail_lp=True)
        self.assertEqual(code, 1)
        state = runner.read_json(directory / "run_state.json")
        self.assertEqual(state["status"], "error")
        self.assertIn("injected LP failure", state["error"])
        self.assertTrue(state["has_complete_selected_policy"])
        self.assertEqual(state["successful_train_forward_count"], 0)
        self.assertEqual(state["final_policy_selection"]["selected_phase"], "greedy_init")
        self.assertIn(("greedy_checkpoint_before_lp", "greedy_init", 12, 12), events)
        self.assertIn("injected LP failure", stdout)

    def test_saved_long_path_checkpoint_recovers_without_any_optimizer_call(self):
        directory, code, _, _ = self.run_worker()
        self.assertEqual(code, 0)
        events = []
        engine = io_engine(events)
        manifest = {"file_prefix": "adp", "scenario": {"credit_limit": 50_000_000}, "data_file": "unused"}
        with mock.patch.object(runner, "load_engine", return_value=(manifest, engine)), \
             mock.patch.dict(sys.modules, {"adp_trainer": engine}), \
             contextlib.redirect_stdout(io.StringIO()):
            runner.recover(SimpleNamespace(run_dir=directory, recovery_reason="offline_long_path_acceptance"))
        self.assertEqual(events, [])
        state = runner.read_json(directory / "run_state.json")
        self.assertEqual(state["selected_results_dir"], str(directory / "recovery"))
        self.assertEqual(state["status"], "error_recovered")
        payload = runner.read_json(directory / "recovery/run_stage_records.json")
        self.assertEqual(len(payload["final_selected"]), 12)
        self.assertTrue(runner.fs_path(directory / "recovery/adp_training_log.xlsx").is_file())
        self.assertTrue(runner.fs_path(directory / "recovery/adp_financing_config.json").is_file())

    def test_secondary_records_failure_preserves_first_error_and_releases_awake(self):
        directory, code, _, stdout = self.run_worker(fail_lp=True, fail_final_records=True)
        self.assertEqual(code, 1)
        state = runner.read_json(directory / "run_state.json")
        self.assertIn("injected LP failure", state["error"])
        self.assertIn("final records persistence failure", state["control_persistence_errors"][0])
        self.assertIn("final records persistence failure", stdout)

    def test_secondary_records_and_state_failures_do_not_mask_original_or_leak_awake(self):
        directory, code, _, stdout = self.run_worker(fail_lp=True, fail_final_records=True, fail_final_state=True)
        self.assertEqual(code, 1)
        self.assertIn("injected LP failure", stdout)
        self.assertIn("final records persistence failure", stdout)
        self.assertIn("final state persistence failure", stdout)
        self.assertTrue(runner.fs_path(directory / "adp_best_policy.pkl").is_file())


if __name__ == "__main__":
    unittest.main()
