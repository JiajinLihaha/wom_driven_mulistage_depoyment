"""Resume only a completed greedy pass; keep initialization and budget controls."""
import contextlib
import datetime as dt
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np  # Keep scalar_records' dependency loaded across patched module scopes.

from scripts import run_baseline_budgeted as runner


_spec = importlib.util.spec_from_file_location(
    "_greedy_resume_worker_fixture", Path(__file__).with_name("test_budgeted_worker_control.py"))
fixture = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = fixture
_spec.loader.exec_module(fixture)


class GreedyResumeControlTests(unittest.TestCase):
    def run_worker(self, mode="normal", with_seed=True, expired=False):
        with tempfile.TemporaryDirectory(prefix="_tmp_greedy_resume_", dir=runner.ROOT) as temp:
            directory = Path(temp)
            engine = fixture.fake_engine(directory, "normal")
            events, instances = [], []
            original_optimizer, original_trainer = engine.StageOptimizer, engine.ADPTrainer

            class CountingOptimizer(original_optimizer):
                def solve(self):
                    events.append(("MILP", self.stage))
                    return super().solve()

                def solve_lp_relaxation(self):
                    events.append(("LP", self.stage))
                    return super().solve_lp_relaxation()

            class InitializationTrainer(original_trainer):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs)
                    instances.append(self)
                    self.last_funding_account = None
                    self.family_vfs = [None] * self.n_stages
                    self.greedy_records = None
                    self.reference_records = None

                def _forward_pass(self, *args, **kwargs):
                    label = kwargs.get("label", args[2] if len(args) > 2 else "forward")
                    events.append(("base_forward", label, kwargs.get("use_vf", False)))
                    return super()._forward_pass(*args, **kwargs)

                def greedy_init(self):
                    if mode == "wrong_vf":
                        self._forward_pass(label="greedy_init", use_vf=True)
                        raise AssertionError("A VF forward must reject the greedy seed")
                    if mode == "train_before_greedy":
                        self._forward_pass(label="train_iter90", use_vf=True)
                    records = self._forward_pass(phase_config=None, use_vf=False, label="greedy_init")
                    self.greedy_records = records
                    log = fixture.MicroLog(0, "greedy_init", records, sum(row.objective for row in records))
                    self.iteration_logs.append(log)
                    self._append_iteration_log(log)
                    if mode == "cancel_before_lp":
                        self.assert_checkpoint_before_cancel = (directory / "micro_best_policy.pkl").is_file()
                        runner.write_json(directory / "stop_requested.json", {"reason": "stop after reused best"})
                    self._init_slopes_from_lp(records)
                    self.reference_records = records
                    self._bootstrap_all_vfs_by_rollout(records=records, use_vf_policy=False, blend=1.)
                    if mode == "repeat_greedy":
                        self._forward_pass(label="greedy_init", use_vf=False)

                def _init_slopes_from_lp(self, records):
                    events.append(("lp_initialization", [row.stage for row in records]))
                    engine.StageOptimizer(0).solve_lp_relaxation()
                    self.family_vfs = ["initialized_from_lp"] * self.n_stages

                def _bootstrap_all_vfs_by_rollout(self, records, use_vf_policy, blend):
                    events.append(("bootstrap_A", use_vf_policy, blend, [row.stage for row in records]))

                def train(self):
                    events.append(("train",))
                    return super().train()

            engine.StageOptimizer, engine.ADPTrainer = CountingOptimizer, InitializationTrainer
            seed = {"iteration": 0, "phase_label": "greedy_init", "n_stages": 3,
                    "total_profit": 6., "stage_records": [fixture.MicroRecord(stage, float(stage + 1)) for stage in range(3)],
                    "state": {"last_funding_account": SimpleNamespace(cash=25., audit=["saved_greedy"]),
                              "family_vfs": [None] * 3, "reference_records": None}}
            manifest = {"soft_stop_utc": (runner.utcnow() - dt.timedelta(seconds=1)).isoformat() if expired else None,
                        "delivery_deadline_utc": "2030-01-01T00:00:00+00:00", "hard_stop_utc": None,
                        "file_prefix": "micro", "scenario": {"credit_limit": 1000}, "data_file": "unused"}
            if with_seed:
                manifest["resume_greedy_seed"] = {"source_run_directory": "unchanged_original_run"}
            original_deadlines = {name: manifest[name] for name in ("soft_stop_utc", "hard_stop_utc", "delivery_deadline_utc")}
            config, data_module, demand, network = (ModuleType(name) for name in ("config", "load_data", "demand", "network"))
            config.dump_config = lambda *args: None
            data_module.load_data = lambda path: {"tau": [[0]]}
            demand.DemandModel = lambda data: data
            network.TSEN = lambda tau: tau
            modules = {"adp_trainer": engine, "config": config, "load_data": data_module,
                       "demand": demand, "network": network}
            with patch.object(runner, "load_engine", return_value=(manifest, engine)), \
                    patch.object(runner, "load_greedy_seed", return_value=seed if with_seed else None), \
                    patch.dict(sys.modules, modules), contextlib.redirect_stdout(io.StringIO()):
                code = runner.worker(SimpleNamespace(run_dir=directory))
            return {"code": code, "state": runner.read_json(directory / "run_state.json"),
                    "payload": runner.read_json(directory / "run_stage_records.json"),
                    "checkpoint": (directory / "micro_best_policy.pkl").is_file(),
                    "selected": runner.read_json(directory / "micro_saved.json"),
                    "events": events, "trainer": instances[0], "seed": seed,
                    "deadlines_before": original_deadlines,
                    "deadlines_after": {name: manifest[name] for name in original_deadlines}}

    def test_seed_skips_greedy_solves_but_keeps_lp_A_and_training(self):
        result = self.run_worker()
        self.assertEqual(result["code"], 0)
        self.assertEqual(result["state"]["status"], "completed")
        self.assertEqual(result["state"]["solve_count"], 4)  # One LP and three actual training quarters.
        self.assertEqual(sum(event[0] == "LP" for event in result["events"]), 1)
        self.assertEqual(sum(event[0] == "MILP" for event in result["events"]), 3)
        self.assertIn(("bootstrap_A", False, 1., [0, 1, 2]), result["events"])
        self.assertLess(next(i for i, event in enumerate(result["events"]) if event[0] == "lp_initialization"),
                        next(i for i, event in enumerate(result["events"]) if event[0] == "bootstrap_A"))
        self.assertLess(next(i for i, event in enumerate(result["events"]) if event[0] == "bootstrap_A"),
                        next(i for i, event in enumerate(result["events"]) if event[0] == "train"))
        self.assertFalse(any(event[:2] == ("base_forward", "greedy_init") for event in result["events"]))
        self.assertEqual(result["state"]["successful_train_forward_count"], 1)
        self.assertEqual(result["selected"]["selected_phase"], "train")
        greedy = result["payload"]["forwards"][0]
        self.assertEqual(greedy["trajectory_source"], "verified_greedy_checkpoint")
        self.assertEqual(result["payload"]["forwards"][1]["trajectory_source"], "current_solver")
        self.assertEqual(result["deadlines_before"], result["deadlines_after"])
        trainer, seed = result["trainer"], result["seed"]
        self.assertIsNot(trainer.greedy_records, seed["stage_records"])
        self.assertIsNot(trainer.greedy_records[0], seed["stage_records"][0])
        self.assertIsNot(trainer.last_funding_account, seed["state"]["last_funding_account"])
        trainer.greedy_records[0].objective = -100.
        trainer.last_funding_account.audit.append("changed_after_restore")
        self.assertEqual(seed["stage_records"][0].objective, 1.)
        self.assertEqual(seed["state"]["last_funding_account"].audit, ["saved_greedy"])

    def test_default_no_seed_runs_original_greedy_then_initialization(self):
        result = self.run_worker(with_seed=False)
        self.assertEqual(result["state"]["solve_count"], 7)
        self.assertIn(("base_forward", "greedy_init", False), result["events"])
        self.assertEqual(result["payload"]["forwards"][0]["trajectory_source"], "current_solver")
        self.assertIn(("bootstrap_A", False, 1., [0, 1, 2]), result["events"])

    def test_cancel_before_lp_preserves_new_checkpoint_and_complete_greedy_fallback(self):
        result = self.run_worker(mode="cancel_before_lp")
        self.assertTrue(result["trainer"].assert_checkpoint_before_cancel)
        self.assertTrue(result["checkpoint"])
        self.assertEqual(result["state"]["status"], "cancelled")
        self.assertEqual(result["state"]["solve_count"], 0)
        self.assertFalse(any(event[0] in ("LP", "MILP", "bootstrap_A", "train") for event in result["events"]))
        self.assertEqual(len(result["payload"]["final_selected"]), 3)
        self.assertEqual(result["selected"]["selected_phase"], "greedy_init")
        self.assertEqual(result["selected"]["reevaluation_status"], "skipped_cancelled")
        self.assertEqual(result["state"]["successful_train_forward_count"], 0)

    def test_expired_original_deadline_stops_before_seed_consumption_or_new_best(self):
        result = self.run_worker(expired=True)
        self.assertEqual(result["state"]["status"], "time_budget")
        self.assertEqual(result["state"]["solve_count"], 0)
        self.assertFalse(result["checkpoint"])
        self.assertFalse(result["state"]["has_complete_selected_policy"])
        self.assertIs(result["trainer"]._resume_greedy_seed, result["seed"])
        self.assertIsNone(result["trainer"].last_funding_account)
        self.assertEqual(result["deadlines_before"], result["deadlines_after"])

    def test_vf_greedy_cannot_reuse_seed_or_solve(self):
        result = self.run_worker(mode="wrong_vf")
        self.assertEqual(result["code"], 1)
        self.assertEqual(result["state"]["status"], "error")
        self.assertEqual(result["state"]["solve_count"], 0)
        self.assertIn("ValueError", result["state"]["error"])
        self.assertIs(result["trainer"]._resume_greedy_seed, result["seed"])
        self.assertFalse(result["checkpoint"])

    def test_seed_is_consumed_once_and_repeated_greedy_uses_solver(self):
        result = self.run_worker(mode="repeat_greedy")
        self.assertEqual(result["state"]["solve_count"], 7)
        greedy = [item for item in result["payload"]["forwards"] if item["phase_label"] == "greedy_init"]
        self.assertEqual([item["trajectory_source"] for item in greedy], ["verified_greedy_checkpoint", "current_solver"])
        self.assertIsNone(result["trainer"]._resume_greedy_seed)
        self.assertEqual(sum(event[:2] == ("base_forward", "greedy_init") for event in result["events"]), 1)

    def test_pending_seed_does_not_replace_a_training_forward(self):
        result = self.run_worker(mode="train_before_greedy")
        self.assertEqual(result["state"]["solve_count"], 7)
        self.assertIn(("base_forward", "train_iter90", True), result["events"])
        first, greedy = result["payload"]["forwards"][:2]
        self.assertEqual(first["trajectory_source"], "current_solver")
        self.assertEqual(first["phase_label"], "train")
        self.assertEqual(greedy["trajectory_source"], "verified_greedy_checkpoint")


if __name__ == "__main__":
    unittest.main()
