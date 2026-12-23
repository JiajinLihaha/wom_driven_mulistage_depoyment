"""Authenticate greedy resume capsules and bounded save retries without a solver."""
import builtins
import copy
from dataclasses import dataclass
import errno
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from scripts import run_baseline_budgeted as runner


ROOT = Path(__file__).resolve().parents[1]


@dataclass
class SeedStageRecord:
    stage: int
    objective: float
    fleet_size: int
    avg_price: float
    total_demand: float
    wom_pre: float
    wom_o_pre: float
    prices: np.ndarray
    od: np.ndarray


class FakeClock:
    def __init__(self):
        self.elapsed = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.elapsed

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.elapsed += seconds


def windows_error(code):
    error = PermissionError(errno.EACCES, "Simulated checkpoint sharing error")
    error.winerror = code
    return error


class GreedySeedValidationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.source = Path(self.temporary.name) / "failed_source"
        self.run_dir = Path(self.temporary.name) / "new_resume"
        self.source.mkdir()
        self.run_dir.mkdir()
        self.financing = {"credit_limit": 20000000, "loan_annual_interest_rate": .03,
                          "loan_periods_per_year": 4, "loan_period_interest_rate": .0075,
                          "gamma": .99, "funding_timing_version": "lease_upfront_interest_v1"}
        self.trainer = SimpleNamespace(n_stages=3, credit_limit=20000000,
                                       _financing_config=mock.Mock(return_value=copy.deepcopy(self.financing)))
        self.original = {
            "file_prefix": "old_adp", "source_sha256": {"config.py": "a" * 64, "model.py": "b" * 64},
            "data_sha256": "c" * 64, "scenario": {"credit_limit": 20000000, "p_o": 10},
            "financing": copy.deepcopy(self.financing),
            "delivery_deadline_utc": "2026-10-11T12:00:00+00:00",
            "soft_stop_utc": "2026-10-11T09:30:00+00:00",
            "hard_stop_utc": "2026-10-11T10:00:00+00:00",
        }
        self.write_json(self.source / "run_manifest.json", self.original)
        records = [SeedStageRecord(stage, 100.0 + stage, 1 + stage, 8.0,
                                   16.0, 0.0, 0.0, np.full((2, 2, 4), 8.0), np.ones((2, 2, 4)))
                   for stage in range(3)]
        self.best = {
            "phase_label": "greedy_init", "iteration": 0, "credit_limit": 20000000,
            "p_o": 10, "financing": copy.deepcopy(self.financing), "n_stages": 3,
            "stage_records": records, "total_profit": sum(record.objective for record in records),
            "state": {"family_vfs": [None] * 3, "vf_bin_initialized": [None] * 3,
                      "rollout_targets": [{} for _ in range(3)], "reference_records": None,
                      "last_funding_account": {"cash": 303.0, "remaining_credit": 19000000.0,
                                               "outstanding_principal": 1000000.0}},
        }
        self.manifest = copy.deepcopy(self.original)
        self.manifest["file_prefix"] = "new_adp"
        self.manifest["resume_greedy_seed"] = {
            "source_run_directory": str(self.source), "seed_file": "verified_greedy_seed.pkl",
            "source_manifest_sha256": runner.digest(self.source / "run_manifest.json"),
        }
        self.persist_best()

    def write_json(self, path, value):
        path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")

    def persist_best(self, synchronize_raw=True):
        content = pickle.dumps(self.best, protocol=pickle.HIGHEST_PROTOCOL)
        checkpoint = self.source / "old_adp_best_policy.pkl"
        local = self.run_dir / "verified_greedy_seed.pkl"
        checkpoint.write_bytes(content)
        local.write_bytes(content)
        self.manifest["resume_greedy_seed"]["checkpoint_sha256"] = runner.digest(local)
        if synchronize_raw:
            self.raw = {"forwards": [{"iteration": 0, "phase_label": "greedy_init",
                                      "stage_records": runner.scalar_records(self.best["stage_records"])}]}
            self.persist_raw()

    def persist_raw(self):
        path = self.source / "run_stage_records.json"
        self.write_json(path, self.raw)
        self.manifest["resume_greedy_seed"]["source_stage_records_sha256"] = runner.digest(path)

    def load(self, manifest=None):
        return runner.load_greedy_seed(self.manifest if manifest is None else manifest,
                                       self.run_dir, self.trainer)

    def test_complete_authenticated_seed_loads_without_solver_imports_or_writes(self):
        paths = [self.source / "run_manifest.json", self.source / "old_adp_best_policy.pkl",
                 self.source / "run_stage_records.json", self.run_dir / "verified_greedy_seed.pkl"]
        before = {path: path.read_bytes() for path in paths}
        real_import = builtins.__import__

        def forbid_solver(name, *args, **kwargs):
            if name.split(".", 1)[0] in {"config", "model", "adp_trainer", "funding", "gurobipy"}:
                raise AssertionError(f"Greedy authentication imported live engine: {name}")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", side_effect=forbid_solver):
            loaded = self.load()
        self.assertEqual(loaded["phase_label"], "greedy_init")
        self.assertEqual(loaded["iteration"], 0)
        self.assertEqual(loaded["total_profit"], 303.0)
        self.assertEqual(runner.scalar_records(loaded["stage_records"]), self.raw["forwards"][0]["stage_records"])
        for old, new in zip(self.best["stage_records"], loaded["stage_records"]):
            np.testing.assert_array_equal(old.prices, new.prices)
            np.testing.assert_array_equal(old.od, new.od)
        self.assertEqual(loaded["state"], self.best["state"])
        self.assertEqual({path: path.read_bytes() for path in paths}, before)
        self.trainer._financing_config.assert_called_once_with()

    def test_no_resume_seed_returns_none(self):
        self.assertIsNone(self.load({}))
        self.trainer._financing_config.assert_not_called()

    def test_changed_source_manifest_fingerprint_is_rejected(self):
        with (self.source / "run_manifest.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "manifest指纹"):
            self.load()

    def test_changed_local_or_source_checkpoint_fingerprint_is_rejected(self):
        for path in (self.run_dir / "verified_greedy_seed.pkl", self.source / "old_adp_best_policy.pkl"):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                path.write_bytes(original + b"changed")
                with self.assertRaisesRegex(ValueError, "检查点指纹"):
                    self.load()
                path.write_bytes(original)

    def test_changed_source_raw_fingerprint_is_rejected(self):
        with (self.source / "run_stage_records.json").open("a", encoding="utf-8") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "季度记录指纹"):
            self.load()

    def test_resume_cannot_change_source_data_scenario_financing_or_deadlines(self):
        replacements = {
            "source_sha256": {"config.py": "changed"}, "data_sha256": "changed",
            "scenario": {"credit_limit": 15000000, "p_o": 10},
            "financing": {**self.financing, "loan_annual_interest_rate": .04},
            "delivery_deadline_utc": "2026-10-11T13:00:00+00:00",
            "soft_stop_utc": "2026-10-11T10:30:00+00:00",
            "hard_stop_utc": "2026-10-11T11:00:00+00:00",
        }
        for name, value in replacements.items():
            with self.subTest(field=name):
                changed = copy.deepcopy(self.manifest)
                changed[name] = value
                with self.assertRaisesRegex(ValueError, name):
                    self.load(changed)

    def test_seed_path_must_be_in_new_run_root(self):
        for path in ("../outside.pkl", str(self.source / "old_adp_best_policy.pkl"), "nested/seed.pkl"):
            with self.subTest(seed_file=path):
                changed = copy.deepcopy(self.manifest)
                changed["resume_greedy_seed"]["seed_file"] = path
                with self.assertRaisesRegex(ValueError, "本次独立目录"):
                    self.load(changed)

    def test_only_phase_greedy_iteration_zero_is_accepted(self):
        base = copy.deepcopy(self.best)
        for field, value in (("phase_label", "train"), ("iteration", 1)):
            with self.subTest(field=field):
                self.best = copy.deepcopy(base)
                self.best[field] = value
                self.persist_best()
                with self.assertRaisesRegex(ValueError, "第0轮完整贪心"):
                    self.load()

    def test_checkpoint_credit_competitor_price_and_financing_must_match(self):
        base = copy.deepcopy(self.best)
        for field, value, reason in (("credit_limit", 10000000, "额度或竞争价格"),
                                      ("p_o", 11, "额度或竞争价格"),
                                      ("financing", {**self.financing, "loan_period_interest_rate": .01}, "融资版本或利率")):
            with self.subTest(field=field):
                self.best = copy.deepcopy(base)
                self.best[field] = value
                self.persist_best()
                with self.assertRaisesRegex(ValueError, reason):
                    self.load()

    def test_number_of_quarters_and_records_must_be_complete(self):
        base = copy.deepcopy(self.best)
        for field, value in (("n_stages", 2), ("stage_records", base["stage_records"][:2])):
            with self.subTest(field=field):
                self.best = copy.deepcopy(base)
                self.best[field] = value
                self.persist_best()
                with self.assertRaisesRegex(ValueError, "完整季度轨迹"):
                    self.load()

    def test_quarter_order_and_finite_actual_profit_are_required(self):
        base = copy.deepcopy(self.best)
        for field, value in (("stage", 2), ("objective", float("nan")), ("objective", float("inf"))):
            with self.subTest(field=field, value=value):
                self.best = copy.deepcopy(base)
                setattr(self.best["stage_records"][0], field, value)
                self.persist_best()
                with self.assertRaisesRegex(ValueError, "季度顺序或实际利润"):
                    self.load()

    def test_finite_matching_three_dimensional_price_and_demand_arrays_required(self):
        base = copy.deepcopy(self.best)
        cases = [("prices", np.full((2, 2, 4), np.nan)), ("prices", np.full((2, 2, 4), np.inf)),
                 ("od", np.full((2, 2, 4), np.nan)), ("od", np.full((2, 2, 4), np.inf)),
                 ("od", np.full((2, 2, 4), -1.0)), ("od", np.ones((1, 2, 4))),
                 ("prices", np.ones((2, 8)))]
        for field, value in cases:
            with self.subTest(field=field, shape=value.shape, sample=value.flat[0]):
                self.best = copy.deepcopy(base)
                setattr(self.best["stage_records"][0], field, value)
                self.persist_best()
                with self.assertRaisesRegex(ValueError, "价格或需求矩阵无效"):
                    self.load()
        self.best = copy.deepcopy(base)
        self.best["stage_records"][0].prices = np.ones((2, 8))
        self.best["stage_records"][0].od = np.ones((2, 8))
        self.persist_best()
        with self.assertRaisesRegex(ValueError, "价格或需求矩阵无效"):
            self.load()

    def test_checkpoint_total_profit_must_equal_record_sum(self):
        self.best["total_profit"] += .01
        self.persist_best()
        with self.assertRaisesRegex(ValueError, "实际利润与保存季度记录"):
            self.load()

    def test_authenticated_raw_scalars_must_match_saved_records(self):
        self.raw["forwards"][0]["stage_records"][1]["fleet_size"] += 1
        self.persist_raw()
        with self.assertRaisesRegex(ValueError, "原始完整贪心前向记录"):
            self.load()

    def test_raw_forward_must_be_greedy_zero(self):
        original = copy.deepcopy(self.raw)
        for field, value in (("phase_label", "train"), ("iteration", 1)):
            with self.subTest(field=field):
                self.raw = copy.deepcopy(original)
                self.raw["forwards"][0][field] = value
                self.persist_raw()
                with self.assertRaisesRegex(ValueError, "原始完整贪心前向记录"):
                    self.load()

    def test_any_partial_vf_initialization_is_rejected(self):
        base = copy.deepcopy(self.best)
        for field, value in (("family_vfs", [None, {"slope": 1.0}, None]),
                             ("family_vfs", [None, None]),
                             ("vf_bin_initialized", [None, False, None]),
                             ("vf_bin_initialized", [])):
            with self.subTest(field=field, value=value):
                self.best = copy.deepcopy(base)
                self.best["state"][field] = value
                self.persist_best()
                with self.assertRaisesRegex(ValueError, "已有VF状态"):
                    self.load()

    def test_training_targets_or_reference_records_are_rejected(self):
        base = copy.deepcopy(self.best)
        for field, value in (("rollout_targets", [{}, {1: 100.0}, {}]),
                             ("rollout_targets", [{}, {}]), ("reference_records", [])):
            with self.subTest(field=field, value=value):
                self.best = copy.deepcopy(base)
                self.best["state"][field] = value
                self.persist_best()
                with self.assertRaisesRegex(ValueError, "训练目标或参考策略"):
                    self.load()

    def test_full_funding_account_must_be_present(self):
        self.best["state"]["last_funding_account"] = None
        self.persist_best()
        with self.assertRaisesRegex(ValueError, "完整融资账户"):
            self.load()


class CheckpointSaveRetryTests(unittest.TestCase):
    def test_callback_return_value_is_preserved(self):
        expected = object()
        callback = mock.Mock(return_value=expected)
        self.assertIs(runner.retry_checkpoint_save(callback), expected)
        callback.assert_called_once_with()

    def test_transient_windows_errors_retry_the_same_callback(self):
        for code in (5, 32, 33):
            with self.subTest(winerror=code):
                expected = object()
                callback = mock.Mock(side_effect=[windows_error(code), windows_error(code), expected])
                clock = FakeClock()
                with mock.patch.object(runner.time, "monotonic", side_effect=clock.monotonic), \
                        mock.patch.object(runner.time, "sleep", side_effect=clock.sleep):
                    self.assertIs(runner.retry_checkpoint_save(callback), expected)
                self.assertEqual(callback.call_args_list, [mock.call(), mock.call(), mock.call()])
                self.assertEqual(len(clock.sleeps), 2)

    def test_permanent_windows_denial_stops_after_five_seconds(self):
        for code in (5, 32, 33):
            with self.subTest(winerror=code):
                error = windows_error(code)
                callback = mock.Mock(side_effect=error)
                clock = FakeClock()
                with mock.patch.object(runner.time, "monotonic", side_effect=clock.monotonic), \
                        mock.patch.object(runner.time, "sleep", side_effect=clock.sleep):
                    with self.assertRaises(PermissionError) as raised:
                        runner.retry_checkpoint_save(callback)
                self.assertIs(raised.exception, error)
                self.assertGreater(callback.call_count, 1)
                self.assertLessEqual(clock.elapsed, 5.0)
                self.assertAlmostEqual(clock.elapsed, 5.0)

    def test_other_errors_are_not_retried_or_hidden(self):
        for error in (PermissionError(errno.EACCES, "No Windows error code"),
                      OSError(errno.EIO, "Disk error"), windows_error(87), RuntimeError("Invalid checkpoint")):
            with self.subTest(error=str(error)):
                callback = mock.Mock(side_effect=error)
                with mock.patch.object(runner.time, "sleep") as sleep:
                    with self.assertRaises(type(error)) as raised:
                        runner.retry_checkpoint_save(callback)
                self.assertIs(raised.exception, error)
                callback.assert_called_once_with()
                sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
