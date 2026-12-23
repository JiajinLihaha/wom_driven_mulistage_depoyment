"""线程配置校验及微型真实 MILP/LP 的实际参数验收。"""
import contextlib
import io
import os
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

import numpy as np

import config
import model
import network


class SolverThreadConfigTests(unittest.TestCase):
    def load_config(self, value):
        with patch.dict(os.environ):
            if value is None:
                os.environ.pop("ADP_GUROBI_THREADS", None)
            else:
                os.environ["ADP_GUROBI_THREADS"] = value
            return runpy.run_path(str(Path(config.__file__)))

    def test_default_zero_and_explicit_thread_count(self):
        self.assertEqual(self.load_config(None)["GUROBI_THREADS"], 0)
        self.assertEqual(self.load_config("0")["GUROBI_THREADS"], 0)
        self.assertEqual(self.load_config("6")["GUROBI_THREADS"], 6)

    def test_invalid_environment_fails_during_config_load(self):
        for value in ("-1", "1.5", "six", ""):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.load_config(value)

    def test_validation_rejects_noninteger_or_negative_values(self):
        for value in (-1, 1.5, "6", True):
            with (self.subTest(value=value), patch.object(config, "GUROBI_THREADS", value),
                  self.assertRaisesRegex(ValueError, "GUROBI_THREADS")):
                config.validate_config()


class _RecordingModel:
    """Delegate to a real Gurobi model and inspect Threads immediately before solving."""
    def __init__(self, real_model, records):
        self._model = real_model
        self._records = records

    def __getattr__(self, name):
        return getattr(self._model, name)

    def optimize(self):
        self._records.append((self._model.ModelName, self._model.Params.Threads))
        return self._model.optimize()


class SolverThreadModelTests(unittest.TestCase):
    def test_real_milp_and_lp_use_configured_threads_before_optimize(self):
        original_model = model.gp.Model
        for threads in (6, 0):
            with self.subTest(threads=threads):
                records = []

                def build_model(*args, **kwargs):
                    return _RecordingModel(original_model(*args, **kwargs), records)

                with (patch.object(network, "N_REGIONS", 1),
                      patch.object(network, "T_PERIODS", 2),
                      patch.object(model, "MIN_INITIAL_FLEET", 1),
                      patch.object(model, "GUROBI_THREADS", threads),
                      patch.object(model.gp, "Model", side_effect=build_model),
                      contextlib.redirect_stdout(io.StringIO())):
                    tsen = network.TSEN(np.zeros((1, 1)))
                    od = np.zeros((1, 1, 2))
                    rent = model.DAYS_PER_STAGE * model.C_LEASE_BASE
                    opt = model.StageOptimizer(tsen, stage=0, initial_budget=rent,
                                               time_limit=5)
                    milp = opt.solve(od, fixed_fleet=1)
                    lp = opt.solve_lp_relaxation(od, fixed_fleet=1, return_details=True)
                self.assertIsNotNone(milp)
                self.assertIsNotNone(lp)
                self.assertAlmostEqual(milp["current_profit"], -rent)
                self.assertAlmostEqual(lp["profit"], -rent)
                self.assertEqual(records, [("Stage_0_MILP", threads),
                                           ("Stage_0_LP_relax", threads)])


if __name__ == "__main__":
    unittest.main()
