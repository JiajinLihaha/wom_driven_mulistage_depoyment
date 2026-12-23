"""The operating feedback changes sign at 85% in both live stage engines."""
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "standard_experiment" / "vfa_shared_20261203" / "engine"
SUPPORT = ROOT / "ParaTestResult" / "wa261017_181948_d59d" / "c"


class BaselineThresholdTests(unittest.TestCase):
    def test_service_rates_in_market_and_optimizer(self):
        import config
        import demand
        import model
        import network

        self.assertEqual((config.LAMBDA_1, config.LAMBDA_2, config.LAMBDA_O), (3, 17, 1))
        # Two opposite trips at the same time. With identical quotes and
        # reputations, each platform receives 100 requests in each direction.
        tau = np.array([[0, 1], [1, 0]])
        market = np.zeros((2, 2, 3))
        market[0, 1, 0] = market[1, 0, 0] = 200
        with patch.object(network, "N_REGIONS", 2), patch.object(network, "T_PERIODS", 3), \
             patch.object(model, "_PRICE_LEVELS", np.array([config.P_O])):
            tsen = network.TSEN(tau)
            optimizer = model.StageOptimizer(tsen, stage=1, initial_budget=10_000_000,
                                             time_limit=10, mip_gap_override=0)
            for fleet in (168, 170, 172):
                with self.subTest(rate=fleet / 200):
                    prior = .25
                    args = dict(wom=prior, wom_o=prior, fixed_fleet=fleet)
                    result = optimizer.solve(market, **args)
                    lp = optimizer.solve_lp_relaxation(market, **args, return_details=True)
                    self.assertAlmostEqual(result["total_served"], fleet)
                    self.assertAlmostEqual(result["total_unmet"], 200-fleet)
                    self.assertAlmostEqual(result["kappa"], 400)
                    # At 84%, 85%, 86%, the feedback is -0.1, 0, +0.1.
                    expected = .9 * prior + (fleet-170) / 20
                    self.assertAlmostEqual(result["wom_post"], expected)
                    self.assertAlmostEqual(lp["wom_post"], expected)
                    market_model = demand.DemandModel({"M": market, "tau": tau})
                    market_model.wom = market_model.wom_o = prior
                    market_model.update_wom(fleet, 200-fleet, 400)
                    market_model.update_wom_o(200, 200-fleet, 400)
                    self.assertAlmostEqual(market_model.wom, expected)
                    self.assertAlmostEqual(result["wom_o_post"], market_model.wom_o)

    def test_g5_engine_with_its_frozen_support_modules(self):
        env = dict(os.environ, AEV_VFA_VARIANT="single_demand", ADP_WOM_FEEDBACK_ENABLED="1",
                   ADP_GUROBI_THREADS="1", PYTHONIOENCODING="utf-8")
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--g5"],
                               env=env, capture_output=True, text=True, encoding="utf-8", timeout=60)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)


if __name__ == "__main__" and sys.argv[1:] == ["--g5"]:
    sys.path[:0] = [str(ENGINE), str(SUPPORT)]
    unittest.main(argv=[sys.argv[0], "BaselineThresholdTests.test_service_rates_in_market_and_optimizer"])
