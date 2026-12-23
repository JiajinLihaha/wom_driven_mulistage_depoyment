"""Tiny operational fits for Eq. (15g), for the common and G5 stage solvers."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "standard_experiment" / "vfa_shared_20261203" / "engine"


class RegionalDayBalanceTests(unittest.TestCase):
    def case(self, tau, slots, requests, stage=0):
        import model
        import network

        with patch.object(network, "N_REGIONS", 2), patch.object(network, "T_PERIODS", slots):
            with contextlib.redirect_stdout(io.StringIO()):
                tsen = network.TSEN(np.array(tau))
        # The order of the two boundary lists has no mathematical meaning.
        tsen.sink_arcs.reverse()
        od = np.zeros((2, 2, slots))
        for i, j, t in requests:
            od[i, j, t] = 1000
        opt = model.StageOptimizer(tsen, stage=stage, initial_budget=100000,
                                   time_limit=10, mip_gap_override=0)
        return tsen, od, opt

    def assert_endpoints(self, tsen, result, fleet):
        flows = result["flows"]
        starts = np.zeros(2)
        ends = np.zeros(2)
        for a in tsen.source_arcs:
            starts[tsen.arcs[a].dest] += flows[a]
        for a in tsen.sink_arcs:
            ends[tsen.arcs[a].origin] += flows[a]
        np.testing.assert_allclose(starts, ends, rtol=0, atol=1e-6)
        self.assertAlmostEqual(starts.sum(), fleet)

    def test_one_way_service_without_a_return_is_impossible(self):
        # A->B is lucrative and physically possible. With no B->A arc at all,
        # even the continuous relaxation cannot return any A->B flow to A.
        tsen, od, opt = self.case([[0, 1], [0, 0]], 3, [(0, 1, 0)])
        self.assertTrue(tsen.service_arcs)
        for fixed in (1, None):  # fixed-fleet rollout and free deployment
            with self.subTest(fixed=fixed):
                result = opt.solve(od, fixed_fleet=fixed)
                self.assertIsNotNone(result)
                self.assertEqual(result["fleet_size"], 1)
                self.assertAlmostEqual(result["total_served"], 0)
                self.assert_endpoints(tsen, result, 1)
        lp = opt.solve_lp_relaxation(od, fixed_fleet=1, return_details=True)
        self.assertIsNotNone(lp)
        self.assertAlmostEqual(lp["served"], 0)

    def test_empty_return_makes_a_profitable_one_way_request_feasible(self):
        # One car can carry A->B, recharge, drive empty B->A and recharge.
        import model

        tsen, od, opt = self.case([[0, 1], [1, 0]], 5, [(0, 1, 0)])
        result = opt.solve(od, fixed_fleet=1)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["total_served"], 1)
        self.assertAlmostEqual(sum(result["flows"][a] for a in tsen.rebalance_arcs), 1)
        self.assert_endpoints(tsen, result, 1)
        expected = model.DAYS_PER_STAGE * (
            model.P_MAX - model.C_A - 2 * model.ENERGY_PER_PERIOD * model.ELECTRICITY_COST
            - model.C_LEASE_BASE
        )
        self.assertAlmostEqual(result["current_profit"], expected)
        lp = opt.solve_lp_relaxation(od, fixed_fleet=1, return_details=True)
        self.assertIsNotNone(lp)
        self.assertAlmostEqual(lp["served"], 1)
        self.assertAlmostEqual(lp["profit"], expected)

    def test_simultaneous_opposite_trips_restore_counts_with_different_cars(self):
        # Neither vehicle has time to return. With two passengers travelling in
        # opposite directions, inventories still match in each individual zone.
        tsen, od, opt = self.case([[0, 1], [1, 0]], 3, [(0, 1, 0), (1, 0, 0)])
        result = opt.solve(od, fixed_fleet=2)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["total_served"], 2)
        self.assert_endpoints(tsen, result, 2)
        lp = opt.solve_lp_relaxation(od, fixed_fleet=2, return_details=True)
        self.assertIsNotNone(lp)
        self.assertAlmostEqual(lp["served"], 2)

    def test_later_stage_still_allows_shutdown(self):
        tsen, od, opt = self.case([[0, 1], [0, 0]], 3, [(0, 1, 0)], stage=1)
        result = opt.solve(od, fixed_fleet=0)
        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["total_served"], 0)
        self.assertAlmostEqual(result["current_profit"], 0)
        self.assert_endpoints(tsen, result, 0)
        lp = opt.solve_lp_relaxation(od, fixed_fleet=0, return_details=True)
        self.assertIsNotNone(lp)
        self.assertAlmostEqual(lp["served"], 0)
        self.assertAlmostEqual(lp["profit"], 0)


class G5RegionalDayBalanceTests(unittest.TestCase):
    def test_same_cases_in_actual_single_demand_engine(self):
        # Both implementations import modules by their unqualified names.
        # A fresh process prevents an earlier test's cached config/model from
        # silently replacing the G5 engine.
        env = dict(os.environ, AEV_VFA_VARIANT="single_demand", ADP_WOM_FEEDBACK_ENABLED="1",
                   ADP_GUROBI_THREADS="1", PYTHONIOENCODING="utf-8")
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--g5"],
                               cwd=ROOT, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", timeout=60)
        self.assertEqual(child.returncode, 0, child.stdout)


if __name__ == "__main__":
    if sys.argv[1:] == ["--g5"]:
        sys.path[:0] = [str(ENGINE), str(ROOT)]
        import model
        if Path(model.__file__).resolve() != ENGINE / "model.py":
            raise RuntimeError("G5 tests did not load the deployment engine")
        unittest.main(argv=[sys.argv[0], "RegionalDayBalanceTests"])
    else:
        sys.path.insert(0, str(ROOT))
        unittest.main()
