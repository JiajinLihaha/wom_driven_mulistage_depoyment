"""Real tiny acceptance of the 70m fixed-fleet domain and upfront financing."""
import contextlib
import io
import unittest
from unittest import mock

import numpy as np

from fixed_capital_worker import canonical_optimizer_class


class Capital7000ModelTests(unittest.TestCase):
    def make_tiny_network(self):
        import network

        with mock.patch.object(network, "N_REGIONS", 2), \
                mock.patch.object(network, "T_PERIODS", 5), \
                contextlib.redirect_stdout(io.StringIO()):
            return network.TSEN(np.array([[0, 1], [1, 0]]))

    def optimizer(self, tsen, fleet):
        import model

        return canonical_optimizer_class(model.StageOptimizer)(
            tsen=tsen, stage=0, initial_budget=70_000_000., prev_fleet=0,
            canonical_fleet=fleet, cash_before=0., outstanding_principal=0.,
            loan_period_interest_rate=.0075, time_limit=5., mip_gap_override=0.,
        )

    def test_real_tiny_first_quarter_2592_bypasses_dynamic_800_cap(self):
        import model
        from funding import FundingAccount

        tsen = self.make_tiny_network()
        od = np.zeros((2, 2, 5))
        # Positive operating receipts are necessary to pay the first-quarter
        # interest: zero demand would be a true funding failure at this F.
        od[0, 1, 0] = od[1, 0, 0] = 10_000.
        optimizer = self.optimizer(tsen, 2592)
        self.assertEqual(optimizer.fleet_upper_bound, 800)
        self.assertTrue(optimizer.is_fleet_budget_feasible(2592))
        with mock.patch.object(model, "GUROBI_THREADS", 6), \
                contextlib.redirect_stdout(io.StringIO()):
            result = optimizer.solve(od, fixed_fleet=2592, stage_vf=None,
                                     gamma=.99, wom_marginal_value=0.)
        self.assertIsNotNone(result)
        self.assertEqual(result["fleet_size"], 2592)
        self.assertEqual(result["r_new"], 2592)
        self.assertEqual(result["r_cont"], 0)
        self.assertAlmostEqual(sum(result["flows"][aid] for aid in tsen.source_arcs), 2592.)
        self.assertAlmostEqual(sum(result["flows"][aid] for aid in tsen.sink_arcs), 2592.)
        self.assertAlmostEqual(result["total_lease_cost"], 69_984_000.)
        self.assertAlmostEqual(result["lease_draw"], 69_984_000.)
        self.assertAlmostEqual(result["interest_paid"], 524_880.)
        self.assertGreater(result["operating_profit_before_lease"], 524_880.)
        self.assertAlmostEqual(result["operating_draw"], 0.)

        account = FundingAccount.new(70_000_000., annual_interest_rate=.03, periods_per_year=4)
        account.settle(result["profit_before_interest"], stage_idx=0,
                       lease_cost=result["total_lease_cost"])
        event = account.draw_log[-1]
        self.assertAlmostEqual(account.total_draw, 69_984_000.)
        self.assertAlmostEqual(account.outstanding_principal, 69_984_000.)
        self.assertAlmostEqual(account.remaining_credit, 16_000.)
        self.assertAlmostEqual(account.total_interest, 524_880.)
        self.assertAlmostEqual(event.profit, result["current_profit"], places=5)
        self.assertAlmostEqual(account.cash, result["cash_after"], places=5)
        self.assertAlmostEqual(account.cash, account.total_draw + result["current_profit"], places=5)
        self.assertAlmostEqual(result["objective"], result["current_profit"], places=5)
        self.assertEqual(result["status"], "OPTIMAL")

    def test_2593_is_rejected_before_building_any_gurobi_model(self):
        import model

        optimizer = self.optimizer(self.make_tiny_network(), 2593)
        self.assertAlmostEqual(optimizer.min_lease_cost_for_fleet(2593), 70_011_000.)
        self.assertFalse(optimizer.is_fleet_budget_feasible(2593))
        with mock.patch.object(model.gp, "Model", side_effect=AssertionError("Budget precheck built a model")):
            result = optimizer.solve(np.zeros((2, 2, 5)), fixed_fleet=2593,
                                     stage_vf=None, gamma=.99, wom_marginal_value=0.)
        self.assertIsNone(result)


if __name__ == "__main__":
    unittest.main()
