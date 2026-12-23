"""先租后运营资金时序、存量本金付息及微型真实MILP验收。"""
import contextlib
import copy
import io
import os
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import model
import network
from funding import FundingAccount


class FundingInterestTests(unittest.TestCase):
    def test_operating_income_does_not_cancel_opening_lease_draw(self):
        account = FundingAccount.new(1000, annual_interest_rate=.03)
        self.assertEqual(account.settle(-20, stage_idx=0, lease_cost=100), 100)
        event = account.draw_log[-1]
        self.assertEqual(event.operating_profit_before_lease, 80)
        self.assertAlmostEqual(event.interest_paid, 0.75)
        self.assertAlmostEqual(account.cash, 79.25)
        self.assertEqual(account.remaining_credit, 900)
        self.assertAlmostEqual(event.profit, -20.75)

    def test_lease_and_operating_loss_both_borrow_end_draw_interests_next_quarter(self):
        account = FundingAccount.new(1000, annual_interest_rate=.03)
        self.assertAlmostEqual(account.settle(-120, stage_idx=0, lease_cost=100), 120.75)
        first = account.draw_log[-1]
        self.assertEqual(first.lease_draw, 100)
        self.assertAlmostEqual(first.operating_draw, 20.75)
        self.assertEqual(first.interest_paid, 0.75)
        # 全部盈利留作现金，不先还本金；无车队也对存量本金付息。
        account.settle(50, stage_idx=1, lease_cost=0)
        second = account.draw_log[-1]
        self.assertAlmostEqual(second.interest_paid, 120.75 * 0.0075)
        self.assertEqual(second.draw, 0)
        self.assertEqual(account.total_draw, 120.75)
        self.assertAlmostEqual(account.outstanding_principal, 120.75)
        self.assertAlmostEqual(account.remaining_credit, 879.25)
        self.assertAlmostEqual(account.cash, 50 - second.interest_paid)

    def test_profit_cash_reduces_next_lease_borrowing_without_restoring_credit(self):
        account = FundingAccount.new(1000, annual_interest_rate=.03)
        account.settle(100, lease_cost=100)
        self.assertAlmostEqual(account.cash, 199.25)
        account.settle(10, lease_cost=220)
        event = account.draw_log[-1]
        self.assertAlmostEqual(event.lease_draw, 20.75)
        self.assertAlmostEqual(event.interest_paid, 120.75 * 0.0075)
        self.assertAlmostEqual(account.total_draw, 120.75)
        self.assertAlmostEqual(account.available_budget, 1000 + sum(e.profit for e in account.draw_log))
        self.assertAlmostEqual(account.cash - account.outstanding_principal,
                               sum(e.profit for e in account.draw_log))

    def test_zero_interest_keeps_budget_profit_but_fixes_gross_draw(self):
        account = FundingAccount.new(1000, annual_interest_rate=0)
        account.settle(-20, lease_cost=100)
        self.assertEqual(account.total_draw, 100)
        self.assertEqual(account.cash, 80)
        self.assertEqual(account.available_budget, 980)
        self.assertEqual(account.total_interest, 0)

    def test_rollout_reconstruction_retains_principal_and_total_credit(self):
        account = FundingAccount.from_state(10, 500, outstanding_principal=500, annual_interest_rate=.03)
        self.assertEqual(account.total_draw, 500)

        self.assertEqual(account.credit_limit_total, 1000)
        self.assertEqual(account.optimizer_kwargs['outstanding_principal'], 500)
        account.settle(100, lease_cost=0)
        self.assertEqual(account.draw_log[-1].interest_paid, 3.75)
        self.assertEqual(account.total_draw, 500)

    def test_reconstructing_without_principal_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "显式提供 outstanding_principal"):
            FundingAccount.from_state(10, 500)

    def test_infeasible_settlement_is_atomic_at_either_node(self):
        for profit, lease in ((-10, 101), (-101, 100)):
            with self.subTest(profit=profit, lease=lease):
                account = FundingAccount.new(100)
                before = copy.deepcopy(vars(account))
                with self.assertRaises(ValueError):
                    account.settle(profit, lease_cost=lease)
                self.assertEqual(vars(account), before)

    def test_nonfinite_and_negative_inputs_rejected(self):
        for value in (-1, float('nan'), float('inf')):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    FundingAccount.new(value)
                with self.assertRaises(ValueError):
                    FundingAccount.new(100, annual_interest_rate=value)


class FinancingModelTests(unittest.TestCase):
    def setUp(self):
        for item in (patch.object(network, 'N_REGIONS', 1),
                     patch.object(network, 'T_PERIODS', 2),
                     patch.object(model, 'MIN_INITIAL_FLEET', 1)):
            item.start()
            self.addCleanup(item.stop)
        self.output = tempfile.TemporaryDirectory()
        self.addCleanup(self.output.cleanup)
        env = patch.dict(os.environ, {'IIS_OUTPUT_DIR': self.output.name})
        env.start()
        self.addCleanup(env.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            self.tsen = network.TSEN(np.zeros((1, 1)))
        self.od = np.zeros((1, 1, 2))
        self.lease = model.DAYS_PER_STAGE * model.C_LEASE_BASE

    def optimize(self, account, stage=0, fleet=1):
        opt = model.StageOptimizer(self.tsen, stage, account.available_budget,
                                   time_limit=5, mip_gap_override=0, **account.optimizer_kwargs)
        with contextlib.redirect_stdout(io.StringIO()):
            milp = opt.solve(self.od, fixed_fleet=fleet)
            lp = opt.solve_lp_relaxation(self.od, fixed_fleet=fleet, return_details=True)
        return milp, lp

    def test_opening_lease_interest_in_milp_lp_and_account_agrees(self):
        account = FundingAccount.new(self.lease * 2, annual_interest_rate=.03)
        result, lp = self.optimize(account)
        interest = self.lease * 0.0075
        self.assertAlmostEqual(result['current_profit'], -self.lease - interest)
        self.assertAlmostEqual(result['objective'], result['current_profit'])
        self.assertAlmostEqual(lp['profit'], result['current_profit'])
        account.settle(result['profit_before_interest'], lease_cost=result['total_lease_cost'])
        self.assertAlmostEqual(result['interest_paid'], account.draw_log[-1].interest_paid)
        self.assertAlmostEqual(result['outstanding_principal_after'], account.outstanding_principal)
        self.assertAlmostEqual(account.total_draw, self.lease + interest)

    def test_positive_cash_lease_draw_exact(self):
        account = FundingAccount.from_state(self.lease / 2, self.lease,
                                            outstanding_principal=1000, annual_interest_rate=.03)
        result, lp = self.optimize(account)
        self.assertAlmostEqual(result['lease_draw'], self.lease / 2)
        self.assertAlmostEqual(result['interest_paid'], (1000 + self.lease / 2) * 0.0075)
        self.assertAlmostEqual(lp['profit'], result['current_profit'])

    def test_stopped_fleet_still_pays_old_debt_interest(self):
        account = FundingAccount.from_state(100, 0, outstanding_principal=1000, annual_interest_rate=.03)
        result, lp = self.optimize(account, stage=1, fleet=0)
        self.assertEqual(result['total_lease_cost'], 0)
        self.assertAlmostEqual(result['current_profit'], -7.5)
        self.assertAlmostEqual(lp['profit'], -7.5)
        account.settle(result['profit_before_interest'], lease_cost=0)
        self.assertAlmostEqual(account.cash, 92.5)

    def test_interest_can_make_previously_affordable_fleet_infeasible(self):
        account = FundingAccount.new(self.lease, annual_interest_rate=.03)
        result, lp = self.optimize(account)
        self.assertIsNone(result)
        self.assertIsNone(lp)
        self.assertEqual(account.total_draw, 0)


if __name__ == '__main__':
    unittest.main()
