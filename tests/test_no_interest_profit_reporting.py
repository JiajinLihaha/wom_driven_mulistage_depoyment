"""New financing/reporting convention; no full scenario training."""
import contextlib
import copy
import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import config
import model
import network
import run_capital_parallel_experiment as capital
import run_po_parallel_experiment as po
from funding import FundingAccount
from profit_reporting import report_discounted_profit
from test_capital_parallel_experiment import synthetic_plan, synthetic_records


class NoInterestReportingTests(unittest.TestCase):
    def test_current_defaults_preserve_training_gamma_and_disable_interest(self):
        self.assertEqual(config.GAMMA, .99)
        self.assertEqual(config.LOAN_ANNUAL_INTEREST_RATE, 0.)
        self.assertEqual(config.LOAN_PERIOD_INTEREST_RATE, 0.)
        self.assertFalse(report_discounted_profit(vars(config)))
        self.assertTrue(report_discounted_profit({}))  # Historical saved outputs.
        account = FundingAccount.new(1000)
        account.settle(-20, lease_cost=100)
        self.assertEqual((account.total_draw, account.cash, account.remaining_credit), (100, 80, 900))
        account.settle(50, lease_cost=0)
        self.assertEqual((account.total_interest, account.cash, account.outstanding_principal), (0, 130, 100))
        self.assertEqual(account.summary()['interest_payment_timing'], 'none')

    def test_zero_interest_milp_lp_and_account_at_exact_lease_budget(self):
        with patch.object(network, 'N_REGIONS', 1), patch.object(network, 'T_PERIODS', 2):
            with contextlib.redirect_stdout(io.StringIO()):
                tsen = network.TSEN(np.zeros((1, 1)))
            lease = model.DAYS_PER_STAGE * model.C_LEASE_BASE
            account = FundingAccount.new(lease)
            optimizer = model.StageOptimizer(tsen, 0, account.available_budget,
                                             time_limit=5, mip_gap_override=0, **account.optimizer_kwargs)
            od = np.zeros((1, 1, 2))
            with contextlib.redirect_stdout(io.StringIO()):
                result = optimizer.solve(od, fixed_fleet=1)
                lp = optimizer.solve_lp_relaxation(od, fixed_fleet=1, return_details=True)
            self.assertIsNotNone(result)
            self.assertEqual(result['interest_paid'], 0)
            self.assertEqual(result['current_profit'], -lease)
            self.assertEqual(lp['profit'], -lease)
            account.settle(result['profit_before_interest'], lease_cost=lease)
            self.assertEqual(account.total_draw, lease)
            self.assertEqual(account.cash, 0)
            self.assertEqual(account.remaining_credit, 0)

    def test_both_adp_collectors_emit_only_stage_sums(self):
        for collector, price in ((capital.collect_result, 10.), (po._collect_result, 6.)):
            with self.subTest(collector=collector.__name__), tempfile.TemporaryDirectory() as tmp:
                run = Path(tmp)
                plan = synthetic_plan(run)
                plan['configuration']['PROFIT_REPORTING_VERSION'] = config.PROFIT_REPORTING_VERSION
                plan['financing'].update(funding_timing_version=config.FUNDING_TIMING_VERSION,
                                         loan_annual_interest_rate=0., loan_period_interest_rate=0.)
                records, _ = synthetic_records(10_000_000)
                account = FundingAccount.new(10_000_000)
                for row in records:
                    row['financing_version'] = config.FUNDING_TIMING_VERSION
                    row['loan_annual_interest_rate'] = 0.
                    row['budget'] = account.available_budget
                    account.settle(row['profit_before_interest'], row['stage'], row['total_lease_cost'])
                    event = account.draw_log[-1]
                    for key in ('cash_before', 'remaining_credit_before', 'outstanding_principal_before',
                                'lease_draw', 'operating_draw', 'cash_after', 'remaining_credit_after',
                                'outstanding_principal_after', 'interest_paid'):
                        row[key] = getattr(event, key)
                    row.update(objective=event.profit, credit_draw=event.draw,
                               cumulative_credit_draw=account.total_draw,
                               outstanding_principal=account.outstanding_principal,
                               cumulative_interest_paid=account.total_interest)
                selection = {'selected_iteration': 1, 'selected_phase': 'train',
                             'selected_total_profit': sum(r['objective'] for r in records)}
                capital.write_json(run/'run_state.json', {'status': 'completed'})
                capital.write_json(run/'run_stage_records.json', {'final_selected': records, 'selection': selection,
                                   'forwards': [{'phase_label': 'train', 'iteration': 1, 'stage_records': copy.deepcopy(records)}]})
                capital.write_json(run/'adp_funding_summary.json', account.summary())
                result = collector({'run_dir': run, 'name': 'case', 'credit_limit': 10_000_000,
                                    'returncode': 0, 'p_o': price}, plan)
                self.assertEqual(result['status'], 'completed_ADP', result)
                self.assertEqual(result['actual_total_profit_yuan'], sum(r['objective'] for r in records))
                self.assertEqual(result['total_interest_yuan'], 0.)
                self.assertFalse(any('discounted' in key for key in result))
                for file in ('final_quarterly_metrics.csv', 'training_iterations.csv'):
                    with (run/file).open(encoding='utf-8-sig', newline='') as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertTrue(rows)
                    self.assertFalse(any('discounted' in key for key in rows[0]))


if __name__ == '__main__':
    unittest.main()
