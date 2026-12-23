"""Isolated price-scenario imports and genuine tiny MILP/LP financing acceptance.

These subprocesses exercise no ADP training, LP grid, or real 12-quarter scene.
LP is a relaxation and may have a higher objective than the integer model.
"""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]
PRICES = (6, 8, 12, 14)
MARKER = "__PO_SCENARIO_TEST__"


IMPORT_CODE = """
import json
import config, model, adp_trainer
from funding import FundingAccount
import numpy as np
key = (0, 1, 0)
demands, probabilities, competing = model.StageOptimizer._precompute_demands(
    [key], {key: 1000.}, {key: 1.}, np.array([10.]), 0., 0.)
trainer = object.__new__(adp_trainer.ADPTrainer)
trainer.credit_limit = config.ADP_CREDIT_LIMIT
trainer.annual_interest_rate = config.LOAN_ANNUAL_INTEREST_RATE
print('__PO_SCENARIO_TEST__' + json.dumps({
    'p_o': [config.P_O, model.P_O, adp_trainer.P_O,
            model.StageOptimizer._precompute_demands.__defaults__[-1]],
    'credit': config.ADP_CREDIT_LIMIT,
    'n_stages': config.N_STAGES, 'threads': config.GUROBI_THREADS,
    'max_train_iterations': config.N_ADP_ITER,
    'finance': trainer._financing_config(),
    'choice_probability': probabilities[key][0],
    'demand': demands[key][0], 'competing_demand': competing[key][0],
}))
"""


MICRO_CODE = """
import contextlib, io, json
from unittest import mock
import numpy as np
import config, model, network, adp_trainer
from funding import FundingAccount
with mock.patch.object(network, 'N_REGIONS', 2), \
        mock.patch.object(network, 'T_PERIODS', 5), \
        contextlib.redirect_stdout(io.StringIO()):
    tsen = network.TSEN(np.array([[0, 1], [1, 0]]))
od = np.zeros((2, 2, 5))
od[0, 1, 0], od[1, 0, 0] = 10., 7.
account = FundingAccount.new(config.ADP_CREDIT_LIMIT,
    annual_interest_rate=config.LOAN_ANNUAL_INTEREST_RATE,
    periods_per_year=config.LOAN_PERIODS_PER_YEAR)
optimizer = model.StageOptimizer(tsen=tsen, stage=0,
    initial_budget=account.available_budget, prev_fleet=0,
    time_limit=5., mip_gap_override=0., **account.optimizer_kwargs)
calls = []
original = model.StageOptimizer._precompute_demands
def capture(*args, **kwargs):
    calls.append(args[-1] if len(args) == 7 else kwargs.get('p_o'))
    return original(*args, **kwargs)
with mock.patch.object(model.StageOptimizer, '_precompute_demands', side_effect=capture), \
        contextlib.redirect_stdout(io.StringIO()):
    milp = optimizer.solve(od, wom=0., wom_o=0., fixed_fleet=3,
        stage_vf=None, gamma=config.GAMMA, wom_marginal_value=0.)
    lp = optimizer.solve_lp_relaxation(od, wom=0., wom_o=0.,
        fixed_fleet=3, return_details=True)
if milp is None or lp is None:
    raise AssertionError('Tiny first-quarter model has no feasible solution')
event = adp_trainer.ADPTrainer._settle_stage_result(account, milp, 0)
lp_account = FundingAccount.new(config.ADP_CREDIT_LIMIT,
    annual_interest_rate=config.LOAN_ANNUAL_INTEREST_RATE,
    periods_per_year=config.LOAN_PERIODS_PER_YEAR)
lp_account.settle(lp['profit_before_interest'], stage_idx=0, lease_cost=81_000.)
print('__PO_SCENARIO_TEST__' + json.dumps({
    'p_o': config.P_O, 'precompute_calls': calls, 'status': milp['status'],
    'milp_profit': milp['current_profit'], 'milp_before_interest': milp['profit_before_interest'],
    'lp_profit': lp['profit'], 'lp_before_interest': lp['profit_before_interest'],
    'lp_interest': lp['interest_paid'], 'lp_lease_draw': lp['lease_draw'],
    'lp_cash': lp['cash_after'], 'lp_account_cash': lp_account.cash,
    'lease': milp['total_lease_cost'], 'interest': milp['interest_paid'],
    'lease_draw': milp['lease_draw'], 'operating_draw': milp['operating_draw'],
    'fleet': milp['fleet_size'], 'r_new': milp['r_new'], 'r_cont': milp['r_cont'],
    'source_flow': sum(milp['flows'][aid] for aid in tsen.source_arcs),
    'sink_flow': sum(milp['flows'][aid] for aid in tsen.sink_arcs),
    'account_cash': account.cash, 'solver_cash': milp['cash_after'],
    'account_debt': account.outstanding_principal,
    'account_remaining': account.remaining_credit, 'event_profit': event.profit,
    'total_draw': account.total_draw, 'total_interest': account.total_interest,
}))
"""


class PoScenarioModelTests(unittest.TestCase):
    def run_isolated(self, price, code):
        env = os.environ.copy()
        env.update(P_O=str(price), ADP_CREDIT_LIMIT="50000000",
                   ADP_GUROBI_THREADS="6", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[name] = "1"
        process = subprocess.run(
            [sys.executable, "-B", "-c", textwrap.dedent(code)], cwd=str(ROOT),
            env=env, capture_output=True, text=True, encoding="utf-8", timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        outputs = [line[len(MARKER):] for line in process.stdout.splitlines() if line.startswith(MARKER)]
        self.assertEqual(len(outputs), 1, process.stdout)
        return json.loads(outputs[0])

    def test_fresh_import_price_identity_and_mnl_competition(self):
        probabilities = []
        for price in PRICES:
            with self.subTest(p_o=price):
                result = self.run_isolated(price, IMPORT_CODE)
                self.assertEqual(result["p_o"], [price] * 4)
                self.assertEqual(result["credit"], 50_000_000.)
                self.assertEqual(result["n_stages"], 12)
                self.assertEqual(result["threads"], 6)
                self.assertEqual(result["max_train_iterations"], 30)
                finance = result["finance"]
                self.assertEqual(finance["credit_limit"], 50_000_000.)
                self.assertEqual(finance["funding_timing_version"], "lease_upfront_no_interest_v1")
                self.assertEqual(finance["loan_annual_interest_rate"], 0.)
                self.assertEqual(finance["loan_period_interest_rate"], 0.)
                self.assertEqual(finance["gamma"], .99)
                self.assertEqual(finance["principal_repayment"], "none")
                self.assertIs(finance["credit_revolving"], False)
                wanted = 1. / (1. + math.exp(.18 * (10. - price)))
                self.assertAlmostEqual(result["choice_probability"], wanted)
                self.assertEqual(result["demand"], math.floor(1000. * wanted))
                self.assertEqual(result["competing_demand"], math.floor(1000. * (1. - wanted)))
                probabilities.append(result["choice_probability"])
        self.assertTrue(all(left < right for left, right in zip(probabilities, probabilities[1:])))

    def test_real_tiny_each_price_milp_lp_financing_and_relaxation_bound(self):
        for price in PRICES:
            with self.subTest(p_o=price):
                result = self.run_isolated(price, MICRO_CODE)
                self.assertEqual(result["p_o"], price)
                self.assertEqual(result["precompute_calls"], [price, price])
                self.assertEqual(result["status"], "OPTIMAL")
                self.assertEqual((result["fleet"], result["r_new"], result["r_cont"]), (3, 3, 0))
                self.assertAlmostEqual(result["source_flow"], 3.)
                self.assertAlmostEqual(result["sink_flow"], 3.)
                self.assertAlmostEqual(result["lease"], 81_000.)
                self.assertAlmostEqual(result["lease_draw"], 81_000.)
                self.assertAlmostEqual(result["interest"], 0.)
                self.assertAlmostEqual(result["lp_lease_draw"], 81_000.)
                self.assertAlmostEqual(result["lp_interest"], 0.)
                self.assertAlmostEqual(result["operating_draw"], 0.)
                self.assertGreaterEqual(result["lp_profit"] + 1e-5, result["milp_profit"])
                self.assertAlmostEqual(result["milp_before_interest"] - 0., result["milp_profit"], places=5)
                self.assertAlmostEqual(result["lp_before_interest"] - 0., result["lp_profit"], places=5)
                self.assertAlmostEqual(result["lp_cash"], result["lp_account_cash"], places=5)
                self.assertAlmostEqual(result["event_profit"], result["milp_profit"], places=5)
                self.assertAlmostEqual(result["account_cash"], result["solver_cash"], places=5)
                self.assertAlmostEqual(result["account_cash"], result["total_draw"] + result["milp_profit"], places=5)
                self.assertAlmostEqual(result["account_debt"], 81_000.)
                self.assertAlmostEqual(result["account_remaining"], 49_919_000.)
                self.assertAlmostEqual(result["total_interest"], 0.)


if __name__ == "__main__":
    unittest.main()
