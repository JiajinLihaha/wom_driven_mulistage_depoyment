"""融资状态跨前向、完整Rollout、LP与导出的离线验收，不运行完整实验。"""
import contextlib
import copy
import io
import json
from pathlib import Path
import pickle
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd

import adp_trainer as module
import model
import network
from adp_trainer import ADPTrainer, IterationLog, StageRecord
from funding import FundingAccount


class DummyDemand:
    def __init__(self, _data):
        self.wom = 0.0
        self.wom_o = 0.0
        self.UN = np.ones((1, 1, 1))


class FinancingPropagationTests(unittest.TestCase):
    def setUp(self):
        self.output = tempfile.TemporaryDirectory()
        self.addCleanup(self.output.cleanup)
        data = SimpleNamespace(tau=np.ones((1, 1)), M=np.ones((1, 1, 1)))
        self.network = SimpleNamespace(tau=data.tau, service_arcs=[], arcs={})
        self.trainer = ADPTrainer(self.network, data, output_dir=self.output.name,
                                  file_prefix="finance", credit_limit=1000,
                                  annual_interest_rate=.03)
        self.trainer.n_stages = 3
        self.trainer.family_vfs = [None] * 3
        self.trainer._get_bass_un = Mock(return_value=np.ones((1, 1, 1)))
        self.optimizer_states = []
        owner = self

        class DummyOptimizer:
            def __init__(self, **state):
                self.state = state
                owner.optimizer_states.append(copy.deepcopy(state))

            def solve(self, **kwargs):
                stage = self.state["stage"]
                lease = [200.0, 300.0, 100.0][stage]
                operating = [100.0, 400.0, -350.0][stage]
                # 独立算术给出模型净利润，避免直接调用被测账户实现。
                interest = self.state["loan_period_interest_rate"] * (
                    self.state["outstanding_principal"]
                    + max(lease - self.state["cash_before"], 0.0)
                )
                profit = operating - lease - interest
                return {
                    "current_profit": profit, "profit_before_interest": operating - lease,
                    "operating_profit_before_lease": operating, "interest_paid": interest,
                    "total_lease_cost": lease, "objective": profit,
                    "fleet_size": kwargs.get("fixed_fleet", [1, 2, 0][stage]),
                    "flows": {}, "prices": np.ones((1, 1, 1)), "od": np.ones((1, 1, 1)),
                    "wom_post": kwargs["wom"] + 1, "wom_o_post": kwargs["wom_o"] + .1,
                    "total_served": 0.0, "total_unmet": 1.0,
                    "status": "MOCK_FINANCE_PIPELINE", "mip_gap": 0.0, "solve_time_sec": 0.0,
                }

        self.optimizer = DummyOptimizer

    def forward(self):
        with patch.object(module, "DemandModel", DummyDemand), \
                patch.object(module, "StageOptimizer", self.optimizer), \
                contextlib.redirect_stdout(io.StringIO()):
            return self.trainer._forward_pass(None, False, "finance_micro")

    def test_forward_preserves_principal_and_settles_terminal_exactly_once(self):
        records = self.forward()
        self.assertEqual(len(records), 3)
        account = self.trainer.last_funding_account
        self.assertEqual(len(account.draw_log), 3)
        self.assertAlmostEqual(records[0].lease_draw, 200.0)
        self.assertAlmostEqual(records[0].cash_after, 98.5)
        self.assertAlmostEqual(records[1].lease_draw, 201.5)
        self.assertAlmostEqual(records[1].interest_paid, 3.01125)
        self.assertAlmostEqual(records[2].lease_draw, 0.0)
        self.assertAlmostEqual(records[2].operating_draw, 56.0225)
        self.assertAlmostEqual(records[2].interest_paid, 3.01125)
        self.assertAlmostEqual(account.total_draw, 457.5225)
        self.assertAlmostEqual(account.total_interest, 7.5225)
        self.assertAlmostEqual(account.remaining_credit, 542.4775)
        self.assertAlmostEqual(sum(rec.objective for rec in records), -457.5225)
        self.assertAlmostEqual(account.cash - account.outstanding_principal,
                               sum(rec.objective for rec in records))
        self.assertEqual([state["outstanding_principal"] for state in self.optimizer_states],
                         [0.0, 200.0, 401.5])
        for record in records:
            self.assertAlmostEqual(record.credit_draw, record.lease_draw + record.operating_draw)
            self.assertAlmostEqual(record.objective, record.profit_before_interest - record.interest_paid)
            self.assertEqual(record.financing_version, "lease_upfront_interest_v1")

    def test_default_forward_has_no_interest_and_preserves_upfront_lease_draws(self):
        self.trainer = ADPTrainer(
            self.network, self.trainer.dm_template, output_dir=self.output.name,
            file_prefix="no_interest", credit_limit=1000,
        )
        self.trainer.n_stages = 3
        self.trainer.family_vfs = [None] * 3
        self.trainer._get_bass_un = Mock(return_value=np.ones((1, 1, 1)))
        records = self.forward()
        self.assertEqual([record.objective for record in records], [-100., 100., -450.])
        self.assertEqual([record.interest_paid for record in records], [0., 0., 0.])
        self.assertEqual([record.lease_draw for record in records], [200., 200., 0.])
        self.assertEqual([record.operating_draw for record in records], [0., 0., 50.])
        self.assertEqual(self.trainer.last_funding_account.outstanding_principal, 450.)
        self.assertEqual(self.trainer.last_funding_account.total_interest, 0.)
        self.assertEqual(self.trainer._financing_config()["policy_selection_metric"], "stage_profit_sum")
        self.assertEqual(self.trainer._financing_config()["funding_timing_version"], "lease_upfront_no_interest_v1")
        self.assertTrue(all(record.financing_version == "lease_upfront_no_interest_v1" for record in records))
        self.assertTrue(all(state["loan_period_interest_rate"] == 0.
                            for state in self.optimizer_states))

    def test_full_rollout_reconstructs_debt_and_settles_last_quarter(self):
        records = self.forward()
        previous = copy.deepcopy(self.trainer.last_funding_account.summary())
        self.optimizer_states.clear()
        with patch.object(module, "DemandModel", DummyDemand), \
                patch.object(module, "StageOptimizer", self.optimizer), \
                contextlib.redirect_stdout(io.StringIO()):
            sample = self.trainer._rollout_stage_sample(1, 2, records, False)
        self.assertIsNotNone(sample)
        self.assertAlmostEqual(sample["current_profit"], 96.98875)
        self.assertAlmostEqual(sample["continuation_value"], -453.01125)
        self.assertAlmostEqual(sample["full_rollout_value"], 96.98875 - .99 * 453.01125)
        self.assertAlmostEqual(sample["current_financing"]["outstanding_principal_before"], 200)
        terminal = sample["stage_rows"][-1]
        self.assertEqual(terminal["stage"], 2)
        self.assertAlmostEqual(terminal["remaining_credit_after"], 542.4775)
        self.assertAlmostEqual(terminal["outstanding_principal_after"], 457.5225)
        self.assertAlmostEqual(terminal["cumulative_interest_paid"], 7.5225)
        self.assertEqual(self.trainer.last_funding_account.summary(), previous)

    def test_lp_uses_same_financing_state_and_does_not_mutate_reference(self):
        rec = StageRecord(1, budget=890, cash_before=90, remaining_credit_before=800,
                          outstanding_principal_before=200)
        optimizer = Mock()
        optimizer.solve_lp_relaxation.side_effect = [100.0, 120.0]
        with patch.object(module, "StageOptimizer", return_value=optimizer) as create:
            slopes = self.trainer._compute_fleet_slopes_by_lp(
                1, np.ones((1, 1, 1)), 0.0, rec.budget, [1, 3], funding_record=rec)
        self.assertEqual(slopes, [10.0])
        for call in create.call_args_list:
            self.assertEqual(call.kwargs["cash_before"], 90)
            self.assertEqual(call.kwargs["outstanding_principal"], 200)
            self.assertEqual(call.kwargs["loan_period_interest_rate"], .0075)
        self.assertEqual(rec.remaining_credit_before, 800)
        with self.assertRaisesRegex(ValueError, "入口现金"):
            self.trainer._compute_fleet_slopes_by_lp(1, np.ones((1, 1, 1)), 0.0, 890, [1, 3])

    def test_legacy_record_can_infer_outstanding_principal(self):
        rec = StageRecord(1, cash_before=100, remaining_credit_before=700)
        account = self.trainer._funding_account_from_record(rec)
        self.assertAlmostEqual(account.outstanding_principal, 300)
        self.assertEqual(account.credit_limit_total, 1000)
        self.assertEqual(account.total_draw, 300)

    def test_missing_financing_result_fails_instead_of_double_subtraction(self):
        account = FundingAccount.new(1000, annual_interest_rate=.03)
        with self.assertRaisesRegex(ValueError, "缺少 profit_before_interest"):
            self.trainer._settle_stage_result(
                account, {"current_profit": 20.0, "total_lease_cost": 100.0}, 0)
        self.assertEqual(account.total_draw, 0)
        self.assertEqual(account.draw_log, [])

    def test_export_and_checkpoint_include_loan_timing_and_net_profit(self):
        records = self.forward()
        self.trainer.iteration_logs = [IterationLog(1, "train", records,
                                                   sum(rec.objective for rec in records))]
        with contextlib.redirect_stdout(io.StringIO()):
            self.trainer._remember_best_policy(records, 1, "train")
            self.trainer._append_iteration_log(self.trainer.iteration_logs[0])
            self.trainer.save_results()
        with (Path(self.output.name) / "finance_best_policy.pkl").open("rb") as stream:
            best = pickle.load(stream)
        self.assertEqual(best["financing"]["loan_annual_interest_rate"], .03)
        self.assertEqual(best["financing"]["funding_timing_version"], "lease_upfront_interest_v1")
        self.assertEqual(best["financing"]["gamma"], .99)
        self.assertAlmostEqual(best["stage_records"][-1].interest_paid, 3.01125)
        detail = pd.read_excel(Path(self.output.name) / "finance_training_log.xlsx",
                               sheet_name="融资明细")
        self.assertAlmostEqual(detail["累计提款"].iloc[-1], 457.5225)
        self.assertAlmostEqual(detail["现金支付利息"].sum(), 7.5225)
        config = json.loads((Path(self.output.name) / "finance_financing_config.json").read_text("utf-8"))
        self.assertEqual(config["policy_selection_metric"], "undiscounted_net_profit_after_interest")
        self.trainer.annual_interest_rate = .04
        with self.assertRaisesRegex(ValueError, "融资版本或利率"):
            self.trainer._restore_best_policy()

    def test_model_accounting_mismatch_does_not_commit_funding_state(self):
        account = FundingAccount.new(1000, annual_interest_rate=.03)
        with self.assertRaisesRegex(ValueError, "净利润与融资结算不一致"):
            self.trainer._settle_stage_result(account, {
                "profit_before_interest": 20.0, "current_profit": 20.0,
                "total_lease_cost": 100.0,
            }, 0)
        self.assertEqual(account.total_draw, 0)
        self.assertEqual(account.total_interest, 0)
        self.assertEqual(account.remaining_credit, 1000)
        self.assertEqual(account.draw_log, [])

    def test_constructor_rejects_old_output_before_any_write(self):
        path = Path(self.output.name) / "finance_value_functions.txt"
        path.write_text("保留历史斜率", encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "拒绝覆盖"):
            ADPTrainer(self.network, self.trainer.dm_template,
                       output_dir=self.output.name, file_prefix="finance", credit_limit=1000)
        self.assertEqual(path.read_text("utf-8"), "保留历史斜率")
        # 独立前缀没有输出冲突；同目录共享轨迹JSON则一律阻止混写。
        other = ADPTrainer(self.network, self.trainer.dm_template,
                           output_dir=self.output.name, file_prefix="other", credit_limit=1000)
        self.assertEqual(other.file_prefix, "other")
        shared = Path(self.output.name) / "run_stage_records.json"
        shared.write_text('{"final_selected": []}', encoding="utf-8")
        with self.assertRaisesRegex(FileExistsError, "run_stage_records.json"):
            ADPTrainer(self.network, self.trainer.dm_template,
                       output_dir=self.output.name, file_prefix="third", credit_limit=1000)
        self.assertFalse((Path(self.output.name) / "third_value_functions.txt").exists())


class RealMicroFinancingTests(unittest.TestCase):
    def test_real_forward_with_no_demand_still_pays_interest_after_stopping(self):
        """一地区两时段三季度微型模型，只核对现金与本金恒等式。"""
        with tempfile.TemporaryDirectory() as output, \
                patch.object(network, "N_REGIONS", 1), \
                patch.object(network, "T_PERIODS", 2), \
                contextlib.redirect_stdout(io.StringIO()):
            tsen = network.TSEN(np.zeros((1, 1)))
            data = SimpleNamespace(tau=np.zeros((1, 1)), M=np.zeros((1, 1, 2)))
            trainer = ADPTrainer(tsen, data, output_dir=output, credit_limit=50_000,
                                 annual_interest_rate=.03)
            trainer.n_stages = 3
            trainer.family_vfs = [None] * 3
            trainer._get_bass_un = Mock(return_value=np.zeros((1, 1, 2)))
            records = trainer._forward_pass({"time_limit": 5, "mip_gap": 0.0}, False, "tiny_finance")
        self.assertIsNotNone(records)
        self.assertEqual([rec.fleet_size for rec in records], [1, 0, 0])
        lease = model.DAYS_PER_STAGE * model.C_LEASE_BASE
        expected_debt = lease
        for rec in records:
            expected_interest = .0075 * expected_debt
            self.assertAlmostEqual(rec.interest_paid, expected_interest, places=5)
            expected_debt += expected_interest
            self.assertAlmostEqual(rec.outstanding_principal_after, expected_debt, places=5)
        self.assertAlmostEqual(trainer.last_funding_account.cash, 0)
        self.assertAlmostEqual(trainer.last_funding_account.total_draw, expected_debt, places=5)
        self.assertAlmostEqual(sum(rec.objective for rec in records), -expected_debt, places=5)


if __name__ == "__main__":
    unittest.main()
