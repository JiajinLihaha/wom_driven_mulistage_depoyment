"""非零潜在需求下的停运状态一致性；只使用微型网络。"""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

import model
import network
from value_function import FamilyPWLValueFunction, PiecewiseLinearVF


class ZeroDeploymentTests(unittest.TestCase):
    def setUp(self):
        for item in (
            patch.object(network, "N_REGIONS", 2),
            patch.object(network, "T_PERIODS", 5),
            patch.object(model, "MIN_INITIAL_FLEET", 1),
        ):
            item.start()
            self.addCleanup(item.stop)
        with contextlib.redirect_stdout(io.StringIO()):
            self.tsen = network.TSEN(np.array([[0, 1], [1, 0]]))
        self.od = np.zeros((2, 2, 5))
        self.od[0, 1, 0] = 10.75
        self.od[1, 0, 0] = 11.5
        self.od[0, 1, 1] = 0.25  # 低于活跃OD阈值，不进入当前归一化口径。
        self.od[0, 1, 4] = 100  # 收车前来不及行驶和充电，没有服务弧。
        self.rent = model.DAYS_PER_STAGE * model.C_LEASE_BASE
        self.wom = -2.5
        self.wom_o = 1.25
        self.retention = 1.0 - model.WOM_DECAY_RATE
        self.constant_vf = FamilyPWLValueFunction(
            [], [PiecewiseLinearVF([0, 2], slopes=[0], intercept=700000)]
        )

    def optimizer(self, budget=None):
        return model.StageOptimizer(
            self.tsen, stage=1, initial_budget=self.rent if budget is None else budget,
            time_limit=5, mip_gap_override=0,
        )

    def test_fixed_zero_has_no_demand_penalty_or_reward_inside_model(self):
        gamma = 0.9
        for marginal in (0, 1000000):
            with self.subTest(wom_marginal_value=marginal):
                result = self.optimizer().solve(
                    self.od, wom=self.wom, wom_o=self.wom_o,
                    fixed_fleet=0, wom_marginal_value=marginal,
                    stage_vf=self.constant_vf, gamma=gamma,
                )
                self.assertIsNotNone(result)
                self.assertEqual(result["fleet_size"], 0)
                self.assertEqual(result["current_profit"], 0)
                self.assertEqual(result["total_served"], 0)
                self.assertEqual(result["total_unmet"], 0)
                self.assertEqual(float(np.sum(result["od"])), 0)
                self.assertEqual(float(np.sum(result["od"])),
                                 result["total_served"] + result["total_unmet"])
                self.assertAlmostEqual(result["wom_post"], self.retention * self.wom)
                self.assertAlmostEqual(result["objective"],
                                       gamma * self.constant_vf.evaluate(0, self.wom))
                self.assertAlmostEqual(result["obj_bound"], result["objective"])
                self.assertAlmostEqual(result["absolute_gap"], 0)
                self.assertAlmostEqual(result["objective_offset"], gamma * 700000)
                self.assertEqual(result["mip_gap_basis"], "variable_objective")
                self.assertEqual(result["avg_choice_prob"], 0)
                self.assertEqual(result["kappa"], 22)
                self.assertEqual(result["comp_demand_total"], 21)
                self.assertAlmostEqual(result["wom_o_post"],
                                       self.retention * self.wom_o + model.LAMBDA_O * 21 / 22)

    def test_zero_budget_free_choice_is_deterministic_stop(self):
        result = self.optimizer(budget=0).solve(
            self.od, wom=self.wom, wom_o=self.wom_o, wom_marginal_value=1000000,
        )
        self.assertEqual(result["fleet_size"], 0)
        self.assertEqual(result["objective"], 0)
        self.assertEqual(result["comp_demand_total"], 21)
        self.assertAlmostEqual(result["wom_post"], self.retention * self.wom)

    def test_fixed_zero_lp_matches_stopped_milp_state(self):
        details = self.optimizer().solve_lp_relaxation(
            self.od, wom=self.wom, wom_o=self.wom_o,
            fixed_fleet=0, return_details=True,
        )
        self.assertIsNotNone(details)
        self.assertEqual(details["profit"], 0)
        self.assertEqual(details["served"], 0)
        self.assertEqual(details["unmet"], 0)
        self.assertAlmostEqual(details["wom_post"], self.retention * self.wom)

    def test_operating_fleet_preserves_demand_transition_and_reward_equation(self):
        marginal = 10000
        result = self.optimizer().solve(
            self.od, wom=self.wom, wom_o=self.wom_o,
            fixed_fleet=1, wom_marginal_value=marginal,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result["fleet_size"], 1)
        self.assertGreater(float(np.sum(result["od"])), 0)
        self.assertAlmostEqual(float(np.sum(result["od"])),
                               result["total_served"] + result["total_unmet"])
        delta_wom = (model.LAMBDA_1 * result["total_served"]
                     - model.LAMBDA_2 * result["total_unmet"]) / result["kappa"]
        self.assertAlmostEqual(result["wom_post"], self.retention * self.wom + delta_wom)
        self.assertAlmostEqual(result["objective"], result["current_profit"] + marginal * delta_wom)
        self.assertAlmostEqual(result["wom_o_post"], self.retention * self.wom_o
                               + model.LAMBDA_O * (result["comp_demand_total"]
                                                   + result["total_unmet"]) / result["kappa"])
        self.assertGreaterEqual(result["obj_bound"] + 1e-6, result["objective"])
        self.assertAlmostEqual(result["absolute_gap"],
                               max(0, result["obj_bound"] - result["objective"]))

    def test_vf_constant_offsets_preserve_decisions_and_full_value_accounting(self):
        gamma = 0.9
        marginal = 10000
        baseline = None
        for intercept in (0, 700000, -700000):
            with self.subTest(intercept=intercept):
                vf = FamilyPWLValueFunction(
                    [], [PiecewiseLinearVF([0, 2], slopes=[100000], intercept=intercept)]
                )
                result = self.optimizer().solve(
                    self.od, wom=self.wom, wom_o=self.wom_o,
                    wom_marginal_value=marginal, stage_vf=vf, gamma=gamma,
                )
                self.assertIsNotNone(result)
                self.assertEqual(result["fleet_size"], 1)
                delta_wom = (model.LAMBDA_1 * result["total_served"]
                             - model.LAMBDA_2 * result["total_unmet"]) / result["kappa"]
                self.assertAlmostEqual(result["objective_offset"], gamma * intercept)
                self.assertAlmostEqual(result["objective"], result["current_profit"]
                                       + gamma * vf.evaluate(result["fleet_size"], self.wom)
                                       + marginal * delta_wom)
                self.assertEqual(result["mip_gap_basis"], "variable_objective")
                if baseline is None:
                    baseline = result
                else:
                    for field in ("fleet_size", "current_profit", "total_served",
                                  "total_unmet", "wom_post", "wom_o_post",
                                  "absolute_gap", "mip_gap"):
                        self.assertAlmostEqual(result[field], baseline[field])
                    self.assertAlmostEqual(result["objective"] - gamma * intercept,
                                           baseline["objective"])
                    self.assertAlmostEqual(result["obj_bound"] - gamma * intercept,
                                           baseline["obj_bound"])


if __name__ == "__main__":
    unittest.main()
