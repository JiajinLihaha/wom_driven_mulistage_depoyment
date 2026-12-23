"""Exercise the real saved G5 state and the lease hook without starting a solver."""
import json
from pathlib import Path
import pickle
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]


class IsolatedEngineTests(unittest.TestCase):
    def test_frozen_policy_in_fresh_worker(self):
        result = subprocess.run(
            [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker"],
            cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Ran 6 tests", result.stderr)


def _run_worker():
    # The frozen code imports config/model by short name. Never place these
    # modules in the parent running the repository-wide test discovery.
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import demand_robustness_engine as dr

    engine = dr.Engine()
    policy = pickle.loads(dr._verified(dr.DEFAULT_SOURCE / "g5/adp_best_policy.pkl", dr.POLICY_SHA256))
    records = policy["stage_records"]

    def archived_result(stage, potential):
        rec = records[stage]
        return dict(vars(rec), current_profit=rec.objective, objective=rec.proxy_objective,
                    solve_time_sec=rec.solve_time,
                    active_od_count=int((potential[engine.service_index] > 0.5).sum()))

    class WorkerChecks(unittest.TestCase):
        def test_replay_12_quarters(self):
            calls = []

            def replay(opt, *, od_upper, wom, wom_o, stage_vf, gamma, wom_marginal_value,
                       fixed_fleet=None):
                stage = opt.stage
                rec = records[stage]
                calls.append((stage, fixed_fleet))
                self.assertEqual(opt.prev_fleet, records[stage-1].fleet_size if stage else 0)
                self.assertAlmostEqual(opt.initial_budget, rec.budget, delta=1e-4)
                self.assertEqual((wom, wom_o), (rec.wom_pre, rec.wom_o_pre))
                self.assertEqual((gamma, wom_marginal_value), (0.99, rec.wom_marginal_value))
                self.assertIs(stage_vf, engine.curves[stage])
                self.assertEqual(stage_vf is None, stage == 11)
                np.testing.assert_array_equal(od_upper, engine.forecasts[stage])
                if fixed_fleet is not None:
                    self.assertEqual(opt.locked, {"r_new": rec.r_new, "r_cont": rec.r_cont})
                return archived_result(stage, od_upper)

            state = engine.initial_state()
            profit = 0
            with patch.object(engine.trainer.StageOptimizer, "solve", replay):
                for q, rec in enumerate(records, 1):
                    row, arrays, state = engine.step(q, state, 1.0)
                    json.dumps([row, state], allow_nan=False)
                    self.assertEqual(calls[-2:], [(q-1, None), (q-1, rec.fleet_size)])
                    for field in ("avg_price", "cash_after", "remaining_credit_after",
                                  "wom_post", "wom_o_post", "lease_draw", "total_lease_cost"):
                        self.assertAlmostEqual(row[field], getattr(rec, field), delta=1e-4)
                    self.assertAlmostEqual(row["cumulative_draw"], rec.cumulative_credit_draw, delta=1e-4)
                    for kind in ("flows", "od", "prices", "potential", "price_mask"):
                        np.testing.assert_array_equal(arrays["forecast_"+kind], arrays["actual_"+kind])
                    self.assertEqual(arrays["actual_price_mask"].sum(), row["active_od_count"])
                    profit += row["current_profit"]
            self.assertEqual(len(calls), 24)
            self.assertAlmostEqual(profit, 87_029_214.0750015, delta=1e-4)
            self.assertAlmostEqual(state["cash"] - state["outstanding_principal"], profit, delta=1e-4)

        def test_shock_only_after_lease_and_only_actual_state_carried(self):
            forecast = engine.forecasts[0].copy()
            realized = forecast * 1.3
            first = archived_result(0, forecast)
            second = archived_result(0, realized)
            second.update(wom_post=-0.4, wom_o_post=0.9,
                          current_profit=first["current_profit"] - 2500,
                          profit_before_interest=first["profit_before_interest"] - 2500,
                          operating_profit_before_lease=first["operating_profit_before_lease"] - 2500)
            with patch.object(engine.trainer.StageOptimizer, "solve", side_effect=[first, second]) as solve:
                row, arrays, state = engine.step(1, engine.initial_state(), 1.3)
            a, b = solve.call_args_list
            np.testing.assert_array_equal(a.kwargs["od_upper"], forecast)
            np.testing.assert_array_equal(b.kwargs["od_upper"], realized)
            self.assertNotIn("fixed_fleet", a.kwargs)
            self.assertEqual(b.kwargs["fixed_fleet"], first["fleet_size"])
            self.assertEqual(a.kwargs["wom_marginal_value"], b.kwargs["wom_marginal_value"])
            self.assertEqual((state["wom"], state["wom_o"]), (-0.4, 0.9))
            self.assertAlmostEqual(state["cash"], records[0].cash_after - 2500)
            self.assertEqual(row["credit_draw"], records[0].credit_draw)
            np.testing.assert_array_equal(arrays["actual_potential"], realized)
            np.testing.assert_array_equal(engine.forecasts[0], forecast)

        def test_bounds_lock_both_quantities(self):
            optimizer = engine.locked_optimizer(tsen=engine.network, stage=1, prev_fleet=15,
                                                initial_budget=3e7, r_new=7, r_cont=11)
            vars_by_name = {k: SimpleNamespace(LB=0, UB=15) for k in ("r_new", "r_cont")}
            model = Mock()
            model.getVarByName.side_effect = vars_by_name.get
            with patch.object(engine.trainer.StageOptimizer, "_add_financing") as finance:
                optimizer._add_financing(model, 123)
                finance.assert_called_once_with(model, 123, relaxation=False)
            for k, value in (("r_new", 7), ("r_cont", 11)):
                var = vars_by_name[k]
                self.assertEqual((var.LB, var.UB), (value, value))
            vars_by_name["r_cont"].UB = 10
            with self.assertRaisesRegex(ValueError, "Invalid locked lease"):
                optimizer._add_financing(model, 123)

        def test_roundoff_in_forecast_lease_does_not_change_actual_rent(self):
            forecast = archived_result(0, engine.forecasts[0])
            actual = forecast.copy()
            forecast["total_lease_cost"] -= 0.033724405
            with patch.object(engine.trainer.StageOptimizer, "solve", side_effect=[forecast, actual]):
                row, _, _ = engine.step(1, engine.initial_state(), 1.)
            self.assertEqual(row["total_lease_cost"], 2376000)
            self.assertEqual(row["lease_draw"], 2376000)
            forecast["total_lease_cost"] -= 0.1
            with patch.object(engine.trainer.StageOptimizer, "solve", return_value=forecast):
                with self.assertRaisesRegex(ValueError, "Forecast rent"):
                    engine.step(1, engine.initial_state(), 1.)

        def test_invalid_state_or_shock_rejected_before_solving(self):
            state = engine.initial_state()
            with patch.object(engine.trainer.StageOptimizer, "solve") as solve:
                for q, factor in ((0, 1), (2, 1), (1, 0), (1, -1), (1, float("nan"))):
                    with self.assertRaises(ValueError):
                        engine.step(q, state, factor)
                with self.assertRaisesRegex(ValueError, "credit limit"):
                    engine.step(1, dict(state, remaining_credit=1), 1.0)
                solve.assert_not_called()
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                dr._verified(Path(__file__), dr.POLICY_SHA256)

        def test_invalid_recourse_never_settled(self):
            state = engine.initial_state()
            plan = archived_result(0, engine.forecasts[0])
            cases = [(None, RuntimeError), (dict(plan, mip_gap=0.01), RuntimeError),
                     (dict(plan, status="TIME_LIMIT"), RuntimeError),
                     (dict(plan, r_new=plan["r_new"]-1, r_cont=1), ValueError)]
            for actual, error in cases:
                with patch.object(engine.trainer.StageOptimizer, "solve", side_effect=[plan, actual]), \
                        patch.object(engine.trainer.ADPTrainer, "_settle_stage_result") as settle:
                    with self.assertRaises(error):
                        engine.step(1, state, 1.0)
                    settle.assert_not_called()
                    self.assertEqual(state, engine.initial_state())

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WorkerChecks)
    with patch("model._get_shared_env", side_effect=AssertionError("solver forbidden")):
        result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        raise SystemExit(_run_worker())
    unittest.main()
