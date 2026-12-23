"""Check the live stopping rule with synthetic forward profits and no solver calls."""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def check_cases(test):
    sys.path[:0] = [str(HERE.parent / "engine"), str(ROOT / "ParaTestResult/wa261017_181948_d59d/c")]
    import adp_trainer as engine

    test.assertEqual((engine.ADP_CONVERGENCE_TOL, engine.ADP_CONVERGENCE_PATIENCE,
                      engine.ADP_MIN_ITER, engine.N_ADP_ITER), (.005, 2, 3, 30))

    def simulate(profits, stages=3, ready_from=1):
        # Only train(), the profit sum and the rotation schedule run production code.
        trainer = Mock(spec=engine.ADPTrainer)
        trainer.n_stages = stages
        trainer.family_vfs = [object()] * (stages - 1) + [None]
        trainer._rollout_refresh_coverage = set()
        trainer.training_stop_diagnostic = None
        trainer._best_policy = None
        trainer.iteration_logs = []
        trainer._forward_pass.side_effect = [
            [SimpleNamespace(objective=p)] + [SimpleNamespace(objective=0)] * (stages - 1)
            for p in profits
        ]
        trainer._compute_total_profit.side_effect = lambda r: engine.ADPTrainer._compute_total_profit(trainer, r)
        trainer._training_refresh_stages.side_effect = lambda i: engine.ADPTrainer._training_refresh_stages(trainer, i)
        trainer._active_bins_ready.side_effect = lambda records: trainer._training_iteration >= ready_from
        trainer._backward_update.side_effect = lambda *a, **kw: trainer._rollout_refresh_coverage.update(kw["stage_indices"])
        with contextlib.redirect_stdout(io.StringIO()):
            engine.ADPTrainer.train(trainer)
        trainer._bootstrap_all_vfs_by_rollout.assert_called_once()
        test.assertEqual(trainer._bootstrap_all_vfs_by_rollout.call_args.kwargs["round_label"], "B")
        return trainer.training_stop_diagnostic

    # Round 4 has one eligible change after calibration B. The change in round 5
    # must reset the streak at either signed boundary, or anywhere above it.
    for profit in (995, 1005, 1007):
        test.assertEqual(simulate([1000] * 4 + [profit] * 3)["iteration"], 7)
    test.assertEqual(simulate([1000] * 4 + [1004.99])["iteration"], 5)
    # B clears the comparison against round 2, even on an entirely flat series.
    test.assertEqual(simulate([1000] * 5)["iteration"], 5)
    test.assertEqual(simulate([1000] * 13, stages=12)["iteration"], 13)
    test.assertEqual(simulate([1000] * 14, stages=12, ready_from=14)["iteration"], 14)
    capped = simulate([1000, 1010] * 15)
    test.assertEqual((capped["reason"], capped["iteration"]), ("iteration_limit", 30))


class ProfitStoppingTest(unittest.TestCase):
    def test_live_rule_without_solver(self):
        env = dict(os.environ, ADP_WOM_FEEDBACK_ENABLED="1", AEV_VFA_VARIANT="single_demand",
                   PYTHONIOENCODING="utf-8")
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--probe"],
                               env=env, capture_output=True, encoding="utf-8", timeout=30)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        check_cases(unittest.TestCase())
    else:
        unittest.main()
