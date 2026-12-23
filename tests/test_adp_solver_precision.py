"""Read the parameters on real G5 models immediately before optimize()."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "standard_experiment/vfa_shared_20261203/engine"
SUPPORT = ROOT / "ParaTestResult/wa261017_181948_d59d/c"


def run_probe():
    # Use the shared runner's import order in a separate process. Only shrink
    # the instance and training grids. Keep all production solver parameters.
    sys.path[:0] = [str(ENGINE), str(SUPPORT)]
    import config as c
    import gurobipy as gp
    import numpy as np

    c.N_REGIONS, c.T_PERIODS, c.N_STAGES = 2, 8, 2
    c.E_GIVE, c.N_ADP_ITER = [0, 0], 1
    c.ROLLOUT_BOOTSTRAP_STAGES = 1
    c.ROLLOUT_STAGE0_FLEET_POINTS = [1, 2, 3]
    c.ROLLOUT_STAGE_MAX_FLEET, c.ROLLOUT_STAGE_STEPS = [3], [1]
    c.MIN_FLEET_RANGE, c.HARD_MAX_FLEET = 4, 6
    c.MIN_INIT_SEGMENTS, c.TARGET_INIT_SEG_WIDTH = 2, 2
    from adp_trainer import ADPTrainer
    from demand import DemandModel
    from model import StageOptimizer, _get_shared_env
    from network import TSEN

    calls = []
    phase = "greedy"

    class RecordingModel(gp.Model):
        def optimize(self, *args, **kwargs):
            self.update()
            fixed = self.getConstrByName("fleet_fix") is not None
            limit = self.Params.TimeLimit
            calls.append([phase, self.ModelName, fixed, self.Params.MIPGap,
                          None if limit >= gp.GRB.INFINITY else limit])
            return super().optimize(*args, **kwargs)

    class RecordingTrainer(ADPTrainer):
        def _rollout_stage_sample(self, *args, **kwargs):
            nonlocal phase
            saved, phase = phase, "rollout_" + phase
            try:
                return super()._rollout_stage_sample(*args, **kwargs)
            finally:
                phase = saved

    # A finite setting already present on the shared environment must not
    # leak into either type of production MILP.
    _get_shared_env().setParam("TimeLimit", 17.0)
    tau = np.array([[0, 2], [2, 0]])
    market = np.zeros((2, 2, 8))
    market[0, 1, 0] = market[1, 0, 0] = 600
    trainer = RecordingTrainer(TSEN(tau), DemandModel({"tau": tau, "M": market}),
                               output_dir=str(Path.cwd()), credit_limit=100000.)
    with patch.object(gp, "Model", RecordingModel):
        trainer.greedy_init()
        phase = "training"
        trainer.train()
        phase = "evaluation"
        trainer.evaluate()
        stage = StageOptimizer(trainer.tsen, stage=0, initial_budget=100000.,
                               time_limit=8., mip_gap_override=.003)
        phase = "explicit_override"
        stage.solve(trainer._get_bass_un(0), fixed_fleet=1)
        phase = "independent_lp"
        stage.solve_lp_relaxation(trainer._get_bass_un(0), fixed_fleet=1)
    Path("parameters.json").write_text(json.dumps(calls, allow_nan=False), encoding="utf-8")


class SharedADPSolverPrecisionTests(unittest.TestCase):
    def test_effective_parameters_at_optimization(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("AEV_", "ADP_"))}
        env.update(AEV_VFA_VARIANT="single_demand", ADP_WOM_FEEDBACK_ENABLED="1",
                   ADP_GUROBI_THREADS="1", P_O="10", PYTHONIOENCODING="utf-8")
        with tempfile.TemporaryDirectory(prefix="adp_precision_") as tmp:
            child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), "--probe"],
                                   cwd=tmp, env=env, capture_output=True, text=True,
                                   encoding="utf-8", timeout=90)
            self.assertEqual(child.returncode, 0, child.stdout[-1500:] + child.stderr)
            calls = json.loads((Path(tmp) / "parameters.json").read_text(encoding="utf-8"))
        for phase in ("greedy", "training", "evaluation"):
            self.assertEqual([(name, fixed, gap, limit) for p, name, fixed, gap, limit in calls if p == phase],
                             [(f"Stage_{s}_MILP", False, .005, None) for s in (0, 1)], phase)
        for phase in ("rollout_greedy", "rollout_training"):
            observed = {(name, fixed, gap, limit) for p, name, fixed, gap, limit in calls if p == phase}
            self.assertEqual(observed, {("Stage_0_MILP", True, .01, None),
                                        ("Stage_1_MILP", False, .01, None)}, phase)
        self.assertEqual([(g, t) for p, _, _, g, t in calls if p == "explicit_override"], [(.003, 8.)])
        self.assertEqual([(name, t) for p, name, _, _, t in calls if p == "independent_lp"],
                         [("Stage_0_LP_relax", 60.)])


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        run_probe()
    else:
        unittest.main()
