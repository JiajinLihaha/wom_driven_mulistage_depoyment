"""Isolated mini-market only. Never run this probe inside the production interpreter."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


def main(root, manifest):
    sys.path.insert(0,str(root/"c"))
    import config as cfg
    import numpy as np
    from gurobipy import gurobi
    assert cfg.wom_model_profile()==manifest["model_profile"]
    assert not any((cfg.WOM_FEEDBACK_ENABLED,cfg.VFA_INDEXED,cfg.VFA_LINEAR))
    assert cfg.ADP_CONVERGENCE_TOL==.005 and cfg.ADP_CONVERGENCE_PATIENCE==2
    assert cfg.GUROBI_TIME_LIMIT is None and cfg.ROLLOUT_TIME_LIMIT is None
    assert cfg.MIP_GAP==.005 and cfg.ROLLOUT_MIP_GAP==.01
    assert cfg.N_STAGES==12 and cfg.GUROBI_THREADS==6
    # Shrink dimensions and sampling grid in this process only. Keep the actual
    # formal convergence tolerance, price competition, and financing semantics.
    cfg.N_REGIONS,cfg.T_PERIODS,cfg.N_STAGES=2,8,3
    cfg.E_GIVE=[0,0,0]
    cfg.GUROBI_THREADS=1
    cfg.N_ADP_ITER,cfg.ADP_MIN_ITER=7,1
    cfg.MIN_FLEET_RANGE,cfg.HARD_MAX_FLEET=4,6
    cfg.MIN_INIT_SEGMENTS,cfg.TARGET_INIT_SEG_WIDTH=2,2
    cfg.ROLLOUT_BOOTSTRAP_STAGES=2
    cfg.ROLLOUT_STAGE0_FLEET_POINTS=[1,2,3]
    cfg.ROLLOUT_STAGE_MAX_FLEET=[2,2]
    cfg.ROLLOUT_STAGE_STEPS=[1,1]
    from adp_trainer import ADPTrainer
    from demand import DemandModel
    from model import StageOptimizer
    from network import TSEN
    for name in ("adp_trainer","config","demand","model","value_function","network","funding"):
        assert os.path.samefile(sys.modules[name].__file__, root/"c"/(name+".py"))
    tau=np.array([[0,2],[2,0]])
    market=np.zeros((2,2,8))
    market[0,1,0]=market[1,0,0]=600
    dm=DemandModel({"tau":tau,"M":market})
    dm.wom=5.; dm.wom_o=-7.
    dm.update_wom(5,30,100); dm.update_wom_o(10,5,100)
    assert dm.wom==dm.wom_o==0
    dm.compute_bass_diffusion(0)
    assert np.array_equal(dm.UN,market*cfg.BASS_P)
    od=(0,1,0)
    def demands(own,rival,price):
        return StageOptimizer._precompute_demands([od],{od:1000.},{od:2.},
                                                   np.array([8.,10.]),own,rival,price)
    assert demands(0,0,10)==demands(9,-16,10)==demands(-9,16,10)
    assert demands(0,0,10)!=demands(0,0,12)
    counts={"MILP":0,"LP":0}
    calibrations=[]
    solve=StageOptimizer.solve
    def counted(*a,**kw):
        counts["MILP"]+=1
        return solve(*a,**kw)
    def forbidden(*a,**kw):
        counts["LP"]+=1
        raise AssertionError("LP called in G5-derived OFF training")
    bootstrap=ADPTrainer._bootstrap_all_vfs_by_rollout
    def track(self,*a,**kw):
        calibrations.append(kw.get("round_label","A"))
        return bootstrap(self,*a,**kw)
    with tempfile.TemporaryDirectory(prefix="adp_off_micro_") as scratch, \
         contextlib.redirect_stdout(io.StringIO()), \
         patch.object(StageOptimizer,"solve",counted), patch.object(StageOptimizer,"solve_lp_relaxation",forbidden), \
         patch.object(ADPTrainer,"_bootstrap_all_vfs_by_rollout",track):
        trainer=ADPTrainer(TSEN(tau),dm,output_dir=scratch,file_prefix="micro",credit_limit=100000.)
        opt=StageOptimizer(trainer.tsen,stage=0,initial_budget=100000.,time_limit=5,mip_gap_override=0)
        r=opt.solve(trainer._get_bass_un(0),wom=3.,wom_o=-4.,wom_marginal_value=900.,fixed_fleet=2)
        assert r["wom_post"]==r["wom_o_post"]==0 and abs(r["objective"]-r["current_profit"])<.001
        trainer.greedy_init()
        trainer.train()
        selected=trainer.evaluate()
        assert len(selected)==3 and sum(x.total_served for x in selected)>0
        for log in trainer.iteration_logs:
            for x in log.stage_records:
                assert x.wom_pre==x.wom_post==x.wom_o_pre==x.wom_o_post==x.wom_marginal_value==0
                assert x.prices is not None and x.od is not None and x.flows is not None
        for vf in trainer.family_vfs[:-1]:
            assert vf.n_bins==1 and vf.wom_bin_edges==[]
        assert len(trainer._restore_best_policy())==3 and calibrations==["A","B"]
        assert counts["MILP"]>10 and counts["LP"]==0
    out=dict(status="passed",mini_test_only=True,formal_optimization_started=False,stages=3,zones=2,
             solver_version=gurobi.version(),calls=counts,calibrations=calibrations,
             bilateral_reputation_zero=True,price_competition_active=True,training_stop=trainer.training_stop_diagnostic,
             source_sha256=manifest["source_sha256"])
    with (root/"micro_validation.json").open("x",encoding="utf-8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(out,ensure_ascii=False))
    return 0
