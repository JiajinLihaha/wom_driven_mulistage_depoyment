"""Use a 2-region x 5-slot synthetic market. Never call the solver on Chengdu data."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/"ParaTestResult/dp261205/fixed_engine"))
import entry

def main(sid):
    import numpy as np
    folder,manifest=entry.setup(sid)
    from fixed_capital_worker import run_candidate,load_committed_prefix,canonical_optimizer_class
    from fixed_capital_common import write_json
    import config,model,network,fixed_capital_worker as worker
    from demand import DemandModel
    from funding import FundingAccount
    # Assert the active runtime can authenticate the real frozen inputs; then
    # use separately constructed small arrays/network for every solve.
    production=worker.load_runtime(manifest["expected"])
    assert production.data["M"].shape==(10,10,64)
    del production
    positive=sid=="FIX_ON"
    key=(0,1,0); args=([key],{key:100.},{key:1},np.array([10.]),0.,0.)
    d1=model.StageOptimizer._precompute_demands(*args)[0][key][0]
    d2=model.StageOptimizer._precompute_demands(*args[:4],5.,-5.)[0][key][0]
    assert (d2>d1)==positive
    tau=np.array([[0,1],[1,0]]);M=np.zeros((2,2,5))
    M[0,1,0]=M[1,0,0]=400.
    with patch.object(network,"N_REGIONS",2), patch.object(network,"T_PERIODS",5):
        graph=network.TSEN(tau)
    synthetic=SimpleNamespace(config=config,tsen=graph,data=dict(M=M,tau=tau),demand_model_factory=DemandModel,
        account_factory=FundingAccount,optimizer_class=canonical_optimizer_class(model.StageOptimizer))
    tiny={**manifest["expected"],"configuration":{**manifest["expected"]["configuration"],"N_REGIONS":2,"T_PERIODS":5},
          "data_sha256":"synthetic-two-regions-no-Chengdu-solve"}
    with tempfile.TemporaryDirectory(prefix="fixed_micro_",dir=HERE) as temp:
        out=Path(temp)/sid; candidate=out/"candidates/F0004"
        with patch.object(worker,"load_runtime",return_value=synthetic):
            result=run_candidate(4,8e7,candidate,tiny)
        saved=load_committed_prefix(candidate,tiny,4,8e7)
        assert len(saved)==12 and result["feasible"] and saved==entry.read(candidate/"fixed_fleet_summary.json")["stage_metrics"]
        assert [(r["r_new"],r["r_cont"]) for r in saved]==[(4,0)]+[(0,4)]*11
        assert positive==any(r["wom_post"]!=0 or r["wom_o_post"]!=0 for r in saved)
        assert all(r["quality"]["status"]=="OPTIMAL" and
            entry.read(candidate/r["solve_attempt_file"])["solver_observation"]["status"]=="OPTIMAL" for r in saved)
        with patch.object(worker,"load_runtime",side_effect=AssertionError("Recovery invoked a solver")):
            restored=run_candidate(4,8e7,candidate,tiny,resume=True)
        assert restored["three_year_profit"]==result["three_year_profit"]
        total=result["three_year_profit"];row=dict(fixed_fleet=4,three_year_profit=total,feasible=True,status_tag="completed_feasible",candidate_dir=str(candidate))
        write_json(out/"run_manifest.json",{"expected":tiny});(out/"search_scan.csv").write_text("micro test",encoding="utf-8")
        write_json(out/"search_result.json",dict(status="completed",evaluated_candidates=[row],best_fleet=4,
            best_profit=total,search_scope={"unresolved_fleets":[]}))
        entry.finalize(out,{"expected":tiny})
        receipt=entry.read(out/"completion.json")
        assert len(receipt["selected_stage_sha256"])==12 and receipt["global_optimum_claimed"] is False
    print(json.dumps(dict(test="2x2x5 synthetic network, 12 tiny stages",scenario=sid,passed=True,
                     checked_lease_and_financing=True,recovery_solver_calls=0,production_solves=0)))

if __name__=="__main__":
    main(sys.argv[1])
