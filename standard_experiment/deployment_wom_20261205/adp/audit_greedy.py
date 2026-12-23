"""One read-only audit of the production OFF greedy initialization. No solver imports."""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
BATCH = ROOT / "ParaTestResult/dp261205"
RUN = BATCH / "ADP_OFF"
OUT = BATCH / "audit"
sys.path.insert(0,str(ROOT/"standard_experiment/five_experiment_plan_20261204"))
import analyze_base_ablation as a


def save(p, data):
    tmp = p.with_suffix(p.suffix+".tmp")
    with tmp.open("xb") as s:
        s.write(data)
    if p.exists():
        raise FileExistsError(p)
    tmp.rename(p)


def js(p, doc):
    save(p,(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())


def take():
    try:
        rawfile=(RUN/"run_stage_records.json").read_bytes()
        raw=json.loads(rawfile)
        f,=[r for r in raw["forwards"] if r["phase_label"]=="greedy_init" and r["iteration"]==0]
        best=(RUN/"adp_best_policy.pkl").read_bytes()
        saved=a.RecordReader(io.BytesIO(best)).load()
        return rawfile,f,best,saved
    except (FileNotFoundError,PermissionError,ValueError) as e:
        if (RUN/"worker_exit.json").exists():
            raise RuntimeError("No complete greedy evidence after worker exit") from e
        return None


def main():
    OUT.mkdir(exist_ok=True)
    target=OUT/"adp_off_greedy.json"
    if target.exists():
        print(target); return
    step=take()
    while step is None:
        time.sleep(8)
        step=take()
    rawfile,forward,blob,checkpoint=step
    m=a.read(RUN/"run_manifest.json")
    cfg=m["configuration"]
    a.matches(m["model_profile"],dict(wom_feedback_enabled=False,model_variant="wom_feedback_off_v1"),"model")
    a.matches(cfg,dict(WOM_FEEDBACK_ENABLED=False,VFA_VARIANT="single_no_linear",VFA_LINEAR=False,VFA_INDEXED=False,
                       LAMBDA_1=3,LAMBDA_2=17,N_STAGES=12,ADP_CREDIT_LIMIT=30000000.,P_O=10),"configuration")
    rows=forward["stage_records"]
    a.ordered(rows)
    a.require(forward["trajectory_source"]=="current_solver","Original forward was not solved locally")
    for r in rows:
        a.require(all(r[k]==0 for k in ("wom_pre","wom_post","wom_o_pre","wom_o_post","wom_marginal_value",
                                       "wom_base_marginal","wom_demand_marginal")), "Nonzero reputation")
    # The frozen feedback-off branches explicitly force own/rival WOM to zero.
    # Only the independent accounting checker substitutes zero increments here.
    a.check_account(rows, dict(cfg,LAMBDA_1=0,LAMBDA_2=0,LAMBDA_O=0))
    a.same(forward["total_profit"],sum(r["objective"] for r in rows),"forward sum")
    js(OUT/"adp_off_greedy_forward.json",forward)
    receipt=dict(scenario_id="ADP_OFF",phase="greedy_init",iteration=0,n_quarters=12,
                 checked_at_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
                 run_manifest_sha256=a.digest(RUN/"run_manifest.json"),
                 frozen_snapshot_sha256=a.digest(RUN/"snapshot.json"),
                 raw_run_stage_records_sha256_at_read=hashlib.sha256(rawfile).hexdigest(),
                 forward_file="adp_off_greedy_forward.json",forward_sha256=a.digest(OUT/"adp_off_greedy_forward.json"),
                 all_bilateral_wom_and_explicit_rewards_zero=True,
                 credit_limit_yuan=cfg["ADP_CREDIT_LIMIT"],cash_after_yuan=rows[-1]["cash_after"],
                 outstanding_principal_yuan=rows[-1]["outstanding_principal_after"],
                 unused_credit_yuan=rows[-1]["remaining_credit_after"],
                 undiscounted_total_profit_yuan=forward["total_profit"],no_solver_called=True,
                 audit_scope="The initial greedy path only. This is not the selected ADP policy or a training result.")
    full=(checkpoint["iteration"],checkpoint["phase_label"])==(0,"greedy_init")
    receipt["status"]="verified_full" if full else "verified_scalar_only_checkpoint_already_replaced"
    if full:
        a.require(checkpoint["experiment_identity"]=={k:m[k] for k in a.KEYS}, "Wrong policy identity")
        a.same(checkpoint["total_profit"],forward["total_profit"],"Greedy checkpoint and raw profit")
        a.require(all(v is None for v in checkpoint["state"]["family_vfs"]), "Greedy has continuation terms")
        need_hash=m["source_sha256"]
        for n in ("network.py","config.py"):
            a.require(a.digest(RUN/"c"/n)==need_hash[n],"Frozen module mismatch")
        a.require(a.digest(RUN/"c/data/real_data.npz")==m["data_sha256"]==a.DATA,"Data mismatch")
        os.environ.update(AEV_VFA_VARIANT="single_no_linear",ADP_WOM_FEEDBACK_ENABLED="0",ADP_CREDIT_LIMIT="30000000",
                          P_O="10",ADP_GUROBI_THREADS="6")
        sys.path.insert(0,str(RUN/"c"))
        from network import TSEN
        with np.load(RUN/"c/data/real_data.npz",allow_pickle=False) as data:
            M,tau=data["M"].astype(float),data["tau"]
        network=TSEN(tau)
        types=("service","rebalance","wait","charge","source","sink")
        meta=np.array([[x.id,types.index(x.arc_type.value),x.origin,x.dest,x.time_start,x.time_end]
                       for x in sorted(network.arcs,key=lambda x:x.id)],dtype=np.int64)
        potential=np.zeros_like(M)
        qs=[]
        for i,(r,rec) in enumerate(zip(rows,checkpoint["stage_records"],strict=True)):
            a.records_match(r,vars(rec))
            a.require(set(rec.flows)==set(map(int,meta[:,0])),"Missing arc flow or extra ID")
            flow=np.array([rec.flows[int(x)] for x in meta[:,0]],dtype=float)
            penetration=np.divide(potential,M,out=np.zeros_like(potential),where=M>0)
            potential=np.minimum(M,potential+np.maximum(0.,(cfg["BASS_P"]+cfg["BASS_Q"]*penetration)*(M-potential)))
            a.check_market(r,meta,rec.prices,rec.od,potential,tau,cfg)
            gap=a.check_arrays(r,meta,flow,rec.prices,rec.od,cfg)
            qs.append(dict(quarter=i+1,fleet=r["fleet_size"],new=r["r_new"],renew=r["r_cont"],profit_yuan=r["objective"],
                           own_demand=float(rec.od.sum()),served_by_flow=float(flow[meta[:,1]==0].sum()),
                           service_weighted_price=r["avg_price"],arc_count=len(flow),
                           price_od_matrix_shape=list(rec.prices.shape),max_regional_vehicle_gap=gap))
        dst=OUT/"adp_off_greedy_policy.pkl"
        save(dst,blob)
        receipt.update(checkpoint_file=dst.name,checkpoint_sha256=a.digest(dst),quarterly=qs,
                       source={"decisions":"Actual initial OFF adp_best_policy.pkl captured at phase greedy_init/0",
                               "graph":"Frozen OFF network.py TSEN using frozen tau, no optimization",
                               "market":"Bass potential computed from frozen demand; both platform demands checked at the saved prices",
                               "financial":"Quarterly actual profit rechecked against 90 representative days of flows, rents and zero-interest funds"})
    js(target,receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ("source","quarterly")}))


if __name__=="__main__":
    main()
