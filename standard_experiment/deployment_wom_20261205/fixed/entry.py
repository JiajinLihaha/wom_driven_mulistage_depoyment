"""Frozen entry for exactly one authorized fixed-fleet search."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

HERE=Path(__file__).resolve().parent
BATCH=HERE.parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_bytes())
def require(ok,msg):
    if not ok: raise ValueError(msg)

def setup(sid):
    require(HERE.name=="fixed_engine" and BATCH.name=="dp261205","Run the frozen entry only")
    os.environ.update(ADP_GUROBI_THREADS="6",ADP_CREDIT_LIMIT="80000000",P_O="10",
                      ADP_WOM_FEEDBACK_ENABLED="1" if sid=="FIX_ON" else "0",PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode=True
    for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        os.environ[k]="1"
    for k in ("IIS_OUTPUT_DIR","ADP_OUTPUT_DIR","ADP_FILE_PREFIX"):
        os.environ.pop(k,None)
    frozen=read(HERE/"freeze_manifest.json");folder=BATCH/sid
    require(all(sha(HERE/f)==h for f,h in frozen["source_files"].items()),"Frozen source checksum mismatch")
    require(sha(folder/"run_manifest.json")==frozen["scenario_manifest_sha256"][sid],"Wrong scenario manifest")
    manifest=read(folder/"run_manifest.json"); ex=manifest["expected"]
    require(manifest["scenario"]["name"]==ex["scenario_id"]==sid and manifest["batch_id"]==BATCH.name and
            manifest["code_directory"]==str(HERE) and manifest["scenario"]["run_directory"]==str(folder) and
            ex["source_sha256"]==frozen["source_files"] and ex["data_file"]==str(HERE/"data/real_data.npz"),"Scope mismatch")
    import numpy as np
    import config as c
    from load_data import verify_current_demand
    from fixed_capital_common import initial_grid,COARSE_STEP,MIDDLE_STEP,TOP_COUNT,NEAR_FRACTION,FINE_RADIUS,SEARCH_PROTOCOL
    require(verify_current_demand()==ex["data_sha256"]==frozen["data_sha256"],"Correct Chengdu data required")
    with np.load(ex["data_file"],allow_pickle=False) as d:
        require(d["M"].shape==(10,10,64) and d["M"].sum()==280001 and d["tau"].shape==(10,10),"Wrong demand")
    require(all(v==getattr(c,k) for k,v in ex["configuration"].items()),"Configuration different from frozen search")
    require((COARSE_STEP,MIDDLE_STEP,TOP_COUNT,NEAR_FRACTION,FINE_RADIUS)==(50,10,5,.02,10)
            and SEARCH_PROTOCOL==manifest["search_protocol"] and
            manifest["scenario"]["initial_upper_bound"]==math.floor(c.ADP_CREDIT_LIMIT/(c.C_LEASE_BASE*c.DAYS_PER_STAGE))==2962,
            "Search specification differs from approved protocol")
    require(c.WOM_FEEDBACK_ENABLED==(sid=="FIX_ON") and (c.LAMBDA_1,c.LAMBDA_2,c.P_O,c.N_STAGES,
            c.ADP_CREDIT_LIMIT,c.GUROBI_TIME_LIMIT,c.MIP_GAP,c.GUROBI_THREADS)==(3,17,10.,12,8e7,600,.01,6)
            and c.LOAN_PERIOD_INTEREST_RATE==c.LOAN_ANNUAL_INTEREST_RATE==0,"Wrong fixed settings")
    print(json.dumps(dict(scenario=sid,data_sha256=ex["data_sha256"],coarse_count=len(initial_grid(2962)),
        threads=6,fixed_stage_time_limit=600,fixed_stage_gap=.01,threshold_active=sid=="FIX_ON",
        source_count=len(frozen["source_files"]))),flush=True)
    return folder,manifest

def native_iis():
    # Native Gurobi file writers can fail on a long/non-ASCII absolute Windows path.
    # Keep actual output in this candidate's directory, using a short relative name for the native call.
    import model
    require(model.DAILY_FLEET_BALANCE_VERSION=="regional_start_end_equal_v1","Wrong fleet balance")
    def writemodel(mdl,stage):
        destination=Path(os.environ["IIS_OUTPUT_DIR"])/f"stage_{stage}_infeasible.ilp"
        destination.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="fixed_iis_") as temp:
            home=os.getcwd()
            try:
                os.chdir(temp); mdl.write("model.ilp")
            finally:
                os.chdir(home)
            shutil.copyfile(Path(temp)/"model.ilp",destination)
    model._write_infeasible_iis=writemodel

def finalize(folder,manifest):
    from fixed_capital_common import write_json,select_best,verify_candidate_summary
    from fixed_capital_worker import load_committed_prefix
    search=read(folder/"search_result.json");rows=search["evaluated_candidates"]
    require(search["status"] in ("completed","completed_with_unresolved") and rows,"Search did not finish")
    chose=select_best(rows)
    require(chose and (chose["fixed_fleet"],chose["three_year_profit"])==(search["best_fleet"],search["best_profit"]),
            "No completed feasible candidate or inconsistent ranking")
    fleet=chose["fixed_fleet"]; win=folder/"candidates"/f"F{fleet:04d}"; ex=manifest["expected"]
    result=read(win/"fixed_fleet_summary.json"); checked=load_committed_prefix(win,ex,fleet,80000000)
    require(checked==result["stage_metrics"] and len(checked)==12 and str(win)==chose["candidate_dir"],
            "Selected quarter commits differ from winning candidate")
    verify_candidate_summary(result,ex,fleet=fleet,credit_limit=80000000)
    require(abs(sum(r["current_profit"] for r in checked)-chose["three_year_profit"])<.001,"Selected profit mismatch")
    count=collections.Counter();timed=[];attempts=collections.Counter()
    for row in rows:
        count[row["status_tag"]]+=1
        path=folder/"candidates"/f"F{row['fixed_fleet']:04d}"
        require(path==Path(row["candidate_dir"]), "Candidate path outside this batch")
        for f in path.glob("attempt_*.json"):
            a=read(f);obs=a.get("solver_observation") or a.get("quality") or {}
            attempts[a["status"]]+=1
            if obs.get("status")=="TIME_LIMIT":
                timed.append(dict(fleet=row["fixed_fleet"],quarter=a["stage"],incumbent=a["status"]=="returned_result",
                    gap=(a.get("quality") or {}).get("mip_gap"),attempt=str(f.relative_to(folder))))
    receipt=dict(scenario_id=folder.name,status=search["status"],best_fleet=fleet,actual_total_profit_yuan=chose["three_year_profit"],
        selected_directory=win.relative_to(folder).as_posix(),candidate_count=len(rows),candidate_status_counts=dict(count),
        unresolved_fleets=search["search_scope"]["unresolved_fleets"],solver_attempt_counts=dict(attempts),
        time_limit_attempts=timed,selected_summary_sha256=sha(win/"fixed_fleet_summary.json"),search_result_sha256=sha(folder/"search_result.json"),
        search_scan_sha256=sha(folder/"search_scan.csv"),run_manifest_sha256=sha(folder/"run_manifest.json"),
        selected_stage_sha256={r["capsule_file"]:r["capsule_sha256"] for r in checked},global_optimum_claimed=False,
        selected_result_is_original_search_trajectory=True)
    write_json(folder/"completion.json",receipt)
    print(json.dumps({k:receipt[k] for k in ("scenario_id","status","best_fleet","actual_total_profit_yuan","candidate_count")}),flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=("check","run","finalize"))
    parser.add_argument("scenario",choices=("FIX_ON","FIX_OFF"));args=parser.parse_args()
    folder,manifest=setup(args.scenario)
    if args.action=="check": return 0
    from fixed_capital_common import ExperimentLock
    with ExperimentLock(folder/"fixed_entry.lock"):
        if args.action=="finalize" or (folder/"completion.json").exists():
            finalize(folder,manifest)
            return 0
        native_iis()
        from run_fixed_capital_experiment import scenario_worker
        rc=scenario_worker(folder)
        if rc not in (0,2):return rc
        finalize(folder,manifest)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
