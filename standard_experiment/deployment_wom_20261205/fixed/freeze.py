"""Prepare independent fixed searches. No Gurobi import and no solver calls."""
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import sys
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BATCH = ROOT / "ParaTestResult" / "dp261205"
IDS = ("FIX_ON", "FIX_OFF")
NAMES = ("model.py", "config.py", "funding.py", "demand.py", "network.py", "load_data.py",
         "value_function.py", "profit_reporting.py", "fixed_capital_common.py",
         "fixed_capital_worker.py", "run_fixed_capital_experiment.py")
PROTOCOL = "fixed_fleet_coarse50_middle10_top5_radius10_v1"
DATA_HASH = "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44"
def digest(f): return hashlib.sha256(f.read_bytes()).hexdigest()
def write(p,v): p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
def replace_once(text, old, new):
    if text.count(old)!=1: raise ValueError("Cannot locate the single expected hook: "+old)
    return text.replace(old,new)


def hooks(code):
    # Diagnostics and additional solution validation only. All constraints and
    # search candidate selection come from the current independent fixed code.
    p=code/"model.py"; t=p.read_text(encoding="utf-8")
    t, sep, untouched_lp=t.partition("    def solve_lp_relaxation(")
    if not sep: raise ValueError("LP routine not found at its expected boundary")
    t=replace_once(t,"        if mdl.status == GRB.INFEASIBLE:\n            mdl.computeIIS()\n            _write_infeasible_iis(mdl, self.stage)",
        """        self.fixed_solver_observation = dict(status_code=int(mdl.Status), incumbent_count=int(mdl.SolCount),
            solve_time_sec=float(mdl.Runtime), time_limit_seconds=float(self._time_limit),
            status=next((s for s in ("OPTIMAL","TIME_LIMIT","INFEASIBLE","INF_OR_UNBD","UNBOUNDED","SUBOPTIMAL","INTERRUPTED","NUMERIC")
                         if getattr(GRB,s,None)==mdl.Status),str(mdl.Status)))
        if mdl.status == GRB.INFEASIBLE:
            try:
                mdl.computeIIS()
                _write_infeasible_iis(mdl, self.stage)
            except (OSError, gp.GurobiError) as err:
                self.fixed_solver_observation["iis_error"] = repr(err)""")
    p.write_text(t+sep+untouched_lp,encoding="utf-8")
    p=code/"fixed_capital_worker.py"; t=p.read_text(encoding="utf-8")
    t=replace_once(t,"        elapsed = time.monotonic() - started",
        "        attempt['solver_observation'] = getattr(optimizer, 'fixed_solver_observation', None)\n        elapsed = time.monotonic() - started")
    t=replace_once(t,"'reason': 'no_incumbent_or_solver_failure_status_unavailable', 'wall_seconds': elapsed,",
        "'reason': 'no_incumbent', 'solver_observation': attempt['solver_observation'], 'wall_seconds': elapsed,")
    t=replace_once(t,"    close(od.sum(), demand, 'capsule demand')",
        """    starts, ends = meta[:,1] == 4, meta[:,1] == 5
    opened = np.bincount(meta[starts,3],weights=flows[starts],minlength=shape[0])
    closed = np.bincount(meta[ends,2],weights=flows[ends],minlength=shape[0])
    if not np.allclose(opened,closed,rtol=0,atol=1e-5):
        raise ValueError("Fixed fleet differs between opening and closing in a region")
    close(od.sum(), demand, 'capsule demand')""")
    p.write_text(t,encoding="utf-8")


def build():
    BATCH.mkdir(parents=True,exist_ok=True)
    if any((BATCH/s).exists() for s in (*IDS,"fixed_engine")):
        raise FileExistsError("Existing fixed freeze or result. Refusing to overwrite.")
    with tempfile.TemporaryDirectory(prefix="_fixed_",dir=BATCH) as tmp:
        stage=Path(tmp); code=stage/"fixed_engine"; code.mkdir()
        actual=BATCH/"fixed_engine"
        (code/"data").mkdir()
        for name in NAMES: shutil.copy2(ROOT/name,code/name)
        shutil.copy2(HERE/"entry.py",code/"entry.py")
        data=ROOT/"data/real_data.npz"
        if digest(data)!=DATA_HASH: raise ValueError("Unexpected Chengdu input")
        shutil.copy2(data,code/"data/real_data.npz")
        hooks(code)
        hashes={k:digest(code/k) for k in (*NAMES,"entry.py")}
        for file in code.glob("*.py"): compile(file.read_bytes(),str(file),"exec")
        manifests={}
        for sid in IDS:
            on=sid=="FIX_ON"; old=os.environ.copy()
            try:
                os.environ.update(P_O="10",ADP_GUROBI_THREADS="6",ADP_CREDIT_LIMIT="80000000",
                    ADP_WOM_FEEDBACK_ENABLED="1" if on else "0")
                cfg=runpy.run_path(str(code/"config.py"))
            finally:
                os.environ.clear();os.environ.update(old)
            keys=("N_REGIONS","T_PERIODS","N_STAGES","P_O","C_LEASE_BASE","LEASE_RENEWAL_RATE","DAYS_PER_STAGE",
                "GUROBI_THREADS","MIP_GAP","GUROBI_TIME_LIMIT","LAMBDA_1","LAMBDA_2","LAMBDA_O","WOM_DECAY_RATE",
                "WOM_FEEDBACK_ENABLED","MODEL_VARIANT","ADP_CREDIT_LIMIT","BASS_P","BASS_Q","BETA_1","BETA_2",
                "BETA_3","DELTA","GAMMA","LOAN_ANNUAL_INTEREST_RATE","LOAN_PERIOD_INTEREST_RATE",
                "FUNDING_TIMING_VERSION","PROFIT_REPORTING_VERSION")
            finance=dict(funding_timing_version="lease_upfront_no_interest_v1",loan_annual_interest_rate=0.,
                loan_period_interest_rate=0.,loan_periods_per_year=4,gamma=.99,principal_repayment=False,
                revolving_credit=False,profit_reporting_version="undiscounted_stage_sum_v1",selection_metric="stage_profit_sum")
            expected=dict(batch_id=BATCH.name,scenario_id=sid,protocol_version="fixed_myopic_canonical_renewal_v1",
                data_file=str(actual/"data/real_data.npz"),data_sha256=DATA_HASH,source_sha256=hashes,p_o=10.,n_stages=12,
                credit_limit=80000000,configuration={k:cfg[k] for k in keys},financing_profile=finance,
                wom_feedback_enabled=on,model_variant=cfg["MODEL_VARIANT"],lease_composition_rule="first_quarter_all_new_then_all_renewed",
                daily_fleet_balance_version="regional_start_end_equal_v1",profit_reporting_version="undiscounted_stage_sum_v1")
            directory=stage/sid;directory.mkdir()
            manifest=dict(batch_id=BATCH.name,scenario=dict(name=sid,initial_upper_bound=math.floor(80000000/(90*300)),
                credit_limit=80000000,run_directory=str(BATCH/sid),wom_feedback_enabled=on,p_o=10),
                code_directory=str(actual),python_executable=sys.executable,expected=expected,search_protocol=PROTOCOL,
                coarse_step=50,near_fraction=.02,middle_step=10,top_count=5,fine_radius=10,
                reused_external_search_results=False,run_time_limit=None)
            write(directory/"run_manifest.json",manifest);manifests[sid]=digest(directory/"run_manifest.json")
        write(code/"freeze_manifest.json",dict(batch_id=BATCH.name,source_files=hashes,
            source_before_diagnostic_overlay={k:digest(ROOT/k) for k in NAMES},data_sha256=DATA_HASH,
            scenario_manifest_sha256=manifests))
        for f in ("fixed_engine",*IDS): (stage/f).rename(BATCH/f)
    print(json.dumps({"engine_sha256":digest(actual/"freeze_manifest.json"),"scenes":manifests},indent=2))

if __name__=="__main__": build()
