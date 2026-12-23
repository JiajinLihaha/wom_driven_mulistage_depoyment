"""Prepare from the verified local G5 snapshot. The frozen copy also runs ADP_OFF."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import pickle
import runpy
import shutil
import sys
import tempfile
import traceback
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
NAMES = "adp_trainer.py config.py demand.py funding.py load_data.py model.py network.py value_function.py".split()
BASE = "vfs261204_w85_q1_gap_stop0p5"
G5_SHA = "27f55ff6303515ae7eb6e1d25679df785a81ec47d543b649811b39daf3213d04"
DATA = "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44"
VARIANT = "single_no_linear"
PROFILE = {"wom_feedback_enabled": False, "model_variant": "wom_feedback_off_v1"}
CHANGES = dict(WOM_FEEDBACK_ENABLED=False, MODEL_VARIANT=PROFILE["model_variant"],
               VFA_VARIANT=VARIANT, VFA_LINEAR=False)


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def fresh(p, value):
    with p.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def need(test, message):
    if not test:
        raise ValueError(message)


def setup():
    for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR", "PYTHONPATH"):
        os.environ.pop(key, None)
    os.environ.update(dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                       "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"), "1"))
    os.environ.update(ADP_CREDIT_LIMIT="30000000", P_O="10", ADP_GUROBI_THREADS="6",
                      ADP_WOM_FEEDBACK_ENABLED="0", AEV_VFA_VARIANT=VARIANT,
                      ADP_VERBOSE_INFEASIBLE_SKIP="0", ADP_VERBOSE_MODEL_SIZE="0")
    sys.dont_write_bytecode = True


def configuration(path):
    setup()
    spec = runpy.run_path(str(path))
    data = {k:v for k,v in spec.items() if k.isupper() and isinstance(v,(str,int,float,bool,list,tuple,type(None)))}
    return json.loads(json.dumps(data, allow_nan=False))


def prepare(out):
    # This branch alone consults another project directory. The frozen worker
    # and post-run verification only read their own directory and its products.
    src = HERE.parents[2] / "ParaTestResult" / BASE
    old = read(src/"g5/run_manifest.json")
    need(sha(src/"g5/run_manifest.json") == G5_SHA and read(src/"g5/worker_exit.json")["returncode"]==0
         and read(src/"g5/run_state.json")["status"]=="completed" and old["data_sha256"]==DATA, "Unverified G5 baseline")
    need(out.name=="ADP_OFF" and out.parent.name=="dp261205" and not out.exists(), "Expected a new dp261205/ADP_OFF")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".offprep_") as temporary:
        root = Path(temporary)/"snapshot"
        srcdir = root/"c"
        (srcdir/"data").mkdir(parents=True)
        targets = {f"c/{n}":(src/"c"/n, old["source_sha256"][n]) for n in NAMES}
        targets.update({"c/data/real_data.npz":(src/"c/data/real_data.npz",DATA),
                        "c/data/demand_manifest.json":(src/"c/data/demand_manifest.json",old["demand_manifest_sha256"]),
                        "run_baseline_budgeted.py":(src/"t/run_baseline_budgeted.py",old["runner_sha256"])})
        for name,(source,digest) in targets.items():
            need(sha(source)==digest, "G5 source changed "+name)
            shutil.copyfile(source,root/name)
        cfg = srcdir/"config.py"
        data = cfg.read_bytes()
        needle = b'if not WOM_FEEDBACK_ENABLED:'
        msg = b'VFA ablation requires enabled market reputation feedback'
        need(data.count(needle)==1 and data.count(msg)==1,"Unexpected source guard")
        cfg.write_bytes(data.replace(needle,b'if not WOM_FEEDBACK_ENABLED and VFA_VARIANT != "single_no_linear":')
                        .replace(msg,b'WOM-off experiments require the single fleet curve without a WOM term'))
        for n in ("run.py","validate_micro.py"):
            shutil.copyfile(HERE/n,root/n)
        actual = configuration(cfg)
        need(actual == {**old["configuration"],**CHANGES}, "Unexpected G5 to OFF configuration difference")
        scene = {**old["scenario"], **PROFILE, "id":"ADP_OFF","name":"ADP_OFF","group":"ADP_OFF",
                 "run_directory":str(out),"vfa_variant":VARIANT}
        m = {**old, **PROFILE,"vfa_variant":VARIANT,"scenario":scene,"model_profile":PROFILE,"configuration":actual,
             "batch_id":out.parent.name,"batch_directory":str(out.parent),"python_executable":sys.executable,
             "source_dir":str(out/"c"),"worker_script":str(out/"run_baseline_budgeted.py"),
             "source_sha256":{n:sha(srcdir/n) for n in NAMES},"data_file":str(out/"c/data/real_data.npz"),
             "reference_g5":{"batch":BASE, "run_manifest_sha256":G5_SHA,"configuration_diff":
                             {k:{"on":old["configuration"][k],"off":v} for k,v in CHANGES.items()},
                             "source_config_sha256":old["source_sha256"]["config.py"],
                             "only_source_change":"config.py guard permits feedback OFF only with single_no_linear"}}
        fresh(root/"run_manifest.json",m)
        frozen = {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob("*")) if p.is_file()}
        fresh(root/"snapshot.json", {"scenario_id":"ADP_OFF","sha256":frozen,"source_reference":BASE})
        root.rename(out)
    print(f"Prepared {out}")


def verify():
    snapshot = read(HERE/"snapshot.json")
    for n,h in snapshot["sha256"].items():
        need(sha(HERE/n)==h, "Frozen input changed "+n)
    m = read(HERE/"run_manifest.json")
    need(m["scenario"]["id"]=="ADP_OFF" and m["model_profile"]==PROFILE and m["vfa_variant"]==VARIANT and
         m["source_dir"]==str(HERE/"c") and m["data_file"]==str(HERE/"c/data/real_data.npz")
         and m["worker_script"]==str(HERE/"run_baseline_budgeted.py") and m["data_sha256"]==DATA
         and m["configuration"]==configuration(HERE/"c/config.py"), "Manifest context mismatch")
    return m


def verify_complete(lib, m):
    state = read(HERE/"run_state.json")
    raw = read(HERE/"run_stage_records.json")
    sel = read(HERE/"adp_policy_selection.json")
    need(state["status"]=="completed" and state["has_complete_selected_policy"] and
         sel==raw["selection"]==state["final_policy_selection"], "Incomplete training or selection")
    train = lib["forward_counts"](raw,12)["successful_train_forward_count"]
    need(train>0 and train==state["successful_train_forward_count"],"No complete training passes")
    with (HERE/"adp_best_policy.pkl").open("rb") as f:
        saved = pickle.load(f)
    lib["verify_model_checkpoint"](saved,m)
    for k in ("vfa_variant","vfa_version"):
        need(saved[k]==m[k]==sel[k],"Wrong checkpoint "+k)
    records = saved["stage_records"]
    need(lib["scalar_records"](records)==raw["final_selected"],"Selected checkpoint and JSON differ")
    ix=read(HERE/"selected_capsules/index.json")
    need(len(ix["stages"])==12 and ix["experiment_identity"]==lib["experiment_identity"](m) and
         ix["model_profile"]==PROFILE and ix["selected_phase"]==saved["phase_label"]==sel["selected_phase"] and
         ix["selected_iteration"]==saved["iteration"]==sel["selected_iteration"],"Selected capsule identity differs")
    for forward in raw["forwards"]:
        for r in forward["stage_records"]:
            need(all(r[k]==0 for k in ("wom_pre","wom_post","wom_o_pre","wom_o_post","wom_marginal_value")),
                 "Nonzero reputation in "+forward["label"])
    import numpy as np
    for i,(r,s) in enumerate(zip(records,ix["stages"],strict=True)):
        p = HERE/f"selected_capsules/q{i+1:02d}.npz"
        need(s["stage"]==r.stage==i and HERE/s["capsule_file"]==p and sha(p)==s["sha256"],"Quarter capsule mismatch")
        with np.load(p,allow_pickle=False) as z:
            need(not z["wom_feedback_enabled"].item() and z["model_variant"].item()==PROFILE["model_variant"]
                 and np.array_equal(z["prices"],r.prices) and np.array_equal(z["od"],r.od)
                 and np.array_equal(z["flows"],[r.flows[int(k)] for k in z["arc_ids"]]),"Quarter decisions differ")
    total=sum(r.objective for r in records)
    need(all(math.isclose(total,x,rel_tol=0,abs_tol=.01) for x in
             (sel["selected_total_profit"],ix["selected_total_profit"],records[-1].cash_after-records[-1].outstanding_principal_after)),
         "Undiscounted profit/cash account mismatch")
    return dict(successful_train_forward_count=train,actual_total_profit_yuan=total,selected_phase=sel["selected_phase"],
                selected_iteration=sel["selected_iteration"],checkpoint_sha256=sha(HERE/"adp_best_policy.pkl"),
                capsule_index_sha256=sha(HERE/"selected_capsules/index.json"))


def worker():
    m=verify()
    here=HERE
    token=dict(scenario="ADP_OFF",pid=os.getpid(),started_at_utc=now(),run_manifest_sha256=sha(here/"run_manifest.json"),
               snapshot_sha256=sha(here/"snapshot.json"),vfa_variant=VARIANT,vfa_version=m["vfa_version"],**PROFILE)
    fresh(here/"worker_identity.json",token)
    code=1
    details={}
    lib=runpy.run_path(str(here/"run_baseline_budgeted.py"))
    try:
        result=lib["worker"](SimpleNamespace(run_dir=here))
        need(result==0,"Frozen worker reported a failure")
        details=verify_complete(lib,m)
        code=0
    except BaseException:
        details={"error":traceback.format_exc()}
        print(details["error"],flush=True)
    finally:
        lib["write_json"](here/"worker_exit.json",{**token,**details,"returncode":code,
                           "status":"completed" if code==0 else "failed","finished_at_utc":now()})
    return code


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    prep=sub.add_parser("prepare"); prep.add_argument("--out",type=Path,required=True)
    sub.add_parser("worker"); sub.add_parser("verify"); sub.add_parser("micro")
    args=p.parse_args()
    if args.action=="prepare":
        prepare(args.out.resolve()); return 0
    if args.action=="worker":return worker()
    m=verify()
    if args.action=="micro":
        return runpy.run_path(str(HERE/"validate_micro.py"))["main"](HERE, m)
    print("Frozen scenario verified, no solver called.")
    return 0


if __name__=="__main__":
    raise SystemExit(main())
