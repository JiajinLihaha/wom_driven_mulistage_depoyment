"""Local two-slot dispatcher for ADP_OFF and two independent fixed-fleet searches."""
import argparse
import contextlib
import ctypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import uuid

import psutil


HERE = Path(__file__).resolve().parent
FROZEN = HERE.name == "dp261205"
ROOT = HERE.parents[1]
B = HERE if FROZEN else ROOT / "ParaTestResult/dp261205"
OLD = ROOT / "ParaTestResult/vfs261204_w85_q1_gap_stop0p5"
CONTROL = B / "dispatch"
ORDER = ("ADP_OFF", "FIX_ON", "FIX_OFF")
COMMANDS = {"ADP_OFF": ["ADP_OFF/run.py", "worker"],
            **{k:["fixed_engine/entry.py","run",k] for k in ORDER[1:]}}
FLAGS = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def write(p, obj):
    tmp=p.with_name(p.name+"."+uuid.uuid4().hex+".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    for i in range(10):
        try:
            os.replace(tmp,p)
            return
        except PermissionError:
            if i==9: raise
            time.sleep(.1*(1+i))


def require(test, message):
    if not test:
        raise ValueError(message)


@contextlib.contextmanager
def lock(p):
    with p.open("a+b") as f:
        if not f.tell():
            f.write(b"x")
            f.flush()
        f.seek(0)
        if os.name=="nt":
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(f.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def prepare():
    B.mkdir(parents=True,exist_ok=True)
    CONTROL.mkdir(exist_ok=True)
    with lock(CONTROL/"prepare.lock"):
        require(not (B/"batch_manifest.json").exists(), "Batch is already prepared")
        ref=read(OLD/"analysis_base_ablation/BASE/reference.json")
        require(ref["source"]["phase"]=="train" and ref["source"]["iteration"]==6
                and abs(ref["actual_profit_yuan"]-87029214.0750015)<.001
                and sha(OLD/ref["source"]["checkpoint"])==ref["source"]["sha256"],
                "Prior ADP_ON checkpoint differs")
        sources={}
        for k in ORDER:
            directory=B/k
            require(directory.is_dir() and not (directory/"run_state.json").exists()
                    and not (directory/"search_result.json").exists(), f"Missing prepared or unexpected prior run: {k}")
        for name in set(x[0] for x in COMMANDS.values()):
            sources[name]=sha(B/name)
        artifacts = {}
        for dirname in (*ORDER,"fixed_engine"):
            for p in sorted((B/dirname).glob("*.json")):
                artifacts[p.relative_to(B).as_posix()]=sha(p)
        require("ADP_OFF/run_manifest.json" in artifacts and
                "ADP_OFF/snapshot.json" in artifacts and
                all(any(name.startswith(k+"/") for name in artifacts) for k in ORDER[1:]),
                "Scenario manifests are not ready")
        shutil.copyfile(__file__,B/"dispatch.py")
        sources["dispatch.py"]=sha(B/"dispatch.py")
        plan={"batch":B.name,"created_utc":now(),"python":sys.executable,
              "max_concurrent":2,"gurobi_threads_per_run":6,"overall_deadline":None,
              "commands":COMMANDS,"order":list(ORDER),"entry_sha256":sources,"child_manifest_sha256":artifacts,
              "base_reference":ref,"base_reference_sha256":sha(OLD/"analysis_base_ablation/BASE/reference.json"),
              "base_batch":OLD.relative_to(ROOT).as_posix(),
              "common":{"competitor_price":10,"quarters":12,"same_demand_sha256":read(OLD/"batch_manifest.json")["data_sha256"],
                        "regional_daily_balance":True,"lease_upfront_zero_interest":True,
                        "wom_percentage_when_enabled":85,"served_reward":3,"unmet_penalty":17},
              "credit_yuan":{"ADP_ON":30000000,"ADP_OFF":30000000,"FIX_ON":80000000,"FIX_OFF":80000000}}
        write(B/"batch_manifest.json",plan)
        return {"prepared":list(ORDER),"reuse":"ADP_ON train/6","path":str(B)}


def verify():
    plan=read(B/"batch_manifest.json")
    require(plan["commands"]==COMMANDS and plan["order"]==list(ORDER)
            and plan["max_concurrent"]==2 and plan["gurobi_threads_per_run"]==6 and plan["overall_deadline"] is None,
            "Unexpected dispatch parameters")
    for name,h in {**plan["entry_sha256"],**plan["child_manifest_sha256"]}.items():
        require(sha(B/name)==h,"Changed entry "+name)
    return plan


def environment():
    env=os.environ.copy()
    for key in ("PYTHONPATH","ADP_OUTPUT_DIR","ADP_FILE_PREFIX","IIS_OUTPUT_DIR"):
        env.pop(key,None)
    env.update(PYTHONUTF8="1",PYTHONUNBUFFERED="1",PYTHONIOENCODING="utf-8",PYTHONDONTWRITEBYTECODE="1",
               ADP_GUROBI_THREADS="6")
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS","BLIS_NUM_THREADS"):
        env[key]="1"
    return env


def popen(plan, cmd, log):
    args=[plan["python"],"-B","-u",str(B/cmd[0]),*cmd[1:]]
    with log.open("ab") as stream:
        return subprocess.Popen(args,cwd=B,env=environment(),stdin=subprocess.DEVNULL,stdout=stream,
                                stderr=subprocess.STDOUT,creationflags=FLAGS,start_new_session=os.name!="nt")


def process_identity(pid):
    proc=psutil.Process(pid)
    return {"pid":pid,"create_time":proc.create_time(),"utc":now()}


def alive(identity):
    try:
        p=psutil.Process(identity["pid"])
        return p.is_running() and abs(p.create_time()-identity["create_time"])<.001
    except (psutil.NoSuchProcess,KeyError): return False


def success(k):
    p=B/k
    if k=="ADP_OFF":
        s=read(p/"run_state.json")
        return s["status"]=="completed" and s["successful_train_forward_count"]>0 and s["has_complete_selected_policy"]
    s=read(p/"completion.json")
    return (s["scenario_id"]==k and s["status"] in ("completed","completed_with_unresolved")
            and isinstance(s["best_fleet"],int) and s["best_fleet"]>0)


def drive(plan):
    require(FROZEN,"Run the frozen dispatcher")
    with lock(CONTROL/"queue.lock"):
        if (B/"batch_exit.json").exists(): return read(B/"batch_exit.json")
        write(CONTROL/"supervisor.json",process_identity(os.getpid()))
        pending,active,outcomes=[],{},{}
        for k in ORDER:
            if (CONTROL/(k+"_exit.json")).is_file():
                outcomes[k]=read(CONTROL/(k+"_exit.json"))
            elif (CONTROL/(k+"_launch.json")).is_file():
                active[k]=None
            else: pending.append(k)
        if os.name=="nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        try:
            while pending or active:
                for k,proc in list(active.items()):
                    if proc is not None and proc.poll() is None: continue
                    if proc is None and alive(read(CONTROL/(k+"_launch.json"))): continue
                    code=proc.returncode if proc is not None else None
                    try: ok=(code in (0,None)) and success(k)
                    except Exception: ok=False
                    outcomes[k]={"task":k,"success":bool(ok),"returncode":code,"ended_utc":now()}
                    write(CONTROL/(k+"_exit.json"),outcomes[k])
                    del active[k]
                while pending and len(active)<2:
                    k=pending.pop(0)
                    argv=COMMANDS[k]
                    try:
                        proc=popen(plan,argv,B/k/"worker_stdout.log")
                    except OSError as e:
                        outcomes[k]={"task":k,"success":False,"error":str(e),"ended_utc":now()}
                        write(CONTROL/(k+"_exit.json"),outcomes[k])
                        continue
                    active[k]=proc
                    write(CONTROL/(k+"_launch.json"),{**process_identity(proc.pid),"task":k,"argv":argv})
                if active: time.sleep(2)
        finally:
            if os.name=="nt": ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        result={"all_completed":all(outcomes[k]["success"] for k in ORDER),"outcomes":outcomes,"ended_utc":now()}
        write(B/"batch_exit.json",result)
        return result


def start(plan):
    with lock(CONTROL/"submit.lock"):
        prior=CONTROL/"submission.json"
        if (B/"batch_exit.json").exists(): return {"already_finished":True}
        if prior.exists() and alive(read(prior)): return {"already_submitted":True,"pid":read(prior)["pid"]}
        proc=popen(plan,["dispatch.py","drive"],CONTROL/"supervisor.log")
        result=process_identity(proc.pid)
        write(prior,result)
        return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("prepare","verify","start","drive"))
    arg=parser.parse_args().action
    if arg=="prepare": res=prepare()
    else:
        plan=verify()
        res=({"verified":True} if arg=="verify" else start(plan) if arg=="start" else drive(plan))
    print(json.dumps(res,ensure_ascii=False,indent=2))
    if res.get("all_completed") is False: sys.exit(1)
