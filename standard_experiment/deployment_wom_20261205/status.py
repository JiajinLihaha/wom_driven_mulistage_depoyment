"""Read a compact current-batch progress snapshot; never imports the model or solver."""
import datetime as dt
import json
from pathlib import Path
import shutil

B = Path(__file__).resolve().parents[2] / "ParaTestResult/dp261205"


def read(p):
    try:
        return json.loads(p.read_bytes())
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as e:
        return {"read_warning":str(e)}


def snapshot():
    output={"time": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "disk_GiB":round(shutil.disk_usage(B).free/2**30,2),"groups":{}}
    for sid in ("ADP_OFF","FIX_ON","FIX_OFF"):
        d = B/sid
        launch = read(B/"dispatch"/(sid+"_launch.json"))
        exit_ = read(B/"dispatch"/(sid+"_exit.json"))
        if sid=="ADP_OFF":
            state=read(d/"run_state.json")
            rows=read(d/"run_stage_records.json").get("forwards",[])
            complete=[r for r in rows if r.get("phase_label")=="train" and len(r.get("stage_records",[]))==12]
            running={k:state.get(k) for k in ("phase","solve_count","updated_at_utc","best","read_warning") if k in state}
            running["complete_training_rounds"]=len(complete)
        else:
            state=read(d/"search_state.json")
            search=read(d/"search_result.json")
            rows=search.get("evaluated_candidates",[])
            best=[r for r in rows if r.get("feasible") and r.get("three_year_profit") is not None]
            best=max(best,key=lambda r:r["three_year_profit"]) if best else {}
            running={k:state.get(k) for k in ("phase","current_fleet","updated_at_utc","recent_activity","read_warning") if k in state}
            running.update(evaluated=len(rows),best_tested_fleet=best.get("fixed_fleet"),best_tested_profit=best.get("three_year_profit"),
                           unresolved=sum(r.get("status_tag") in ("unresolved","error") for r in rows))
        output["groups"][sid]={"status":state.get("status","starting" if launch else "queued"),
                               "pid":launch.get("pid"),**running}
        if exit_: output["groups"][sid]["exit"]=exit_
    end=read(B/"batch_exit.json")
    output["all_completed"]=end.get("all_completed")
    return output


if __name__=="__main__":
    print(json.dumps(snapshot(),ensure_ascii=False,indent=2))
