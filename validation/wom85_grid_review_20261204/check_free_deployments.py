"""Compare archived free actions with successful full-grid fleet samples from the applicable round."""
import csv
import hashlib
import json
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
G5 = OUT.parents[1] / "ParaTestResult/vfs261203/g5"


def run():
    raw = json.loads((G5/"run_stage_records.json").read_text(encoding="utf-8"))
    audit = json.loads((OUT/"grid_evidence.json").read_text(encoding="utf-8"))
    for name in ("run_stage_records.json", "adp_rollout_all_stages.csv", "solve_calls.jsonl"):
        assert hashlib.sha256((G5/name).read_bytes()).hexdigest() == audit["source_hashes"][name]
    with (G5/"adp_rollout_all_stages.csv").open(encoding="utf-8-sig", newline="") as f:
        paths=list(csv.DictReader(f))
    n = audit["stage_count"]
    grid = {(r,s): sorted(int(x["candidate_fleet"]) for x in paths if x["round"]==r and int(x["stage_idx"])==s)
            for r in ("A","B") for s in range(n-1)}
    assert all(points and len(points)==len(set(points)) for points in grid.values())
    observations=defaultdict(list)
    calls=Counter()
    def observe(category,ledger_phase,r,s,f,source):
        calls[ledger_phase,s]+=1
        if s==n-1: return
        pts=grid[r,s]
        a,b=bisect_right(pts,f)-1,bisect_left(pts,f)
        lo=pts[a] if a>=0 else None
        hi=pts[b] if b<len(pts) else None
        observations[category].append(dict(source=source,quarter=s+1,fleet=f,grid=r,left=lo,right=hi,
                  outside=lo is None or hi is None,distance=min(abs(x-f) for x in pts)))
    assert not raw["failed_forwards"] and raw["selection"]["selected_iteration"]==13
    for fw in raw["forwards"]:
        tag=fw["phase_label"]
        it=fw["iteration"]
        if tag=="train":
            r="A" if it<=2 else "B"
            key,phase="train_"+r,f"train_iter{it}"
        elif tag=="greedy_init":
            key,phase,r="greedy_compared_retrospectively",tag,"A"
        else:
            assert tag=="final_eval_candidate"
            key,phase,r="final_reevaluation",tag,"B"
        assert [z["stage"] for z in fw["stage_records"]]==list(range(n))
        for z in fw["stage_records"]:
            observe(key,phase,r,z["stage"],int(z["fleet_size"]),str(it) if tag=="train" else tag)
    for path in paths:
        rnd,s,f=path["round"],int(path["stage_idx"]),int(path["candidate_fleet"])
        if rnd=="A":
            key,phase,r="rollout_greedy_compared_retrospectively","bootstrap_A","A"
        elif rnd=="B":
            key,phase,r="calibration_B_frozen_A","bootstrap_B","A"
        else:
            it=int(rnd.removeprefix("local_iter"))
            assert it!=2
            r="A" if it==1 else "B"
            key,phase="local_"+r,"local_refresh"
        tail=json.loads(path["stage_rows"])
        assert [z["stage"] for z in tail]==list(range(s+1,n))
        for z in tail:
            observe(key,phase,r,z["stage"],int(z["fleet"]),f"{rnd}:Q{s+1}:F{f}")
    ledger=Counter()
    for line in (G5/"solve_calls.jsonl").read_text(encoding="utf-8").splitlines():
        x=json.loads(line)
        if x["event"]=="returned_result" and x["fixed_fleet"] is None:
            ledger[x["phase"],x["stage"]]+=1
    assert calls==ledger
    final=[int(z["fleet_size"]) for z in raw["final_selected"]]
    assert final==[int(z["fleet_size"]) for fw in raw["forwards"] if fw["phase_label"]=="train" and fw["iteration"]==13 for z in fw["stage_records"]]
    stats={}
    for key,rr in observations.items():
        stats[key]=dict(count=len(rr),outside=sum(o["outside"] for o in rr),examples_outside=[o for o in rr if o["outside"]][:5],
                        largest_distance=max(o["distance"] for o in rr),exact_matches=sum(o["distance"]==0 for o in rr))
    train=observations["train_A"]+observations["train_B"]
    all_train_vs_either={r:sum(not (grid[r,o["quarter"]-1][0] <= o["fleet"] <= grid[r,o["quarter"]-1][-1])
                               for o in train) for r in ("A","B")}
    rows=[]
    for s in range(n-1):
        rr=[o for o in train if o["quarter"]==s+1]
        assert len(rr)==13
        last=next(o for o in rr if o["source"]=="13")
        rows.append(dict(quarter=s+1,A_min=grid["A",s][0],A_max=grid["A",s][-1],B_min=grid["B",s][0],B_max=grid["B",s][-1],
                         train_min=min(o["fleet"] for o in rr),train_max=max(o["fleet"] for o in rr),
                         outside_at_decision=sum(o["outside"] for o in rr),max_distance=max(o["distance"] for o in rr),
                         final_fleet=last["fleet"],final_left=last["left"],final_right=last["right"]))
    for name,items in [("free_deployment_by_quarter.csv",rows),("training_free_deployments.csv",train)]:
        with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=items[0].keys());w.writeheader();w.writerows(items)
    report=dict(archive="vfs261203/g5",coefficients=[audit["lambda_served"],audit["lambda_unmet"]],
                regional_day_balance=audit["regional_day_balance"],terminal_quarter_excluded=n,
                reference="Successful full-grid samples for each quarter. Train 1-2 -> A; train 3-13 -> B. The frozen policy during B rollouts predates the B update. Greedy used no fitted curve.",
                free_actions_and_ledger_match_by_phase_and_quarter=True,stats=stats,
                outside_comparing_all_training_actions_to_each_round_separately=all_train_vs_either,
                training_max_distance_examples=[o for o in train if o["distance"]==max(v["distance"] for v in train)])
    (OUT/"free_deployment_coverage.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(stats,ensure_ascii=False))


if __name__=="__main__":
    run()
