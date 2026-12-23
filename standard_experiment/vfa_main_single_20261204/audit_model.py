"""Audit selected group-5 daily fleet distributions, demand coefficients and rollout fleets, without resolving."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
B = HERE.parents[1] / "ParaTestResult/vfs261203"
G = B / "g5"
def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def audit():
    cfg = read(G / "run_manifest.json")["configuration"]
    stages = read(G / "run_stage_records.json")["final_selected"]
    tmat = np.load(B / "c/data/real_data.npz", allow_pickle=False)["tau"]
    levels = np.linspace(cfg["P_MIN"],cfg["P_MAX"],cfg["K_PRICE_LEVELS"])
    rows = []
    for i, s in enumerate(stages,1):
        path = G / "selected_capsules" / f"q{i:02}.npz"
        with np.load(path, allow_pickle=False) as cap:
            a, flow = cap["arc_meta"],cap["flows"]
            src, sink = a[:,1]==4,a[:,1]==5
            start = np.bincount(a[src,3],weights=flow[src],minlength=10)
            end = np.bincount(a[sink,2],weights=flow[sink],minlength=10)
            assert np.allclose(start,np.rint(start)) and np.allclose(end,np.rint(end))
            start,end = np.rint(start).astype(int),np.rint(end).astype(int)
            assert start.sum()==end.sum()==s["fleet_size"]
            sv = a[a[:,1]==0]
            ii,jj,t = sv[:,2],sv[:,3],sv[:,4]
            act = cap["potential_demand"][ii,jj,t]>.5
            ii,jj,t = ii[act],jj[act],t[act]
            N = cap["potential_demand"][ii,jj,t]
            tau=tmat[ii,jj]
            def raw(price,tau):
                v = cfg["DELTA"]*(cfg["BETA_1"]*(price-cfg["P_O"])*tau+
                                  cfg["BETA_2"]*(s["wom_pre"]-s["wom_o_pre"]))
                return 1/(1+np.exp(-v))
            u = raw(levels[None,:],tau[:,None])
            up = np.clip(u,.01,.99)
            p = raw(cap["prices"][ii,jj,t],tau)
            dp = np.clip(p,.01,.99)
            assert np.allclose(np.floor(N*dp),cap["od"][ii,jj,t])
            assert int(np.floor(N.sum())) == s["kappa"]
            rows.append(dict(quarter=i,fleet=s["fleet_size"],start=start.tolist(),end=end.tolist(),
                             minimum_relocated_vehicles=int(np.maximum(end-start,0).sum()),
                             region_count_different=int(np.count_nonzero(end-start)),
                             clipped_candidates=int(np.count_nonzero(u!=up)),candidates=int(u.size),
                             changed_integer_candidate_pairs=int(np.count_nonzero(
                                 (np.floor(N[:,None]*u)!=np.floor(N[:,None]*up)) |
                                 (np.floor(N[:,None]*(1-u))!=np.floor(N[:,None]*(1-up))))),
                             clipped_selected=int(np.count_nonzero(p!=dp)),
                             changed_selected_integer_demands=int(np.count_nonzero(np.floor(N*p)!=np.floor(N*dp))),
                             changed_selected_competitor_demands=int(np.count_nonzero(
                                 np.floor(N*(1-p))!=np.floor(N*(1-dp)))),
                             kappa=s["kappa"],end_cash=s["cash_after"],end_principal=s["outstanding_principal_after"]))
    with (G/"adp_rollout_all_stages.csv").open(encoding="utf-8-sig",newline="") as src:
        sam=list(csv.DictReader(src))
    outside=[r for r in sam if int(r["candidate_fleet"])-int(r["reference_prev_fleet"])>800]
    shut=[r for r in sam if int(r["candidate_fleet"])==0]
    return dict(group=5,selected_iteration=13,code_root="ParaTestResult/vfs261203/c",
                raw_record_sha256=hashlib.sha256((G/"run_stage_records.json").read_bytes()).hexdigest(),
                quarters=rows,total_successful_endpoints=len(sam),endpoints_above_free_net_growth_cap=len(outside),
                zero_fleet_endpoints=len(shut),
                example_above_growth_cap=({k:outside[0][k] for k in
                   ("round","stage_idx","reference_prev_fleet","candidate_fleet")} if outside else None))


if __name__ == "__main__":
    evidence=audit()
    (HERE/"model_audit_evidence.json").write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding="utf-8")
    print({k:v for k,v in evidence.items() if k!="quarters"})
    for r in evidence["quarters"]:
        print(r["quarter"],r["minimum_relocated_vehicles"],r["region_count_different"],r["clipped_candidates"],
              r["clipped_selected"],r["changed_selected_integer_demands"],r["kappa"])
