"""End-to-end fixtures in a temporary directory, no solver or model imports."""
import json
import pickle
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

import analyze as z


def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False),encoding="utf-8")


def quarters(m,enabled,fixed,folder):
    cfg=z.read(z.BASE/"g5/run_manifest.json")["configuration"]
    credit=80_000_000 if fixed else 30_000_000
    with np.load(z.BASE/"c/data/real_data.npz") as data:cap,tau=data["M"].astype(float),data["tau"]
    with np.load(z.BASE/"g5/selected_capsules/q01.npz") as data:meta=data["arc_meta"].copy()
    flow=np.zeros(len(meta));flow[(meta[:,2]==0)&np.isin(meta[:,1],(2,4,5))]=1
    potential=np.zeros_like(cap); prices=np.full_like(cap,6.)
    arc=meta[meta[:,1]==0];pos=tuple(arc[:,i] for i in (2,3,4))
    own=rival=principal=0.;rows=[];entries=[];arrays=[]
    folder.mkdir(parents=True,exist_ok=True)
    for i in range(12):
        ratio=np.divide(potential,cap,out=np.zeros_like(cap),where=cap>0)
        potential=np.minimum(cap,potential+np.maximum(0,(cfg["BASS_P"]+cfg["BASS_Q"]*ratio)*(cap-potential)))
        active=potential[pos]>.5
        idx=tuple(p[active] for p in pos);v=potential[idx];k=max(1,int(np.floor(sum(v))))
        duration=tau[idx[0],idx[1]];util=cfg["BETA_1"]*prices[idx]*duration+cfg["BETA_2"]*own+cfg["BETA_3"]*duration
        other=cfg["BETA_1"]*10*duration+cfg["BETA_2"]*rival+cfg["BETA_3"]*duration
        prob=np.clip(1/(1+np.exp(-np.clip(cfg["DELTA"]*(util-other),-60,60))),.01,.99)
        od=np.zeros_like(cap);od[idx]=np.floor(v*prob)
        dem=float(od.sum());od_rival=float(np.floor(v*(1-prob)).sum());rent=27000 if i==0 else 21600
        r=dict(stage_idx=i,stage=i+1 if fixed else i,objective=-rent,current_profit=-rent,fleet_size=1,fleet=1,
               total_demand=dem,total_served=0.,total_unmet=dem,avg_price=0.,kappa=k,comp_demand_total=od_rival,
               cash_before=0,cash_after=0,outstanding_principal_before=principal,remaining_credit_before=credit-principal,
               cash_after_lease=0,lease_draw=rent,operating_draw=0,credit_draw=rent,interest_paid=0,total_lease_cost=rent,
               r_new=int(i==0),r_cont=int(i>0),profit_before_interest=-rent,operating_profit_before_lease=0,
               outstanding_principal_after=principal+rent,remaining_credit_after=credit-principal-rent,wom_pre=own,
               wom_o_pre=rival,wom_marginal_value=0,delta_fleet=int(i==0),mip_gap=0.,status="OPTIMAL")
        own=(1-cfg["WOM_DECAY_RATE"])*own-cfg["LAMBDA_2"]*dem/k if enabled else 0.
        rival=(1-cfg["WOM_DECAY_RATE"])*rival+cfg["LAMBDA_O"]*(od_rival+dem)/k if enabled else 0.
        r.update(wom_post=own,wom_o_post=rival);principal+=rent;f=folder/f"q{i+1:02d}.npz"
        np.savez_compressed(f,prices=prices,flows=flow,arc_meta=meta,arc_ids=meta[:,0],od=od,
                            potential_demand=potential,stage_idx=i,wom_feedback_enabled=enabled)
        if fixed:
            r.update(capsule_file=f.name,capsule_sha256=z.sha(f),provenance=m["expected"])
            put(folder/f"q{i+1:02d}.json",r)
        else:
            entries.append(dict(stage=i,capsule_file="selected_capsules/"+f.name,sha256=z.sha(f)))
        rows.append(r);arrays.append((prices,od,dict(zip(map(int,meta[:,0]),map(float,flow)))))
    return rows,entries,arrays


def fix(batch,sid):
    folder=batch/sid;m=z.read(z.BATCH/sid/"run_manifest.json");put(folder/"run_manifest.json",m)
    chosen=folder/"candidates/F0001";rows,_,_=quarters(m,sid=="FIX_ON",True,chosen);p=sum(r["current_profit"] for r in rows)
    summary=dict(stage_metrics=rows,provenance=m["expected"],fixed_fleet=1,three_year_profit=p,status_tag="completed_feasible",feasible=True,
                 wom_feedback_enabled=sid=="FIX_ON",funding=dict(final_cash=0,total_draw=-p,final_remaining_credit=80_000_000+p))
    put(chosen/"fixed_fleet_summary.json",summary)
    unresolved=[2] if sid=="FIX_OFF" else []
    status="completed_with_unresolved" if unresolved else "completed"
    candidates=[dict(fixed_fleet=1,phase="coarse",feasible=True,n_stages=12,three_year_profit=p,status_tag="completed_feasible"),
                dict(fixed_fleet=2,phase="fine",feasible=False,n_stages=1,three_year_profit=None,
                     status_tag="unresolved" if unresolved else "budget_precheck_infeasible")]
    search=dict(status=status,scenario=sid,best_fleet=1,best_profit=p,global_optimum_claimed=False,evaluated_candidates=candidates,
                search_scope=dict(initial_upper_bound=2962,evaluated_fleets=[1,2],unsearched_fleets=list(range(3,2963)),
                                  exhaustive_integer_coverage=False,coarse_step=50,middle_step=10,top_count=5,fine_radius=10,
                                  near_fraction=.02,unresolved_fleets=unresolved))
    put(folder/"search_result.json",search);(folder/"search_scan.csv").write_text("fixture only",encoding="utf-8")
    receipt=dict(scenario_id=sid,status=status,candidate_count=2,unresolved_fleets=unresolved,actual_total_profit_yuan=p,
                 best_fleet=1,selected_directory="candidates/F0001",selected_summary_sha256=z.sha(chosen/"fixed_fleet_summary.json"),
                 search_result_sha256=z.sha(folder/"search_result.json"),search_scan_sha256=z.sha(folder/"search_scan.csv"),
                 run_manifest_sha256=z.sha(folder/"run_manifest.json"))
    put(folder/"completion.json",receipt)


def off_adp(batch):
    folder=batch/"ADP_OFF";m=z.read(z.BATCH/"ADP_OFF/run_manifest.json");put(folder/"run_manifest.json",m)
    cap=folder/"selected_capsules";rows,entries,arr=quarters(m,False,False,cap);p=sum(r["objective"] for r in rows)
    ident={k:m[k] for k in z.a.KEYS}
    sel=dict(selected_iteration=1,selected_phase="train",selected_total_profit=p)
    put(folder/"adp_policy_selection.json",sel)
    put(folder/"run_stage_records.json",dict(selection=sel,final_selected=rows,forwards=[
        dict(iteration=1,phase_label="train",total_profit=p,stage_records=rows)]))
    put(folder/"run_state.json",dict(status="completed",has_complete_selected_policy=True,successful_train_forward_count=1,
                                    training_stop_diagnostic={"reason":"fixture"},final_policy_selection=sel))
    put(cap/"index.json",dict(stages=entries,experiment_identity=ident,**sel))
    mod=types.ModuleType("adp_trainer");mod.StageRecord=type("StageRecord",(),{"__module__":"adp_trainer"})
    with patch.dict(sys.modules,{"adp_trainer":mod}):
        o=[]
        for r,(prices,od,flows) in zip(rows,arr):
            item=mod.StageRecord();item.__dict__.update(**r,prices=prices,od=od,flows=flows);o.append(item)
        (folder/"adp_best_policy.pkl").write_bytes(pickle.dumps(dict(total_profit=p,experiment_identity=ident,
            iteration=1,phase_label="train",stage_records=o),protocol=5))
    mh=z.sha(folder/"run_manifest.json")
    put(folder/"snapshot.json",dict(sha256={"run_manifest.json":mh}))
    put(folder/"worker_exit.json",dict(status="completed",returncode=0,successful_train_forward_count=1,
            actual_total_profit_yuan=p,selected_iteration=1,selected_phase="train",run_manifest_sha256=mh,
            checkpoint_sha256=z.sha(folder/"adp_best_policy.pkl"),capsule_index_sha256=z.sha(cap/"index.json")))


class OfflineAnalysis(unittest.TestCase):
    def test_fixture_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp)/"batch";ref=z.BASE/"analysis_base_ablation/BASE/reference.json"
            plan=dict(base_batch=z.BASE.relative_to(z.ROOT).as_posix(),base_reference=z.read(ref),
                      base_reference_sha256=z.sha(ref),order=list(z.IDS[1:]),entry_sha256={},child_manifest_sha256={})
            put(b/"batch_manifest.json",plan)
            with self.assertRaisesRegex(ValueError,"Only complete"):z.analyze(b)
            self.assertFalse((b/"analysis_result").exists())
            off_adp(b);fix(b,"FIX_ON");fix(b,"FIX_OFF")
            dest=z.analyze(b);audit=z.read(dest/"verification.json");scope=z.read(dest/"fixed_search_scope.json")
            published=("scenario_totals.csv","quarterly.csv","comparisons.csv","fixed_candidates.csv",
                       "fixed_search_scope.json","summary_zh.md")
            self.assertEqual(audit["output_sha256"],{name:z.sha(dest/name) for name in published})
            with (dest/"summary_zh.md").open("a",encoding="utf-8") as edited:edited.write("fixture modification")
            self.assertNotEqual(audit["output_sha256"]["summary_zh.md"],z.sha(dest/"summary_zh.md"))
            self.assertEqual(audit["counts"]["quarters"],48)
            self.assertEqual(len((dest/"quarterly.csv").read_text(encoding="utf-8-sig").splitlines()),49)
            self.assertEqual(scope["FIX_ON"]["budget_precheck_count"],1);self.assertEqual(scope["FIX_OFF"]["unresolved_fleets"],[2])
            self.assertTrue(audit["search_has_unresolved"]);self.assertFalse(scope["FIX_OFF"]["global_optimum_claimed"])
            with self.assertRaisesRegex(ValueError,"preserved"):z.analyze(b)
            winner=b/"FIX_ON/candidates/F0001/q01.npz";winner.write_bytes(winner.read_bytes()+b"corrupt")
            with self.assertRaisesRegex(ValueError,"SHA-256"):z.fixed_arm(b/"FIX_ON","FIX_ON")


if __name__=="__main__":
    unittest.main()
