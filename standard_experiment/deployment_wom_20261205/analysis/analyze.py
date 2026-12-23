"""Offline four-cell analysis. No optimizer or research model is imported.

python analyze.py --base-only
python analyze.py --status
python analyze.py                 # only after all three new workers finish
"""
import argparse
import ast
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT/"standard_experiment/five_experiment_plan_20261204"))
import analyze_base_ablation as a

BASE = ROOT/"ParaTestResult/vfs261204_w85_q1_gap_stop0p5"
BATCH = ROOT/"ParaTestResult/dp261205"
IDS = ("ADP_ON","ADP_OFF","FIX_ON","FIX_OFF")
OUTPUT_FILES = ("scenario_totals.csv","quarterly.csv","comparisons.csv","fixed_candidates.csv",
                "fixed_search_scope.json","summary_zh.md")
BASE_HASH = "cffe7c3708df6c1ec6b233e37f106044edfefb24f0d7d339cf3e439e7777710b"
need, same, read, sha = a.require, a.same, a.read, a.digest


def base_ref():
    """Re-read the original 12-quarter policy rather than ingesting a sensitivity BASE."""
    need(a.status(BASE)["g5"]["ready"],"Referenced G5 is not complete")
    s = a.scene(BASE,"g5",a.frozen(BASE)); q,ref = a.trajectory(s,"BASE")
    need(ref["phase"]=="train" and ref["iteration"]==6 and ref["sha256"]==BASE_HASH,"Wrong baseline checkpoint")
    same(sum(r["actual_profit_yuan"] for r in q),87029214.075,"baseline actual-profit sum",.001)
    return s,ref,q


def progress(batch):
    result={}
    for sid in IDS[1:]:
        p=batch/sid
        end=p/("worker_exit.json" if sid=="ADP_OFF" else "completion.json")
        statefile=p/("run_state.json" if sid=="ADP_OFF" else "search_state.json")
        state=read(statefile) if statefile.is_file() else {}
        marker=read(end) if end.is_file() else {}
        result[sid]=dict(state=state.get("status","not_started"),phase=state.get("phase"),
                         marker=marker.get("status"),ready=marker.get("status") in ("completed","completed_with_unresolved")
                         and (sid!="ADP_OFF" or marker.get("returncode")==0))
    return result


def manifest_checks(batch):
    bp=batch/"batch_manifest.json";plan=read(bp)
    need(plan["order"]==list(IDS[1:]),"Wrong experimental scope")
    for group in ("entry_sha256","child_manifest_sha256"):
        for path,h in plan[group].items():
            need(sha(batch/path)==h,"Batch fingerprint mismatch: "+path)
    ref=BASE/"analysis_base_ablation/BASE/reference.json"
    need((ROOT/plan["base_batch"]).resolve()==BASE and plan["base_reference"]==read(ref)
         and sha(ref)==plan["base_reference_sha256"],"BASE reference fingerprint differs")
    return {"batch_manifest_sha256":sha(bp),"base_reference_sha256":sha(ref)}


def verified_file(path,expected):
    digest=sha(path)
    need(digest==expected,f"SHA-256 mismatch: {path}")
    return digest


def check_qs(sid,rows,m):
    enabled=sid.endswith("_ON"); fixed=sid.startswith("FIX")
    credit=80_000_000 if fixed else 30_000_000
    cfg=m.get("configuration") or m["expected"]["configuration"]
    a.matches(cfg,dict(N_REGIONS=10,T_PERIODS=64,N_STAGES=12,DAYS_PER_STAGE=90,P_O=10,
                       WOM_FEEDBACK_ENABLED=enabled,LAMBDA_1=3,LAMBDA_2=17),"common configuration")
    need(len(rows)==12,"Incomplete quarterly trace")
    cash=principal=profit_sum=own=rival=0.;left=credit
    qs=[]
    for q,(raw,gap) in enumerate(rows,1):
        r=dict(raw); idx=r["stage_idx"] if fixed else r["stage"]
        need(idx==q-1,f"Quarter order mismatch {sid}")
        profit=r["current_profit"] if fixed else r["objective"]
        n=r["fleet"] if fixed else r["fleet_size"]
        if fixed:
            need(n==rows[0][0]["fleet"] and r["r_new"]==(n if q==1 else 0)
                 and r["r_cont"]==(0 if q==1 else n),"Fixed-fleet lease policy differs")
        if not fixed and (not enabled or q==12):
            same(r["wom_marginal_value"],0,"disabled/terminal explicit WOM")
        lease=r["total_lease_cost"]; op=r["operating_profit_before_lease"]
        rentdraw=max(0.,lease-cash);opdraw=max(0.,-(cash+profit+rentdraw));draw=rentdraw+opdraw
        served,unmet,demand=r["total_served"],r["total_unmet"],r["total_demand"]
        check=dict(cash_before=cash,remaining_credit_before=left,outstanding_principal_before=principal,
                   credit_draw=draw,lease_draw=rentdraw,operating_draw=opdraw,interest_paid=0.,
                   total_demand=served+unmet,profit_before_interest=profit,
                   total_lease_cost=cfg["DAYS_PER_STAGE"]*cfg["C_LEASE_BASE"]*
                                  (r["r_new"]+cfg["LEASE_RENEWAL_RATE"]*r["r_cont"]),
                   wom_pre=own,wom_o_pre=rival)
        same(profit,op-lease,"profit after lease",.01)
        if enabled:
            k=r["kappa"]
            own=(1-cfg["WOM_DECAY_RATE"])*own+(cfg["LAMBDA_1"]*served-cfg["LAMBDA_2"]*unmet)/k
            rival=(1-cfg["WOM_DECAY_RATE"])*rival+cfg["LAMBDA_O"]*(r["comp_demand_total"]+unmet)/k
        profit_sum+=profit;cash+=profit+draw;principal+=draw; left-=draw
        check.update(wom_post=own,wom_o_post=rival,cash_after=cash,remaining_credit_after=left,outstanding_principal_after=principal)
        for key,value in check.items():same(r[key],value,f"{sid} Q{q} {key}",1e-5 if key.startswith("wom") else .01)
        same(cash-principal,profit_sum,"quarterly funds closure",.01)
        need(min(cash,principal,left)>=-.01 and min(served,unmet,demand)>=-1e-5,"Negative funding or demand")
        qs.append(dict(scenario_id=sid,quarter=q,wom_feedback_enabled=enabled,credit_limit_yuan=credit,
                       fleet=n,new_leases=r["r_new"],renewals=r["r_cont"],actual_profit_yuan=profit,
                       cumulative_actual_profit_yuan=profit_sum,lease_cost_yuan=lease,draw_yuan=draw,
                       closing_cash_yuan=r["cash_after"],remaining_credit_yuan=r["remaining_credit_after"],
                       outstanding_principal_yuan=r["outstanding_principal_after"],representative_day_demand=demand,
                       representative_day_served=served,representative_day_unmet=unmet,service_rate=served/demand if demand else None,
                       served_weighted_price_yuan_per_15min=r["avg_price"],own_wom_before=r["wom_pre"],own_wom_after=r["wom_post"],
                       rival_wom_before=r["wom_o_pre"],rival_wom_after=r["wom_o_post"],status=r["status"],
                       reported_stage_proxy_gap=r["mip_gap"],regional_max_gap_vehicles=gap))
    return qs


def norm_fixed(r):
    return dict(r,stage=r["stage_idx"],fleet_size=r["fleet"],objective=r["current_profit"])


def check_capsules(manifest,entries,raws,folder,fixed,saved=None):
    """Rebuild market choice and operating profit on the saved physical trajectory."""
    cfg=manifest.get("configuration") or manifest["expected"]["configuration"]
    data=Path(manifest["data_file"]); verified_file(data,a.DATA)
    with np.load(data,allow_pickle=False) as z: capacity,tau=z["M"].astype(float),z["tau"]
    need(capacity.sum()==280001 and capacity.shape==(10,10,64),"Wrong Chengdu demand")
    potential=np.zeros_like(capacity); result=[]
    for i,(item,r) in enumerate(zip(entries,raws,strict=True)):
        cap=folder/item["capsule_file"]
        verified_file(cap,item["capsule_sha256"] if fixed else item["sha256"])
        with np.load(cap,allow_pickle=False) as z:
            flow,prices,od,ids,meta=(z[key] for key in ("flows","prices","od","arc_ids","arc_meta"))
            need(np.array_equal(meta[:,0],ids),"Wrong arc keys")
            if not fixed:need(z["stage_idx"].item()==i and not z["wom_feedback_enabled"].item(),"Wrong ADP_OFF capsule")
            if saved is not None:
                s=saved[i];a.records_match(r,vars(s))
                need(np.array_equal(s.prices,prices) and np.array_equal(s.od,od)
                     and np.array_equal([s.flows[int(k)] for k in ids],flow),"Selected ADP checkpoint does not match capsule")
            ratio=np.divide(potential,capacity,out=np.zeros_like(potential),where=capacity>0)
            potential=np.minimum(capacity,potential+np.maximum(0,(cfg["BASS_P"]+cfg["BASS_Q"]*ratio)*(capacity-potential)))
            need(np.array_equal(z["potential_demand"],potential),"Saved Bass demand differs")
            n=norm_fixed(r) if fixed else r
            a.check_market(n,meta,prices,od,potential,tau,cfg)
            result.append((r,a.check_arrays(n,meta,flow,prices,od,cfg)))
    return result


def adp_off(folder,base_m):
    m=read(folder/"run_manifest.json");end=read(folder/"worker_exit.json");raw=read(folder/"run_stage_records.json")
    state=read(folder/"run_state.json");sel=read(folder/"adp_policy_selection.json")
    need(end["status"]=="completed" and not end["returncode"] and state["status"]=="completed" and
         state["has_complete_selected_policy"] and raw["selection"]==state["final_policy_selection"]==sel,"Incomplete ADP_OFF")
    cfg={**base_m["configuration"],"WOM_FEEDBACK_ENABLED":False,"VFA_VARIANT":"single_no_linear",
         "MODEL_VARIANT":"wom_feedback_off_v1","VFA_LINEAR":False}
    need(m["configuration"]==cfg and m["profit_reporting_version"]==a.REPORT and m["data_sha256"]==a.DATA and
         m["financing"]==base_m["financing"],"ADP arms differ beyond WOM-specific configuration")
    for name,h in read(folder/"snapshot.json")["sha256"].items():verified_file(folder/name,h)
    for name,h in m["source_sha256"].items():verified_file(Path(m["source_dir"])/name,h)
    a.matches(m["scenario"],dict(id="ADP_OFF",credit_limit=30_000_000,p_o=10,wom_feedback_enabled=False),"ADP_OFF")
    pk=folder/"adp_best_policy.pkl";index=folder/"selected_capsules/index.json"
    for f,k in ((folder/"run_manifest.json","run_manifest_sha256"),(pk,"checkpoint_sha256"),(index,"capsule_index_sha256")):
        verified_file(f,end[k])
    obj=a.read_policy(pk);ix=read(index);idn={k:m[k] for k in a.KEYS}
    need(obj["experiment_identity"]==ix["experiment_identity"]==idn,"ADP_OFF identity mismatch")
    for k,field in (("iteration","selected_iteration"),("phase_label","selected_phase")):
        need(obj[k]==sel[field]==end[field]==ix[field],"Selected ADP_OFF policy label mismatch")
    rawrows=raw["final_selected"];a.ordered(rawrows);a.ordered(ix["stages"]);total=sum(r["objective"] for r in rawrows)
    for x in (end["actual_total_profit_yuan"],obj["total_profit"],sel["selected_total_profit"],ix["selected_total_profit"]):same(total,x,"selected ADP_OFF profit",.01)
    q=check_qs("ADP_OFF",check_capsules(m,ix["stages"],rawrows,folder,False,obj["stage_records"]),m)
    trace=a.training(dict(raw=raw,state=state,sel=sel),"ADP_OFF")
    need(len(trace)==end["successful_train_forward_count"],"ADP_OFF iteration mismatch")
    return q,dict(run_manifest_sha256=sha(folder/"run_manifest.json"),checkpoint_sha256=sha(pk),capsule_index_sha256=sha(index),
                  run_stage_records_sha256=sha(folder/"run_stage_records.json"),snapshot_sha256=sha(folder/"snapshot.json"),
                  stage_records="ADP_OFF/run_stage_records.json#final_selected",policy_source=sel["selected_phase"],
                  selected_iteration=sel["selected_iteration"],complete_train_iterations=len(trace)),m


def audit_search(result,receipt,sid):
    """Distinguish attempted sizes, complete policies, budget prechecks and unresolved candidates."""
    status=result["status"];sc=result["search_scope"];car=result["evaluated_candidates"];upper=int(sc["initial_upper_bound"])
    need(receipt["status"] in ("completed","completed_with_unresolved") and status in
         ("completed","completed_with_unresolved") and result["scenario"]==sid,"Unfinished/mislabeled fixed search")
    nums=[r["fixed_fleet"] for r in car];seen=set(nums);domain=set(range(1,upper+1))
    need(len(nums)==len(seen)==receipt["candidate_count"] and seen==set(sc["evaluated_fleets"]) and seen<=domain,
         "Candidate count/domain differs")
    need(set(sc["unsearched_fleets"])==domain-seen and sc["exhaustive_integer_coverage"]==(seen==domain),"Wrong unsearched fleet range")
    need(sc["coarse_step"]==50 and sc["middle_step"]==10 and sc["top_count"]==5 and sc["fine_radius"]==10
         and sc["near_fraction"]==.02 and upper==2962,"Wrong fixed search protocol")
    ok=[r for r in car if r["status_tag"]=="completed_feasible"]
    need(ok and all(r["feasible"] is True and r["n_stages"]==12 and math.isfinite(r["three_year_profit"]) for r in ok),
         "Fixed search has no complete feasible path or contains invalid completed rows")
    for r in car:
        need(r["status_tag"] in ("completed_feasible","budget_precheck_infeasible","unresolved","error"),"Unknown candidate state")
        if r not in ok:need(not r["feasible"] and r["three_year_profit"] is None,"Incomplete trajectory reported as a feasible total")
    unresolved=sorted(r["fixed_fleet"] for r in car if r["status_tag"] in ("unresolved","error"))
    need(unresolved==sorted(sc["unresolved_fleets"])==sorted(receipt["unresolved_fleets"]),"Unresolved fleets differ")
    need(receipt["status"]==("completed_with_unresolved" if unresolved else "completed"),"Fixed completion marker ignores unresolved points")
    best=next(r for r in ok if r["fixed_fleet"]==result["best_fleet"])
    for x in (max(r["three_year_profit"] for r in ok),result["best_profit"],receipt["actual_total_profit_yuan"]):
        same(best["three_year_profit"],x,"Fixed search best",.001)
    need(receipt["best_fleet"]==best["fixed_fleet"] and not result["global_optimum_claimed"],"Fixed selection does not match search")
    brief=dict(search_status=receipt["status"],domain_lower=1,domain_upper=upper,evaluated_count=len(car),
               feasible_count=len(ok),budget_precheck_count=sum(r["status_tag"]=="budget_precheck_infeasible" for r in car),
               unresolved_count=len(unresolved),unresolved_fleets=unresolved,untested_count=len(domain-seen),best_fleet=best["fixed_fleet"],
               candidate_counts_by_phase=dict(Counter(r["phase"] for r in car)),full_integer_coverage=seen==domain,
               best_profit_yuan=best["three_year_profit"],global_optimum_claimed=False,search_scope=sc)
    rows=[dict(scenario_id=sid,fixed_fleet=r["fixed_fleet"],phase=r["phase"],status_tag=r["status_tag"],feasible=r["feasible"],
               complete_quarters=r["n_stages"],actual_total_profit_yuan=r["three_year_profit"],selected=r is best,
               candidate_directory=f"{sid}/candidates/F{r['fixed_fleet']:04d}",error=r.get("error")) for r in sorted(car,key=lambda r:r["fixed_fleet"])]
    return brief,rows


def fixed_arm(folder,sid):
    m=read(folder/"run_manifest.json");ex=m["expected"];cfg=ex["configuration"];end=read(folder/"completion.json")
    for name,k in (("run_manifest.json","run_manifest_sha256"),("search_result.json","search_result_sha256"),("search_scan.csv","search_scan_sha256")):
        verified_file(folder/name,end[k])
    report=read(folder/"search_result.json");scope,scan=audit_search(report,end,sid)
    enabled=sid.endswith("_ON")
    a.matches(m["scenario"],dict(name=sid,credit_limit=80_000_000,p_o=10,wom_feedback_enabled=enabled),sid)
    a.matches(ex,dict(data_sha256=a.DATA,credit_limit=80_000_000,p_o=10,wom_feedback_enabled=enabled,
                      n_stages=12,profit_reporting_version=a.REPORT),sid)
    a.matches(ex["financing_profile"],dict(funding_timing_version=a.FUND,loan_annual_interest_rate=0,loan_period_interest_rate=0),sid)
    engine=Path(m["code_directory"])
    for name,h in ex["source_sha256"].items():verified_file(engine/name,h)
    a.matches(ex,dict(daily_fleet_balance_version="regional_start_end_equal_v1",scenario_id=sid),sid)
    # The fixed manifest records the variable controls. Other required coefficients are
    # literal constants from its separately hash-verified frozen config, never current imports.
    full_cfg=dict(cfg)
    missing={"P_MIN","P_MAX","K_PRICE_LEVELS","C_A","ENERGY_PER_PERIOD","ELECTRICITY_COST"}-cfg.keys()
    for line in ast.parse((engine/"config.py").read_text(encoding="utf-8-sig")).body:
        if isinstance(line,ast.Assign):
            for key in line.targets:
                if isinstance(key,ast.Name) and key.id in missing:full_cfg[key.id]=ast.literal_eval(line.value)
    need(missing<=full_cfg.keys(),"Missing frozen fixed-fleet constants")
    n=scope["best_fleet"];directory=folder/"candidates"/f"F{n:04d}"
    need((folder/end["selected_directory"]).resolve()==directory.resolve(),"Fixed receipt selects wrong directory")
    summary=read(directory/"fixed_fleet_summary.json")
    verified_file(directory/"fixed_fleet_summary.json",end["selected_summary_sha256"])
    need(summary["provenance"]==ex and summary["fixed_fleet"]==n and summary["status_tag"]=="completed_feasible" and
         summary["feasible"] and summary["wom_feedback_enabled"] is enabled,"Fixed identity/selection mismatch")
    same(summary["three_year_profit"],scope["best_profit_yuan"],"Fixed winner recorded total",.01)
    rows=summary["stage_metrics"];need(len(rows)==12,"Incomplete winner")
    for i,r in enumerate(rows,1):
        piece=read(directory/f"q{i:02d}.json")
        need(piece==r and r["provenance"]==ex and r["capsule_file"]==f"q{i:02d}.npz","Quarterly source mismatch")
    q=check_qs(sid,check_capsules(dict(configuration=full_cfg,data_file=ex["data_file"]),rows,rows,directory,True),m)
    same(sum(r["actual_profit_yuan"] for r in q),scope["best_profit_yuan"],"Fixed selected quarterly sum",.01)
    fund=summary["funding"]
    for key,target in (("total_draw","outstanding_principal_yuan"),("final_cash","closing_cash_yuan"),("final_remaining_credit","remaining_credit_yuan")):
        same(fund[key],q[-1][target],"Fixed funding total",.01)
    return q,dict(run_manifest_sha256=sha(folder/"run_manifest.json"),completion_sha256=sha(folder/"completion.json"),
                  search_result_sha256=sha(folder/"search_result.json"),selected_summary_sha256=sha(directory/"fixed_fleet_summary.json"),
                  stage_records=f"{sid}/candidates/F{n:04d}/fixed_fleet_summary.json#stage_metrics",policy_source="best_evaluated_fleet",
                  selected_iteration=None,complete_train_iterations=None),scope,scan,ex


def agg(rows,ref):
    last=rows[-1];n=last["scenario_id"]
    dem=sum(q["representative_day_demand"] for q in rows);served=sum(q["representative_day_served"] for q in rows)
    return dict(scenario_id=n,method="dynamic_adp" if n.startswith("ADP") else "fixed_myopic",
                wom_feedback_enabled=n.endswith("_ON"),credit_limit_yuan=last["credit_limit_yuan"],competitor_price=10,
                actual_total_profit_yuan=last["cumulative_actual_profit_yuan"],actual_total_profit_wan=last["cumulative_actual_profit_yuan"]/10000,
                first_fleet=rows[0]["fleet"],last_fleet=last["fleet"],representative_days_demand=dem,representative_days_served=served,
                service_rate=served/dem if dem else None,served_weighted_price_yuan_per_15min=
                sum(q["representative_day_served"]*q["served_weighted_price_yuan_per_15min"] for q in rows)/served if served else None,
                cumulative_draw_yuan=sum(q["draw_yuan"] for q in rows),final_cash_yuan=last["closing_cash_yuan"],
                final_credit_left_yuan=last["remaining_credit_yuan"],total_lease_yuan=sum(q["lease_cost_yuan"] for q in rows),
                final_own_wom=last["own_wom_after"],final_rival_wom=last["rival_wom_after"],
                regional_max_gap_vehicles=max(q["regional_max_gap_vehicles"] for q in rows),
                selected_source=ref["policy_source"],selected_iteration=ref["selected_iteration"],
                complete_train_iterations=ref["complete_train_iterations"],raw_stage_source=ref["stage_records"])


def compare(totals):
    pairs=[("ADP_OFF","ADP_ON",True),("FIX_OFF","FIX_ON",True),("FIX_ON","ADP_ON",False),("FIX_OFF","ADP_OFF",False)]
    d={r["scenario_id"]:r for r in totals};result=[]
    for x,y,within in pairs:
        p,q=d[x],d[y];gain=q["actual_total_profit_yuan"]-p["actual_total_profit_yuan"]
        result.append(dict(from_scenario=x,to_scenario=y,comparison="within_method_feedback" if within else "cross_method_descriptive",
                           same_credit=p["credit_limit_yuan"]==q["credit_limit_yuan"],from_credit_yuan=p["credit_limit_yuan"],
                           to_credit_yuan=q["credit_limit_yuan"],profit_difference_yuan=gain,profit_difference_wan=gain/10000,
                           profit_change_fraction=gain/abs(p["actual_total_profit_yuan"]) if p["actual_total_profit_yuan"] else None,
                           service_rate_difference_pp=100*(q["service_rate"]-p["service_rate"])))
    return result


def analyze(batch):
    audit=manifest_checks(batch);pr=progress(batch)
    need(all(s["ready"] for s in pr.values()),f"Only complete workers may enter the four-cell report: {pr}")
    dest=batch/"analysis_result";need(not dest.exists(),f"Output exists; preserved: {dest}")
    s,br,refq=base_ref();baseq=s["raw"]["final_selected"]
    raw={};refs={};scopes={};scans=[]
    raw["ADP_ON"]=check_qs("ADP_ON",[(r,float(q["regional_max_gap_vehicles"])) for r,q in zip(baseq,refq,strict=True)],s["manifest"])
    refs["ADP_ON"]=dict(run_manifest_sha256=sha(BASE/"g5/run_manifest.json"),checkpoint_sha256=br["sha256"],
                        capsule_index_sha256=br["capsule_index_sha256"],stage_records="../"+BASE.name+"/g5/run_stage_records.json#final_selected",
                        run_stage_records_sha256=sha(BASE/"g5/run_stage_records.json"),policy_source=br["phase"],selected_iteration=6,
                        complete_train_iterations=s["state"]["successful_train_forward_count"])
    raw["ADP_OFF"],refs["ADP_OFF"],_=adp_off(batch/"ADP_OFF",s["manifest"])
    exs={}
    for sid in IDS[2:]:
        raw[sid],refs[sid],scopes[sid],scan,exs[sid]=fixed_arm(batch/sid,sid);scans.extend(scan)
    ignore={"WOM_FEEDBACK_ENABLED","MODEL_VARIANT"}
    common=lambda cfg:{k:v for k,v in cfg.items() if k not in ignore}
    need(common(exs["FIX_ON"]["configuration"])==common(exs["FIX_OFF"]["configuration"]) and
         exs["FIX_ON"]["source_sha256"]==exs["FIX_OFF"]["source_sha256"],"Fixed arms differ beyond WOM")
    physical=("N_REGIONS","T_PERIODS","N_STAGES","P_O","C_LEASE_BASE","LEASE_RENEWAL_RATE","DAYS_PER_STAGE",
              "LAMBDA_1","LAMBDA_2","LAMBDA_O","WOM_DECAY_RATE","BASS_P","BASS_Q","BETA_1","BETA_2","BETA_3",
              "DELTA","LOAN_ANNUAL_INTEREST_RATE","LOAN_PERIOD_INTEREST_RATE","FUNDING_TIMING_VERSION","PROFIT_REPORTING_VERSION")
    for ex in exs.values():a.matches(ex["configuration"],{k:s["manifest"]["configuration"][k] for k in physical},"shared market and operations")
    totals=[agg(raw[k],refs[k]) for k in IDS];comps=compare(totals)
    audit.update(status="complete_four_cell_report",sources=refs,demand_sha256=a.DATA,demand_total=280001,
                 funding=a.FUND,reporting=a.REPORT,search_has_unresolved=any(sc["unresolved_count"] for sc in scopes.values()),
                 solver_settings={k:{key:cfg[key] for key in keys} for k,cfg,keys in
                                (("ADP",s["manifest"]["configuration"],("MIP_GAP","GUROBI_TIME_LIMIT","ROLLOUT_MIP_GAP","ROLLOUT_TIME_LIMIT")),
                                 ("fixed",exs["FIX_ON"]["configuration"],("MIP_GAP","GUROBI_TIME_LIMIT")))},
                 counts=dict(scenarios=4,quarters=48,unique_fixed_candidates_by_arm={k:v["evaluated_count"] for k,v in scopes.items()}),
                 interpretation="每种方法内部用相同额度比较市场口碑反馈的开关；跨方法比较同时改变额度、部署和定价前瞻。")
    with tempfile.TemporaryDirectory(dir=batch,prefix=".comparison_") as tmp:
        work=Path(tmp)/"analysis_result";work.mkdir()
        for name,records in (("scenario_totals",totals),("quarterly",[r for sid in IDS for r in raw[sid]]),
                             ("comparisons",comps),("fixed_candidates",scans)):
            a.csv_out(work/(name+".csv"),records)
        a.json_out(work/"fixed_search_scope.json",scopes)
        labels=dict(ADP_ON="动态部署，有口碑",ADP_OFF="动态部署，无口碑",FIX_ON="固定车队，有口碑",FIX_OFF="固定车队，无口碑")
        lines=["# 部署和口碑反馈的四组结果","","| 策略 | 额度（万元） | 12 季净利润（万元） | 服务率 | 首季／末季车队 |",
               "|---|---:|---:|---:|---:|"]
        for r in totals:
            lines.append(f"| {labels[r['scenario_id']]} | {r['credit_limit_yuan']/10000:,.0f} | {r['actual_total_profit_wan']:,.2f} | {r['service_rate']:.2%} | {r['first_fleet']}／{r['last_fleet']} |")
        lines.extend(["","动态策略有口碑组复用已核验的本机 G5 第 6 轮。其余三组独立运行。"])
        for r in comps[:2]:
            lines.append(f"\n在同等额度下，{labels[r['to_scenario']]}相对关闭口碑的 12 季利润差为 {r['profit_difference_wan']:+,.2f} 万元。")
        for k,v in scopes.items():
            lines.append(f"\n{labels[k]}在 1 至 {v['domain_upper']} 辆范围内评估 {v['evaluated_count']} 个不同规模，"
                         f"{v['feasible_count']} 个得到完整可行轨迹，{v['budget_precheck_count']} 个在既有部署轨迹下未通过租金预算检查，"
                         f"{v['unresolved_count']} 个未解决，{v['untested_count']} 个未测。已测完整轨迹中最高利润对应 {v['best_fleet']} 辆。")
        lines+=["","固定车队的价格只考虑当季利润。跨方法同时改变部署、定价前瞻和信用额度，其差额仅作综合策略对照。"
                "服务率按 12 个季度代表日总服务量除以总需求量。利润按 12 季实际净利润直接相加。"]
        (work/"summary_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
        audit["output_sha256"]={name:sha(work/name) for name in OUTPUT_FILES}
        a.json_out(work/"verification.json",audit)
        work.rename(dest)
    return dest


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--batch",type=Path,default=BATCH)
    g=parser.add_mutually_exclusive_group();g.add_argument("--base-only",action="store_true");g.add_argument("--status",action="store_true")
    args=parser.parse_args()
    try:
        if args.base_only:
            scene,ref,_=base_ref();print(json.dumps(dict(profit_yuan=scene["sel"]["selected_total_profit"],**ref),ensure_ascii=False))
        elif args.status:print(json.dumps(progress(args.batch),indent=2))
        else:print(analyze(args.batch.resolve()))
    except (OSError,ValueError,KeyError,StopIteration) as exc:
        parser.exit(2,f"No four-cell report published: {exc}\n")
