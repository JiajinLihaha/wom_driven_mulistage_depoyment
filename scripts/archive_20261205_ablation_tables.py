"""Read-only aggregation of the two local ADP runs and their saved greedy policy."""
import argparse
import csv
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "ParaTestResult/vfs261204_w85_q1_gap_stop0p5"
ARCHIVE = ROOT / "Latest_Result/experiments_2"
TEMPLATE = ROOT / "New_Result/experiment_2/tables"
IDS = ("GREEDY", "ADP_CURVE", "BASE")
LABELS = dict(zip(IDS, ("贪心", "单条车队曲线 ADP", "单条车队曲线与下一季需求口碑项 ADP")))
TITLES = [p.name for p in sorted(TEMPLATE.glob("*.csv"))]


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def csvrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(n, rows, headers=None):
    t = ARCHIVE / "tables"; t.mkdir(parents=True,exist_ok=True)
    out = t / TITLES[n-1]
    cols = list(headers) if headers is not None else list(rows[0])
    with out.open("w",encoding="utf-8-sig",newline="") as stream:
        w=csv.DictWriter(stream, fieldnames=cols)
        w.writeheader(); w.writerows(rows)


def same(x,y,eps=.001):
    if not math.isclose(float(x),float(y),abs_tol=eps,rel_tol=0):
        raise ValueError(f"{x} differs from {y}")


def compile_tables(include_prices):
    data={k:[] for k in range(1,11)}
    verify=read(BATCH/"analysis_base_ablation/verification.json")
    controls={r["strategy"]:r for r in csvrows(BATCH/"analysis_base_ablation/strategy_totals.csv")}
    for sid in IDS:
        greedy=sid=="GREEDY"; group="g2" if sid=="ADP_CURVE" else "g5"
        root=BATCH/group
        ref=verify["sources_relative_to_batch"][sid]
        meta=read(root/"run_manifest.json"); raw=read(root/"run_stage_records.json");state=read(root/"run_state.json")
        kind="greedy" if greedy else "adp"
        traj=next(f["stage_records"] for f in raw["forwards"] if f["phase_label"]=="greedy_init" and f["iteration"]==0) if greedy else raw["final_selected"]
        if [r["stage"] for r in traj]!=list(range(12)): raise ValueError(sid)
        train=[] if greedy else [f for f in raw["forwards"] if f["phase_label"]=="train"]
        qs=[]; peak=None; dd=0.; best=None; prev=None
        for f in train:
            p=f["total_profit"];same(p,sum(r["objective"] for r in f["stage_records"]))
            if peak is None or p>peak:peak,best=p,f["iteration"]
            dd=max(dd,peak-p)
            data[5].append(dict(kind=kind,wom_feedback_enabled=True,model_variant=meta["model_variant"],
                                credit_limit_yuan=30_000_000,p_o=10,iteration=f["iteration"],actual_total_profit_yuan=p,
                                selected_source=(ref["phase"],ref["iteration"])==("train",f["iteration"]),
                                source_scenario=group,scenario_id=sid,relative_change=None if prev is None else abs(p-prev)/max(abs(prev),1.),
                                first_quarter_fleet=f["stage_records"][0]["fleet_size"],drawdown_yuan=peak-p))
            prev=p
        for r in traj:
            n=r["stage"]+1
            q=dict(quarter=n,wom_feedback_enabled=True,credit_limit_yuan=30_000_000,p_o=10,kind=kind,
                   source_phase=ref["phase"],source_iteration=ref["iteration"],fleet=r["fleet_size"],actual_profit_yuan=r["objective"])
            pairs={"total_lease_cost_yuan":"total_lease_cost","budget_before_yuan":"budget","cash_before_yuan":"cash_before",
                   "cash_after_yuan":"cash_after","remaining_credit_before_yuan":"remaining_credit_before",
                   "remaining_credit_after_yuan":"remaining_credit_after","outstanding_principal_yuan":"outstanding_principal_after",
                   "lease_draw_yuan":"lease_draw","operating_draw_yuan":"operating_draw","credit_draw_yuan":"credit_draw",
                   "interest_paid_yuan":"interest_paid","total_demand_representative_day":"total_demand",
                   "total_served_representative_day":"total_served","total_unmet_representative_day":"total_unmet",
                   "service_weighted_avg_price_yuan_per_15min":"avg_price","solve_time_sec":"solve_time"}
            q.update({k:r[v] for k,v in pairs.items()})
            q.update({k:r[k] for k in ("r_cont","r_new","wom_pre","wom_post","wom_o_pre","wom_o_post","kappa","comp_demand_total",
                                       "proxy_objective","status","mip_gap","mip_gap_basis","obj_bound","absolute_gap","objective_offset")})
            q.update(lease_budget_slack_yuan=r["budget"]-r["total_lease_cost"],
                     service_rate=r["total_served"]/r["total_demand"] if r["total_demand"] else None,
                     source_scenario=group,scenario_id=sid,model_variant=meta["model_variant"],
                     next_quarter_wom_coefficient=r["wom_marginal_value"])
            qs.append(q)
            change=r["cash_after"]-r["cash_before"]; paid=r["objective"]+r["credit_draw"]
            same(change,paid)
            data[7].append(dict(scenario_id=sid,quarter=n,cash_change_yuan=change,profit_plus_draw_yuan=paid,
                                cash_identity_error_yuan=change-paid,upfront_rent_draw_yuan=r["lease_draw"],
                                recomputed_rent_draw_yuan=max(0,r["total_lease_cost"]-r["cash_before"]),
                                lease_budget_slack_yuan=q["lease_budget_slack_yuan"],outstanding_principal_yuan=q["outstanding_principal_yuan"],
                                remaining_credit_after_yuan=q["remaining_credit_after_yuan"]))
            data[8].append({k:q[k] for k in ("scenario_id","quarter","status","mip_gap","mip_gap_basis","proxy_objective","obj_bound","absolute_gap","objective_offset","solve_time_sec","source_phase","source_iteration")})
        data[2].extend(qs)
        net=sum(r["objective"] for r in traj);dem=sum(r["total_demand"] for r in traj);served=sum(r["total_served"] for r in traj)
        weighted_price=sum(r["total_served"]*r["avg_price"] for r in traj)/served if served else None
        last=traj[-1];slack=min(qs,key=lambda q:q["lease_budget_slack_yuan"])
        for key,val in (("actual_profit_yuan",net),("sum_representative_day_demand",dem),("sum_representative_day_served",served),
                        ("served_weighted_price_yuan_per_slot",weighted_price),("outstanding_principal_yuan",last["outstanding_principal_after"])):
            same(controls[sid][key],val)
        stop=state["training_stop_diagnostic"] if train else {}
        d=dict(scenario_id=sid,label=LABELS[sid],actual_total_profit_yuan=net,credit_limit_yuan=30_000_000,p_o=10,
               wom_feedback_enabled=True,feedback_threshold=.85,selected_phase=ref["phase"],selected_iteration=ref["iteration"],
               complete_train_count=len(train),total_credit_draw_yuan=sum(r["credit_draw"] for r in traj),
               final_cash_yuan=last["cash_after"],final_remaining_credit_yuan=last["remaining_credit_after"],
               outstanding_principal_yuan=last["outstanding_principal_after"],min_lease_budget_slack_yuan=slack["lease_budget_slack_yuan"],
               min_slack_quarter=slack["quarter"],total_rent_yuan=sum(r["total_lease_cost"] for r in traj),
               sum_representative_day_demand=dem,sum_representative_day_served=served,sum_representative_day_unmet=dem-served,
               weighted_service_rate=served/dem if dem else None,service_flow_weighted_avg_price=weighted_price,
               first_quarter_fleet=traj[0]["fleet_size"],final_quarter_fleet=last["fleet_size"],final_own_wom=last["wom_post"],
               final_competitor_wom=last["wom_o_post"],max_train_drawdown_yuan=dd if train else None,
               last_train_profit_yuan=prev,best_train_profit_yuan=peak,best_train_iteration=best,
               stop_reason=stop.get("reason","not_training"),last_below_best_yuan=peak-prev if train else None,
               rotation_complete=stop.get("rotation_complete"),active_bins_ready=stop.get("active_bins_ready"),
               worker_status=state["status"] if train else "part_of_completed_ADP_initialization",kind=kind,
               solve_count=state["solve_count"] if train else None,elapsed_seconds=state["elapsed_seconds"] if train else None,
               selected_max_proxy_mip_gap=max(r["mip_gap"] for r in traj),
               selected_path_available_gurobi_runtime_sec=sum(r["solve_time"] for r in traj),source_scenario=group,
               source_batch=BATCH.name,source_run_directory=root.relative_to(ROOT).as_posix(),selected_checkpoint_sha256=ref["sha256"],
               matrix_availability="complete",profit_reporting_version=meta["profit_reporting_version"])
        data[1].append(d)
        for y in range(3):
            a=traj[4*y:4*y+4]; e=a[-1];total=lambda k:sum(r[k] for r in a)
            data[3].append(dict(scenario_id=sid,year=y+1,actual_profit_yuan=total("objective"),credit_draw_yuan=total("credit_draw"),
                                total_rent_yuan=total("total_lease_cost"),representative_day_demand_sum=total("total_demand"),
                                representative_day_served_sum=total("total_served"),end_fleet=e["fleet_size"],end_own_wom=e["wom_post"],
                                end_competitor_wom=e["wom_o_post"],end_cash_yuan=e["cash_after"],end_remaining_credit_yuan=e["remaining_credit_after"],
                                end_principal_yuan=e["outstanding_principal_after"],weighted_service_rate=total("total_served")/total("total_demand"),
                                service_flow_weighted_avg_price=sum(r["total_served"]*r["avg_price"] for r in a)/total("total_served")))
        if include_prices:
            directory=ARCHIVE/"details"/sid
            dist=csvrows(directory/"price_distribution.csv"); mat=read(directory/"matrix_availability.json")
            assert len(dist)==180 and mat["available"] and set(r["scenario_id"] for r in dist)=={sid}
            for q in qs:
                items=[r for r in dist if int(r["quarter"])==q["quarter"]]
                assert len(items)==15
                for key,col in [("actual_service_flow","total_served_representative_day"),("platform_demand","total_demand_representative_day")]:
                    same(sum(float(r[key]) for r in items),q[col])
                same(sum(float(r["actual_service_flow"])*float(r["price_yuan_per_15min"]) for r in items)/q["total_served_representative_day"], q["service_weighted_avg_price_yuan_per_15min"])
            data[9].extend(dist)
            data[10].append(dict(scenario_id=sid,source_phase=ref["phase"],source_iteration=ref["iteration"],complete_quarters=12,
                                 full_prices_OD_flows_saved=True,reason="所选策略的完整价格、OD需求和逐弧车辆流均已保存",
                                 source_run_directory=root.relative_to(ROOT).as_posix(),checkpoint=ref["checkpoint"].replace("\\","/"),
                                 checkpoint_sha256=ref["sha256"],price_matrix_positions=sum(x["price_matrix_positions"] for x in mat["quarterly"]),
                                 arc_rows=sum(x["arc_rows"] for x in mat["quarterly"])))
    for i,j in [(0,1),(1,2),(0,2)]:
        a,b=(data[1][k] for k in (i,j)); diff=lambda k:b[k]-a[k]
        data[4].append(dict(from_scenario=a["scenario_id"],to_scenario=b["scenario_id"],actual_profit_difference_yuan=diff("actual_total_profit_yuan"),
                            profit_difference_fraction=diff("actual_total_profit_yuan")/abs(a["actual_total_profit_yuan"]),
                            same_capital=True,same_WOM=True,same_competitor_price=True,service_rate_difference_pp=100*diff("weighted_service_rate"),
                            total_credit_draw_difference_yuan=diff("total_credit_draw_yuan"),final_cash_difference_yuan=diff("final_cash_yuan"),
                            remaining_credit_difference_yuan=diff("final_remaining_credit_yuan"),total_rent_difference_yuan=diff("total_rent_yuan"),
                            interpretation="差额均为后者减前者，利润相对变化以先列策略的利润绝对值为分母"))
    for n in range(1,11 if include_prices else 9):
        write(n,data[n],["no_records"] if n==6 else None)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--first-eight",action="store_true")
    compile_tables(not p.parse_args().first_eight)
