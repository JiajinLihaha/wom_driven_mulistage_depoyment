"""Offline acceptance and export of BASE and its three-policy ablation.

Usage: python analyze_base_ablation.py BATCH [--output NEW_DIRECTORY]
       python analyze_base_ablation.py BATCH --status
No solver, project model imports or training. A partial batch produces no results.
"""
import argparse
import csv
import hashlib
import json
import math
import pickle
import tempfile
from pathlib import Path

import numpy as np


VERSION = "shared_rollout_v5_stop_0p5pct_20261204"
FUND = "lease_upfront_no_interest_v1"
REPORT = "undiscounted_stage_sum_v1"
DATA = "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44"
BOOK = "7cd7eacbae169c25bd48c4402fe0dc8f624361e8db5dfa5888eff751ecf437c1"
GROUPS = {"g5": "single_demand", "g2": "single_no_linear"}
KEYS = ("batch_id", "scenario", "configuration", "source_sha256", "data_sha256", "model_profile")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def same(a, b, name, tol=1e-4):
    require(math.isclose(a, b, rel_tol=0, abs_tol=tol), f"{name}: {a} != {b}")


def matches(actual, expected, label):
    for k, value in expected.items():
        require(k in actual and actual[k] == value, f"{label}.{k}: expected {value!r}, found {actual.get(k)!r}")


class SavedObject:
    """Data-only stand-in for trusted, frozen project records."""


class RecordReader(pickle.Unpickler):
    def find_class(self, module, name):
        objects = {"adp_trainer": {"StageRecord", "WOMMarginalBreakdown"},
                   "value_function": {"FamilyPWLValueFunction", "PiecewiseLinearVF"},
                   "funding": {"FundingAccount", "DrawEvent"}}
        if name in objects.get(module, ()):
            return SavedObject
        allowed = {"numpy": {"dtype", "ndarray"},
                   "numpy.core.numeric": {"_frombuffer"}, "numpy.core.multiarray": {"_reconstruct", "scalar"}}
        if name in allowed.get(module.replace("numpy._core", "numpy.core"), ()):
            return super().find_class(module, name)
        raise ValueError(f"Unknown checkpoint object {module}.{name}")


def read_policy(path):
    with path.open("rb") as src:
        return RecordReader(src).load()


def status(batch):
    result = {}
    for group in GROUPS:
        folder = batch / group
        state = read(folder / "run_state.json") if (folder / "run_state.json").exists() else {}
        end = read(folder / "worker_exit.json") if (folder / "worker_exit.json").exists() else {}
        result[group] = dict(status=state.get("status", "awaiting_worker"), phase=state.get("phase"),
                             successful_train_forward_count=state.get("successful_train_forward_count"),
                             returncode=end.get("returncode"), ready=end.get("returncode") == 0
                             and state.get("status") == "completed" and state.get("has_complete_selected_policy") is True)
    return result


def frozen(batch):
    plan = read(batch / "batch_manifest.json")
    matches(plan, dict(vfa_version=VERSION, daily_fleet_balance_version="regional_start_end_equal_v1",
                       demand_total=280001, data_sha256=DATA, source_xlsx_sha256=BOOK), "batch")
    matches(plan["greedy_reference"],dict(group=1,source_group=5,phase_label="greedy_init",iteration=0),"greedy source")
    matches(plan["frozen_sha256"],{**{"c/"+k:v for k,v in plan["source_sha256"].items()},
                                   "t/run_baseline_budgeted.py":plan["runner_sha256"],
                                   "c/data/source.xlsx":BOOK,"c/data/real_data.npz":DATA,
                                   "c/data/demand_manifest.json":plan["demand_manifest_sha256"]},"frozen files")
    for relative, expected in plan["frozen_sha256"].items():
        require(digest(batch / relative) == expected, f"Frozen input changed: {relative}")
    data_path = batch / "c/data/real_data.npz"
    require(digest(data_path) == DATA, "Demand file SHA-256 differs")
    with np.load(data_path, allow_pickle=False) as data:
        require(data["M"].shape == (10, 10, 64) and data["M"].sum() == 280001, "Demand shape or total differs")
    return plan


def scene(batch, group, plan):
    folder = batch / group
    mfile = folder / "run_manifest.json"
    hash_value = digest(mfile)
    require(hash_value == plan["run_manifest_sha256"][group], f"{group}: wrong manifest")
    v = GROUPS[group]
    m = read(mfile)
    matches(m, {k: plan[k] for k in ("batch_id", "source_sha256", "data_sha256", "financing", "runner_sha256",
                                      "demand_manifest_sha256", "source_xlsx_sha256", "daily_fleet_balance_version")}, group)
    matches(m, dict(vfa_variant=v, vfa_version=VERSION, wom_feedback_enabled=True,
                    profit_reporting_version=REPORT, selection_metric="stage_profit_sum", save_selected_capsules=True), group)
    matches(m["scenario"], dict(group=int(group[1:]), vfa_variant=v, p_o=10,
                                credit_limit=30_000_000, wom_feedback_enabled=True), group)
    matches(m["configuration"], dict(N_STAGES=12, DAYS_PER_STAGE=90, N_REGIONS=10, T_PERIODS=64,
                                     VFA_VARIANT=v, VFA_VERSION=VERSION, VFA_INDEXED=False,
                                     VFA_LINEAR=group == "g5", P_O=10, ADP_CREDIT_LIMIT=30_000_000,
                                     WOM_FEEDBACK_ENABLED=True, LAMBDA_1=3, LAMBDA_2=17, GAMMA=.99,
                                     GUROBI_TIME_LIMIT=None, MIP_GAP=.005, ROLLOUT_MIP_GAP=.01, ROLLOUT_TIME_LIMIT=None,
                                     ADP_CONVERGENCE_TOL=.005, ADP_CONVERGENCE_PATIENCE=2, N_ADP_ITER=30), group)
    matches(read(folder / "worker_exit.json"), dict(run_manifest_sha256=hash_value, vfa_variant=v,
                                                    vfa_version=VERSION, returncode=0), group)
    state, raw = read(folder / "run_state.json"), read(folder / "run_stage_records.json")
    sel = read(folder / "adp_policy_selection.json")
    require(state["final_policy_selection"] == raw["selection"] == sel, f"{group}: selection differs")
    matches(sel, dict(vfa_variant=v, vfa_version=VERSION, wom_feedback_enabled=True), group)
    fin = read(folder / "adp_financing_config.json")
    matches(fin, dict(funding_timing_version=FUND, credit_limit=30_000_000, loan_annual_interest_rate=0,
                      loan_period_interest_rate=0, gamma=.99, policy_selection_metric="stage_profit_sum",
                      principal_repayment="none", credit_revolving=False), group)
    require(sel["financing"] == fin, f"{group}: financing differs")
    return dict(folder=folder, manifest=m, raw=raw, sel=sel, state=state, fin=fin,
                identity={k: m[k] for k in KEYS})


def ordered(rows):
    require([r["stage"] for r in rows] == list(range(12)), "Missing or unordered quarters")


def records_match(a, b):
    for key, value in a.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            same(value, b[key], key)
        else:
            require(b[key] == value, f"Mismatch in {key}")


def check_account(rows, cfg):
    ordered(rows)
    cash, credit, principal, own, rival, cumulative, previous_n = 0., 30_000_000., 0., 0., 0., 0., 0
    for r in rows:
        q = str(r["stage"] + 1)
        cost, op, profit = (r[k] for k in ("total_lease_cost", "operating_profit_before_lease", "objective"))
        n = r["fleet_size"]
        lease_draw = max(0., cost - cash)
        after_lease = cash + lease_draw - cost
        op_draw = max(0., -(after_lease + op))
        draw = lease_draw + op_draw
        served, unmet, kappa = r["total_served"], r["total_unmet"], r["kappa"]
        expected = dict(wom_pre=own, wom_o_pre=rival, budget=cash+credit, interest_paid=0,
                        cash_before=cash, outstanding_principal_before=principal, remaining_credit_before=credit,
                        profit_before_interest=op-cost, objective=op-cost, credit_draw=draw,
                        lease_draw=lease_draw, operating_draw=op_draw, cash_after_lease=after_lease,
                        delta_fleet=n-previous_n, total_demand=served+unmet,
                        total_lease_cost=cfg["DAYS_PER_STAGE"]*cfg["C_LEASE_BASE"]*
                        (r["r_new"]+cfg["LEASE_RENEWAL_RATE"]*r["r_cont"]))
        same(n, r["r_new"]+r["r_cont"], "fleet components")
        require(kappa > 0 and r["financing_version"] == FUND and n >= (1 if q == "1" else 0), "Invalid quarter " + q)
        own = (1-cfg["WOM_DECAY_RATE"])*own + (cfg["LAMBDA_1"]*served-cfg["LAMBDA_2"]*unmet)/kappa
        rival = (1-cfg["WOM_DECAY_RATE"])*rival + cfg["LAMBDA_O"]*(r["comp_demand_total"]+unmet)/kappa
        previous_n = n
        cash, credit, principal = after_lease+op+op_draw, credit-draw, principal+draw
        cumulative += profit
        expected.update(wom_post=own, wom_o_post=rival, cash_after=cash, cumulative_credit_draw=principal,
                        remaining_credit_after=credit, outstanding_principal_after=principal)
        for k, value in expected.items():
            same(value, r[k], f"Q{q} {k}", tol=.01 if k not in ("wom_post", "wom_o_post") else 1e-5)
        same(cash-principal, cumulative, "account closure", tol=.01)
        require(min(cash, credit, principal, after_lease) >= -.01, f"Negative account balance Q{q}")


def check_arrays(r, m, flows, prices, od, cfg, regional=True):
    """Independent physical, financial and demand checks on a saved representative day."""
    n = cfg["N_REGIONS"]
    require(m.ndim == 2 and m.shape[1] == 6 and flows.shape == (len(m),), "Arc metadata/flow shape differs")
    require(np.unique(m[:, 0]).size == len(m) and np.isin(m[:, 1], np.arange(6)).all(), "Invalid arc identifiers")
    require(prices.shape == od.shape == (n,n,cfg["T_PERIODS"]), "Price/OD shape differs")
    require(all(np.isfinite(x).all() for x in (prices, od, flows)) and od.min() >= 0 and flows.min() >= -1e-5,
            "Invalid flows, prices or OD")
    src, sink, sv, reb = (m[:,1] == k for k in (4,5,0,1))
    starts = np.bincount(m[src,3], weights=flows[src], minlength=n)
    ends = np.bincount(m[sink,2], weights=flows[sink], minlength=n)
    require(starts.shape == ends.shape == (n,), "Region index out of range")
    imbalance = float(np.max(np.abs(starts-ends)))
    if regional:
        require(imbalance <= 1e-4, f"Q{1+r['stage']} regional gap {imbalance} vehicles")
    for total in (starts.sum(), ends.sum()):
        same(total, r["fleet_size"], "endpoint fleet")
    idx = (m[sv,2], m[sv,3], m[sv,4])
    service = flows[sv]
    require((service <= od[idx]+1e-4).all(), "Service exceeds OD demand")
    duration = m[:,5] - m[:,4]
    rate = prices[idx]
    revenue = float((duration[sv]*rate)@service)
    move = cfg["C_A"]*float(duration[reb]@flows[reb])
    drive = sv|reb
    energy = cfg["ELECTRICITY_COST"]*cfg["ENERGY_PER_PERIOD"]*float(duration[drive]@flows[drive])
    same(cfg["DAYS_PER_STAGE"]*(revenue-move-energy), r["operating_profit_before_lease"], "flow operating profit", tol=.1)
    same(float(service.sum()), r["total_served"], "served by flows")
    same(float(od.sum()), r["total_demand"], "OD sum")
    if r["total_served"] > 1e-5:
        same(float(rate@service)/r["total_served"], r["avg_price"], "service-weighted price")
    return imbalance


def check_market(r, meta, prices, od, potential, tau, cfg):
    arcs = meta[meta[:,1]==0]
    i,j,t = arcs[:,2],arcs[:,3],arcs[:,4]
    cap = potential[i,j,t]
    active = cap > .5
    cap,i,j,t = cap[active],i[active],j[active],t[active]
    same(max(1,math.floor(sum(cap))),r["kappa"],"active potential demand")
    if r["fleet_size"] == 0:
        same(np.abs(od).sum(),0,"closed platform demand")
        same(np.floor(cap).sum(),r["comp_demand_total"],"closed platform rival demand")
        return
    rates = prices[i,j,t]
    grid = np.linspace(cfg["P_MIN"],cfg["P_MAX"],cfg["K_PRICE_LEVELS"])
    require(np.isin(rates,grid).all(),"Selected active OD price outside price grid")
    dur = tau[i,j]
    own = cfg["BETA_1"]*rates*dur + cfg["BETA_2"]*r["wom_pre"] + cfg["BETA_3"]*dur
    rival = cfg["BETA_1"]*cfg["P_O"]*dur + cfg["BETA_2"]*r["wom_o_pre"] + cfg["BETA_3"]*dur
    prob = np.clip(1/(1+np.exp(-np.clip(cfg["DELTA"]*(own-rival),-60,60))),.01,.99)
    predicted = np.zeros_like(od)
    predicted[i,j,t] = np.floor(cap*prob)
    require(np.array_equal(predicted,od),"OD market choice differs from frozen price/demand")
    same(np.floor(cap*(1-prob)).sum(),r["comp_demand_total"],"rival market choice")


def capsule_rows(s, policy, rows, greedy):
    folder, cfg = s["folder"], s["manifest"]["configuration"]
    pkname = "adp_greedy_policy.pkl" if greedy else "adp_best_policy.pkl"
    saved = read_policy(folder/pkname)
    phase, it = ("greedy_init", 0) if greedy else (s["sel"]["selected_phase"], s["sel"]["selected_iteration"])
    matches(saved, dict(phase_label=phase, iteration=it, n_stages=12, financing=s["fin"], credit_limit=30_000_000,
                        p_o=10, experiment_identity=s["identity"], **{k:s["manifest"][k] for k in
                        ("vfa_variant","vfa_version","wom_feedback_enabled")}), policy)
    families = saved["state"]["family_vfs"]
    require(len(families)==12 and families[-1] is None, "Unexpected quarterly value function structure")
    if phase == "greedy_init":
        require(all(f is None for f in families),"Greedy initialization has a continuation curve")
    else:
        for family in families[:-1]:
            require(family is not None and family.n_bins == 1 and len(family.wom_bin_edges) == 0
                    and len(family.fleet_vfs)==1 and family.vfa_variant==s["manifest"]["vfa_variant"]
                    and family.vfa_version==VERSION, "Expected one unbinned fleet curve per non-terminal quarter")
    same(sum(r["objective"] for r in rows), saved["total_profit"], "checkpoint actual profit", .01)
    ordered(rows)
    check_account(rows, cfg)
    require(len(saved["stage_records"]) == 12, f"{policy}: incomplete checkpoint")
    cap_index = folder/"selected_capsules/index.json"
    ix = read(cap_index)
    matches(ix, dict(experiment_identity=s["identity"], data_sha256=DATA, selected_phase=s["sel"]["selected_phase"],
                     selected_iteration=s["sel"]["selected_iteration"]), policy + " capsule index")
    same(ix["selected_total_profit"], s["sel"]["selected_total_profit"], "selected capsule actual profit", .01)
    ordered(ix["stages"])
    with np.load(folder.parent/"c/data/real_data.npz",allow_pickle=False) as data:
        capacities,tau = data["M"].astype(float),data["tau"]
    potential = np.zeros_like(capacities)
    results = []
    for r, rr, entry in zip(rows, saved["stage_records"], ix["stages"]):
        records_match(r, vars(rr))
        stage = r["stage"]
        cap = folder/f"selected_capsules/q{stage+1:02d}.npz"
        require(cap == folder/entry["capsule_file"] and digest(cap) == entry["sha256"], f"{policy}: quarter capsule SHA-256 differs")
        with np.load(cap, allow_pickle=False) as z:
            require(z["stage_idx"].item()==stage and z["wom_feedback_enabled"].item() is True, "Q capsule identity differs")
            m, ids = z["arc_meta"], z["arc_ids"]
            require(np.array_equal(m[:,0], ids) and len(rr.flows) == len(ids), "Missing arc flows")
            fl = np.array([rr.flows[int(a)] for a in ids])
            if not greedy:
                require(all(np.array_equal(a,z[k]) for k,a in (("prices",rr.prices),("od",rr.od),("flows",fl))),
                        f"{policy} Q{stage+1}: selected capsule and best policy differ")
            penetration = np.divide(potential,capacities,out=np.zeros_like(potential),where=capacities>0)
            potential = np.minimum(capacities, potential + np.maximum(0.,
                              (cfg["BASS_P"]+cfg["BASS_Q"]*penetration)*(capacities-potential)))
            require(np.array_equal(potential,z["potential_demand"]),"Bass demand differs from source data")
            check_market(r,m,rr.prices,rr.od,potential,tau,cfg)
            gap = check_arrays(r,m,fl,np.asarray(rr.prices),np.asarray(rr.od),cfg)
            if greedy or policy == "ADP_CURVE" or stage == 11:
                same(r["wom_marginal_value"], 0., "explicit WOM marginal")
        results.append(dict(strategy=policy,quarter=stage+1,actual_profit_yuan=r["objective"],
                            actual_profit_wan=r["objective"]/10000, fleet=r["fleet_size"], new_leases=r["r_new"],
                            renewals=r["r_cont"], representative_day_demand=r["total_demand"],
                            representative_day_served=r["total_served"], representative_day_unmet=r["total_unmet"],
                            service_rate=r["total_served"]/r["total_demand"] if r["total_demand"] else None,
                            served_weighted_price_yuan_per_slot=r["avg_price"],wom_pre=r["wom_pre"],wom_post=r["wom_post"],
                            rival_wom_pre=r["wom_o_pre"],rival_wom_post=r["wom_o_post"],
                            wom_marginal=r["wom_marginal_value"],cash_after_yuan=r["cash_after"],
                            credit_draw_yuan=r["credit_draw"],remaining_credit_after_yuan=r["remaining_credit_after"],
                            principal_after_yuan=r["outstanding_principal_after"], regional_max_gap_vehicles=gap,
                            solver_status=r["status"],reported_stage_mip_gap=r["mip_gap"]))
    return results, dict(checkpoint=str((folder/pkname).relative_to(folder.parent)), sha256=digest(folder/pkname),
                         phase=phase,iteration=it, capsule_index=str(cap_index.relative_to(folder.parent)),
                         capsule_index_sha256=digest(cap_index),
                         capsule_usage="shared arc metadata and verified Bass demand; prices/OD/flows from greedy checkpoint" if greedy
                         else "all quarters matched to selected checkpoint prices/OD/flows")


def trajectory(s, policy):
    greedy = policy == "GREEDY"
    rows = s["raw"]["final_selected"]
    if greedy:
        f = [x for x in s["raw"]["forwards"] if x["phase_label"]=="greedy_init" and x["iteration"]==0]
        require(len(f)==1 and f[0]["trajectory_source"]=="current_solver", "Expected one same-run greedy_init")
        rows = f[0]["stage_records"]
        same(f[0]["total_profit"],sum(r["objective"] for r in rows),"greedy forward", .01)
    else:
        same(s["sel"]["selected_total_profit"],sum(r["objective"] for r in rows),"selected forward", .01)
    return capsule_rows(s,policy,rows,greedy)


def training(s, policy):
    logs = [f for f in s["raw"]["forwards"] if f["phase_label"] == "train"]
    require(len(logs) == s["state"]["successful_train_forward_count"] and logs, "Missing complete training forwards")
    last = best = None
    result = []
    for f in logs:
        ordered(f["stage_records"])
        p = f["total_profit"]
        same(p,sum(r["objective"] for r in f["stage_records"]), "training profit", .01)
        best = p if best is None else max(best,p)
        result.append(dict(strategy=policy,iteration=f["iteration"], train_profit_yuan=p,
                           train_profit_wan=p/10000, relative_change_from_previous_train=
                           abs(p-last)/max(abs(last),1.) if last is not None else None,
                           best_train_profit_yuan=best, first_quarter_fleet=f["stage_records"][0]["fleet_size"],
                           selected_training_iteration=s["sel"]["selected_phase"]=="train"
                           and s["sel"]["selected_iteration"]==f["iteration"]))
        last = p
    stop = s["state"]["training_stop_diagnostic"]
    if stop["reason"] in ("profit_plateau","declining_plateau"):
        require(len(result)>=3 and all(x["relative_change_from_previous_train"] < .005 for x in result[-2:])
                and stop["rotation_complete"] and stop["active_bins_ready"], "Recorded plateau does not meet rule")
    return result


def total(rows):
    def added(k):
        return sum(r[k] for r in rows)
    demand, served = (added(k) for k in ("representative_day_demand","representative_day_served"))
    end = rows[-1]
    return dict(strategy=end["strategy"], actual_profit_yuan=added("actual_profit_yuan"),
                actual_profit_wan=added("actual_profit_yuan")/10000, first_fleet=rows[0]["fleet"],last_fleet=end["fleet"],
                sum_representative_day_demand=demand, sum_representative_day_served=served,
                service_rate=served/demand if demand else None,
                served_weighted_price_yuan_per_slot=sum(r["representative_day_served"]*r["served_weighted_price_yuan_per_slot"]
                                                         for r in rows)/served if served else None,
                final_cash_yuan=end["cash_after_yuan"], remaining_credit_yuan=end["remaining_credit_after_yuan"],
                outstanding_principal_yuan=end["principal_after_yuan"], final_wom=end["wom_post"],
                max_regional_gap_vehicles=max(r["regional_max_gap_vehicles"] for r in rows))


def csv_out(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as dst:
        w = csv.DictWriter(dst,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def json_out(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")


def analyze(batch, dest):
    batch, dest = batch.resolve(), dest.resolve()
    require(not dest.exists(), f"Output already exists: {dest}")
    states = status(batch)
    require(all(s["ready"] for s in states.values()), f"Unfinished or unsuccessful workers; no report written. {states}")
    plan = frozen(batch)
    scenes = {g:scene(batch,g,plan) for g in GROUPS}
    cfg = {g:{k:v for k,v in s["manifest"]["configuration"].items() if k not in ("VFA_VARIANT","VFA_LINEAR")}
           for g,s in scenes.items()}
    require(cfg["g2"] == cfg["g5"], "Non-architecture settings differ across arms")
    quarters, sources, totals, traces = [], {}, [], []
    for policy,group in (("GREEDY","g5"),("ADP_CURVE","g2"),("BASE","g5")):
        s = scenes[group]
        rows, ref = trajectory(s,policy)
        quarters.extend(rows)
        totals.append(total(rows))
        sources[policy] = dict(**ref,group=group,run_manifest_sha256=plan["run_manifest_sha256"][group],
                               run_stage_records_sha256=digest(s["folder"]/"run_stage_records.json"))
        if policy != "GREEDY":
            traces.extend(training(s,policy))
    audit = dict(status="complete_verified", source_batch=batch.name, batch_manifest_sha256=digest(batch/"batch_manifest.json"),
                 demand_sha256=DATA, workbook_sha256=BOOK, vfa_version=VERSION, financing=FUND,
                 daily_fleet_balance_version=plan["daily_fleet_balance_version"], demand_total=280001,
                 thresholds=dict(wom_feedback=.85,forward_mip_gap=.005,rollout_mip_gap=.01,profit_plateau=.005),
                 sources_relative_to_batch=sources, stop={g:s["state"]["training_stop_diagnostic"] for g,s in scenes.items()},
                 checks=["same frozen source/data and matched market/credit/solver settings",
                         "quarterly upfront lease funding, credit continuity and actual profit closure",
                         "own and rival WOM transitions; explicit WOM marginal zero for GREEDY/ADP_CURVE and Q12",
                         "36 checkpoint stage records vs raw results; 24 selected NPZ capsules vs ADP checkpoints",
                         "Bass potential by OD and quarter; both platforms' demand at actual selected prices",
                         "flows vs demand/served/weighted price/operating profit; 10 regional start/end balances per quarter"],
                 limitations=["This is not a complete independent MILP replication or an optimality proof.",
                              "Training profit plateau is not Bellman convergence; one market input is not a multi-sample test."])
    # Write privately, publish only after every audit and report write succeeds.
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".base_ablation_") as td:
        work = Path(td)/"report"
        work.mkdir()
        csv_out(work/"strategy_totals.csv", totals)
        csv_out(work/"quarterly.csv", quarters)
        csv_out(work/"training.csv", traces)
        json_out(work/"verification.json",audit)
        base = work/"BASE"
        base.mkdir()
        csv_out(base/"totals.csv", [totals[-1]])
        csv_out(base/"quarterly.csv", [r for r in quarters if r["strategy"]=="BASE"])
        csv_out(base/"training.csv", [r for r in traces if r["strategy"]=="BASE"])
        json_out(base/"reference.json",dict(status="complete_verified",task_id="BASE",batch_directory=str(batch),
                 source=sources["BASE"],market_wom=True,credit_limit_yuan=30_000_000,competitor_price=10,
                 feedback_threshold=.85,demand_sha256=DATA,vfa_version=VERSION,financing=FUND,
                 profit_reporting_version=REPORT, actual_profit_yuan=totals[-1]["actual_profit_yuan"],
                 reuse=["main_strategy","strategy_ablation.BASE"],
                 reuse_scope="仅用于本机主策略和本机消融对照。外机三张敏感性表均使用外机同批次生成的 BASE。"))
        report = ["# 主策略与三策略消融", "", "双方口碑均参与需求反馈。三种策略共用成都需求、3000 万元信用额度、10 元竞争价和 85% 反馈阈值。每种策略均优化及统计 12 季。", "",
                  "| 策略 | 12 季实际利润（万元） | 服务率 | 首季／末季车辆 |", "|---|---:|---:|---:|"]
        names = ["贪心","仅单条车队曲线的 ADP","单条车队曲线加下一季需求口碑项的 ADP（主策略）"]
        for name,r in zip(names,totals):
            rate = f"{r['service_rate']:.2%}" if r["service_rate"] is not None else "无需求"
            report.append(f"| {name} | {r['actual_profit_wan']:,.2f} | {rate} | {r['first_fleet']}／{r['last_fleet']} |")
        for a,b,title in [(0,1,"单曲线 ADP 相对贪心"),(1,2,"主策略相对单曲线 ADP"),(0,2,"主策略相对贪心")]:
            x,y = (totals[i]["actual_profit_wan"] for i in (a,b))
            percent = f"（{(y-x)/abs(x):+.2%}）" if x else ""
            report.append(f"\n{title}，12 季实际利润相差 {y-x:+,.2f} 万元{percent}。")
        for group,policy in (("g5","BASE"),("g2","ADP_CURVE")):
            s=scenes[group]
            report.append(f"\n{policy} 完成 {s['state']['successful_train_forward_count']} 轮训练，停止原因为 "
                          f"`{s['state']['training_stop_diagnostic']['reason']}`。最终选用 "
                          f"`{s['sel']['selected_phase']}` 第 {s['sel']['selected_iteration']} 轮。")
        report += ["", "利润按 12 季实际净利润直接加总。需求和服务量是各季代表日计数，服务率以这 12 个代表日的总服务量除以总需求量。平均价格按服务量加权，单位为元／15 分钟。贪心只取本批 G5 的第 0 轮，不进入训练轮数。",
                   "", "BASE/reference.json 指向本机主策略和本机消融对照共用的检查点。外机的信用额度、竞争价、口碑反馈阈值三张敏感性表均引用外机同批次生成的 BASE。各季各区域的出车和收车数量已用保存的车辆流核对。单次情景差异不能证明其他市场也有同样差异，达到训练停止条件也不能证明最优。"]
        (work/"summary_zh.md").write_text("\n".join(report)+"\n", encoding="utf-8")
        work.rename(dest)
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch",type=Path)
    p.add_argument("--output",type=Path)
    p.add_argument("--status",action="store_true")
    args=p.parse_args()
    if args.status:
        print(json.dumps(status(args.batch),ensure_ascii=False,indent=2))
        return
    try:
        print(analyze(args.batch,args.output or args.batch/"analysis_base_ablation"))
    except (ValueError, FileNotFoundError) as exc:
        p.exit(2,f"{exc}\n")


if __name__ == "__main__":
    main()
