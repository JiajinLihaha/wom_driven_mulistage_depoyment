"""Read saved fixed-fleet searches and ADP policies; never import an optimizer.

The only writes are new files beneath --output-dir (default batch/analysis).
Funding is checked independently from the saved two-node cash-flow equations.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import importlib.util
import math
from pathlib import Path
import sys

def _common_module():
    directory = Path(__file__).resolve().parent
    # A frozen tools/ entry must use its sibling code/, even when the invoking
    # process has a different project version on sys.path or as its cwd.
    path = directory.parent / ("code/fixed_capital_common.py" if directory.name == "tools" else "fixed_capital_common.py")
    if not path.is_file():
        raise FileNotFoundError(f"Missing experiment-owned read-only helper: {path}")
    spec = importlib.util.spec_from_file_location("_fixed_capital_analysis_common", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_common = _common_module()
fs_path, read_json, write_json, sha256 = _common.fs_path, _common.read_json, _common.write_json, _common.sha256

CORE = ("config.py", "funding.py", "model.py", "demand.py", "network.py", "load_data.py", "value_function.py")
VERSION = "lease_upfront_interest_v1"
NO_INTEREST_VERSION = "lease_upfront_no_interest_v1"
TOL = .001


def reports_discounted_profit(profile):
    return (profile.get("profit_reporting_version", profile.get("PROFIT_REPORTING_VERSION")) != "undiscounted_stage_sum_v1"
            and profile.get("funding_timing_version", profile.get("financing_version")) != NO_INTEREST_VERSION)


def number(value, label):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite {label}")
    return value


def equal(actual, expected, label, tolerance=TOL):
    if abs(number(actual, label) - expected) > tolerance:
        raise ValueError(f"{label}: {actual!r} differs from {expected!r}")


def child_path(directory, value):
    path = Path(value)
    path = (directory / path if not path.is_absolute() else path).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError("Saved artifact path escaped its source directory")
    return path


def financing(profile):
    version = profile.get("funding_timing_version", profile.get("financing_version"))
    if version not in (VERSION, NO_INTEREST_VERSION):
        raise ValueError("Saved financing version differs")
    rate = 0. if version == NO_INTEREST_VERSION else .0075
    equal(profile.get("loan_annual_interest_rate", 0.), rate * 4, "annual interest", 1e-12)
    equal(profile.get("loan_periods_per_year"), 4, "loan periods", 0)
    equal(profile.get("loan_period_interest_rate", 0.), rate, "quarter interest", 1e-12)
    equal(profile.get("value_function_gamma", profile.get("gamma")), .99, "quarter gamma", 1e-12)
    return .99, rate


def reconcile(records, credit, funding, *, fixed_fleet=None, strategy="fixed", profile=None):
    """Normalize quarters without changing raw precision or importing funding.py."""
    credit = number(credit, "credit")
    profile = profile or {"funding_timing_version": funding.get("financing_version", VERSION)}
    discount = reports_discounted_profit(profile)
    rate = 0. if profile.get("funding_timing_version", profile.get("financing_version")) == NO_INTEREST_VERSION else .0075
    expected_stages = list(range(1, 13)) if strategy == "fixed" else list(range(12))
    if [r.get("stage") for r in records] != expected_stages:
        raise ValueError("Selected trajectory must contain ordered quarters 1..12 (ADP 0..11)")
    cash, remaining, debt, paid, own, rival = 0., credit, 0., 0., 0., 0.
    rows = []
    for i, raw in enumerate(records):
        fleet = number(raw.get("fleet", raw.get("fleet_size")), "fleet")
        if fleet < (1 if strategy == "fixed" or i == 0 else 0) or fleet != round(fleet):
            raise ValueError("Fixed comparison selected an invalid fleet")
        if fixed_fleet is not None:
            equal(fleet, fixed_fleet, "constant fleet", 0)
        lease = number(raw.get("total_lease_cost"), "lease")
        if lease < 0 or lease > cash + remaining + TOL:
            raise ValueError("Opening lease budget is infeasible")
        lease_draw = max(0., lease - cash)
        after_lease = max(0., cash + lease_draw - lease)
        interest = rate * (debt + lease_draw)
        before_interest = number(raw.get("profit_before_interest"), "profit before interest")
        operating = before_interest + lease
        operating_draw = max(0., -(after_lease + operating - interest))
        draw = lease_draw + operating_draw
        if draw > remaining + TOL:
            raise ValueError("Closing operating/interest draw exceeds unused credit")
        new_cash = max(0., after_lease + operating - interest + operating_draw)
        profit = number(raw.get("current_profit", raw.get("objective")), "actual profit")
        if strategy == "fixed" and raw.get("proxy_objective") is not None:
            equal(raw["proxy_objective"], profit, "myopic fixed objective excludes VF/WOM reward")
        expected = {"cash_before": cash, "remaining_credit_before": remaining, "outstanding_principal_before": debt,
                    "lease_draw": lease_draw, "operating_draw": operating_draw, "credit_draw": draw,
                    "cash_after_lease": after_lease, "operating_profit_before_lease": operating, "interest_paid": interest,
                    "cash_after": new_cash, "remaining_credit_after": remaining - draw, "outstanding_principal_after": debt + draw,
                    "wom_pre": own, "wom_o_pre": rival}
        for key, value in expected.items():
            equal(raw.get(key), value, key)
        equal(raw.get("budget_before", raw.get("budget")), cash + remaining, "opening budget")
        equal(profit, before_interest - interest, "actual profit identity")
        if "cumulative_credit_draw" in raw:
            equal(raw["cumulative_credit_draw"], debt + draw, "cumulative draw")
        if "r_cont" in raw and "r_new" in raw:
            renew, new = number(raw["r_cont"], "renew"), number(raw["r_new"], "new")
            if min(renew, new) < -TOL or renew > (records[i-1].get("fleet", records[i-1].get("fleet_size")) if i else 0) + TOL:
                raise ValueError("Invalid renewal/new leasing composition")
            equal(renew + new, fleet, "fleet leasing composition")
            equal(lease, 90 * (240 * renew + 300 * new), "lease composition cost")
            if strategy == "fixed":
                equal(renew, fleet if i else 0, "canonical fixed renewals")
                equal(new, 0 if i else fleet, "canonical fixed new leases")
        demand, served, unmet = (number(raw.get(k), k) for k in ("total_demand", "total_served", "total_unmet"))
        if min(demand, served, unmet) < 0:
            raise ValueError("Negative representative-day demand/service count")
        equal(demand, served + unmet, "demand identity")
        own, rival = number(raw.get("wom_post"), "own WOM"), number(raw.get("wom_o_post"), "rival WOM")
        paid += interest
        cash, remaining, debt = new_cash, remaining - draw, debt + draw
        quality = raw.get("quality") or {}
        rows.append({"quarter": i+1, "fleet": int(fleet), "actual_profit_yuan": profit,
                     **({"discounted_profit_yuan": .99**i * profit} if discount else {}), "budget_before_yuan": expected["cash_before"] + expected["remaining_credit_before"],
                     "total_lease_cost_yuan": lease, "lease_budget_slack_yuan": expected["cash_before"] + expected["remaining_credit_before"] - lease,
                     "cash_before_yuan": expected["cash_before"], "cash_after_yuan": cash, "remaining_credit_before_yuan": expected["remaining_credit_before"],
                     "remaining_credit_after_yuan": remaining, "outstanding_principal_yuan": debt, "cumulative_credit_draw_yuan": debt,
                     "lease_draw_yuan": lease_draw, "operating_draw_yuan": operating_draw, "credit_draw_yuan": draw, "interest_paid_yuan": interest,
                     "wom_pre": expected["wom_pre"], "wom_post": own, "wom_o_pre": expected["wom_o_pre"], "wom_o_post": rival,
                     "total_demand_representative_day": demand, "total_served_representative_day": served,
                     "total_unmet_representative_day": unmet, "service_rate": served/demand if demand else 0.,
                     "service_weighted_avg_price_yuan_per_15min": number(raw.get("avg_price"), "price"),
                     "r_cont": raw.get("r_cont"), "r_new": raw.get("r_new"),
                     "proxy_objective": quality.get("objective", quality.get("proxy_objective", raw.get("proxy_objective"))),
                     **{key: quality.get(key, raw.get(key)) for key in ("status", "mip_gap", "mip_gap_basis", "obj_bound", "absolute_gap", "objective_offset", "solve_time_sec")}})
    for key, expected in {"credit_limit_total": credit, "total_draw": debt, "outstanding_principal": debt,
                          "total_interest": paid, "final_cash": cash, "final_remaining_credit": remaining}.items():
        equal(funding.get(key), expected, "funding summary " + key)
    equal(funding.get("annual_interest_rate", 0.), rate * 4, "funding annual rate", 1e-12)
    equal(funding.get("loan_period_interest_rate", 0.), rate, "funding quarter rate", 1e-12)
    total_demand = sum(r["total_demand_representative_day"] for r in rows)
    served = sum(r["total_served_representative_day"] for r in rows)
    totals = {"actual_total_profit_yuan": sum(r["actual_profit_yuan"] for r in rows),
              **({"discounted_total_profit_yuan": sum(r["discounted_profit_yuan"] for r in rows)} if discount else {}),
              "total_credit_draw_yuan": debt, "total_interest_yuan": paid, "final_cash_yuan": cash,
              "final_remaining_credit_yuan": remaining, "min_lease_budget_slack_yuan": min(r["lease_budget_slack_yuan"] for r in rows),
              "weighted_service_rate": served/total_demand if total_demand else 0.,
              "sum_representative_day_demand": total_demand, "sum_representative_day_served": served,
              "sum_representative_day_unmet": total_demand-served,
              "service_weighted_avg_price_yuan_per_15min": sum(r["service_weighted_avg_price_yuan_per_15min"]*r["total_served_representative_day"] for r in rows)/served if served else 0.}
    return totals, rows


def read_fixed(scenario):
    run = Path(scenario["run_directory"]).resolve()
    search = read_json(run / "search_result.json")
    candidate = child_path(run, search["best_candidate_directory"])
    summary = read_json(candidate / "fixed_fleet_summary.json")
    expected = read_json(run / "run_manifest.json")["expected"]
    if summary.get("provenance") != expected:
        raise ValueError("Selected fixed policy provenance differs from its frozen scenario")
    if summary.get("status_tag") != "completed_feasible" or summary.get("feasible") is not True:
        raise ValueError("Best fixed candidate is not a complete feasible solve")
    credit, fleet = float(scenario["credit_limit"]), int(search["best_fleet"])
    equal(summary["credit_limit"], credit, "fixed credit", 0)
    equal(summary["p_o"], 10., "fixed rival price", 0)
    equal(summary["fixed_fleet"], fleet, "selected fixed fleet", 0)
    financing(summary["financing_profile"])
    totals, rows = reconcile(summary["stage_metrics"], credit, summary["funding"], fixed_fleet=fleet, profile=summary["financing_profile"])
    for key, value in (("three_year_profit", totals["actual_total_profit_yuan"]),
                       *([("discounted_profit", totals["discounted_total_profit_yuan"])] if "discounted_total_profit_yuan" in totals else [])):
        equal(summary.get(key), value, key)
    equal(search["best_profit"], totals["actual_total_profit_yuan"], "search best profit")
    if "discounted_total_profit_yuan" in totals:
        equal(search["best_discounted_profit"], totals["discounted_total_profit_yuan"], "search best discounted profit")
    for row in summary["stage_metrics"]:
        if (row.get("stage_capsule_file", row["capsule_file"]) != row["capsule_file"]
                or row.get("stage_capsule_sha256", row["capsule_sha256"]) != row["capsule_sha256"]):
            raise ValueError("Capsule metadata aliases disagree")
        capsule = child_path(candidate, row["capsule_file"])
        if sha256(capsule) != row["capsule_sha256"]:
            raise ValueError("Selected fixed policy capsule hash differs")
    feasible = [row for row in search["evaluated_candidates"] if row.get("status_tag") == "completed_feasible" and row.get("feasible") is True]
    if not any(int(row["fixed_fleet"]) == fleet for row in feasible):
        raise ValueError("Selected fleet is absent from the completed candidate scan")
    if any(number(row["three_year_profit"], "candidate profit") > totals["actual_total_profit_yuan"] + TOL for row in feasible):
        raise ValueError("Search did not select the highest recorded completed candidate")
    totals.update(best_fleet=fleet, candidate_directory=str(candidate), search_status=search.get("status"),
                  fixed_lease_composition_policy="first_quarter_all_new_then_all_renewed",
                  search_scope=search["search_scope"], global_optimum_claimed=False,
                  summary_sha256=sha256(candidate / "fixed_fleet_summary.json"),
                  selected_candidate_solve_attempt_count=summary.get("solve_attempt_count"),
                  selected_candidate_total_solve_wall_time_sec=summary.get("total_solver_wall_time_sec", summary.get("total_solve_time")),
                  selected_candidate_solve_wall_time_basis=summary.get("total_solve_time_basis"),
                  selected_candidate_wall_time_is_lower_bound=summary.get("total_solve_time_is_lower_bound"),
                  selected_candidate_incomplete_attempt_count=summary.get("incomplete_attempt_count"),
                  selected_candidate_total_gurobi_runtime_available_sec=summary.get("total_gurobi_runtime_available_sec"),
                  selected_path_gurobi_runtime_sec=summary.get("selected_path_gurobi_runtime_sec"))
    return totals, rows, search


def read_adp(source):
    run = Path(source["run_directory"]).resolve()
    for filename, expected in source["source_files_sha256"].items():
        if sha256(child_path(run, filename)) != expected:
            raise ValueError("Captured ADP source changed: " + filename)
    manifest = read_json(run / "run_manifest.json")
    state = read_json(run / "run_state.json")
    payload = read_json(run / "run_stage_records.json")
    prefix = source["prefix"]
    selection = read_json(run / (prefix + "_policy_selection.json"))
    credit = float(source["credit_limit"])
    equal(manifest["scenario"]["credit_limit"], credit, "ADP credit", 0)
    equal(manifest["scenario"]["p_o"], 10., "ADP rival price", 0)
    financing(manifest["financing"])
    selected = payload["final_selected"]
    match = next((f for f in payload["forwards"] if f["phase_label"] == selection["selected_phase"]
                  and (selection["selected_phase"] == "final_eval_candidate" or f["iteration"] == selection["selected_iteration"])
                  and f["stage_records"] == selected), None)
    if match is None:
        raise ValueError("ADP selected records differ from their saved complete source")
    funding_directory = Path(state.get("selected_results_dir", run)).resolve()
    if not funding_directory.is_relative_to(run):
        raise ValueError("ADP funding export escaped the captured source")
    totals, rows = reconcile(selected, credit, read_json(funding_directory / (prefix + "_funding_summary.json")), strategy="adp", profile=manifest["financing"])
    equal(selection["selected_total_profit"], totals["actual_total_profit_yuan"], "ADP selected profit")
    training = [f for f in payload["forwards"] if f["phase_label"] == "train" and len(f["stage_records"]) == 12]
    resources = manifest.get("resources", {})
    totals.update(run_directory=str(run), selected_phase=selection["selected_phase"], selected_iteration=selection["selected_iteration"],
                  worker_status=state.get("status"), complete_train_count=len(training),
                  partial_training=state.get("status") != "completed", reevaluation_status=selection.get("reevaluation_status"),
                  gurobi_threads=resources.get("gurobi_threads_per_scenario", resources.get("gurobi_threads")),
                  value_function_gamma=.99, annual_interest_rate=manifest["financing"].get("loan_annual_interest_rate", 0.), bellman_convergence_claimed=False,
                  data_sha256=manifest["data_sha256"], research_source_sha256={key: manifest["source_sha256"].get(key) for key in CORE})
    return totals, rows


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key,value in row.items() if not isinstance(value, (dict,list))))
    with fs_path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def analyze(batch_dir, output_dir=None):
    batch_dir = Path(batch_dir).resolve()
    manifest = read_json(batch_dir / "batch_manifest.json")
    output = Path(output_dir).resolve() if output_dir else batch_dir / "analysis"
    if output == batch_dir or not output.is_relative_to(batch_dir):
        raise ValueError("Analysis writes must remain in a new subdirectory of the batch")
    if fs_path(output).exists():
        raise FileExistsError("Preserving previous analysis; choose a new --output-dir")
    sources = {s["name"]: s for s in manifest["adp_sources"]}
    discount = reports_discounted_profit(manifest.get("financing_profile", {}))
    result = {"generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "batch_directory": str(batch_dir),
              "no_solver_called": True, "search_method": "adaptive_coarse_scan_and_all_competitive_intervals_integer_refinement",
              "fixed_pricing_policy": "quarterly_myopic_profit_after_lease_and_interest_no_VF_no_WOM_reward",
              "full_horizon_fixed_pricing_global_optimum_claimed": False, "scenarios": [], "errors": [],
              "unit_notes": {"money": "CNY; profit excludes borrowing and includes lease/interest",
                             "demand_service": "each quarter's 64-period representative day; summed quarters are not actual three-year trips",
                             "prices": "service-weighted CNY per 15 minutes; includes no fabricated default quotes",
                             "discount": "quarter gamma=.99; selection uses undiscounted actual profit"}}
    totals_rows, quarters, scans, pairs = [], [], [], []
    for scenario in manifest["scenarios"]:
        name, credit = scenario["name"], float(scenario["credit_limit"])
        item = {"name": name, "credit_limit_yuan": credit, "valid": False}
        try:
            fixed, fq, search = read_fixed(scenario)
            if name not in sources and not discount:
                item.update(valid=True, fixed=fixed, adp_comparison_available=False)
                totals_rows.append({"scenario": name, "credit_limit_yuan": credit, "strategy": "fixed", **fixed})
                quarters.extend({"scenario": name, "credit_limit_yuan": credit, "strategy": "fixed", **row} for row in fq)
                scans.extend({"scenario": name, "credit_limit_yuan": credit, **row} for row in search["evaluated_candidates"])
                result["scenarios"].append(item)
                continue
            adp, aq = read_adp(sources[name])
            equal(sources[name]["credit_limit"], credit, "paired ADP credit", 0)
            pair = {"scenario": name, "credit_limit_yuan": credit, "fixed_best_fleet": fixed["best_fleet"],
                    "fixed_actual_profit_yuan": fixed["actual_total_profit_yuan"],
                    "adp_actual_profit_yuan": adp["actual_total_profit_yuan"],
                    "adp_minus_fixed_actual_yuan": adp["actual_total_profit_yuan"]-fixed["actual_total_profit_yuan"],
                    "adp_selected_phase": adp["selected_phase"], "adp_selected_iteration": adp["selected_iteration"],
                    "adp_complete_train_count": adp["complete_train_count"], "adp_worker_status": adp["worker_status"],
                    "adp_partial_training": adp["partial_training"], "adp_gurobi_threads": adp["gurobi_threads"],
                    "search_status": fixed["search_status"], "exhaustive_integer_coverage": search["search_scope"].get("exhaustive_integer_coverage"),
                    "fixed_lease_composition_policy": fixed["fixed_lease_composition_policy"],
                    "adp_lease_composition_policy": "original_optimizer_renewal_new_decisions",
                    "same_lease_composition_restriction": False,
                    "unresolved_fleet_count": len(search["search_scope"].get("unresolved_fleets", [])),
                    "same_credit_financing_data_comparison": True, "isolated_dynamic_deployment_causal_effect_claimed": False}
            if discount and "discounted_total_profit_yuan" in adp and "discounted_total_profit_yuan" in fixed:
                pair.update(fixed_discounted_profit_yuan=fixed["discounted_total_profit_yuan"],
                            adp_discounted_profit_yuan=adp["discounted_total_profit_yuan"],
                            adp_minus_fixed_discounted_yuan=adp["discounted_total_profit_yuan"]-fixed["discounted_total_profit_yuan"])
            frozen = manifest.get("source_sha256", {})
            if frozen:
                pair["research_core_hashes_match"] = all(frozen.get(key) == value for key,value in adp["research_source_sha256"].items())
                pair["data_hashes_match"] = manifest.get("data_sha256") == adp["data_sha256"]
                if not pair["research_core_hashes_match"] or not pair["data_hashes_match"]:
                    pair["same_credit_financing_data_comparison"] = False
            else:
                pair.update(research_core_hashes_match=None, data_hashes_match=None, same_credit_financing_data_comparison=False)
            item.update(valid=True, fixed=fixed, adp=adp, comparison=pair)
            for strategy,total,qrows in (("fixed",fixed,fq),("adp",adp,aq)):
                totals_rows.append({"scenario": name, "credit_limit_yuan": credit, "strategy": strategy, **total})
                quarters.extend({"scenario": name, "credit_limit_yuan": credit, "strategy": strategy, **row} for row in qrows)
            pairs.append(pair)
            scans.extend({"scenario": name, "credit_limit_yuan": credit, **row} for row in search["evaluated_candidates"])
        except Exception as error:
            item["error"] = str(error)
            result["errors"].append({"scenario": name, "error": str(error)})
        result["scenarios"].append(item)
    result["status"] = "completed" if not result["errors"] else "completed_with_validation_errors"
    if not discount:
        result["fixed_pricing_policy"] = "quarterly_myopic_profit_after_lease_no_VF_no_WOM_reward"
        result["unit_notes"]["money"] = "CNY; profit excludes borrowing, includes lease; no loan interest"
        result["unit_notes"].pop("discount", None)
        result["unit_notes"]["total_profit"] = "sum of all 12 stage profits; gamma=.99 is retained only for ADP value-function training"
    fs_path(output).mkdir(parents=True)
    write_json(output / "analysis_summary.json", result)
    write_csv(output / "scenario_totals.csv", totals_rows)
    write_csv(output / "quarterly_metrics.csv", quarters)
    write_csv(output / "search_scan.csv", scans)
    write_csv(output / "adp_fixed_comparison.csv", pairs)
    lines = ["# 五额度固定车队实验" if not pairs else "# 五额度固定车队与ADP对比", "", "固定车队保持12季度同一F，每季度按即期实际利润定价，不含VF或额外WOM奖励。",
             "本次采用全范围粗扫及全部竞争力区间逐辆细搜，报告的是已评估候选中的最高利润；未扫描整数、未解决求解失败及季度求解容差均保留。",
             "这不构成所有整数F或固定F下全期联合定价的全局最优证明；即使整数范围扫全，逐季即期定价仍不同于全期联合定价。", "",
             "|额度/万元|固定搜索最佳F|固定实际利润/万元|ADP实际利润/万元|ADP减固定/万元|ADP选中轮次|", "|---:|---:|---:|---:|---:|---:|"]
    for pair in pairs:
        lines.append(f"|{pair['credit_limit_yuan']/10000:g}|{pair['fixed_best_fleet']}|{pair['fixed_actual_profit_yuan']/10000:.4f}|{pair['adp_actual_profit_yuan']/10000:.4f}|{pair['adp_minus_fixed_actual_yuan']/10000:.4f}|{pair['adp_selected_iteration']}|")
    if not pairs:
        lines = lines[:5] + ["", "本批没有同融资版本的ADP参考，不生成受控对比。", "", "|额度/万元|固定搜索最佳F|12季度实际总利润/万元|", "|---:|---:|---:|"]
        lines.extend(f"|{item['credit_limit_yuan']/10000:g}|{item['fixed']['best_fleet']}|{item['fixed']['actual_total_profit_yuan']/10000:.4f}|" for item in result["scenarios"] if item["valid"])
    lines += ["", "2000万元ADP只完成3轮训练，以时间预算停止保存第3轮完整轨迹，没有完成轮转或最终重评；不能称为正常训练完成或与其他额度拥有同等训练预算。",
              "3000万元ADP使用自动Gurobi线程0；500/1000/1500万元ADP使用每场景6线程。线程与求解容差可能影响近似策略，需保留配置而不事后替换结果。",
              "同额度、同利率和数据的ADP/固定对比仍同时包含部署、定价目标及价值学习差异，不能把利润差全部归因于动态部署。",
              "固定基准首季全新租、后续全续租，消除同一F下被支配的租赁组成；ADP保留原优化器的续租/新租选择，原有租赁组成及利润不会事后替换。该执行口径差异也须随对比披露。",
              "历史8000万元无息固定823辆结果不参与本批排名或缓存。利润平台、下降平台或保留历史最佳不代表Bellman收敛。", "",
              "需求/服务/未服务是每季度64时段代表日计数，12期之和不是三年实际人次；利润已乘每季度90天。价格均值为服务流加权的元/15分钟价格。",
              "累计提款包括季度初租金和季度末运营/付息缺口；现金包含借款，纯利润不包含借款。不还本金、不恢复额度。最小租金预算余量只说明所存路径，不能证明资金充分。",
              "阶段MIP Gap及ObjBound针对该阶段目标，不能解释为全期动态策略利润的误差界。原始ADP、固定候选及历史归档保持原样。"]
    for item in result["scenarios"]:
        if not item["valid"]:
            lines += ["", f"{item['name']}核验未通过：{item['error']}。未发布该组利润指标。"]
        else:
            fixed = item["fixed"]
            scope = fixed["search_scope"]
            profit_text = (f"折扣利润{fixed['discounted_total_profit_yuan']/10000:.4f}万元" if discount
                           else f"实际总利润{fixed['actual_total_profit_yuan']/10000:.4f}万元")
            lines += ["", f"{item['name']}：搜索状态{fixed['search_status']}，已评估{len(scope.get('evaluated_fleets', []))}个F；"
                      f"未扫描{len(scope.get('unsearched_fleets', []))}个整数，未解决{len(scope.get('unresolved_fleets', []))}个F。",
                      f"所存最佳F={fixed['best_fleet']}，{profit_text}，"
                      f"代表日需求合计口径的服务率{fixed['weighted_service_rate']:.4%}；"
                      f"累计实际提款{fixed['total_credit_draw_yuan']/10000:.4f}万元，"
                      f"期末未提额度{fixed['final_remaining_credit_yuan']/10000:.4f}万元，"
                      f"累计付息{fixed['total_interest_yuan']/10000:.4f}万元，"
                      f"最小期初租金预算余量{fixed['min_lease_budget_slack_yuan']/10000:.4f}万元。"
                      "这些资金指标仅描述该保存路径的支付与借款状态。"]
            calls = fixed["selected_candidate_solve_attempt_count"]
            wall = fixed["selected_candidate_total_solve_wall_time_sec"]
            runtime = fixed["selected_path_gurobi_runtime_sec"]
            if calls is not None and wall is not None and runtime is not None:
                lower_bound = "（含未完调用，因此为已记录耗时下界）" if fixed["selected_candidate_wall_time_is_lower_bound"] else ""
                lines.append(f"该最佳F候选记录{calls}次模型调用，调用墙钟合计{wall:.2f}秒{lower_bound}；"
                             f"所选12季度路径的Gurobi Runtime合计{runtime:.2f}秒。"
                             "调用墙钟包含模型构建及已记录失败调用，不是整场搜索耗时或纯Gurobi耗时。")
    if not discount:
        lines = [line for line in lines if not any(text in line for text in ("2000万元ADP只完成", "3000万元ADP使用", "同额度、同利率和数据的ADP", "固定基准首季"))]
        lines = [line.replace("运营/付息缺口", "运营缺口").replace("扣租扣息", "扣租") for line in lines]
        lines.insert(2, "本批贷款不计利息。总利润直接累加12季度实际利润；ADP价值函数训练继续使用季度折扣因子0.99。")
    fs_path(output / "brief_report_zh.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    write_json(output / "analysis_manifest.json", {"no_solver_called": True, "batch_manifest_sha256": sha256(batch_dir / "batch_manifest.json"),
               "script_sha256": sha256(__file__), "files": [{"relative_path": path.name, "sha256": sha256(path)} for path in sorted(fs_path(output).iterdir()) if path.is_file()]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        result = analyze(args.batch_dir, args.output_dir)
        print(result["status"], flush=True)
        return 0 if result["status"] == "completed" else 1
    except Exception as error:
        print(str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
