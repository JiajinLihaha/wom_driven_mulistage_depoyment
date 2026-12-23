"""Archive recorded ADP/fixed-fleet results without importing a solver or rerunning a policy."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path


ADP_REL = Path("ParaTestResult/adp_stability_validation_v2/credit10000000_20261010_0029")
FIXED_REL = Path("ParaTestResult/fixed_fleet_search_po10_credit80000000")
DEST_REL = Path("standard_experiment/ample_capital_contrast")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No records for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def close(actual, expected, context, tolerance=0.001):
    if not math.isfinite(actual) or abs(actual - expected) > tolerance:
        raise ValueError(f"{context}: {actual!r} != {expected!r}")


def quarters(records, strategy, credit, p_o, gamma, source_file, adp):
    """Keep raw scalars; reconstruct missing funding/pre-state only from the recorded path."""
    if len(records) != 12:
        raise ValueError("Expected a complete 12-quarter selected trajectory")
    cash, remaining, own_wom, rival_wom = 0.0, credit, 0.0, 0.0
    cumulative, discounted_cumulative = 0.0, 0.0
    rows = []
    for idx, record in enumerate(records):
        expected_stage_index = idx if adp else idx + 1
        if record["stage"] != expected_stage_index:
            raise ValueError("Unexpected quarter numbering/order")
        profit = record["objective" if adp else "current_profit"]
        budget = record["budget" if adp else "budget_before"]
        lease = record["total_lease_cost"]
        close(budget, cash + remaining, f"{strategy} Q{idx+1} available budget")
        draw = max(0.0, -(cash + profit))
        if draw > remaining + 0.001 or lease > budget + 0.001:
            raise ValueError("Recorded selected path is not funding-feasible")
        demand, served, unmet = (record[k] for k in ("total_demand", "total_served", "total_unmet"))
        close(demand, served + unmet, f"{strategy} Q{idx+1} demand balance")
        if adp:
            close(record["cash_before"], cash, "ADP recorded pre cash")
            close(record["remaining_credit_before"], remaining, "ADP recorded pre credit")
            close(record["wom_pre"], own_wom, "ADP own WOM transition")
            close(record["wom_o_pre"], rival_wom, "ADP rival WOM transition")
        else:
            close(record["credit_draw"], draw, "Fixed recorded credit draw")
        cash_after, remaining_after = cash + profit + draw, remaining - draw
        if not adp:
            close(record["cash_after"], cash_after, "Fixed recorded cash after")
            close(record["remaining_credit_after"], remaining_after, "Fixed recorded credit after")
        discounted = profit * gamma ** idx
        cumulative += profit
        discounted_cumulative += discounted
        rows.append({
            "strategy": strategy, "same_capital_comparison_ready": False,
            "credit_limit_yuan": credit, "rival_price": p_o, "reporting_gamma": gamma,
            "stage": idx + 1, "year": idx // 4 + 1, "quarter_in_year": idx % 4 + 1,
            "fleet_vehicles": record["fleet_size" if adp else "fleet"],
            "fleet_new_vehicles": record.get("r_new"), "fleet_renewed_vehicles": record.get("r_cont"),
            "actual_profit_yuan": profit, "actual_profit_wan_yuan": profit / 10000,
            "discounted_profit_yuan": discounted,
            "cumulative_profit_yuan": cumulative, "cumulative_discounted_profit_yuan": discounted_cumulative,
            "avg_price_served_weighted": record["avg_price"],
            "avg_choice_probability": record["avg_choice_prob"],
            "representative_day_demand": demand, "representative_day_served": served,
            "representative_day_unmet": unmet, "service_rate": served / demand if demand else None,
            "own_wom_before": own_wom, "own_wom_after": record["wom_post"],
            "rival_wom_before": rival_wom, "rival_wom_after": record["wom_o_post"],
            "available_budget_before_yuan": budget, "cash_before_yuan": cash,
            "remaining_credit_before_yuan": remaining, "lease_cost_yuan": lease,
            "lease_budget_slack_yuan": budget - lease, "credit_draw_yuan": draw,
            "cash_after_yuan": cash_after, "remaining_credit_after_yuan": remaining_after,
            "available_budget_after_yuan": cash_after + remaining_after,
            "solver_status": record.get("status"), "stage_objective_mip_gap": record.get("mip_gap"),
            "mip_gap_basis": record.get("mip_gap_basis") if adp else "historical_current_profit_objective",
            "stage_proxy_objective_yuan": record.get("proxy_objective"),
            "stage_proxy_bound_yuan": record.get("obj_bound"),
            "solve_time_sec": record["solve_time" if adp else "solve_time_sec"],
            "source_file": source_file, "source_stage_index": record["stage"],
        })
        cash, remaining, own_wom, rival_wom = cash_after, remaining_after, record["wom_post"], record["wom_o_post"]
    return rows


def aggregate(rows, scope, number=None):
    demand = sum(x["representative_day_demand"] for x in rows)
    served = sum(x["representative_day_served"] for x in rows)
    result = {
        "strategy": rows[0]["strategy"], "same_capital_comparison_ready": False,
        "credit_limit_yuan": rows[0]["credit_limit_yuan"], "rival_price": rows[0]["rival_price"],
        "reporting_gamma": rows[0]["reporting_gamma"], "scope": scope,
        "actual_total_profit_yuan": sum(x["actual_profit_yuan"] for x in rows),
        "actual_total_profit_wan_yuan": sum(x["actual_profit_yuan"] for x in rows) / 10000,
        "discounted_total_profit_yuan": sum(x["discounted_profit_yuan"] for x in rows),
        "discounted_total_profit_wan_yuan": sum(x["discounted_profit_yuan"] for x in rows) / 10000,
        "initial_fleet_vehicles": rows[0]["fleet_vehicles"], "final_fleet_vehicles": rows[-1]["fleet_vehicles"],
        "min_fleet_vehicles": min(x["fleet_vehicles"] for x in rows),
        "max_fleet_vehicles": max(x["fleet_vehicles"] for x in rows),
        "representative_day_demand_sum": demand, "representative_day_served_sum": served,
        "representative_day_unmet_sum": sum(x["representative_day_unmet"] for x in rows),
        "demand_weighted_service_rate": served / demand if demand else None,
        "served_weighted_avg_price": sum(x["avg_price_served_weighted"] * x["representative_day_served"] for x in rows) / served if served else None,
        "credit_draw_yuan": sum(x["credit_draw_yuan"] for x in rows),
        "ending_cash_yuan": rows[-1]["cash_after_yuan"],
        "ending_remaining_credit_yuan": rows[-1]["remaining_credit_after_yuan"],
        "ending_own_wom": rows[-1]["own_wom_after"], "ending_rival_wom": rows[-1]["rival_wom_after"],
        "lease_cost_sum_yuan": sum(x["lease_cost_yuan"] for x in rows),
        "min_lease_budget_slack_yuan": min(x["lease_budget_slack_yuan"] for x in rows),
        "selected_path_solve_time_sec": sum(x["solve_time_sec"] for x in rows),
        "max_stage_objective_mip_gap": max(x["stage_objective_mip_gap"] for x in rows),
    }
    if number is not None:
        result["year"] = number
    return result


def verify(archive, check_sources=True):
    manifest = read_json(archive / "archive_manifest.json")
    source_count = 0
    for record in manifest["files"]:
        target = archive / record["relative_path"]
        if sha256(target) != record["sha256"] or target.stat().st_size != record["size_bytes"]:
            raise ValueError(f"Archive file changed: {target}")
        if check_sources and record.get("source_path"):
            if sha256(Path(record["source_path"])) != record["sha256"]:
                raise ValueError(f"Original source changed: {record['source_path']}")
            source_count += 1
    return {"verified_files": len(manifest["files"]), "unchanged_original_files": source_count}


def build(root, output):
    adp_dir, fixed_dir = root / ADP_REL, root / FIXED_REL
    analysis = read_json(adp_dir / "analysis_verified/analysis_summary.json")["new_run"]
    raw = read_json(adp_dir / "run_stage_records.json")
    state, manifest = read_json(adp_dir / "run_state.json"), read_json(adp_dir / "run_manifest.json")
    fixed_search = read_json(fixed_dir / "optimal_fixed_fleet.json")
    best_fleet = int(fixed_search["best_fleet"])
    fixed_selected_rel = Path(f"confirm/F{best_fleet:04d}")
    fixed = read_json(fixed_dir / fixed_selected_rel / "fixed_fleet_summary.json")
    gamma = float(analysis["gamma"])
    for filename, expected_hash in manifest["source_sha256"].items():
        if sha256(adp_dir / "code_snapshot" / filename) != expected_hash:
            raise ValueError(f"Frozen ADP code hash mismatch: {filename}")
    if sha256(adp_dir / "data_snapshot/real_data.npz") != manifest["data_sha256"]:
        raise ValueError("Frozen ADP data hash mismatch")
    if not state["has_complete_selected_policy"] or state["status"] != "completed":
        raise ValueError("Only archive a completed selected ADP policy")
    adp_credit, p_o = (float(manifest["scenario"][x]) for x in ("credit_limit", "p_o"))
    adp_rows = quarters(raw["final_selected"], "adp_v2_credit10000000", adp_credit, p_o, gamma,
                        "adp_credit10000000/run_stage_records.json:final_selected", True)
    fixed_rows = quarters(fixed["stage_metrics"], f"fixed_fleet_F{best_fleet}_credit80000000",
                          fixed["credit_limit"], fixed["p_o"], gamma,
                          f"fixed_fleet_F{best_fleet}_credit80000000/selected/fixed_fleet_summary.json:stage_metrics", False)
    adp_total, fixed_total = aggregate(adp_rows, "12_quarters"), aggregate(fixed_rows, "12_quarters")
    close(adp_total["actual_total_profit_yuan"], raw["selection"]["selected_total_profit"], "ADP selected actual total")
    close(adp_total["discounted_total_profit_yuan"], analysis["final_selected_record"]["discounted_total_profit"], "ADP selected discounted total")
    close(fixed_total["actual_total_profit_yuan"], fixed["three_year_profit"], "Fixed selected actual total")
    close(fixed_total["actual_total_profit_yuan"], fixed_search["best_profit"], "Fixed searched best total")
    for total, funding in ((adp_total, analysis["funding_summary"]), (fixed_total, fixed["funding"])):
        close(total["credit_draw_yuan"], funding["total_draw"], "Total credit draw")
        close(total["ending_cash_yuan"], funding["final_cash"], "Ending cash")
        close(total["ending_remaining_credit_yuan"], funding["final_remaining_credit"], "Ending credit")
    train = [record for record in analysis["records"] if record["phase"] == "train"]
    search_rows = []
    for phase in ("coarse", "refine", "confirm"):
        for result in read_json(fixed_dir / phase / "stage_results.json"):
            stages = result.get("stage_metrics", [])
            search_rows.append({
                "search_phase": phase, "fleet_vehicles": result["fixed_fleet"],
                "credit_limit_yuan": result["credit_limit"], "rival_price": result["p_o"],
                "feasible": result["feasible"], "actual_total_profit_yuan": result.get("three_year_profit"),
                "discounted_total_profit_yuan": sum(x["current_profit"] * gamma ** (x["stage"] - 1) for x in stages) if result["feasible"] and len(stages) == 12 else None,
                "demand_weighted_service_rate": result.get("weighted_service_rate"),
                "final_own_wom": result.get("final_wom"), "final_rival_wom": result.get("final_wom_o"),
                "total_credit_draw_yuan": (result.get("funding") or {}).get("total_draw"),
                "mean_stage_objective_mip_gap": result.get("mean_mip_gap"),
                "selected_path_solve_time_sec": result.get("total_solve_time"),
                "is_selected_fleet": result["fixed_fleet"] == best_fleet,
                "source_file": f"fixed_fleet_F{best_fleet}_credit80000000/search/{phase}/stage_results.json",
            })
    distinct_fleets = set(x["fleet_vehicles"] for x in search_rows)
    distinct_feasible = set(x["fleet_vehicles"] for x in search_rows if x["feasible"])
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing archive: {output}")
    output.mkdir(parents=True)
    copied = {}

    def copy(source, relative):
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha256(source)
        shutil.copy2(source, target)
        if sha256(target) != before or sha256(source) != before:
            raise ValueError(f"Copy integrity failure: {source}")
        copied[target.relative_to(output).as_posix()] = str(source.resolve())

    for source in sorted(adp_dir.iterdir()):
        if source.is_file():
            copy(source, Path("adp_credit10000000") / source.name)
    for folder in ("analysis_verified", "code_snapshot", "data_snapshot", "tool_snapshot"):
        for source in sorted((adp_dir / folder).rglob("*")):
            if source.is_file() and "__pycache__" not in source.parts:
                copy(source, Path("adp_credit10000000") / source.relative_to(adp_dir))
    fixed_archive = Path(f"fixed_fleet_F{best_fleet}_credit80000000")
    for name in ("optimal_fixed_fleet.json", "experiment_config.json", "run_stdout.log"):
        copy(fixed_dir / name, fixed_archive / "search" / name)
    for phase in ("coarse", "refine", "confirm"):
        copy(fixed_dir / phase / "stage_results.json", fixed_archive / "search" / phase / "stage_results.json")
    for source in sorted((fixed_dir / fixed_selected_rel).iterdir()):
        if source.is_file():
            copy(source, fixed_archive / "selected" / source.name)
    copy(Path(__file__).resolve(), Path("tools") / Path(__file__).name)
    write_csv(output / "quarterly_metrics.csv", adp_rows + fixed_rows)
    write_csv(output / "scenario_summary.csv", [adp_total, fixed_total])
    annual = [aggregate([x for x in rows if x["year"] == year], "year", year)
              for rows in (adp_rows, fixed_rows) for year in (1, 2, 3)]
    write_csv(output / "annual_metrics.csv", annual)
    training_rows = [{
        "strategy": "adp_v2_credit10000000", "iteration": record["iteration"],
        "actual_total_profit_yuan": record["total_profit"],
        "discounted_total_profit_yuan": record["discounted_total_profit"],
        "running_best_profit_yuan": record["running_best_profit"],
        "drawdown_from_running_best_yuan": record["drawdown_from_running_best"],
        "first_quarter_fleet_vehicles": record["stages"][0]["fleet"],
        "is_final_selected_iteration": record["iteration"] == raw["selection"]["selected_iteration"],
        "wall_time_seconds": record["wall_time_seconds"],
        "source_file": "adp_credit10000000/run_stage_records.json:logs",
    } for record in train]
    write_csv(output / "adp_training_iterations.csv", training_rows)
    write_csv(output / "fixed_fleet_search.csv", search_rows)
    metadata = {
        "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "archive_name": "ample_capital_contrast", "same_capital_comparison_ready": False,
        "capital_conditions_equal": adp_credit == fixed["credit_limit"],
        "comparison_status": "different_credit_limits_ADP_funding_constraints_near_binding",
        "comparison_note_zh": "文件夹沿用用户指定名称；ADP信用1000万元且早期租赁预算接近绑定，固定车队信用8000万元。当前支持描述性并列，不构成同等充足资金的受控对照。",
        "adp": {
            "source_directory": str(adp_dir.resolve()), "credit_limit_yuan": adp_credit,
            "selected_training_iteration": raw["selection"]["selected_iteration"],
            "selection": raw["selection"], "training_iterations": len(train),
            "training_stop": analysis["training_stop"], "elapsed_seconds": state["elapsed_seconds"],
            "model_calls_including_MILP_and_LP": state["solve_count"],
            "code_sha256": manifest["source_sha256"], "data_sha256": manifest["data_sha256"],
            "capital_constraint_slack_q2_to_q6_yuan": [x["lease_budget_slack_yuan"] for x in adp_rows[1:6]],
            "pkl_contents_note": "最佳第6轮含价格、OD需求矩阵与StageRecord；OD不是服务流，未完整保存调度流。",
            "diagnostic_rollout_candidate_is_official_result": False,
        },
        "fixed": {
            "source_directory": str(fixed_dir.resolve()), "credit_limit_yuan": fixed["credit_limit"],
            "selected_fleet": best_fleet, "different_fleets_scanned": len(distinct_fleets),
            "different_feasible_fleets": len(distinct_feasible), "recorded_search_rows": len(search_rows),
            "selection_scope": "highest_recorded_profit_in_coarse_refine_confirm_scan",
            "pricing_policy": "per_quarter_current_profit_maximization_without_VF_or_WOM_reward",
            "global_optimum_certified": False, "historical_code_sha256": None, "historical_data_sha256": None,
            "price_matrix_and_vehicle_flows_saved": False,
            "discounted_profit_provenance": "recomputed_from_recorded_quarter_profits_using_common_reporting_gamma_0.99",
        },
        "reporting": {
            "gamma": gamma, "stage_index": "1 through 12", "money_unit": "CNY_yuan",
            "wom_authoritative_source": "original_final_selected_records_not_rounded_analysis_wom_o_post",
            "avg_price": "served_trip_weighted_unit_time_price_not_total_trip_fare",
            "counts": "representative_day_counts_for_each_quarter; their sum is not a three_year_total_trip_count",
            "annual_discounting": "uses_global_quarter_exponent_stage_minus_one; does_not_restart_each_year",
            "missing_fields": "null_in_JSON_or_blank_in_CSV; never_imputed_as_zero",
            "stage_gap": "bound_on_corresponding_stage_objective_not_entire_dynamic_policy_profit",
        },
        "recommended_next_step_zh": "先冻结此版并完成研究对照口径。需要正式充足资金对照时另行确认同额度、同版本结果；不自动重跑。后续斜率、候选保存和续租组成改进先做有限验收。",
    }
    write_json(output / "comparison_metadata.json", metadata)
    dictionaries = []
    descriptions = {
        "strategy": "策略标识，含资金条件", "same_capital_comparison_ready": "当前为False，不能解释为同额度算法收益对照",
        "rival_price": "竞争方固定价格10，本方价格仍逐OD/时段优化", "reporting_gamma": "共同报告折扣因子0.99；固定结果为重算",
        "stage": "统一1—12；原ADP索引0—11，固定索引1—12", "stage_objective_mip_gap": "对应阶段求解目标的相对Gap，不是12季度实际利润误差界",
        "stage_proxy_objective_yuan": "ADP含价值函数/WOM奖励的阶段代理目标，不能替代纯利润",
        "avg_price_served_weighted": "代表日按服务人次加权的单位时间价格；不是OD需求均价或平均行程总价",
        "served_weighted_avg_price": "跨季度以代表日服务量加权原季度均价",
        "demand_weighted_service_rate": "代表日服务量之和/代表日需求量之和，非季度服务率简单平均",
        "service_rate": "本季度代表日服务量/需求量", "source_file": "归档内的相对来源文件及JSON记录区域",
        "source_stage_index": "原始记录中的季度索引", "solver_status": "固定历史记录缺失，留空",
        "own_wom_before": "本方季度初口碑；固定由前期末值重构", "rival_wom_before": "竞争方季度初口碑；固定由前期末值重构",
        "own_wom_after": "原始记录本方季度末口碑", "rival_wom_after": "原始记录竞争方季度末口碑，保留全部精度",
        "cash_before_yuan": "季度初现金；按前一期资金账户滚动重构并核对",
        "available_budget_before_yuan": "季度初现金+剩余可提授信；租赁成本必须不超过此值",
        "lease_budget_slack_yuan": "季度初可用预算-本季度实际租赁成本",
        "cash_after_yuan": "包括提款；不等于累计利润", "ending_cash_yuan": "包括提款；不等于累计利润",
        "scope": "汇总区间：12_quarters或year", "selected_path_solve_time_sec": "所选路径逐季求解时间之和；不等于完整训练/搜索耗时",
        "representative_day_demand_sum": "各季度代表日需求计数之和，不是三年需求总人次",
        "representative_day_served_sum": "各季度代表日服务计数之和，不是三年服务总人次",
        "representative_day_unmet_sum": "各季度代表日未服务计数之和，不是三年未服务总人次",
        "is_final_selected_iteration": "正式导出策略所对应训练轮，不是最后训练轮",
        "search_phase": "粗搜/细搜/整数确认；同一规模可能跨阶段重复", "feasible": "原始搜索记录标记的可行性",
    }
    seen = set()
    for filename, rows in (("quarterly_metrics.csv", adp_rows), ("scenario_summary.csv", [adp_total]),
                           ("annual_metrics.csv", annual), ("adp_training_iterations.csv", training_rows),
                           ("fixed_fleet_search.csv", search_rows)):
        for column in rows[0]:
            key = (filename, column)
            if key in seen:
                continue
            seen.add(key)
            unit = "yuan" if column.endswith("_yuan") and not column.endswith("_wan_yuan") else "wan_yuan" if column.endswith("_wan_yuan") else "vehicles" if column.endswith("_vehicles") else "seconds" if column.endswith("_sec") or column.endswith("_seconds") else "fraction" if "rate" in column and "strategy" != column or "probability" in column or "gap" in column and "basis" not in column else ""
            desc = descriptions.get(column)
            if desc is None:
                if "discounted" in column and "profit" in column:
                    desc = "原始季度纯利润按gamma^(季度序号-1)折扣后累加；年度仍使用全期指数"
                elif "profit" in column and "proxy" not in column:
                    desc = "实际经营纯利润（含租赁成本，不含提款、价值函数或WOM奖励）或由其重算的汇总"
                elif column.startswith("representative_day_"):
                    desc = "本季度64时段代表日计数；未乘季度90天"
                elif column in ("fleet_new_vehicles", "fleet_renewed_vehicles"):
                    desc = "ADP原始新租/续租车辆数；固定历史未记录时留空"
                elif "credit" in column:
                    desc = "授信/提款资金字段，按记录或资金账户滚动重构；不是利润"
                else:
                    desc = "对应原始记录字段或逐季度汇总，口径见comparison_metadata.json与README.md"
            dictionaries.append({"file": filename, "column": column, "unit": unit, "description_zh": desc})
    write_csv(output / "field_dictionary.csv", dictionaries)
    readme = f"""# ADP与固定车队结果归档

已冻结本次ADP正式第6轮策略，并归档历史固定车队搜索最佳 **{best_fleet}辆** 的结果。原始实验目录保留不动，本次只复制、整理、核对，没有调用求解器。

**当前两份结果资金条件不同。** ADP信用额度1000万元，早期部署仍接近租赁预算边界；固定车队信用额度8000万元。文件夹沿用指定名称 `ample_capital_contrast`，不表示两份结果已经构成同等充足资金对照。

| 项目 | ADP v2 | 固定车队搜索最佳 |
| --- | ---: | ---: |
| 信用额度（万元） | 1000 | 8000 |
| 实际总利润（万元） | {adp_total['actual_total_profit_wan_yuan']:.4f} | {fixed_total['actual_total_profit_wan_yuan']:.4f} |
| 0.99折扣利润（万元） | {adp_total['discounted_total_profit_wan_yuan']:.4f} | {fixed_total['discounted_total_profit_wan_yuan']:.4f} |
| 初期/末期车队（辆） | {adp_rows[0]['fleet_vehicles']}/{adp_rows[-1]['fleet_vehicles']} | {best_fleet}/{best_fleet} |
| 需求加权服务率 | {adp_total['demand_weighted_service_rate']:.4%} | {fixed_total['demand_weighted_service_rate']:.4%} |
| 累计提款（万元） | {adp_total['credit_draw_yuan']/10000:.4f} | {fixed_total['credit_draw_yuan']/10000:.4f} |
| 最小租赁预算余量（万元） | {adp_total['min_lease_budget_slack_yuan']/10000:.4f} | {fixed_total['min_lease_budget_slack_yuan']/10000:.4f} |

固定车队的823为现有扫描最高，不是832，也没有全整数规模/全期定价全局最优证明。扫描{len(distinct_fleets)}种规模，{len(distinct_feasible)}种记录为可行；确认范围810—830。固定车队本方价格逐期、逐OD/时段按即期利润优化，不含VF或WOM奖励；`rival_price=10`是竞争方价格。

## 绘图文件

- `quarterly_metrics.csv`：24行，两个策略各12季度。车队、纯利润、折扣/累计利润、价格、双方口碑、需求与服务、现金/授信/租赁预算余量、阶段求解质量。
- `scenario_summary.csv`：2行总量指标；`annual_metrics.csv`：6行年度汇总。
- `adp_training_iterations.csv`：13轮原始训练利润及历史最优回撤。正式策略来自第6轮，不是最后第13轮。
- `fixed_fleet_search.csv`：{len(search_rows)}条分阶段搜索记录，同规模可能重复，绘制利润—规模曲线时保留搜索阶段或按规模显式去重。
- `field_dictionary.csv`：逐表字段、单位与定义；`comparison_metadata.json`：选择来源、资金条件、代码/数据指纹及比较限制。

CSV使用UTF-8 BOM，Excel/Python/R可直接读取；金额默认元，`*_wan_yuan`为万元；比例是0—1，季度统一1—12。空白代表未记录或不适用，不能填成0。累计利润不包含提款；现金包含提款。年度折扣不重新从0开始。

需求、服务、未服务是每季度64时段的**代表日计数**，没有乘90天；跨季度计数之和不是三年实际总人次。加权服务率=服务之和/需求之和；价格按服务量加权，单位是模型单位时间价格，不是平均行程总价。

季度WOM取原始 `run_stage_records.json:final_selected`，避免已分析JSON中竞争方WOM四位小数的覆盖。ADP价格/OD需求矩阵保留于原始pkl；OD不是服务流，完整车辆调度流未保存。固定历史仅保存标量、季度CSV和日志，没有完整价格矩阵与历史代码/数据哈希。

## 原始文件

- `adp_credit10000000/`：最佳策略pkl、训练xlsx、全季度记录、价值函数/回放/诊断/日志、冻结代码和数据，以及 `analysis_verified/` 中中文报告、指标和已有图。
- `fixed_fleet_F{best_fleet}_credit80000000/selected/`：823季度CSV、完整标量JSON、控制台日志。
- `fixed_fleet_F{best_fleet}_credit80000000/search/`：原实验配置、最佳规模选择、搜索日志及粗搜/细搜/确认三份完整汇总JSON。
- `archive_manifest.json`：原始绝对来源、复制文件与整理文件的SHA256；`verification.json`：利润/资金/计数核对。

复制的历史报告保留其原有链接，仍指向保留的原实验目录。资金字段与竞争WOM精度的统一绘图以本目录CSV为准。

## 当前结论与下一步

这版可以作为“信用1000万元、12季度ADP”的阶段性结果，先推进案例说明和图表。后期回撤仍存在，保留历史最优不证明价值函数收敛。回放267辆的高利润候选仅作诊断证据，缺完整策略记录，未替换正式结果，也未事后扣减续租组成冗余增加利润。

正式“充足资金ADP与固定车队”受控对照尚需同额度、同冻结版本核验。仅用当前两份结果不能把利润差归因于动态部署或训练修复。固定823已记录路径的预算余量较大，但本次ADP第2—6季度仅约1.17—2.45万元。当前不启动额外完整训练。

后续优化限于完整回放候选保存、活动段排序/投影失真与续租组成的小规模验收，再决定是否需要限定对照；一般非凹PWL仍暂缓。

归档脚本为项目 `scripts/organize_ample_capital_contrast.py`，副本保留在 `tools/`。默认拒绝覆盖已存在文件夹；可在项目根目录执行 `python scripts/organize_ample_capital_contrast.py --verify-only` 只读重验指纹。
"""
    (output / "README.md").write_text(readme, encoding="utf-8")
    verification = {
        "quarterly_rows": len(adp_rows + fixed_rows), "scenario_rows": 2, "annual_rows": len(annual),
        "training_rows": len(training_rows), "fixed_search_rows": len(search_rows),
        "checks": {"quarter_order_and_completeness": True, "pure_profit_totals_match_original": True,
                   "ADP_discounted_profit_matches_verified_original": True, "funding_roll_forward_matches_recorded": True,
                   "demand_equals_served_plus_unmet": True, "lease_cost_within_available_budget": True,
                   "frozen_ADP_code_and_data_match_run_manifest": True,
                   "original_rival_WOM_precision_preserved": True},
        "adp_actual_total_profit_yuan": adp_total["actual_total_profit_yuan"],
        "fixed_actual_total_profit_yuan": fixed_total["actual_total_profit_yuan"],
        "same_capital_comparison_ready": False, "no_solver_called": True,
    }
    write_json(output / "verification.json", verification)
    inventory = [{"relative_path": source.relative_to(output).as_posix(), "size_bytes": source.stat().st_size,
                  "sha256": sha256(source), "kind": "copied_original" if source.relative_to(output).as_posix() in copied else "derived",
                  "source_path": copied.get(source.relative_to(output).as_posix())}
                 for source in sorted(output.rglob("*")) if source.is_file()]
    write_json(output / "archive_manifest.json", {"schema_version": 1, "created_utc": metadata["created_utc"],
                                                "source_directories": [str(adp_dir.resolve()), str(fixed_dir.resolve())],
                                                "source_outputs_preserved": True, "files": inventory})
    return {"output_directory": str(output), **verify(output), **verification}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = (args.output_dir or root / DEST_REL).resolve()
    if not output.is_relative_to(root / "standard_experiment"):
        raise ValueError("Archive target must remain inside project standard_experiment")
    result = verify(output) if args.verify_only else build(root, output)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
