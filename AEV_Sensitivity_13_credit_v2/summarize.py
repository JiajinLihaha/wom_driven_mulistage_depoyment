"""Summarize current sensitivity results without importing the model or Gurobi."""

import argparse
import csv
import hashlib
import json
import math
import tempfile
from pathlib import Path


PLAN = Path(__file__).resolve().with_name("plan.json")
PARAMETERS = ("credit_yuan", "price", "threshold_pct", "lambda_1", "lambda_2")
TOTAL_FIELDS = (
    "scenario_id", "status", *PARAMETERS, "actual_total_profit_yuan", "actual_total_profit_wan",
    "profit_difference_vs_base_wan", "profit_change_vs_base_pct", "first_fleet", "last_fleet",
    "representative_days_demand", "representative_days_served", "service_rate_pct",
    "served_weighted_price", "final_wom", "final_cash_yuan", "credit_drawn_yuan",
    "remaining_credit_yuan", "selected_phase", "selected_iteration", "complete_train_count",
    "source_records", "reason",
)
QUARTER_FIELDS = (
    "scenario_id", "quarter", "actual_profit_yuan", "cumulative_profit_yuan", "fleet_size",
    "r_new", "r_cont", "total_lease_cost", "total_demand", "total_served", "total_unmet",
    "service_rate_pct", "avg_price", "wom_pre", "wom_post", "wom_o_pre", "wom_o_post",
    "cash_before", "lease_draw", "operating_draw", "credit_draw", "cash_after",
    "outstanding_principal_after", "remaining_credit_after", "selected_phase", "selected_iteration",
)
TABLE_KEYS = {"credit": "credit_wan", "price": "competitor_price", "threshold": "threshold_pct_value"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def same(amount, expected, label):
    require(math.isclose(amount, expected, abs_tol=.01, rel_tol=0), f"{label}不一致")


def fields_match(obj, expected, label):
    for key, value in expected.items():
        require(obj[key] == value, f"{label} 的 {key} 不符")


def percent(n, d):
    return 100 * n / d if d else None


def quarter_rows(rows, scenario, selected):
    """Reconcile net profit and upfront, non-revolving financing in chronological order."""
    require([r["stage"] for r in rows] == list(range(12)), "缺少季度或季度顺序异常")
    quarters = []
    cash = principal = cumulative = 0.
    credit = scenario["credit_yuan"]
    for q, r in enumerate(rows, 1):
        lease, profit = r["total_lease_cost"], r["objective"]
        lease_draw = max(0., lease - cash)
        op_draw = max(0., -(cash + profit + lease_draw))
        draw = lease_draw + op_draw
        for key, expected in (("cash_before", cash), ("remaining_credit_before", credit),
                              ("outstanding_principal_before", principal), ("interest_paid", 0),
                              ("lease_draw", lease_draw), ("operating_draw", op_draw),
                              ("credit_draw", draw), ("total_demand", r["total_served"] + r["total_unmet"])):
            same(r[key], expected, f"Q{q} {key}")
        cash += profit + draw
        credit -= draw
        principal += draw
        cumulative += profit
        same(r["cash_after"], cash, f"Q{q} 期末现金")
        same(r["remaining_credit_after"], credit, f"Q{q} 剩余额度")
        same(r["outstanding_principal_after"], principal, f"Q{q} 未偿本金")
        same(r["cash_after"] - r["outstanding_principal_after"], cumulative, f"Q{q} 资金对账")
        require(min(cash, credit, principal) >= -.01, f"Q{q} 资金为负")
        item = {k: r[k] for k in QUARTER_FIELDS if k in r}
        item.update(scenario_id=scenario["id"], quarter=q, actual_profit_yuan=profit,
                    cumulative_profit_yuan=cumulative,
                    service_rate_pct=percent(r["total_served"], r["total_demand"]), **selected)
        quarters.append(item)
    return quarters


def current_result(results, scenario, model):
    sid = scenario["id"]
    folder = results / sid
    marker = folder / "completion.json"
    exit_path = results / "_launcher" / f"{sid}.exit.json"
    if exit_path.is_file():
        end = read(exit_path)
        require(end["scenario_id"] == sid, "启动器场景编号不符")
        if end["status"] == "failed" or end["returncode"] not in (None, 0):
            return "failed", f"启动器记录失败，返回码 {end['returncode']}"
        require(end["status"] == "completed" and (end["returncode"] == 0 or end.get("recovered") is True),
                "启动器状态与返回码不符")
    if not folder.is_dir():
        return "missing", "未找到本次场景目录"
    state_file = folder / "run_state.json"
    state = read(state_file) if state_file.exists() else {}
    if state.get("status") in ("failed", "error", "interrupted", "aborted"):
        return "failed", f"求解状态为 {state['status']}"
    if not marker.is_file():
        return "incomplete", "尚无完成标记，可能仍在运行或已中断"
    done = read(marker)
    if done.get("status") != "completed":
        return "failed", "场景未成功完成"
    fields_match(done, {"scenario_id": sid, **{k: scenario[k] for k in PARAMETERS}}, "完成记录")
    manifest_path = folder / "run_manifest.json"
    records_path = folder / "run_stage_records.json"
    require(sha(manifest_path) == done["run_manifest_sha256"], "场景清单校验失败")
    require(sha(folder / "adp_best_policy.pkl") == done["checkpoint_sha256"], "最佳策略文件校验失败")
    records_hash = sha(records_path)
    fields_match(done["files_sha256"], {"run_stage_records.json": records_hash,
                                        "run_state.json": sha(state_file)}, "原始结果校验")
    m = read(manifest_path)
    fields_match(m["scenario"], dict(id=sid, credit_limit=scenario["credit_yuan"], p_o=scenario["price"],
                                     **{k: scenario[k] for k in PARAMETERS[2:]}), "场景清单")
    fields_match(m, dict(data_sha256=model["data_sha256"], vfa_variant=model["variant"],
                         profit_reporting_version=model["actual_profit_reporting"]), "模型")
    fields_match(state, dict(status="completed", has_complete_selected_policy=True,
                             successful_train_forward_count=done["complete_train_count"]), "训练状态")
    require(done["complete_train_count"] > 0, "没有完整 ADP 训练轮次")
    raw = read(records_path)
    selected = {key: done[key] for key in ("selected_iteration", "selected_phase")}
    fields_match(raw["selection"], selected, "最终策略")
    same(raw["selection"]["selected_total_profit"], done["actual_total_profit_yuan"], "选择记录总利润")
    quarters = quarter_rows(raw["final_selected"], scenario, selected)
    first, last = quarters[0], quarters[-1]
    profit = last["cumulative_profit_yuan"]
    same(profit, done["actual_total_profit_yuan"], "12 季实际利润合计")
    demand = sum(q["total_demand"] for q in quarters)
    served = sum(q["total_served"] for q in quarters)
    price = sum(q["total_served"] * q["avg_price"] for q in quarters if q["total_served"]) / served if served else None
    records_rel = f"{sid}/run_stage_records.json"
    metrics = dict(actual_total_profit_yuan=profit, actual_total_profit_wan=profit / 10000,
                   first_fleet=first["fleet_size"], last_fleet=last["fleet_size"],
                   representative_days_demand=demand, representative_days_served=served,
                   service_rate_pct=percent(served, demand), served_weighted_price=price,
                   final_wom=last["wom_post"], final_cash_yuan=last["cash_after"],
                   credit_drawn_yuan=last["outstanding_principal_after"],
                   remaining_credit_yuan=last["remaining_credit_after"],
                   complete_train_count=done["complete_train_count"], source_records=records_rel, **selected)
    source = dict(records=records_rel, records_sha256=records_hash, checkpoint=f"{sid}/adp_best_policy.pkl",
                  checkpoint_sha256=done["checkpoint_sha256"], run_manifest_sha256=done["run_manifest_sha256"],
                  completion_sha256=sha(marker), **selected)
    return "completed", (metrics, quarters, source)


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(results, plan_path=PLAN):
    require(results.is_absolute() and results.is_dir(), "请提供已存在的 results 目录的绝对路径")
    plan = read(plan_path)
    scenarios = {s["id"]: s for s in plan["scenarios"]}
    require(len(scenarios) == len(plan["scenarios"]) == 13 and "BASE" in scenarios, "计划必须包含 13 个独立场景")
    totals, quarterly, sources, pending = {}, [], {}, {}
    for sid, scenario in scenarios.items():
        record = dict(scenario_id=sid, **{k: scenario[k] for k in PARAMETERS})
        try:
            status, info = current_result(results, scenario, plan["model"])
            if status == "completed":
                from launcher_support.reuse import validate_saved
                info[2].update(validate_saved(results / sid, scenario))
        except (OSError, ValueError, TypeError, KeyError, IndexError, OverflowError) as exc:
            status, info = "invalid", str(exc)
        record["status"] = status
        if status == "completed":
            metrics, quarters, sources[sid] = info
            record.update(metrics)
            quarterly.extend(quarters)
        else:
            record["reason"] = info
            pending[sid] = dict(status=status, reason=info)
        totals[sid] = record
    base = totals["BASE"].get("actual_total_profit_yuan")
    if base is not None:
        for row in totals.values():
            if row["status"] == "completed":
                delta = row["actual_total_profit_yuan"] - base
                row.update(profit_difference_vs_base_wan=delta / 10000, profit_change_vs_base_pct=percent(delta, abs(base)))
    overview = dict(status="incomplete" if pending else "completed", expected_count=len(scenarios),
                    completed_count=len(sources), pending=pending, plan_sha256=sha(plan_path), sources=sources,
                    notes="仅汇总当前目录。各表基准共用 BASE，未核实场景的结果留空。需求、服务量是代表日计数，价格按服务量加权。")
    out = results / "_summary"
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out, prefix=".write_") as td:
        stage = Path(td)
        write_csv(stage / "scenarios.csv", TOTAL_FIELDS, totals.values())
        write_csv(stage / "quarterly.csv", QUARTER_FIELDS, quarterly)
        for table, column in TABLE_KEYS.items():
            entries = plan["tables"][table]
            require(len(entries) == 5 and sum(e["scenario"] == "BASE" for e in entries) == 1, f"{table} 的档位异常")
            rows = [{column: e["value"], **totals[e["scenario"]]} for e in entries]
            write_csv(stage / f"{table}.csv", (column, *TOTAL_FIELDS), rows)
        for path in stage.glob("*.csv"):
            path.replace(out / path.name)
        report = stage / "summary.json"
        report.write_text(json.dumps(overview, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        report.replace(out / report.name)
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path, help="results 目录的绝对路径")
    results = parser.parse_args().results
    try:
        report = summarize(results)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"汇总未写完，原始结果保留。{exc}\n")
    print(f"已核实 {report['completed_count']}/{report['expected_count']} 个场景。输出目录为 {results / '_summary'}")
    for sid, item in report["pending"].items():
        print(f"{sid} [{item['status']}] {item['reason']}")
    if report["pending"]:
        print("当前仅有部分结果。未核实的档位已留空。")
        raise SystemExit(3)


if __name__ == "__main__":
    main()
