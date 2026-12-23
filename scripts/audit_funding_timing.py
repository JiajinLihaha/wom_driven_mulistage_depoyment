"""Read-only two-event financing replay: lease first, operating net cash flow later."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def replay(records, credit, name, adp=False):
    cash = net_cash = total = net_total = 0.0
    remaining = net_remaining = float(credit)
    rows = []
    for stage, record in enumerate(records, 1):
        profit = float(record["objective" if adp else "current_profit"])
        lease = float(record["total_lease_cost"])
        operating = profit + lease  # original profit already deducts lease exactly once
        before, net_before = cash, net_cash
        budget_before = cash + remaining
        if abs(budget_before - record["budget" if adp else "budget_before"]) > 0.001:
            raise ValueError("Replayed available budget differs from original trajectory")
        lease_draw = max(0.0, lease - cash)
        if lease_draw > remaining + 0.001:
            raise ValueError("Cannot fund opening lease payment")
        cash += lease_draw - lease
        remaining -= lease_draw
        operating_draw = max(0.0, -(cash + operating))
        if operating_draw > remaining + 0.001:
            raise ValueError("Cannot fund operating-net shortfall")
        cash += operating + operating_draw
        remaining -= operating_draw
        total += lease_draw + operating_draw
        net_draw = max(0.0, -(net_cash + profit))
        net_cash += profit + net_draw
        net_remaining -= net_draw
        net_total += net_draw
        difference = cash + remaining - net_cash - net_remaining
        if abs(difference) > 0.001:
            raise ValueError("Available budgets no longer match")
        rows.append({
            "strategy": name, "stage": stage, "credit_limit_yuan": credit,
            "original_actual_profit_yuan": profit, "lease_cost_yuan": lease,
            "operating_profit_before_lease_yuan": operating,
            "legacy_cash_before_yuan": net_before, "legacy_net_draw_yuan": net_draw,
            "legacy_cumulative_net_draw_yuan": net_total,
            "legacy_cash_after_yuan": net_cash, "legacy_remaining_credit_after_yuan": net_remaining,
            "lease_first_cash_before_yuan": before, "opening_lease_draw_yuan": lease_draw,
            "operating_net_shortfall_draw_yuan": operating_draw,
            "lease_first_total_stage_draw_yuan": lease_draw + operating_draw,
            "lease_first_cumulative_draw_yuan": total,
            "lease_first_cash_after_yuan": cash, "lease_first_remaining_credit_after_yuan": remaining,
            "available_budget_before_yuan": budget_before,
            "available_budget_after_yuan": cash + remaining,
            "available_budget_difference_between_methods_yuan": difference,
        })
    return rows, {
        "strategy": name, "credit_limit_yuan": credit,
        "actual_total_profit_yuan": sum(r["original_actual_profit_yuan"] for r in rows),
        "legacy_cumulative_net_draw_yuan": net_total, "legacy_final_cash_yuan": net_cash,
        "legacy_final_remaining_credit_yuan": net_remaining,
        "lease_first_cumulative_draw_yuan": total, "lease_first_final_cash_yuan": cash,
        "lease_first_final_remaining_credit_yuan": remaining,
        "lease_first_credit_usage_rate": total / credit,
        "max_budget_difference_yuan": max(abs(r["available_budget_difference_between_methods_yuan"]) for r in rows),
        "all_recorded_operating_profits_before_lease_positive": all(r["operating_profit_before_lease_yuan"] > 0 for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project_root.resolve()
    adp_path = root / "ParaTestResult/adp_stability_validation_v2/credit10000000_20261010_0029/run_stage_records.json"
    fixed_path = root / "ParaTestResult/fixed_fleet_search_po10_credit80000000/confirm/F0823/fixed_fleet_summary.json"
    adp = load(adp_path)
    fixed = load(fixed_path)
    rows_a, summary_a = replay(adp["final_selected"], 10000000.0, "adp_v2_best6_credit10000000", True)
    rows_f, summary_f = replay(fixed["stage_metrics"], fixed["credit_limit"], "fixed_F823_credit80000000")
    # Independent hand-calculated example: operating loss, positive operating surplus, then cash-funded lease.
    example = [{"current_profit": -120., "total_lease_cost": 100., "budget_before": 1000.},
               {"current_profit": 20., "total_lease_cost": 80., "budget_before": 880.},
               {"current_profit": -20., "total_lease_cost": 70., "budget_before": 900.}]
    example_rows, _ = replay(example, 1000., "illustrative_units")
    assert [r["lease_first_total_stage_draw_yuan"] for r in example_rows] == [120., 80., 0.]
    assert [r["lease_first_cash_after_yuan"] for r in example_rows] == [0., 100., 80.]
    output = root / "standard_experiment/ample_capital_contrast/funding_timing_audit_20261010"
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite audit: {output}")
    output.mkdir(parents=True)
    with (output / "quarterly_funding_timing.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows_a[0]))
        writer.writeheader()
        writer.writerows(rows_a + rows_f)
    report = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "quarter_start_lease_payment_then_aggregate_operating_net_cash_flow",
        "assumptions": {"interest": False, "repayment": False, "revolving_credit": False,
                        "initial_cash_yuan": 0.0, "intra_quarter_cash_flow_peak_modelled": False},
        "core_funding_implementation_changed": False, "no_solver_called": True,
        "original_outputs_unchanged": True,
        "sources": [{"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                    for path in (adp_path, fixed_path)],
        "summaries": [summary_a, summary_f],
        "adp_formal_selection": adp["selection"],
        "interpretation": "Legacy net-deficit draws are not the gross borrowing needed to pay the opening lease. Available-budget and profit trajectories remain equal under the stated assumptions. No claim of complete intra-quarter liquidity feasibility.",
    }
    (output / "funding_timing_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    note = f"""# 租金先支付的融资时序核对

当前 `funding.py:104` 在季度末按含租金的净利润填补缺口，没有记录先付租金的实际借款。租金已包含在净利润内，重算时不能再重复扣成本。

本次只读重放季度初先付租金、随后结算扣租前运营净现金流，继续采用不计息、不还本金、不循环额度。核心代码、原实验及原归档没有改动，也未调用求解器。

| 指标（万元） | ADP原净缺口账法 | ADP先付租金 | 固定823原净缺口账法 | 固定823先付租金 |
| --- | ---: | ---: | ---: | ---: |
| 累计提款 | {summary_a['legacy_cumulative_net_draw_yuan']/10000:.4f} | {summary_a['lease_first_cumulative_draw_yuan']/10000:.4f} | {summary_f['legacy_cumulative_net_draw_yuan']/10000:.4f} | {summary_f['lease_first_cumulative_draw_yuan']/10000:.4f} |
| 末剩余额度 | {summary_a['legacy_final_remaining_credit_yuan']/10000:.4f} | {summary_a['lease_first_final_remaining_credit_yuan']/10000:.4f} | {summary_f['legacy_final_remaining_credit_yuan']/10000:.4f} | {summary_f['lease_first_final_remaining_credit_yuan']/10000:.4f} |
| 末现金 | {summary_a['legacy_final_cash_yuan']/10000:.4f} | {summary_a['lease_first_final_cash_yuan']/10000:.4f} | {summary_f['legacy_final_cash_yuan']/10000:.4f} | {summary_f['lease_first_final_cash_yuan']/10000:.4f} |

ADP第一季度租金467.1万元、扣租前运营盈利132.1297万元，先付租金需借467.1万元，不能抵消季度内随后才取得的盈利。第二季度期初现金132.1297万元，租金662.58万元，新增提款530.4503万元。第三、四季度仍新增约1.0144和0.2677万元。扣租前运营利润在本次12季度都为正，前两季度净亏损来自租金超过运营盈利。

现有程序默认盈利留存、不还本金，下一季度先用现金，现金不足再提款，已借额度不恢复。两种账法均满足下一期“现金+未提款额度”=本期预算+净利润，所以现有模型的所选车队、价格、口碑及利润不会仅因记账拆分而必然改变。不能据此延伸到计息、还款、独立债务约束等新模型。

`quarterly_funding_timing.csv` 含24条季度记录，金额单位元，同时保留原净缺口与先付租金的现金、提款和余额；`funding_timing_summary.json` 保存来源指纹和假设。父目录原始指标仍对应旧账法；解释租金预付融资需求时以本次核对为准。

该核对只含两个资金节点，没有逐日/逐时收入和调度、电费支付顺序，不能证明完整季度内流动性可行性。后续实现应统一修改前向、Rollout、固定车队、融资重放和导出，再做离线/微型验收；不要直接改被冻结实验的旧结果。
"""
    (output / "README.md").write_text(note, encoding="utf-8")
    print(json.dumps({"output_directory": str(output), "summaries": report["summaries"],
                      "row_count": len(rows_a + rows_f)}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
