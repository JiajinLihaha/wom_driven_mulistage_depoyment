"""Verify the five selected trajectories and compare their realized profits, without a solver."""
import argparse
import csv
import hashlib
import json
import math
import time
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
BATCH = PROJECT / "ParaTestResult" / "vfs261203"
VARIANTS = {2: "single_no_linear", 3: "indexed_no_linear", 5: "single_demand", 6: "indexed_full"}
NAMES = {1: "贪心", 2: "单条车队曲线", 3: "口碑索引车队曲线",
         5: "单条车队曲线＋需求口碑项", 6: "完整方法"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_source(batch):
    plan = read_json(batch / "batch_manifest.json")
    for rel, expected in plan["frozen_sha256"].items():
        if digest(batch / rel) != expected:
            raise ValueError(f"Changed input: {rel}")
    data = batch / "c/data"
    demand = read_json(data / "demand_manifest.json")
    if (demand["matched_cells"] != 6400 or demand["demand_total"] != 280001
            or digest(data / "source.xlsx") != demand["source_sha256"]
            or digest(data / "real_data.npz") != demand["data_sha256"]
            or plan["data_sha256"] != demand["data_sha256"]):
        raise ValueError("Demand source mismatch")
    for group, variant in VARIANTS.items():
        folder = f"g{group}"
        manifest_path = batch / folder / "run_manifest.json"
        manifest = read_json(manifest_path)
        if (manifest["data_sha256"] != demand["data_sha256"] or manifest["vfa_variant"] != variant
                or digest(manifest_path) != plan["run_manifest_sha256"][folder]
                or manifest["source_sha256"] != plan["source_sha256"]):
            raise ValueError(f"Inconsistent group {group} inputs")
        with (batch / folder / "solve_calls.jsonl").open(encoding="utf-8-sig") as ledger:
            for line in ledger:
                if json.loads(line)["kind"] != "MILP":
                    raise ValueError(f"Unexpected standalone LP in group {group}")
    return demand


def close(actual, expected, label):
    if not math.isclose(actual, expected, abs_tol=0.01, rel_tol=1e-10):
        raise ValueError(f"{label}: {actual} <> {expected}")


def csv_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify_trajectory(rows):
    if [r["stage"] for r in rows] != list(range(12)) or rows[0]["fleet_size"] < 1:
        raise ValueError("Invalid horizon or initial fleet")
    cash, credit, principal, own, rival = 0.0, 30_000_000.0, 0.0, 0.0, 0.0
    profit = 0.0
    for row in rows:
        close(row["wom_pre"], own, "opening WOM")
        close(row["wom_o_pre"], rival, "opening competitor WOM")
        close(row["cash_before"], cash, "opening cash")
        close(row["remaining_credit_before"], credit, "opening credit")
        close(row["outstanding_principal_before"], principal, "opening debt")
        close(row["lease_draw"], max(row["total_lease_cost"] - cash, 0), "upfront rent")
        close(row["total_demand"], row["total_served"] + row["total_unmet"], "demand")
        close(row["interest_paid"], 0, "interest")
        close(row["objective"], row["operating_profit_before_lease"] - row["total_lease_cost"], "actual profit")
        draw = row["credit_draw"]
        close(draw, row["lease_draw"] + row["operating_draw"], "draws")
        cash += row["objective"] + draw
        credit -= draw
        principal += draw
        profit += row["objective"]
        own, rival = row["wom_post"], row["wom_o_post"]
        close(row["cash_after"], cash, "closing cash")
        close(row["remaining_credit_after"], credit, "closing credit")
        close(row["outstanding_principal_after"], principal, "closing debt")
        if min(cash, credit, draw) < -0.01 or row["financing_version"] != "lease_upfront_no_interest_v1":
            raise ValueError("Financial feasibility or version mismatch")
    close(cash - principal, profit, "terminal reconciliation")
    return profit


def summarize(group, directory):
    raw = read_json(directory / "run_stage_records.json")
    state = read_json(directory / "run_state.json")
    manifest = read_json(directory / "run_manifest.json")
    if state["status"] != "completed" or not state["has_complete_selected_policy"]:
        raise ValueError(f"Group {group} has not finished normally")
    if not raw["wom_feedback_enabled"] or raw["model_variant"] != "wom_feedback_on_v1":
        raise ValueError("Real WOM feedback is required")
    if group in VARIANTS and manifest["vfa_variant"] != VARIANTS[group]:
        raise ValueError(f"Incorrect model for group {group}")
    select = raw["selection"]
    close(select["financing"]["credit_limit"], 30_000_000, "credit limit")
    close(manifest["configuration"]["P_O"], 10, "competitor price")
    close(manifest["configuration"]["GAMMA"], .99, "training gamma")
    trained = [f for f in raw["forwards"] if f["phase_label"] == "train"]
    greedy = next(f for f in raw["forwards"] if f["phase_label"] == "greedy_init")
    for f in raw["forwards"]:
        close(verify_trajectory(f["stage_records"]), f["total_profit"], f["label"])
        for row in f["stage_records"]:
            if f is greedy and abs(row["wom_marginal_value"]) > 1e-8:
                raise ValueError("Explicit linear term during greedy policy")
            if group in (2, 3) and abs(row["wom_marginal_value"]) > 1e-8:
                raise ValueError(f"Unexpected explicit reputation coefficient in group {group}")
            if group == 5 and abs(row["wom_base_marginal"]) > 1e-8:
                raise ValueError("Single-curve group used cross-bin value")
    stages = greedy["stage_records"] if group == 1 else raw["final_selected"]
    total = verify_trajectory(stages)
    if group != 1:
        close(total, select["selected_total_profit"], "selected")
        close(total, max(f["total_profit"] for f in raw["forwards"]), "best forward")
        if not any(f["stage_records"] == stages for f in raw["forwards"]):
            raise ValueError("Selected trajectory has no matching full evaluation")
    training = [] if group == 1 else [
        {"group": group, "iteration": f["iteration"], "profit_yuan": f["total_profit"],
         "q1_fleet": f["stage_records"][0]["fleet_size"], "q2_fleet": f["stage_records"][1]["fleet_size"],
         "positive_cross_bin_quarters": sum(r["wom_base_marginal"] > 1e-8 for r in f["stage_records"])}
        for f in trained
    ]
    served = sum(r["total_served"] for r in stages)
    demand = sum(r["total_demand"] for r in stages)
    peak, drawdown = -math.inf, 0
    for rec in training:
        peak = max(peak, rec["profit_yuan"])
        drawdown = max(drawdown, peak - rec["profit_yuan"])
    stop = state.get("training_stop_diagnostic") or {}
    summary = dict(group=group, method=NAMES[group], profit_yuan=total,
                   selected_iteration=0 if group == 1 else select["selected_iteration"],
                   selected_phase="greedy_init" if group == 1 else select["selected_phase"],
                   complete_train_iterations=len(training), max_train_drawdown_yuan=drawdown if training else None,
                   last_train_profit_yuan=training[-1]["profit_yuan"] if training else None,
                   first_fleet=stages[0]["fleet_size"], final_fleet=stages[-1]["fleet_size"],
                   second_fleet=stages[1]["fleet_size"],
                   positive_cross_bin_quarters=sum(r["wom_base_marginal"] > 1e-8 for r in stages),
                   positive_demand_quarters=sum(r["wom_demand_marginal"] > 1e-8 for r in stages),
                   final_wom=stages[-1]["wom_post"], service_rate=served/demand if demand else None,
                   service_weighted_price=sum(r["total_served"]*r["avg_price"] for r in stages)/served if served else None,
                   total_draw_yuan=stages[-1]["cumulative_credit_draw"],
                   elapsed_seconds=None if group == 1 else state["elapsed_seconds"],
                   solve_entries=None if group == 1 else state["solve_entry_attempt_count"],
                   stop_reason=None if group == 1 else stop.get("reason"),
                   failed_forwards=None if group == 1 else state.get("failed_forward_count"),
                   selected_max_stage_proxy_gap=max(r["mip_gap"] for r in stages if r.get("mip_gap") is not None))
    quarter = [dict(group=group, quarter=r["stage"]+1, profit_yuan=r["objective"],
                    fleet=r["fleet_size"], price_per_15min=r["avg_price"],
                    representative_day_demand=r["total_demand"], representative_day_served=r["total_served"],
                    wom_pre=r["wom_pre"], wom_post=r["wom_post"], wom_o_post=r["wom_o_post"],
                    cross_bin_marginal=r["wom_base_marginal"], demand_marginal=r["wom_demand_marginal"],
                    adjacent_ready=r["wom_adjacent_bins_ready"], wom_bin=r["wom_bin"],
                    linear_coefficient=r["wom_marginal_value"], credit_draw_yuan=r["credit_draw"],
                    remaining_credit_yuan=r["remaining_credit_after"], cash_after_yuan=r["cash_after"])
               for r in stages]
    return summary, quarter, training


def write_report(output, totals, differences, quarters):
    checks_path = output / "comparison_checks.json"
    # Only the reviewed trajectories below support the batch-specific narrative.
    reviewed = digest(output / "source_sha256.json") == "2a8da5848e65bfd621a049664da6f9ab17cc54c1954c79a4e1ad3f53f4920664"
    checks = read_json(checks_path) if reviewed and checks_path.exists() else None
    lines = ["# 车队价值函数五组对照", "",
             "同一场景，12 个季度，额度 3000 万元，竞争价 10 元/15 分钟。"
             "五组均使用新需求表（代表日潜在需求合计 280,001）和真实口碑反馈。"
             "季度初先付租金，贷款零利息。利润为 12 季度实际净利润直接相加。",
             "", "| 组别 | 方法 | 总利润（万元） | 首季车队 | 第二季车队 | 履约率 | 最佳轮 / 完整训练轮 | 训练运行小时 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for g, t in totals.items():
        iteration = f"{t['selected_iteration']} / {t['complete_train_iterations']}" if g != 1 else "贪心初始化"
        if t["selected_phase"] != "train" and g != 1:
            source = "最终重评" if t["selected_phase"] == "final_eval_candidate" else "贪心初始化"
            iteration = f"{source} / {t['complete_train_iterations']}"
        elapsed = f"{t['elapsed_seconds']/3600:.2f}" if g != 1 else "与第 6 组共享"
        lines.append(f"| {g} | {NAMES[g]} | {t['profit_yuan']/1e4:,.2f} | {t['first_fleet']} | "
                     f"{t['second_fleet']} | {t['service_rate']:.1%} | {iteration} | {elapsed} |")
    if checks and checks["effective_use"]["6"]["nonzero_cross_bin_terms_in_train"] == 0:
        lines.extend(["", "本场景第 5 组利润最高。单条曲线和口碑索引曲线加入下一季需求估值后，"
                      "实际净利润分别提高 361.38 万元和 299.00 万元。"
                      "按口碑分箱带来的利润变化方向不一致，两次差异的绝对值都小于 0.3%。"
                      "单次场景结果尚不能说明分箱有稳定增益。"])
    lines.extend(["", "## 各组实际利润差额", "",
                  "| 比较 | 解释 | 利润差（万元） | 相对基线 |", "|---|---|---:|---:|"])
    meanings = ["单条车队曲线相对贪心", "无线性口碑项时，按期初口碑选车队曲线",
                "共用车队曲线时，计入下一季新增需求价值", "有口碑索引时计入完整线性口碑项",
                "有线性口碑项时，按期初口碑选车队曲线", "完整方法相对贪心"]
    for row, meaning in zip(differences, meanings):
        pct = row["relative_difference_pct"]
        shown = f"{pct:+.2f}%" if pct is not None else "基准非正"
        lines.append(f"| {row['group']} 减 {row['reference']} | {meaning} | "
                     f"{row['profit_difference_yuan']/1e4:+,.2f} | {shown} |")
    lines.extend(["", "## 同用单条车队曲线时，下一季需求估值怎样影响决策", "",
                  "| 指标 | 第 2 组 | 第 5 组 |", "|---|---:|---:|"])
    paths = [[r for r in quarters if r["group"] == g] for g in (2, 5)]
    def service_price(year):
        return (sum(r["price_per_15min"] * r["representative_day_served"] for r in year)
                / sum(r["representative_day_served"] for r in year))
    for label, values in [
        ("首季车队（辆）", [str(s[0]["fleet"]) for s in paths]),
        ("第一年服务量加权均价（元/15 分钟）", [f"{service_price(s[:4]):.2f}" for s in paths]),
        ("第一年末本方口碑", [f"{s[3]['wom_post']:.2f}" for s in paths]),
        ("第一年实际净利润（万元）", [f"{sum(r['profit_yuan'] for r in s[:4])/1e4:,.2f}" for s in paths]),
        ("第二年实际净利润（万元）", [f"{sum(r['profit_yuan'] for r in s[4:8])/1e4:,.2f}" for s in paths]),
        ("第三年实际净利润（万元）", [f"{sum(r['profit_yuan'] for r in s[8:])/1e4:,.2f}" for s in paths]),
    ]:
        lines.append(f"| {label} | {values[0]} | {values[1]} |")
    if checks:
        info = checks["effective_use"]
        lines.extend(["", "## 分箱如何影响了这次实验", "",
                      f"四组首次校准的 {checks['common_calibration_A_samples']} 个共同样本逐点核对一致。"
                      "每个季度的各箱从同一条回放曲线出发。四个训练组最终的首季和第二季车队均为 128 辆、246 辆。", "",
                      f"第 3、6 组的训练前向中，分别有 {info['3']['interpolated_decisions']} 次和 "
                      f"{info['6']['interpolated_decisions']} 次决策同时使用边界两侧的曲线。"
                      "但同一季度在不同训练轮次进入过不同口碑箱的情况较少。"
                      "第 3 组仅在第 7、8 季出现，第 6 组仅在第 7 季出现。", "",
                      "第 6 组第 7 季的第二次全网格校准落在编号 3 的箱。第 8 轮局部回放才为编号 4 的箱取得独立样本。"
                      "那次回放使用采样前的系数，之后到训练停止都未再刷新第 7 季。"
                      "因此训练中没有一次在重新估计系数时同时具备满足条件的两侧样本。"
                      "这次可以观察分箱曲线的效果，无法测出跨箱差分项本身的利润贡献。", "",
                      "两对比较在首轮第 3 季就有细微决策差别。当季期初资金、双方口碑、车队规模和口碑系数分别相同，"
                      "第 3 组比第 2 组少 1,710 元，第 6 组比第 5 组多 810 元。"
                      "此时尚未按箱分开训练，等价曲线的不同模型表达和求解容差可能影响决策路径。"
                      "不能把最终的小额差异全部归因于分箱学习。", "",
                      "## 运行与核验", "",
                      f"并行批次耗时 {checks['elapsed_hours']:.2f} 小时。逐组核验最优完整前向记录、季度实际利润、资金、"
                      "口碑更新、回放残余目标和选中方案，另逐项核对汇总表与 60 条季度记录。"
                      "独立 LP 调用为零。7 次求解触及单次时限且有可行解，均未出现在选中轨迹中。", "",
                      "第 2、3 组各发生一次求解日志写入权限错误。第 2 组第 3561 次调用缺结束事件，"
                      "已用第 10 轮首季记录核对，缺失的整次调用耗时无法精确还原。"
                      "第 3 组第 939 次调用缺开始事件，返回记录与首次校准第 3 季固定 40 辆后的第 4 季回放一致。"
                      "两处均保留原文件，未补造日志。"])
    lines.extend(["", "## 统计口径", "",
                  "第 3 组与第 2 组都没有显式口碑项，可直接比较按口碑区分车队曲线的策略表现。"
                  "第 6 组与第 5 组的比较还允许第 6 组使用相邻区间的信息。"
                  f"第 6 组选中轨迹中，下一季新增需求估值为正的有 {totals[6]['positive_demand_quarters']} 季，"
                  f"跨箱估值为正的有 {totals[6]['positive_cross_bin_quarters']} 季。", "",
                  "本批次四个训练组都从新需求重新求解。第 1 组取第 6 组在训练前新求得的 12 季度贪心轨迹。"
                  "各训练组使用完整回放初始化，同一季度各口碑箱共享起始曲线，后续按实际访问学习。"
                  "各组按实际总利润保留最佳完整轨迹。"
                  "训练限额和收益平台停止均只描述本场景下的学习过程。"
                  "各组运行小时为各自从初始化到最终导出的实测时间，包含并行资源竞争。"
                  "履约率按各季度代表日的服务量合计除以需求量合计。"
                  "需求分布和训练方法同时变化，跨批利润差无法单独衡量算法改进。", "",
                  "五组汇总见 five_groups.csv，逐季决策与财务见 quarterly.csv，"
                  "各轮完整训练利润见 training.csv，差额原值见 profit_differences.csv。"])
    (output / "results_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, default=BATCH)
    parser.add_argument("--wait", action="store_true", help="wait for the four workers in this batch")
    args = parser.parse_args()
    terminal = args.batch / "batch_exit.json"
    if args.wait:
        while not terminal.is_file():
            time.sleep(30)
    if not read_json(terminal)["all_completed"]:
        raise RuntimeError("A group requires review; check worker_exit.json and run_state.json")
    demand = validate_source(args.batch)
    totals, quarters, training = {}, [], []
    sources = {"input": demand, "greedy_source": "g6/greedy_init", "batch": digest(args.batch / "batch_manifest.json")}
    for group in NAMES:
        directory = args.batch / ("g6" if group == 1 else f"g{group}")
        total, quarter, train = summarize(group, directory)
        totals[group] = total
        quarters.extend(quarter)
        training.extend(train)
        sources[str(group)] = {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                               for name in ["run_stage_records.json", "run_manifest.json", "run_state.json"]}
    differences = []
    for left, right in [(2,1), (3,2), (5,2), (6,3), (6,5), (6,1)]:
        diff = totals[left]["profit_yuan"] - totals[right]["profit_yuan"]
        differences.append(dict(group=left, reference=right, profit_difference_yuan=diff,
                                relative_difference_pct=100*diff/totals[right]["profit_yuan"]
                                if totals[right]["profit_yuan"] > 0 else None))
    output = args.batch / "analysis"
    output.mkdir(exist_ok=True)
    csv_rows(output / "five_groups.csv", list(totals.values()))
    csv_rows(output / "quarterly.csv", quarters)
    csv_rows(output / "training.csv", training)
    csv_rows(output / "profit_differences.csv", differences)
    (output / "source_sha256.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    write_report(output, totals, differences, quarters)
    print(json.dumps(list(totals.values()), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
