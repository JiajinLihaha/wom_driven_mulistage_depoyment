"""Offline tables for the Chengdu demand tests. No training code or solver imports."""
from __future__ import annotations

import csv
from collections import defaultdict
from math import fsum, isclose, sqrt
from pathlib import Path
from statistics import fmean, stdev


RANDOM = ("R05", "R10", "R20", "R30")
SHOCKS = tuple(f"S{q:02d}{sign}" for q in (2, 6, 10) for sign in ("p", "m"))
SCENARIOS = ("base", *RANDOM, *SHOCKS)
PAPER_PROFIT = 87_029_214.075
# Two-sided 95% confidence intervals, t(0.975, sample size - 1).
T_CRITICAL = {50: 2.009575234489209, 100: 1.9842169515086827}


def _csv(path: Path, records: list[dict]) -> None:
    if not records:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _mean(rows, field):
    values = [r[field] for r in rows if r[field] is not None]
    return fmean(values) if values else None


def _diff(value, base):
    return value - base if value is not None and base is not None else None


def _pct(value, base):
    return 100 * (value - base) / base if value is not None and base else None


def _service(rows):
    """Use integer counts, ignore quarters with no demand in the sign test."""
    demand = sum(round(r["total_demand"]) for r in rows)
    served = sum(round(r["total_served"]) for r in rows)
    active = sum(round(r["total_demand"]) > 0 for r in rows)
    negative = sum(20 * round(r["total_served"]) < 17 * round(r["total_demand"]) for r in rows)
    return {
        "service_rate": served / demand if demand else None,
        "positive_demand_quarters": active,
        "negative_feedback_quarters": negative,
        "negative_feedback_rate": negative / active if active else None,
    }


def _relative(row):
    return row["wom_post"] - row["wom_o_post"]


def _totals(path, base_profit):
    profit = fsum(r["current_profit"] for r in path)
    served = fsum(r["total_served"] for r in path)
    fare_sum = fsum(r["total_served"] * r["avg_price"] for r in path if r["total_served"])
    return {
        **{key: path[0][key] for key in ("path_id", "scenario", "replicate")},
        "total_profit_yuan": profit,
        "profit_delta_yuan": _diff(profit, base_profit),
        "profit_change_pct": _pct(profit, base_profit),
        "draw_yuan": path[-1]["cumulative_draw"],
        "lease_yuan": fsum(r["total_lease_cost"] for r in path),
        "peak_fleet": max(r["fleet_size"] for r in path),
        "representative_demand": fsum(r["total_demand"] for r in path),
        "representative_served": served,
        "representative_unmet": fsum(r["total_unmet"] for r in path),
        **_service(path),
        "service_weighted_price": fare_sum / served if served else None,
        "terminal_wom": path[-1]["wom_post"],
        "terminal_rival_wom": path[-1]["wom_o_post"],
        "terminal_relative_wom": _relative(path[-1]),
    }


def _summary(scenario, totals, base_profit, replications):
    profits = sorted(row["total_profit_yuan"] for row in totals)
    n = len(profits)
    mean = fmean(profits) if n else None
    sd = stdev(profits) if n > 1 else None
    full_sample = scenario in RANDOM and n == replications
    half = T_CRITICAL[n] * sd / sqrt(n) if full_sample else None
    active = sum(r["positive_demand_quarters"] for r in totals)
    negative = sum(r["negative_feedback_quarters"] for r in totals)
    return {
        "scenario": scenario,
        "complete_paths": n,
        "expected_paths": 1 if scenario == "base" else replications,
        "mean_profit_yuan": mean,
        "mean_profit_delta_yuan": _diff(mean, base_profit),
        "mean_profit_change_pct": _pct(mean, base_profit),
        "profit_sd_yuan": sd,
        "mean_profit_ci95_low_yuan": mean - half if half is not None else None,
        "mean_profit_ci95_high_yuan": mean + half if half is not None else None,
        "lower_cvar10_yuan": fmean(profits[:n // 10]) if full_sample else None,
        "mean_draw_yuan": _mean(totals, "draw_yuan"),
        "mean_service_rate": _mean(totals, "service_rate"),
        "mean_terminal_wom": _mean(totals, "terminal_wom"),
        "mean_terminal_rival_wom": _mean(totals, "terminal_rival_wom"),
        "mean_terminal_relative_wom": _mean(totals, "terminal_relative_wom"),
        "positive_demand_quarters": active,
        "negative_feedback_quarters": negative,
        "negative_feedback_rate": negative / active if active else None,
    }


def _shocks(paths, base):
    """Keep pre-shock differences visible even if a solver picks another incumbent."""
    records = []
    for scenario in SHOCKS:
        if not (base and paths[scenario]):
            continue
        path = paths[scenario][0]
        i = int(scenario[1:3]) - 1
        r, b = path[i], base[i]
        delta = [a["current_profit"] - ref["current_profit"] for a, ref in zip(path, base)]
        same_prefix = all(
            isclose(p[k], ref[k], abs_tol=tol, rel_tol=0)
            for p, ref in zip(path[:i], base[:i])
            for k, tol in (("current_profit", .01), ("fleet_size", 0),
                           ("wom_post", 1e-8), ("wom_o_post", 1e-8),
                           ("cash_after", .01), ("remaining_credit_after", .01))
        )
        records.append({
            "scenario": scenario,
            "shock_quarter": i + 1,
            "shock_pct": round((r["factor"] - 1) * 100, 6),
            "matched_prefix_and_leases": same_prefix and all(r[k] == b[k] for k in ("r_new", "r_cont")),
            "pre_shock_delta_yuan": fsum(delta[:i]),
            "direct_delta_yuan": delta[i],
            "subsequent_delta_yuan": fsum(delta[i + 1:]),
            "next_two_delta_yuan": fsum(delta[i + 1:i + 3]),
            "total_delta_yuan": fsum(delta),
            "kappa_delta_at_shock": r["kappa"] - b["kappa"],
            "service_rate_delta_at_shock": _diff(_service([r])["service_rate"], _service([b])["service_rate"]),
            "relative_wom_delta_at_shock": _relative(r) - _relative(b),
            "terminal_relative_wom_delta": _relative(path[-1]) - _relative(base[-1]),
        })
    return records


def _quarterly(paths, base):
    records = []
    for scenario in SCENARIOS:
        cumulative = 0.0
        reference = 0.0 if base else None
        for i, stages in enumerate(zip(*paths[scenario])):
            profit = _mean(stages, "current_profit")
            gap = fmean(_relative(r) for r in stages)
            cumulative += profit
            if base:
                reference += base[i]["current_profit"]
            prices = [r["avg_price"] for r in stages if r["total_served"]]
            records.append({
                "scenario": scenario, "quarter": i + 1, "complete_paths": len(stages),
                "mean_factor": _mean(stages, "factor"),
                "mean_profit_yuan": profit, "mean_cumulative_profit_yuan": cumulative,
                "profit_delta_yuan": _diff(profit, base[i]["current_profit"] if base else None),
                "cumulative_profit_delta_yuan": _diff(cumulative, reference),
                "mean_relative_wom": gap,
                "relative_wom_delta": _diff(gap, _relative(base[i]) if base else None),
                "mean_service_rate": _mean([_service([r]) for r in stages], "service_rate"),
                "mean_service_weighted_price": fmean(prices) if prices else None,
                **{f"mean_{k}": _mean(stages, k) for k in (
                    "fleet_size", "r_new", "r_cont", "total_demand", "total_served",
                    "total_unmet", "wom_post", "wom_o_post", "cumulative_draw")},
            })
    return records


def _display(value, scale=1, digits=3):
    return "—" if value is None else f"{value * scale:.{digits}f}"


def _markdown(coverage, summary, shocks):
    num = sum(r["complete_paths"] for r in coverage)
    expected = sum(r["expected_paths"] for r in coverage)
    replications = summary[1]["expected_paths"]
    base = summary[0]["mean_profit_yuan"]
    lines = [
        "# ADP-Full 需求稳健性检验", "",
        f"已纳入 {num}/{expected} 条完整的 12 季路径。"
        + ("" if num == expected else "**结果未齐，仅描述已完成路径。** 缺失编号见 05_coverage.csv，原因需核对运行日志。"),
        "",
        "各季先按预测值锁定新租和续租数量，再按实际潜在需求重新定价和调度。"
        "各路径沿用基准第 6 轮策略，仅用执行结果更新车队、资金和双方口碑。",
        "",
        "金额单位为百万元，CSV 中金额单位为元。总利润为 12 季实际利润之和。"
        "差值均以本次零扰动路径为参照。"
        + (f"零扰动总利润为 {base / 1e6:.6f} 百万元，与原第 6 轮相差 {base - PAPER_PROFIT:+,.2f} 元。"
           if base is not None else "**缺少零扰动路径，无法计算相对变化。**"),
        "", "## 随机需求波动", "",
        "| 幅度 | 路径数 | 平均利润 | 较基准变动 % | 标准差 | 均值 95% 区间 | 最差 10% 均值 | 服务率 % | 期末口碑差 | 负反馈频率 % |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in summary:
        label = "基准" if r["scenario"] == "base" else f"±{int(r['scenario'][1:])}%"
        ci = "—" if r["mean_profit_ci95_low_yuan"] is None else (
            f"{r['mean_profit_ci95_low_yuan'] / 1e6:.3f} 至 {r['mean_profit_ci95_high_yuan'] / 1e6:.3f}")
        cells = [
            label, str(r["complete_paths"]), _display(r["mean_profit_yuan"], 1e-6),
            _display(r["mean_profit_change_pct"]), _display(r["profit_sd_yuan"], 1e-6), ci,
            _display(r["lower_cvar10_yuan"], 1e-6), _display(r["mean_service_rate"], 100),
            _display(r["mean_terminal_relative_wom"]), _display(r["negative_feedback_rate"], 100),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "同编号路径在四档共用标准化随机数。固定训练结果和设定的扰动分布后，"
        f"各档均值区间用 {replications} 条独立路径的样本标准差和自由度为 {replications - 1} 的 t 分布估算。"
        f"最差 10% 均值取利润最低的 {replications // 10} 条路径的平均利润。"
        "样本未齐的档位不报告区间或尾部均值。扰动幅度是仿真假设。",
        "",
        "先用各路径 12 个代表日的总服务量除以总需求量，再对路径取平均。"
        "负反馈频率为有平台需求的季度中服务率严格低于 85% 的占比。口碑差为本方减竞争方。",
        "", "## 单季需求冲击", "",
        "| 冲击 | 冲击前利润差 | 当季利润差 | 后续全部利润差 | 其中后两季 | 全期利润差 | 期末口碑差变化 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in shocks:
        cells = [f"Q{r['shock_quarter']} {r['shock_pct']:+.0f}%"]
        cells += [_display(r[k + "_delta_yuan"], 1e-6)
                  for k in ("pre_shock", "direct", "subsequent", "next_two", "total")]
        cells.append(_display(r["terminal_relative_wom_delta"]))
        lines.append("| " + " | ".join(cells) + " |")
    if len(shocks) < 6:
        lines.extend(["", f"6 种冲击中可与零扰动路径比较的有 {len(shocks)} 种。"])
    unmatched = [r["scenario"] for r in shocks if not r["matched_prefix_and_leases"]]
    if unmatched:
        lines.extend(["", f"**请核对 {'、'.join(unmatched)}**。冲击前轨迹或当季租赁数与基准不一致，不能将差异全部归因于冲击。"])
    lines.extend([
        "",
        "后两季指冲击后的两个完整季度，已计入后续全部利润差。各时点市场规模不同，"
        "后续差异可能由口碑、资金和车队共同传递。",
        "",
        "01_path_totals.csv 提供逐路径结果，02_random_summary.csv 汇总随机场景，"
        "03_shock_effects.csv 分解单季冲击，04_quarterly.csv 提供季度均值与相对基准的轨迹。"
        "CSV 的 rate 字段为比例，pct 字段为百分数。", "",
    ])
    return "\n".join(lines)


def generate_report(output_dir: Path, rows: list[dict], *, replications: int = 100) -> None:
    """Export one fresh analysis directory from completed, flattened execution records."""
    if not isinstance(replications, int) or replications not in T_CRITICAL:
        raise ValueError("replications must be 50 or 100")
    random_ids = range(1, replications + 1)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for r in rows:
        key = (r["scenario"], int(r["replicate"]))
        if key[0] not in SCENARIOS or key[1] not in (random_ids if key[0] in RANDOM else (0,)):
            raise ValueError(f"Unknown scenario or replication {key}")
        groups[key].append(r)

    paths = {scenario: [] for scenario in SCENARIOS}
    coverage = []
    for scenario in SCENARIOS:
        expected = random_ids if scenario in RANDOM else (0,)
        missing = []
        for j in expected:
            path = sorted(groups.get((scenario, j), []), key=lambda r: r["quarter"])
            if not path:
                missing.append(str(j))
                continue
            if [r["quarter"] for r in path] != list(range(1, 13)) or len({r["path_id"] for r in path}) != 1:
                raise ValueError(f"Invalid 12-quarter path for {scenario}, replicate {j}")
            paths[scenario].append(path)
        coverage.append({
            "scenario": scenario, "expected_paths": len(expected), "complete_paths": len(paths[scenario]),
            "missing_replicates": " ".join(missing),
        })

    base = paths["base"][0] if paths["base"] else None
    base_profit = fsum(r["current_profit"] for r in base) if base else None
    totals = {s: [_totals(p, base_profit) for p in paths[s]] for s in SCENARIOS}
    summary = [_summary(s, totals[s], base_profit, replications) for s in ("base", *RANDOM)]
    shocks = _shocks(paths, base)
    _csv(output_dir / "01_path_totals.csv", [row for group in totals.values() for row in group])
    _csv(output_dir / "02_random_summary.csv", summary)
    _csv(output_dir / "03_shock_effects.csv", shocks)
    _csv(output_dir / "04_quarterly.csv", _quarterly(paths, base))
    _csv(output_dir / "05_coverage.csv", coverage)
    with (output_dir / "README.md").open("x", encoding="utf-8") as report:
        report.write(_markdown(coverage, summary, shocks))
