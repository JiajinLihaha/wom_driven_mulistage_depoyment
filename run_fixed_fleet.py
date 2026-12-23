"""固定车队规模基线实验（信用额度融资口径，实验一新增版本）。

融资口径（与 ADP 侧 funding.FundingAccount 完全一致）：
    总融资额度从第1阶段起全部可用，初始现金为0；每阶段喂给优化器的
    initial_budget = 现金 + 剩余额度（因此额度从一开始就能撑大车队上限，
    不是只在出现现金缺口时才兜底）；季度初先提款支付租金，季度末
    收付运营净现金流，现金不足时再补提款。不计利息、不还本金、
    不恢复已使用额度；总利润直接累加各阶段实际利润。

与旧版本的关键区别：
  - 旧版本按固定车队规模缩放 E_GIVE 并额外增加“元/车/阶段”注资，
    车队越大自动获得越多资金——不适合做"相同资金"的公平搜索。
  - 新版本要求显式传入 --credit-limit，同一次搜索中的所有候选车队
    使用完全相同的信用额度，不再按车队规模联动。

用法（单次运行一组候选车队）：
    python run_fixed_fleet.py --credit-limit 125000000 --fleet-values 700,750,800,850,900,950,1000

配套的自动三步搜索（粗扫→细化→确认）见 search_optimal_fixed_fleet.py。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import math
from pathlib import Path

# CLI价格须在 config/model 导入前生效，避免输出场景标签与实际需求
# 参数不一致。搜索入口已在导入本模块前设置 P_O。
if __name__ == "__main__":
    early_parser = argparse.ArgumentParser(add_help=False)
    early_parser.add_argument("--p-o", type=float, default=10.0)
    early_args, _ = early_parser.parse_known_args()
    os.environ["P_O"] = str(early_args.p_o)
else:
    os.environ.setdefault("P_O", "10.0")

import numpy as np

from config import (
    N_STAGES, GAMMA, P_O as CONFIG_P_O, LOAN_ANNUAL_INTEREST_RATE, LOAN_PERIODS_PER_YEAR,
    LOAN_PERIOD_INTEREST_RATE, FUNDING_TIMING_VERSION, PROFIT_REPORTING_VERSION, stage_label,
)
from demand import DemandModel
from funding import FundingAccount
from load_data import load_data, generate_data, DATA_PATH
from model import StageOptimizer
from network import TSEN
from fixed_capital_common import fixed_market_profile, fixed_market_tag


def financing_profile() -> dict:
    """所有融资结果与缓存必须携带的口径标识。"""
    return {
        "funding_timing_version": FUNDING_TIMING_VERSION,
        "loan_annual_interest_rate": LOAN_ANNUAL_INTEREST_RATE,
        "loan_periods_per_year": LOAN_PERIODS_PER_YEAR,
        "loan_period_interest_rate": LOAN_PERIOD_INTEREST_RATE,
        "interest_timing": "none" if LOAN_ANNUAL_INTEREST_RATE == 0 else "quarter_end_on_opening_principal_plus_lease_draw",
        "principal_repayment": False,
        "revolving_credit": False,
        "gamma": GAMMA,
        "value_function_gamma": GAMMA,
        "gamma_usage": "value_function_training_only",
        "profit_reporting_version": PROFIT_REPORTING_VERSION,
        "selection_metric": "stage_profit_sum",
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parent / name).read_bytes()).hexdigest()
            for name in (
                "config.py", "funding.py", "model.py", "demand.py", "network.py",
                "load_data.py", "value_function.py", "profit_reporting.py", "run_fixed_fleet.py", "data/real_data.npz",
            ) if (Path(__file__).resolve().parent / name).is_file()
        },
    }


def parse_fleet_values(raw: str) -> list[int]:
    values = sorted(set(int(x.strip()) for x in raw.split(",") if x.strip()))
    if not values or any(v <= 0 for v in values):
        raise ValueError("--fleet-values 必须是逗号分隔的正整数")
    return values


def weighted_average_price(tsen: TSEN, result: dict) -> float:
    served_total = float(result["total_served"])
    if served_total <= 1e-9:
        return 0.0
    weighted = 0.0
    flows = result["flows"]
    prices = result["prices"]
    for aid in tsen.service_arcs:
        served = float(flows[aid])
        if served <= 1e-9:
            continue
        arc = tsen.arcs[aid]
        weighted += float(prices[arc.origin, arc.dest, arc.time_start]) * served
    return weighted / served_total


def run_one(
    fleet: int,
    output_root: Path,
    credit_limit: float,
    p_o: float,
) -> dict:
    """在给定信用额度下，对固定车队规模 fleet 跑完 12 个阶段。"""
    if not math.isfinite(credit_limit) or credit_limit <= 0:
        raise ValueError("credit_limit 必须为有限正数")
    if not math.isfinite(p_o) or abs(float(p_o) - CONFIG_P_O) > 1e-9:
        raise ValueError("p_o 与已加载模型参数不一致；须在新进程导入模型前设置 P_O")
    run_dir = output_root / f"F{fleet:04d}"
    # 拒绝覆盖旧结果；搜索入口负责明确验证同版本结果的复用。
    run_dir.mkdir(parents=True, exist_ok=False)
    data = load_data(DATA_PATH) if Path(DATA_PATH).exists() else generate_data(DATA_PATH)
    tsen = TSEN(data["tau"])
    dm = DemandModel(data)

    account = FundingAccount.new(
        credit_limit=credit_limit,
        annual_interest_rate=LOAN_ANNUAL_INTEREST_RATE,
        periods_per_year=LOAN_PERIODS_PER_YEAR,
    )
    prev_fleet = 0
    total_profit = 0.0
    stage_rows: list[dict] = []

    # 将本次固定车队实验的 IIS 诊断文件写入独立的 F 结果目录，
    # 避免不同车队/场景之间覆盖同名 stage_X_infeasible.ilp。
    os.environ["IIS_OUTPUT_DIR"] = str(run_dir)
    log_path = run_dir / "console_output.log"

    with log_path.open("w", encoding="utf-8") as log:
        def emit(msg: str = ""):
            print(msg)
            log.write(msg + "\n")

        emit("=" * 72)
        emit(f"固定车队实验（先付租金/无息） | p_o={p_o} | F_fixed={fleet} | 总额度={credit_limit:,.0f}")
        emit("总利润=各季度实际利润直接累加；固定车队逐期按即期利润定价")
        emit("=" * 72)

        for stage in range(N_STAGES):
            dm.compute_bass_diffusion(stage)
            budget = account.available_budget
            optimizer = StageOptimizer(
                tsen=tsen,
                stage=stage,
                initial_budget=budget,
                prev_fleet=prev_fleet,
                **account.optimizer_kwargs,
            )
            result = optimizer.solve(
                od_upper=dm.UN.copy(),
                wom=dm.wom,
                wom_o=dm.wom_o,
                stage_vf=None,
                gamma=GAMMA,
                fixed_fleet=fleet,
                wom_marginal_value=0.0,
            )
            if result is None:
                emit(f"未取得可行解：{stage_label(stage)}，F={fleet}，可用预算={budget:.2f}"
                     f"（现金={account.cash:.2f}，剩余额度={account.remaining_credit:.2f}）")
                summary = {
                    "fixed_fleet": fleet,
                    "p_o": p_o,
                    "credit_limit": credit_limit,
                    "financing_profile": financing_profile(),
                    "market_profile": fixed_market_profile(),
                    "profit_reporting_version": PROFIT_REPORTING_VERSION,
                    "feasible": False,
                    "status_tag": ("unresolved" if optimizer.is_fleet_budget_feasible(fleet)
                                   else "budget_precheck_infeasible"),
                    "failed_stage": stage + 1,
                    "three_year_profit": None,
                    "stage_metrics": stage_rows,
                    "funding": account.summary(),
                }
                (run_dir / "fixed_fleet_summary.json").write_text(
                    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                return summary

            current_profit = float(result["current_profit"])
            total_profit += current_profit
            avg_price = weighted_average_price(tsen, result)
            total_demand = float(np.sum(result["od"]))
            served = float(result["total_served"])
            unmet = float(result["total_unmet"])

            lease_cost = float(result["total_lease_cost"])
            draw = account.settle(
                float(result["profit_before_interest"]),
                stage_idx=stage, lease_cost=lease_cost,
            )
            event = account.draw_log[-1]
            if not np.isclose(current_profit, event.profit, atol=1e-5, rtol=1e-10):
                raise ValueError("优化器实际利润与融资结算不一致，拒绝保存混合口径结果")

            stage_rows.append({
                "stage": stage + 1,
                "stage_label": stage_label(stage),
                "budget_before": budget,
                "credit_draw": draw,
                "lease_draw": event.lease_draw,
                "operating_draw": event.operating_draw,
                "cash_before": event.cash_before,
                "cash_after_lease": event.cash_after_lease,
                "remaining_credit_before": event.remaining_credit_before,
                "outstanding_principal_before": event.outstanding_principal_before,
                "outstanding_principal_after": event.outstanding_principal_after,
                "fleet": int(result["fleet_size"]),
                "current_profit": current_profit,
                "profit_before_interest": event.profit_before_interest,
                "operating_profit_before_lease": event.operating_profit_before_lease,
                "interest_paid": event.interest_paid,
                "total_lease_cost": lease_cost,
                "total_demand": total_demand,
                "total_served": served,
                "total_unmet": unmet,
                "service_rate": served / total_demand if total_demand > 1e-9 else 0.0,
                "avg_price": avg_price,
                "avg_choice_prob": float(result["avg_choice_prob"]),
                "wom_post": float(result["wom_post"]),
                "wom_o_post": float(result["wom_o_post"]),
                "mip_gap": float(result["mip_gap"]),
                "solve_time_sec": float(result["solve_time_sec"]),
                "cash_after": account.cash,
                "remaining_credit_after": account.remaining_credit,
            })

            emit(
                f"{stage_label(stage)} | 可用预算={budget:.2f} | F={result['fleet_size']} | "
                f"实际profit={current_profit:.2f} | 租金提款={event.lease_draw:.2f} | "
                f"季末提款={event.operating_draw:.2f} | "
                f"本金={account.outstanding_principal:.2f} | served={served:.0f} | unmet={unmet:.0f} | "
                f"choice_prob={result['avg_choice_prob']:.2%} | "
                f"WOM={result['wom_post']:.4f} | price={avg_price:.2f} | "
                f"现金后={account.cash:.2f} | 剩余额度={account.remaining_credit:.2f}"
            )

            dm.wom = float(result["wom_post"])
            dm.wom_o = float(result["wom_o_post"])
            prev_fleet = fleet

    final = stage_rows[-1]
    funding_summary = account.summary()
    summary = {
        "fixed_fleet": fleet,
        "p_o": p_o,
        "credit_limit": credit_limit,
        "financing_profile": financing_profile(),
        "market_profile": fixed_market_profile(),
        "profit_reporting_version": PROFIT_REPORTING_VERSION,
        "feasible": True,
        "status_tag": "completed_feasible",
        "three_year_profit": total_profit,
        "total_profit_before_interest": sum(row["profit_before_interest"] for row in stage_rows),
        "total_interest_paid": sum(row["interest_paid"] for row in stage_rows),
        "final_wom": final["wom_post"],
        "final_wom_o": final["wom_o_post"],
        "total_served": sum(x["total_served"] for x in stage_rows),
        "total_unmet": sum(x["total_unmet"] for x in stage_rows),
        "total_demand": sum(x["total_demand"] for x in stage_rows),
        "weighted_service_rate": (
            sum(x["total_served"] for x in stage_rows)
            / sum(x["total_demand"] for x in stage_rows)
            if sum(x["total_demand"] for x in stage_rows) > 1e-9 else 0.0
        ),
        "mean_service_rate": float(np.mean([x["service_rate"] for x in stage_rows])),
        "final_choice_prob": float(final["avg_choice_prob"]),
        "mean_mip_gap": float(np.mean([x["mip_gap"] for x in stage_rows])),
        "total_solve_time": sum(x["solve_time_sec"] for x in stage_rows),
        "funding": funding_summary,
        "stage_metrics": stage_rows,
    }
    (run_dir / "fixed_fleet_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (run_dir / "fixed_fleet_stage_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(stage_rows[0].keys()))
        writer.writeheader()
        writer.writerows(stage_rows)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="固定车队基线实验（信用额度口径）")
    parser.add_argument("--credit-limit", type=float, required=True,
                         help="本次搜索使用的总融资额度（元），同一批候选车队共用同一额度")
    parser.add_argument("--fleet-values", required=True,
                         help="逗号分隔的固定车队候选规模，如 700,750,800,850,900,950,1000")
    parser.add_argument("--p-o", type=float, default=10.0)
    parser.add_argument("--output-dir", default=None,
                         help="新结果目录；默认目录包含融资版本和利率，拒绝覆盖已有输出")
    args = parser.parse_args()

    fleets = parse_fleet_values(args.fleet_values)
    if not math.isfinite(args.credit_limit) or args.credit_limit <= 0:
        raise ValueError("--credit-limit 必须为正数")

    output_root = Path(
        args.output_dir or (
            f"ParaTestResult/{fixed_market_tag()}/fixed_fleet_po{args.p_o:g}_credit{int(args.credit_limit)}_"
            f"{FUNDING_TIMING_VERSION}_annual{LOAN_ANNUAL_INTEREST_RATE:g}"
        )
    )
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"结果目录已有内容，请使用新目录：{output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "experiment_config.json").write_text(
        json.dumps({
            "p_o": args.p_o,
            "credit_limit": args.credit_limit,
            "fleet_values": fleets,
            "market_profile": fixed_market_profile(),
            "funding_mode": FUNDING_TIMING_VERSION,
            "financing_profile": financing_profile(),
        }, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summaries = [run_one(f, output_root, args.credit_limit, args.p_o) for f in fleets]
    feasible = [x for x in summaries if x.get("feasible")]

    fields = ["fixed_fleet", "p_o", "credit_limit", "feasible", "three_year_profit",
              "final_wom", "final_wom_o", "total_served", "total_unmet", "total_demand",
              "weighted_service_rate", "mean_service_rate", "final_choice_prob",
              "mean_mip_gap", "total_solve_time",
              "total_profit_before_interest", "total_interest_paid"]
    with (output_root / "fixed_fleet_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in summaries:
            flat = dict(row)
            writer.writerow({k: flat.get(k) for k in fields})

    if feasible:
        best = max(feasible, key=lambda x: float(x["three_year_profit"]))
        print(f"\n候选车队规模: {fleets}")
        print(f"最佳固定规模: F={best['fixed_fleet']}, 三年累计利润={best['three_year_profit']:.2f}, "
              f"加权总体服务率={best['weighted_service_rate']:.2%}, "
              f"融资使用率={best['funding']['usage_rate']:.2%}")
    else:
        print("所有固定车队候选均不可行，请检查信用额度是否过低。")


if __name__ == "__main__":
    main()
