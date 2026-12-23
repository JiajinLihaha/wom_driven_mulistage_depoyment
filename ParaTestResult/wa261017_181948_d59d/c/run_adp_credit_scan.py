"""实验1A：ADP 高资金边界（H_ADP）试探脚本（直接点击运行版）。

对一组候选信用额度依次跑一次完整 ADP 训练+评估（子进程调用 main.py，
通过环境变量 ADP_CREDIT_LIMIT 切换到信用额度融资口径），并汇总关键
指标，用于判断"继续增加额度是否还会明显改变结果"。

用法一：直接点击运行（推荐）
    在下方"用户可修改参数区"改好 CREDIT_LIMITS / P_O 等参数，
    直接点击 IDE 的运行按钮即可，不需要在终端敲命令。

用法二：命令行（兼容旧用法，可选）
    python run_adp_credit_scan.py --credit-limits 80000000,125000000,160000000,200000000
    命令行传了 --credit-limits 时，会覆盖下方模块变量里的默认值；
    不传参数直接运行时，使用下方模块变量的值。

产出：
    ParaTestResult/adp_credit_scan_no_interest/run_时间戳_标识/<额度>/test_adp_*.{log,txt,xlsx,json}
    ParaTestResult/adp_credit_scan_no_interest/run_时间戳_标识/credit_scan_summary.csv

每次点击建立新批次，拒绝复用历史场景目录或覆盖历史汇总。当前不计贷款
利息，总利润直接累加12季度；季度GAMMA仅用于VF训练和决策。

判断 H_ADP 时建议关注 summary.csv 中相邻两档：
  - three_year_profit 相对变化 < 0.5%~1%
  - peak_fleet / final_fleet 相对变化 < 2%
  - final_wom 基本稳定
  - 同时检查total_draw、逐季期初租金预算余量（未用满额度不能单独证明无约束）

关于不可行候选点（重要）
------------------------
model.py 的 StageOptimizer 在固定车队规模求解前，会先做一次预算可行性
快检（is_fleet_budget_feasible）：若目标车队规模的最低租金成本已经超过
当期可用预算，直接判定不可行并跳过，不再建立 Gurobi 模型、不再产生
stage_*_infeasible.ilp 文件。这类跳过在训练网格扫描（rollout候选车队）
中是正常现象，尤其在信用额度较低、车队还在爬坡阶段时会更频繁；需在
正常完成后核对完整轨迹及融资可行性。利润平台或达到训练轮数上限都不
代表价值函数收敛。如需在跳过时打印诊断信息，运行前设置环境变量
ADP_VERBOSE_INFEASIBLE_SKIP=1。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
import uuid


# =====================================================================
# 用户可修改参数区——通常只需要修改这里，然后直接点击“运行”按钮
# =====================================================================

# 要试探的信用额度候选（元）。直接改这个列表即可。
CREDIT_LIMITS: list[float] = [
    80_000_000.0,
    125_000_000.0,
    160_000_000.0,
    200_000_000.0,
]

# 竞争平台价格场景，默认标准场景 10.0
P_O = 10.0

# 结果输出根目录（相对本脚本所在目录）
OUTPUT_DIR = "ParaTestResult/adp_credit_scan_no_interest"

# 跑子进程 main.py 用的 Python 解释器路径；默认沿用当前解释器
PYTHON_EXE = sys.executable

# 跳过不可行候选点时是否打印诊断信息（1=打印，0=不打印）
VERBOSE_INFEASIBLE_SKIP = "0"

# 脚本所在项目目录；确保在 IDE 中直接点击运行时不受当前工作目录影响
BASE_DIR = Path(__file__).resolve().parent


def create_scan_batch(output_root: Path) -> Path:
    """每次启动独立批次；旧目录只作为父目录，绝不读取旧结果充当新结果。"""
    from config import (FUNDING_TIMING_VERSION, LOAN_ANNUAL_INTEREST_RATE,
                        PROFIT_REPORTING_VERSION, N_STAGES, GAMMA)
    output_root.mkdir(parents=True, exist_ok=True)
    batch = output_root / f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    batch.mkdir()
    with (batch / "experiment_settings.json").open("x", encoding="utf-8") as stream:
        json.dump({"funding_timing_version": FUNDING_TIMING_VERSION,
                   "loan_annual_interest_rate": LOAN_ANNUAL_INTEREST_RATE,
                   "profit_reporting_version": PROFIT_REPORTING_VERSION,
                   "profit_metric": "stage_profit_sum", "n_stages": N_STAGES,
                   "value_function_gamma": GAMMA}, stream, ensure_ascii=False, indent=2)
    return batch


def parse_credit_limits(raw: str) -> list[float]:
    values = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not values:
        raise ValueError("--credit-limits 不能为空")
    if any(v <= 0 for v in values):
        raise ValueError("--credit-limits 必须全部为正数")
    return sorted(set(values))


def _extract_final_eval_metrics(log_path: Path) -> dict:
    """从 console_output.log 的最终评估表格里解析关键汇总数据。

    该表格格式固定（见 adp_trainer.py._print_evaluation_summary），
    用简单的行匹配解析，不依赖 Gurobi 或其他运行时依赖，可在没有
    Gurobi 许可的机器上离线解析既有日志。
    """
    if not log_path.exists():
        return {"parsed_ok": False, "error": f"log not found: {log_path}"}

    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    def find_row(prefix: str) -> list[str] | None:
        for line in lines:
            if line.strip().startswith(prefix):
                parts = [p.strip() for p in line.split("|")]
                return parts[1:]
        return None

    fleet_row = find_row("累计车队 F")
    wom_row = find_row("WOM^a(决策后)")
    demand_row = find_row("总需求量")
    served_row = find_row("总服务量")
    unmet_row = find_row("未满足需求")

    metrics: dict = {"parsed_ok": True}

    if fleet_row:
        fleets = [int(float(x)) for x in fleet_row]
        metrics["final_fleet"] = fleets[-1]
        metrics["peak_fleet"] = max(fleets)
        metrics["fleet_trajectory"] = fleets
    if wom_row:
        woms = [float(x) for x in wom_row]
        metrics["final_wom"] = woms[-1]
        metrics["min_wom"] = min(woms)
    if demand_row and served_row:
        total_demand = sum(float(x) for x in demand_row)
        total_served = sum(float(x) for x in served_row)
        metrics["total_demand"] = total_demand
        metrics["total_served"] = total_served
        metrics["weighted_service_rate"] = (
            total_served / total_demand if total_demand > 1e-9 else 0.0
        )
    if unmet_row:
        metrics["total_unmet"] = sum(float(x) for x in unmet_row)

    profits = re.findall(r"(?:3年|\d+季度)累计总利润 \(Sum E_Z\) = ([\-0-9.]+)", text)
    if profits:
        metrics["three_year_profit"] = float(profits[-1])
    m = re.search(r"贪心基准总利润\s*=\s*([\-0-9.]+)", text)
    if m:
        metrics["greedy_baseline_profit"] = float(m.group(1))
    m = re.search(r"ADP 提升\s*=\s*([+\-0-9.]+)%", text)
    if m:
        metrics["adp_improvement_pct"] = float(m.group(1))

    return metrics


def run_one(credit_limit: float, output_root: Path, p_o: float,
            python_exe: str, extra_env: dict[str, str] | None = None) -> dict:
    tag = f"credit{int(credit_limit):d}"
    output_dir = output_root / tag
    output_dir.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    env["ADP_CREDIT_LIMIT"] = f"{credit_limit:.6f}"
    env["P_O"] = f"{p_o:.6f}"
    env["ADP_OUTPUT_DIR"] = str(output_dir)
    env["ADP_FILE_PREFIX"] = "test_adp"
    env.setdefault("ADP_VERBOSE_INFEASIBLE_SKIP", VERBOSE_INFEASIBLE_SKIP)
    if extra_env:
        env.update(extra_env)

    script_dir = Path(__file__).resolve().parent
    log_path = output_dir / "run_stdout.log"
    print(f"[启动] credit_limit={credit_limit:,.0f}  p_o={p_o}  输出目录={output_dir}")
    with log_path.open("x", encoding="utf-8") as f:
        proc = subprocess.run(
            [python_exe, "main.py"],
            cwd=str(script_dir),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    ok = proc.returncode == 0
    print(f"  {'✓ 成功' if ok else '✗ 失败(returncode=' + str(proc.returncode) + ')'}")

    console_log = output_dir / "test_adp_console_output.log"
    metrics = _extract_final_eval_metrics(console_log)

    funding_path = output_dir / "test_adp_funding_summary.json"
    funding_summary = {}
    if funding_path.exists():
        funding_summary = json.loads(funding_path.read_text(encoding="utf-8"))

    return {
        "credit_limit": credit_limit,
        "p_o": p_o,
        "returncode": proc.returncode,
        **metrics,
        **{f"funding_{k}": v for k, v in funding_summary.items()},
    }


SUMMARY_FIELDS = [
    "credit_limit", "p_o", "returncode", "three_year_profit",
    "greedy_baseline_profit", "adp_improvement_pct",
    "final_fleet", "peak_fleet", "final_wom", "min_wom",
    "weighted_service_rate", "total_demand", "total_served", "total_unmet",
    "funding_credit_limit_total", "funding_total_draw", "funding_usage_rate",
    "funding_max_draw", "funding_max_draw_stage", "funding_first_draw_stage",
]


def write_summary(output_root: Path, results: list[dict]) -> Path:
    summary_path = output_root / "credit_scan_summary.csv"
    with summary_path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in results:
            writer.writerow({k: row.get(k) for k in SUMMARY_FIELDS})
    return summary_path


def print_summary_table(results: list[dict], summary_path: Path) -> None:
    print("\n" + "=" * 72)
    print("ADP 高资金边界试探汇总")
    print("=" * 72)
    header = f"{'额度':>14} | {'三年利润':>14} | {'峰值车队':>8} | {'最终车队':>8} | {'最终WOM':>9} | {'服务率':>7} | {'实际提款':>14} | {'使用率':>7}"
    print(header)
    print("-" * len(header))
    for row in results:
        print(
            f"{row.get('credit_limit', 0):>14,.0f} | "
            f"{row.get('three_year_profit', float('nan')):>14,.1f} | "
            f"{row.get('peak_fleet', 0):>8} | "
            f"{row.get('final_fleet', 0):>8} | "
            f"{row.get('final_wom', float('nan')):>9.3f} | "
            f"{row.get('weighted_service_rate', float('nan')):>7.2%} | "
            f"{row.get('funding_total_draw', float('nan')):>14,.0f} | "
            f"{row.get('funding_usage_rate', float('nan')):>7.2%}"
        )
    print(f"\n详细结果已写入 {summary_path}")
    print(
        "\n判断 H_ADP：观察相邻两档利润变化是否 < 0.5%~1%、峰值/最终车队变化是否 < 2%、"
        "并结合逐季租金预算余量；未用满额度不单独证明无约束。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="实验1A：ADP 高资金边界（H_ADP）试探")
    parser.add_argument("--credit-limits", default=None,
                         help="逗号分隔的信用额度候选（元），如 80000000,125000000,160000000,200000000；"
                              "不传则使用脚本内 CREDIT_LIMITS 变量的值")
    parser.add_argument("--p-o", type=float, default=None, help="竞争平台价格场景；不传则使用脚本内 P_O")
    parser.add_argument("--output-dir", default=None, help="不传则使用脚本内 OUTPUT_DIR")
    parser.add_argument("--python", default=None, help="用于跑子进程 main.py 的 Python 解释器路径；不传则使用当前解释器")
    args = parser.parse_args()

    credit_limits = (
        parse_credit_limits(args.credit_limits)
        if args.credit_limits
        else sorted(set(float(x) for x in CREDIT_LIMITS))
    )
    p_o = args.p_o if args.p_o is not None else P_O
    output_root = create_scan_batch(BASE_DIR / (args.output_dir or OUTPUT_DIR))
    python_exe = args.python or PYTHON_EXE

    if not credit_limits:
        raise ValueError("CREDIT_LIMITS 不能为空，请在脚本顶部的用户可修改参数区填写候选额度。")

    print("=" * 72)
    print("ADP 高资金边界试探 — 运行前预览")
    print("=" * 72)
    print(f"信用额度候选: {', '.join(f'{x:,.0f}' for x in credit_limits)}")
    print(f"竞争场景 p_o: {p_o}")
    print(f"输出目录: {output_root}")
    print()

    results = []
    for cl in credit_limits:
        results.append(run_one(cl, output_root, p_o, python_exe))

    summary_path = write_summary(output_root, results)
    print_summary_table(results, summary_path)


if __name__ == "__main__":
    main()
