"""批量运行固定车队最优规模搜索（多个竞争场景）。

用途
----
一次性跑完多个竞争平台价格 p_o 下的固定车队三级渐进搜索，不需要逐个
手工修改 search_optimal_fixed_fleet.py 再点运行。默认场景：

    P_O = 6.0, 8.0, 10.0, 12.0

每个场景在独立子进程中运行 search_optimal_fixed_fleet.py，通过环境变量
SEARCH_P_O / SEARCH_CREDIT_LIMIT 传入该场景参数，互不干扰。所有场景跑完
后自动汇总成一张跨场景对比表，可直接用于竞争强度敏感性分析。

用法
----
直接点击 IDE 的运行按钮即可（本文件无命令行参数）。需要调整时修改下方
“用户可修改参数区”。

并行还是依次
------------
RUN_MODE = "parallel"  ：按 MAX_PARALLEL 分批并行，适合快速出结果；
RUN_MODE = "sequential"：一个场景接一个场景跑，适合机器核数有限、
                         或希望日志更清晰时使用。

关于并行度的提醒（重要）
------------------------
model.py 中 Gurobi 设置为 Threads=0，即每个求解进程会占用机器的全部
CPU 核心。如果同时并行 4 个场景，4 个求解进程会互相抢占核心，实际
很可能比并行 2 个更慢，甚至出现内存紧张。

因此默认 MAX_PARALLEL = 2。若你的机器核心数很多（如 32 核以上）且
内存充足，可以调到 3 或 4；若只有 8 核左右，建议保持 2 或改用
RUN_MODE = "sequential"。

结果位置
--------
每个场景的输出目录（与单独运行 search_optimal_fixed_fleet.py 完全一致）：

    ParaTestResult/fixed_fleet_search_po{X}_credit{Y}_{融资版本}_annual{年利率}/
        ├── coarse/  refine/  confirm/
        ├── optimal_fixed_fleet.json
日志与跨场景汇总存入独立的带时间戳批次目录，不覆盖旧实验汇总。
"""

from __future__ import annotations

import csv
import json
import os
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from search_optimal_fixed_fleet import (
    FUNDING_TIMING_VERSION, LOAN_ANNUAL_INTEREST_RATE, LOAN_PERIOD_INTEREST_RATE,
    PROFIT_REPORTING_VERSION, financing_profile, has_current_financing_profile,
)


# =====================================================================
# 用户可修改参数区——通常只需要修改这里，然后直接点击“运行”按钮
# =====================================================================

# 要批量运行的竞争平台价格场景
P_O_LEVELS = [6.0, 8.0, 10.0, 12.0,14.0]

# 各场景统一使用的信用额度（元）。1.4亿元。
CREDIT_LIMIT = 140_000_000.0

# 运行方式："parallel"=分批并行，"sequential"=依次运行
RUN_MODE = "sequential"

# 并行时每批最多同时运行几个场景（仅 RUN_MODE="parallel" 时生效）
MAX_PARALLEL = 2

# 是否在启动前打印各场景的搜索网格与预计规模，便于确认
VERBOSE_PREVIEW = True

# 脚本所在项目目录；确保在 IDE 中直接点击运行时不受工作目录影响
BASE_DIR = Path(__file__).resolve().parent

# 要执行的搜索脚本
SEARCH_SCRIPT = BASE_DIR / "search_optimal_fixed_fleet.py"

# 日志不提前进入场景求解目录，避免无manifest日志导致目录被误认。
# 每次批量入口均生成独立日志/汇总，保留历次失败与中断证据。
BATCH_OUTPUT_ROOT = (
    BASE_DIR / "ParaTestResult"
    / (f"fixed_fleet_batch_credit{int(CREDIT_LIMIT)}_{FUNDING_TIMING_VERSION}_"
       f"annual{LOAN_ANNUAL_INTEREST_RATE:g}_{datetime.now():%Y%m%d_%H%M%S_%f}")
)
SUMMARY_CSV = BATCH_OUTPUT_ROOT / "scenario_summary.csv"
SUMMARY_JSON = BATCH_OUTPUT_ROOT / "scenario_summary.json"


# =====================================================================
# 工具函数
# =====================================================================

def scenario_output_dir(p_o: float, credit_limit: float) -> Path:
    """与 search_optimal_fixed_fleet.py 中 OUTPUT_ROOT 的命名规则保持一致。"""
    return (
        BASE_DIR / "ParaTestResult"
        / (f"fixed_fleet_search_po{p_o:g}_credit{int(credit_limit)}_"
           f"{FUNDING_TIMING_VERSION}_annual{LOAN_ANNUAL_INTEREST_RATE:g}")
    )


def load_scenario_result(p_o: float, credit_limit: float) -> dict | None:
    """读取单个场景的 optimal_fixed_fleet.json。缺失或损坏时返回 None。"""
    path = scenario_output_dir(p_o, credit_limit) / "optimal_fixed_fleet.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not has_current_financing_profile(data):
        return None
    try:
        actual_price = float(data["p_o"])
        actual_credit = float(data["credit_limit"])
        if (not math.isfinite(actual_price) or not math.isfinite(actual_credit)
                or abs(actual_price - p_o) > 1e-9 or abs(actual_credit - credit_limit) > 1e-6):
            return None
    except (KeyError, TypeError, ValueError):
        return None
    data["_source_file"] = str(path)
    return data


def run_one_scenario(p_o: float, credit_limit: float, log_path: Path) -> dict:
    """在子进程中运行一个竞争场景的三级搜索，返回执行状态。"""
    env = os.environ.copy()
    # search 脚本会优先读 SEARCH_* 变量；同时设置 P_O 作为双保险，
    # 确保 config.py 在任何导入路径下都取到正确的竞争价格。
    env["SEARCH_P_O"] = f"{p_o:g}"
    env["P_O"] = f"{p_o:g}"
    env["SEARCH_CREDIT_LIMIT"] = f"{credit_limit:.6f}"

    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with log_path.open("x", encoding="utf-8") as log_file:
        proc = subprocess.run(
            [sys.executable, str(SEARCH_SCRIPT.name)],
            cwd=str(BASE_DIR),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    elapsed = time.time() - started

    return {
        "p_o": p_o,
        "returncode": proc.returncode,
        "elapsed_sec": elapsed,
        "log": str(log_path),
    }


def print_preview(credit_limit: float) -> None:
    """打印各场景将执行的搜索层次，便于运行前确认参数。"""
    print("=" * 76)
    print("批量固定车队搜索 — 运行前预览")
    print("=" * 76)
    print(f"信用额度: {credit_limit:,.0f}")
    print(f"竞争场景: {', '.join(f'{x:g}' for x in P_O_LEVELS)}")
    print(f"运行方式: {RUN_MODE}" + (
        f"（每批最多 {MAX_PARALLEL} 个）" if RUN_MODE == "parallel" else "（依次执行）"
    ))
    print()
    for p_o in P_O_LEVELS:
        print(f"  p_o={p_o:g}")
        print(f"    输出目录: {scenario_output_dir(p_o, credit_limit)}")
    print()


def summarize_and_save(credit_limit: float, run_records: list[dict]) -> list[dict]:
    """汇总各场景结果，输出跨场景对比 CSV/JSON。"""
    rows: list[dict] = []
    for record in run_records:
        p_o = record["p_o"]
        result = load_scenario_result(p_o, credit_limit)
        row = {
            "p_o": p_o,
            "returncode": record["returncode"],
            "elapsed_sec": round(record["elapsed_sec"], 1),
            "log": record["log"],
            "funding_timing_version": FUNDING_TIMING_VERSION,
            "loan_annual_interest_rate": LOAN_ANNUAL_INTEREST_RATE,
            "loan_period_interest_rate": LOAN_PERIOD_INTEREST_RATE,
            "profit_reporting_version": PROFIT_REPORTING_VERSION,
            "selection_metric": "stage_profit_sum",
        }
        if result is None:
            row["status"] = "缺少结果文件"
            rows.append(row)
            continue

        plateau = result.get("near_optimal_fleet_range") or []
        row.update({
            "status": "完成" if record["returncode"] == 0 else "本次失败，已有同口径历史结果",
            "credit_limit": result.get("credit_limit"),
            "coarse_best_fleet": result.get("coarse_best_fleet"),
            "refine_best_fleet": result.get("refine_best_fleet"),
            "best_fleet": result.get("best_fleet"),
            "best_profit": result.get("best_profit"),
            "best_total_interest_paid": result.get("best_total_interest_paid"),
            "best_weighted_service_rate": result.get("best_weighted_service_rate"),
            "best_final_wom": result.get("best_final_wom"),
            "best_funding_usage_rate": result.get("best_funding_usage_rate"),
            "best_inferred_minimum_credit": result.get("best_inferred_minimum_credit"),
            "near_optimal_range": ",".join(str(x) for x in plateau),
            "financing_profile": result["financing_profile"],
        })
        rows.append(row)

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    if SUMMARY_CSV.exists() or SUMMARY_JSON.exists():
        raise FileExistsError("批次汇总已存在，拒绝覆盖；请使用新批次目录")

    fields = [
        "p_o", "status", "credit_limit",
        "coarse_best_fleet", "refine_best_fleet", "best_fleet",
        "best_profit", "best_total_interest_paid",
        "best_weighted_service_rate", "best_final_wom",
        "best_funding_usage_rate", "best_inferred_minimum_credit",
        "near_optimal_range", "elapsed_sec", "returncode", "log",
        "funding_timing_version", "loan_annual_interest_rate", "loan_period_interest_rate",
        "profit_reporting_version", "selection_metric",
    ]
    with SUMMARY_CSV.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fields})

    SUMMARY_JSON.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


def print_summary_table(rows: list[dict]) -> None:
    print("\n" + "=" * 76)
    print("跨场景汇总")
    print("=" * 76)
    header = (
        f"{'p_o':>5} | {'状态':<10} | {'粗搜索F':>8} | {'二层F':>7} | "
        f"{'最优F':>7} | {'三年利润':>16} | {'服务率':>8} | {'最终WOM':>9}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        if row.get("status") != "完成":
            print(f"{row.get('p_o', 0):>5g} | {row.get('status', ''):<10} | (无结果)")
            continue
        profit = row.get("best_profit")
        profit_text = f"{float(profit):,.0f}" if profit is not None else "N/A"
        service_rate = row.get("best_weighted_service_rate")
        rate_text = f"{float(service_rate):.2%}" if service_rate is not None else "N/A"
        wom = row.get("best_final_wom")
        wom_text = f"{float(wom):.3f}" if wom is not None else "N/A"
        print(
            f"{row.get('p_o', 0):>5g} | {row.get('status', ''):<10} | "
            f"{str(row.get('coarse_best_fleet', '')):>8} | "
            f"{str(row.get('refine_best_fleet', '')):>7} | "
            f"{str(row.get('best_fleet', '')):>7} | "
            f"{profit_text:>16} | {rate_text:>8} | {wom_text:>9}"
        )
    print(f"\n汇总CSV : {SUMMARY_CSV}")
    print(f"汇总JSON: {SUMMARY_JSON}")


# =====================================================================
# 主程序
# =====================================================================

def main() -> None:
    if not P_O_LEVELS:
        raise ValueError("P_O_LEVELS 不能为空。")
    if not math.isfinite(CREDIT_LIMIT) or CREDIT_LIMIT <= 0:
        raise ValueError("CREDIT_LIMIT 必须为正数。")
    if (any(not math.isfinite(p_o) for p_o in P_O_LEVELS)
            or len(set(P_O_LEVELS)) != len(P_O_LEVELS)):
        raise ValueError("P_O_LEVELS 必须为互不重复的有限数值。")
    if RUN_MODE not in ("parallel", "sequential"):
        raise ValueError('RUN_MODE 只能是 "parallel" 或 "sequential"。')
    if RUN_MODE == "parallel" and MAX_PARALLEL < 1:
        raise ValueError("MAX_PARALLEL 至少为 1。")
    if not SEARCH_SCRIPT.exists():
        raise FileNotFoundError(f"找不到搜索脚本：{SEARCH_SCRIPT}")
    BATCH_OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
    (BATCH_OUTPUT_ROOT / "batch_manifest.json").write_text(
        json.dumps({"p_o_levels": P_O_LEVELS, "credit_limit": CREDIT_LIMIT,
                    "financing_profile": financing_profile()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    total_started = time.time()
    if VERBOSE_PREVIEW:
        print_preview(CREDIT_LIMIT)

    run_records: list[dict] = []

    if RUN_MODE == "sequential":
        # ---- 依次运行 ----
        for index, p_o in enumerate(P_O_LEVELS, start=1):
            print("=" * 76)
            print(f"【{index}/{len(P_O_LEVELS)}】p_o={p_o:g} — 开始")
            print("=" * 76)
            log_path = BATCH_OUTPUT_ROOT / f"po{p_o:g}_run_stdout.log"
            record = run_one_scenario(p_o, CREDIT_LIMIT, log_path)
            run_records.append(record)
            status = "成功" if record["returncode"] == 0 else f"失败(返回码={record['returncode']})"
            print(
                f"【{index}/{len(P_O_LEVELS)}】p_o={p_o:g} — {status}，"
                f"耗时 {record['elapsed_sec']:.1f}s"
            )
            print(f"        日志: {log_path}\n")
    else:
        # ---- 分批并行 ----
        batches = [
            P_O_LEVELS[i:i + MAX_PARALLEL]
            for i in range(0, len(P_O_LEVELS), MAX_PARALLEL)
        ]
        print(f"共 {len(P_O_LEVELS)} 个场景，每批最多 {MAX_PARALLEL} 个并行，"
              f"分 {len(batches)} 批运行\n")

        for batch_index, batch in enumerate(batches, start=1):
            print("=" * 76)
            print(f"【第 {batch_index}/{len(batches)} 批】启动 {len(batch)} 个场景: "
                  f"{', '.join(f'{x:g}' for x in batch)}")
            print("=" * 76)

            processes = []
            for p_o in batch:
                log_path = BATCH_OUTPUT_ROOT / f"po{p_o:g}_run_stdout.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)

                env = os.environ.copy()
                env["SEARCH_P_O"] = f"{p_o:g}"
                env["P_O"] = f"{p_o:g}"
                env["SEARCH_CREDIT_LIMIT"] = f"{CREDIT_LIMIT:.6f}"

                log_file = open(log_path, "x", encoding="utf-8")
                proc = subprocess.Popen(
                    [sys.executable, str(SEARCH_SCRIPT.name)],
                    cwd=str(BASE_DIR),
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
                processes.append({
                    "p_o": p_o,
                    "proc": proc,
                    "log_file": log_file,
                    "log_path": log_path,
                    "started": time.time(),
                })
                print(f"  已启动: p_o={p_o:g}  日志={log_path}")

            print(f"\n  等待第 {batch_index} 批全部完成...")
            for item in processes:
                item["proc"].wait()
                item["log_file"].close()
                elapsed = time.time() - item["started"]
                returncode = item["proc"].returncode
                run_records.append({
                    "p_o": item["p_o"],
                    "returncode": returncode,
                    "elapsed_sec": elapsed,
                    "log": str(item["log_path"]),
                })
                status = "成功" if returncode == 0 else f"失败(返回码={returncode})"
                print(f"  [{status}] p_o={item['p_o']:g}  耗时={elapsed:.1f}s")

            print(f"  第 {batch_index} 批完成\n")

    total_elapsed = time.time() - total_started
    print("=" * 76)
    print(f"全部场景执行完毕，总耗时 {total_elapsed:.1f}s")
    print("=" * 76)

    rows = summarize_and_save(CREDIT_LIMIT, run_records)
    print_summary_table(rows)

    # 若存在未完成的场景，明确提示，避免误以为已全部跑完。
    incomplete = [row for row in rows if row.get("status") != "完成"]
    if incomplete:
        print("\n[注意] 以下场景未正常产出结果，请查看对应 run_stdout.log：")
        for row in incomplete:
            print(f"  p_o={row.get('p_o'):g}  {row.get('status')}  {row.get('log')}")


if __name__ == "__main__":
    main()
