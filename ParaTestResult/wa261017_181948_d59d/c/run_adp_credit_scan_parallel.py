"""实验1A：ADP 高资金边界（H_ADP）试探 —— 并行批量版（直接点击运行版）。

用途
----
一次性并行跑完多个信用额度候选下的完整 ADP 训练+评估，不需要像
run_adp_credit_scan.py 那样一个额度接一个额度顺序等待。每个额度在
独立子进程中运行 main.py，通过环境变量 ADP_CREDIT_LIMIT / ADP_OUTPUT_DIR
互相隔离，互不干扰；跑完后自动汇总成一张跨额度对比表（复用
run_adp_credit_scan.py 里的解析与汇总逻辑，口径完全一致）。

用法
----
直接点击 IDE 的运行按钮即可（本文件无命令行参数）。需要调整候选额度、
并行度时，改下方"用户可修改参数区"。

并行还是依次
------------
RUN_MODE = "parallel"  ：按 MAX_PARALLEL 分批并行，适合快速出结果；
RUN_MODE = "sequential"：一个额度接一个额度跑，等价于直接调用
                         run_adp_credit_scan.py，适合机器核数有限、
                         或希望日志更清晰时使用。

关于并行度的提醒（重要）
------------------------
model.py 中 Gurobi 设置为 Threads=0，即每个求解进程会占用机器的全部
CPU 核心。如果同时并行 4 个信用额度，4 个求解进程会互相抢占核心，实际
很可能比并行 2 个更慢，甚至出现内存紧张。

因此默认 MAX_PARALLEL = 2。若你的机器核心数很多（如 32 核以上）且
内存充足，可以调到 3 或 4；若只有 8 核左右，建议保持 2 或改用
RUN_MODE = "sequential"。

结果位置
--------
每个额度的输出目录（与单独运行 run_adp_credit_scan.py 完全一致）：

    ParaTestResult/adp_credit_scan_parallel_no_interest/run_时间戳_标识/credit<额度>/test_adp_*.{log,txt,xlsx,json}
    ParaTestResult/adp_credit_scan_parallel_no_interest/run_时间戳_标识/credit<额度>/run_stdout.log

跨额度汇总仅写入本次新批次，不复用历史结果：

    ParaTestResult/adp_credit_scan_parallel_no_interest/run_时间戳_标识/credit_scan_summary.csv

当前无贷款利息，总利润只直接累加12季度；VF训练继续保留GAMMA。

关于不可行候选点
----------------
model.py 已内置预算可行性快检：训练过程中若某个固定车队候选点的最低
租金成本已超当期预算，会直接跳过、不再调用 Gurobi、不再产生
stage_*_infeasible.ilp 文件。信用额度越低，训练早期跳过的候选点会
越多，这是正常现象，不代表训练出错。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from run_adp_credit_scan import (
    SUMMARY_FIELDS,
    _extract_final_eval_metrics,
    create_scan_batch,
    write_summary,
)
import json


# =====================================================================
# 用户可修改参数区——通常只需要修改这里，然后直接点击“运行”按钮
# =====================================================================

# 要批量运行的信用额度候选（元）
CREDIT_LIMITS: list[float] = [
    2_000_000.0,
    # 4_000_000.0,
    6_000_000.0,
    # 8_000_000.0,
    10_000_000.0,
    20_000_000.0,
]

# 竞争平台价格场景，默认标准场景 10.0
P_O = 10.0

# 运行方式："parallel"=分批并行，"sequential"=依次运行
RUN_MODE = "sequential"

# 并行时每批最多同时运行几个额度（仅 RUN_MODE="parallel" 时生效）
MAX_PARALLEL = 2

# 结果输出根目录（相对本脚本所在目录）
OUTPUT_DIR = "ParaTestResult/adp_credit_scan_parallel_no_interest"

# 跑子进程 main.py 用的 Python 解释器路径；默认沿用当前解释器
PYTHON_EXE = sys.executable

# 跳过不可行候选点时是否打印诊断信息（1=打印，0=不打印）
VERBOSE_INFEASIBLE_SKIP = "0"

# 是否在启动前打印各额度的输出目录，便于确认
VERBOSE_PREVIEW = True

# 脚本所在项目目录；确保在 IDE 中直接点击运行时不受工作目录影响
BASE_DIR = Path(__file__).resolve().parent


# =====================================================================
# 工具函数
# =====================================================================

def output_dir_of(credit_limit: float, output_root: Path) -> Path:
    """与 run_adp_credit_scan.py 中 run_one 的目录命名规则保持一致。"""
    return output_root / f"credit{int(credit_limit):d}"


def build_env(credit_limit: float, p_o: float, output_dir: Path) -> dict:
    env = os.environ.copy()
    env["ADP_CREDIT_LIMIT"] = f"{credit_limit:.6f}"
    env["P_O"] = f"{p_o:.6f}"
    env["ADP_OUTPUT_DIR"] = str(output_dir)
    env["ADP_FILE_PREFIX"] = "test_adp"
    env.setdefault("ADP_VERBOSE_INFEASIBLE_SKIP", VERBOSE_INFEASIBLE_SKIP)
    return env


def collect_result(credit_limit: float, p_o: float, output_dir: Path,
                    returncode: int) -> dict:
    """跑完子进程后，解析日志与融资摘要，拼成与 run_adp_credit_scan.py 一致的结果行。"""
    console_log = output_dir / "test_adp_console_output.log"
    metrics = _extract_final_eval_metrics(console_log)

    funding_path = output_dir / "test_adp_funding_summary.json"
    funding_summary = {}
    if funding_path.exists():
        funding_summary = json.loads(funding_path.read_text(encoding="utf-8"))

    return {
        "credit_limit": credit_limit,
        "p_o": p_o,
        "returncode": returncode,
        **metrics,
        **{f"funding_{k}": v for k, v in funding_summary.items()},
    }


def print_preview(credit_limits: list[float], p_o: float, output_root: Path) -> None:
    print("=" * 76)
    print("ADP 高资金边界批量试探（并行版）— 运行前预览")
    print("=" * 76)
    print(f"竞争场景 p_o: {p_o}")
    print(f"运行方式: {RUN_MODE}" + (
        f"（每批最多 {MAX_PARALLEL} 个）" if RUN_MODE == "parallel" else "（依次执行）"
    ))
    print()
    for cl in credit_limits:
        print(f"  credit_limit={cl:,.0f}")
        print(f"    输出目录: {output_dir_of(cl, output_root)}")
    print()


def print_summary_table(results: list[dict], summary_path: Path) -> None:
    print("\n" + "=" * 72)
    print("ADP 高资金边界批量试探汇总（并行版）")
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


# =====================================================================
# 主程序
# =====================================================================

def main() -> None:
    credit_limits = sorted(set(float(x) for x in CREDIT_LIMITS))
    if not credit_limits:
        raise ValueError("CREDIT_LIMITS 不能为空。")
    if RUN_MODE not in ("parallel", "sequential"):
        raise ValueError('RUN_MODE 只能是 "parallel" 或 "sequential"。')
    if RUN_MODE == "parallel" and MAX_PARALLEL < 1:
        raise ValueError("MAX_PARALLEL 至少为 1。")

    output_root = create_scan_batch(BASE_DIR / OUTPUT_DIR)

    if VERBOSE_PREVIEW:
        print_preview(credit_limits, P_O, output_root)

    total_started = time.time()
    results: list[dict] = []

    if RUN_MODE == "sequential":
        for index, cl in enumerate(credit_limits, start=1):
            print("=" * 76)
            print(f"【{index}/{len(credit_limits)}】credit_limit={cl:,.0f} — 开始")
            print("=" * 76)
            output_dir = output_dir_of(cl, output_root)
            output_dir.mkdir(parents=True, exist_ok=False)
            log_path = output_dir / "run_stdout.log"
            env = build_env(cl, P_O, output_dir)
            started = time.time()
            with log_path.open("x", encoding="utf-8") as log_file:
                proc = subprocess.run(
                    [PYTHON_EXE, "main.py"],
                    cwd=str(BASE_DIR),
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
            elapsed = time.time() - started
            status = "成功" if proc.returncode == 0 else f"失败(返回码={proc.returncode})"
            print(f"【{index}/{len(credit_limits)}】credit_limit={cl:,.0f} — {status}，耗时 {elapsed:.1f}s")
            print(f"        日志: {log_path}\n")
            results.append(collect_result(cl, P_O, output_dir, proc.returncode))
    else:
        batches = [
            credit_limits[i:i + MAX_PARALLEL]
            for i in range(0, len(credit_limits), MAX_PARALLEL)
        ]
        print(f"共 {len(credit_limits)} 个信用额度，每批最多 {MAX_PARALLEL} 个并行，"
              f"分 {len(batches)} 批运行\n")

        for batch_index, batch in enumerate(batches, start=1):
            print("=" * 76)
            print(f"【第 {batch_index}/{len(batches)} 批】启动 {len(batch)} 个额度: "
                  f"{', '.join(f'{x:,.0f}' for x in batch)}")
            print("=" * 76)

            processes = []
            for cl in batch:
                output_dir = output_dir_of(cl, output_root)
                output_dir.mkdir(parents=True, exist_ok=False)
                log_path = output_dir / "run_stdout.log"
                env = build_env(cl, P_O, output_dir)

                log_file = open(log_path, "x", encoding="utf-8")
                proc = subprocess.Popen(
                    [PYTHON_EXE, "main.py"],
                    cwd=str(BASE_DIR),
                    env=env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                )
                processes.append({
                    "credit_limit": cl,
                    "proc": proc,
                    "log_file": log_file,
                    "log_path": log_path,
                    "output_dir": output_dir,
                    "started": time.time(),
                })
                print(f"  已启动: credit_limit={cl:,.0f}  日志={log_path}")

            print(f"\n  等待第 {batch_index} 批全部完成...")
            for item in processes:
                item["proc"].wait()
                item["log_file"].close()
                elapsed = time.time() - item["started"]
                returncode = item["proc"].returncode
                status = "成功" if returncode == 0 else f"失败(返回码={returncode})"
                print(f"  [{status}] credit_limit={item['credit_limit']:,.0f}  耗时={elapsed:.1f}s")
                results.append(collect_result(
                    item["credit_limit"], P_O, item["output_dir"], returncode
                ))

            print(f"  第 {batch_index} 批完成\n")

    total_elapsed = time.time() - total_started
    print("=" * 76)
    print(f"全部信用额度执行完毕，总耗时 {total_elapsed:.1f}s")
    print("=" * 76)

    # 按额度排序后写汇总，字段与 run_adp_credit_scan.py 完全一致
    results.sort(key=lambda r: r["credit_limit"])
    summary_path = write_summary(output_root, results)
    print_summary_table(results, summary_path)

    incomplete = [r for r in results if r.get("returncode") != 0]
    if incomplete:
        print("\n[注意] 以下额度未正常结束，请查看对应 run_stdout.log：")
        for row in incomplete:
            output_dir = output_dir_of(row["credit_limit"], output_root)
            print(f"  credit_limit={row['credit_limit']:,.0f}  returncode={row['returncode']}  "
                  f"日志={output_dir / 'run_stdout.log'}")


if __name__ == "__main__":
    main()
