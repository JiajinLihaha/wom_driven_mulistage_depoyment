"""实验1A：固定车队最优规模三级渐进搜索（直接点击运行版）。

无需命令行参数：在下方“用户可修改参数区”修改数值后，直接点击 IDE 的
运行按钮即可。搜索范围适用于后续不同竞争价格 p_o 场景：

  1. 粗搜索：F=100~1800，步长100；
  2. 中等精度搜索：以粗搜索最优点为中心，左右各100，步长10；
  3. 精细搜索：以中等精度最优点为中心，左右各10，步长1；
  4. 前面阶段已经运行过的车队规模自动复用，不重复调用Gurobi；
  5. 信用额度为1亿元。

脚本会自动复用本轮100M、同一p_o场景中已经完成的结果，例如：
  - 第二层与第一层重合的车队规模；
  - 第三层与第二层重合的车队规模；
  - 运行中断后再次点击运行时，OUTPUT_ROOT中已存在的完整结果。

为保持不同资金和竞争场景的实验口径独立，默认不会复用125M/60M或其他
p_o场景的结果。若你手工添加外部历史目录，脚本也只接受信用额度和p_o
与本轮完全相同、融资时序、利率、利润口径及代码指纹也相同的完整结果。
本轮不计贷款利息，总利润直接累加各季度实际利润；旧实验不得混为本轮缓存。
"""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import math
from pathlib import Path

# =====================================================================
# 用户可修改参数区——通常只需要修改这里，然后直接点击“运行”按钮
# =====================================================================

# 本轮统一信用额度：1亿元。
# 默认1亿元；批量运行时会由 run_search_all_scenarios.py 通过环境变量
# SEARCH_CREDIT_LIMIT 自动覆盖。单独运行本文件时保持原样即可。
CREDIT_LIMIT = float(os.environ.get("SEARCH_CREDIT_LIMIT", "100000000"))

# 竞争平台固定价格。默认10.0；如果通过 run_search_all_scenarios.py 批量
# 启动，会由环境变量 SEARCH_P_O 自动覆盖，无需手工修改本文件。
# 单独运行本文件时，直接改这里的数值即可（6.0 / 8.0 / 10.0 / 12.0 / 14.0）。
P_O = float(os.environ.get("SEARCH_P_O", "10.0"))

# 第一层：全局粗搜索，100~1500辆，步长100
COARSE_MIN = 100
COARSE_MAX = 1500
COARSE_STEP = 100

# 第二层：以粗搜索最优点为中心，左右各100辆，步长10
REFINE_HALF_WINDOW = 100
REFINE_STEP = 10

# 第三层：以中等精度搜索最优点为中心，左右各10辆，步长1
CONFIRM_HALF_WINDOW = 10
CONFIRM_STEP = 1

# 与最优利润相差不超过0.5%的车队，列入“近似最优区间”
PLATEAU_TOL = 0.005

# 是否复用已有实验结果
REUSE_EXISTING_RESULTS = True

# 脚本所在项目目录；使用绝对路径，确保在 IDE 中直接点击运行时不受
# 当前工作目录影响。
BASE_DIR = Path(__file__).resolve().parent

# 可复用的外部历史结果目录。为了避免将不同资金场景混为同一实验，
# 这里只复用 p_o 与 credit_limit 都和本轮完全相同的结果。
# 本轮输出目录下已经完成的结果始终会自动复用。
REUSE_RESULT_DIRS = [
    # 只需在这里填写“相同p_o、相同信用额度”下的完整历史结果目录。
    # 本轮首次运行时保持为空；中断后再次运行会自动读取OUTPUT_ROOT下
    # 已完成的coarse/refine/confirm结果，不需要手工填写。
]


# 必须在导入 run_fixed_fleet/config/model 之前设置竞争价格。
os.environ["P_O"] = str(P_O)

from config import (
    GAMMA, N_STAGES, LOAN_ANNUAL_INTEREST_RATE, LOAN_PERIODS_PER_YEAR,
    LOAN_PERIOD_INTEREST_RATE, FUNDING_TIMING_VERSION, PROFIT_REPORTING_VERSION,
)
from funding import FundingAccount

# 参数版本分目录，旧无息搜索与归档不被覆盖或隐式复用。
OUTPUT_ROOT = (
    BASE_DIR / "ParaTestResult"
    / (f"fixed_fleet_search_po{P_O:g}_credit{int(CREDIT_LIMIT)}_"
       f"{FUNDING_TIMING_VERSION}_annual{LOAN_ANNUAL_INTEREST_RATE:g}")
)


def financing_profile() -> dict:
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
            name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
            for name in (
                "config.py", "funding.py", "model.py", "demand.py", "network.py",
                "load_data.py", "value_function.py", "profit_reporting.py", "run_fixed_fleet.py", "data/real_data.npz",
            ) if (BASE_DIR / name).is_file()
        },
    }


def has_current_financing_profile(summary: dict) -> bool:
    """缺失版本和利率的历史结果不能被当作当前模型的缓存。"""
    actual = summary.get("financing_profile")
    if not isinstance(actual, dict):
        return False
    expected = financing_profile()
    for key, value in expected.items():
        if isinstance(value, float):
            try:
                candidate = float(actual[key])
                if not math.isfinite(candidate) or abs(candidate - value) > 1e-12:
                    return False
            except (KeyError, TypeError, ValueError):
                return False
        elif actual.get(key) != value:
            return False
    return True


# =====================================================================
# 工具函数
# =====================================================================

def build_grid(start: int, end: int, step: int) -> list[int]:
    """生成包含左右端点的整数车队网格。"""
    if step <= 0:
        raise ValueError("步长必须为正整数。")
    if end < start:
        raise ValueError("搜索上限不能小于搜索下限。")
    return list(range(int(start), int(end) + 1, int(step)))


def best_of(results: list[dict]) -> dict | None:
    feasible = [
        r for r in results
        if r.get("feasible") and r.get("three_year_profit") is not None
    ]
    if not feasible:
        return None
    return max(feasible, key=lambda r: float(r["three_year_profit"]))


def find_plateau(results: list[dict], best: dict, tol: float) -> list[int]:
    """找出与最优利润相差不超过tol的全部可行车队规模。"""
    # 同一车队规模可能同时出现在粗搜索和精细搜索中，先按F去重。
    by_fleet: dict[int, dict] = {}
    for row in results:
        if row.get("feasible") and row.get("three_year_profit") is not None:
            by_fleet[int(row["fixed_fleet"])] = row

    best_profit = float(best["three_year_profit"])
    if abs(best_profit) < 1e-9:
        return [int(best["fixed_fleet"])]

    return sorted(
        fleet for fleet, row in by_fleet.items()
        if abs(float(row["three_year_profit"]) - best_profit) / abs(best_profit) <= tol
    )


def infer_minimum_credit(
    stage_metrics: list[dict], *, annual_interest_rate: float = LOAN_ANNUAL_INTEREST_RATE,
) -> float:
    """仅对明确无息的冻结轨迹反推可行信用额度；不证明策略最优。

    信用额度口径下，第z阶段入口的可用预算恒为：
        C + 前z-1阶段累计利润

    为保证既有阶段解仍然可行，需要同时满足：
        可用预算 >= 当期总租金
        可用预算 + 当期净利润 >= 0

    计息后，信用额度与现金时序影响未偿本金及后续预算，不能沿用此
    无息公式，更不能据此继承原策略在新额度下的最优性。
    """
    if abs(float(annual_interest_rate)) > 1e-12:
        raise ValueError("计息轨迹不支持无息最低额度公式；请评价固定轨迹或在新额度重新求解")
    cumulative_previous_profit = 0.0
    required_credit = 0.0

    for row in stage_metrics:
        profit = float(row.get("profit_before_interest", row["current_profit"]))
        if abs(float(row.get("interest_paid", 0.0))) > 1e-9:
            raise ValueError("无息最低额度公式不能使用已计息的利润记录")
        lease_cost = float(row["total_lease_cost"])
        stage_budget_requirement = max(lease_cost, -profit, 0.0)
        required_credit = max(
            required_credit,
            stage_budget_requirement - cumulative_previous_profit,
        )
        cumulative_previous_profit += profit

    return max(0.0, required_credit)


def replay_funding(
    summary: dict, credit_limit: float, *,
    annual_interest_rate: float = LOAN_ANNUAL_INTEREST_RATE,
    periods_per_year: int = LOAN_PERIODS_PER_YEAR,
) -> dict | None:
    """离线评价既有策略的融资可行性，不继承新参数下的最优性。"""
    stage_metrics = summary.get("stage_metrics") or []
    if not stage_metrics:
        return None

    normalized = copy.deepcopy(summary)
    account = FundingAccount.new(
        credit_limit=credit_limit, annual_interest_rate=annual_interest_rate,
        periods_per_year=periods_per_year,
    )
    new_rows = []

    for index, source_row in enumerate(stage_metrics):
        row = copy.deepcopy(source_row)
        # 旧无息记录的 current_profit 可重建扣息前利润；未知计息记录
        # 若缺少该字段则无法可靠剥离利息，拒绝静默沿用。
        if "profit_before_interest" in row:
            profit = float(row["profit_before_interest"])
        elif summary.get("financing_profile") is not None or float(row.get("interest_paid", 0.0)) != 0.0:
            return None
        else:
            profit = float(row["current_profit"])
        lease_cost = float(row["total_lease_cost"])
        row["budget_before"] = account.available_budget
        try:
            draw = account.settle(profit, stage_idx=index, lease_cost=lease_cost)
        except ValueError:
            return None
        event = account.draw_log[-1]
        row["credit_draw"] = draw
        row["lease_draw"] = event.lease_draw
        row["operating_draw"] = event.operating_draw
        row["cash_before"] = event.cash_before
        row["cash_after_lease"] = event.cash_after_lease
        row["remaining_credit_before"] = event.remaining_credit_before
        row["profit_before_interest"] = event.profit_before_interest
        row["operating_profit_before_lease"] = event.operating_profit_before_lease
        row["interest_paid"] = event.interest_paid
        row["current_profit"] = event.profit
        row["outstanding_principal_before"] = event.outstanding_principal_before
        row["outstanding_principal_after"] = event.outstanding_principal_after
        row["cash_after"] = account.cash
        row["remaining_credit_after"] = account.remaining_credit
        # 删除旧固定注资口径遗留字段，避免误解。
        row.pop("external_funding_next", None)
        new_rows.append(row)

    funding = account.summary()
    normalized["credit_limit"] = credit_limit
    normalized["funding"] = funding
    normalized["stage_metrics"] = new_rows
    normalized["financing_profile"] = {
        **financing_profile(),
        "funding_timing_version": funding["funding_timing_version"],
        "loan_annual_interest_rate": annual_interest_rate,
        "loan_periods_per_year": periods_per_year,
        "loan_period_interest_rate": annual_interest_rate / periods_per_year,
        "interest_timing": "none" if annual_interest_rate == 0 else "quarter_end_on_opening_principal_plus_lease_draw",
    }
    normalized["three_year_profit"] = sum(row["current_profit"] for row in new_rows)
    normalized.pop("discounted_profit", None)
    normalized["profit_reporting_version"] = PROFIT_REPORTING_VERSION
    normalized["total_profit_before_interest"] = sum(row["profit_before_interest"] for row in new_rows)
    normalized["total_interest_paid"] = sum(row["interest_paid"] for row in new_rows)
    normalized["evaluation_type"] = "frozen_policy_funding_replay"
    normalized["optimized_under_replay_parameters"] = False
    normalized["reused_without_rerun"] = False
    normalized.pop("inferred_minimum_credit", None)

    # 删除旧资金口径下的摘要字段。
    for key in ("initial_budget", "total_external_funding", "final_budget"):
        normalized.pop(key, None)

    total_demand = sum(float(r.get("total_demand", 0.0)) for r in new_rows)
    total_served = sum(float(r.get("total_served", 0.0)) for r in new_rows)
    normalized["total_demand"] = total_demand
    normalized["total_served"] = total_served
    normalized["total_unmet"] = sum(float(r.get("total_unmet", 0.0)) for r in new_rows)
    normalized["weighted_service_rate"] = (
        total_served / total_demand if total_demand > 1e-9 else 0.0
    )
    return normalized


def candidate_summary_paths(fleet: int) -> list[Path]:
    """返回可能包含该车队历史结果的JSON路径。"""
    paths: list[Path] = []

    # 优先复用本轮已生成的三级搜索结果，方便中断后直接继续运行。
    for phase in ("coarse", "refine", "confirm"):
        paths.append(OUTPUT_ROOT / phase / f"F{fleet:04d}" / "fixed_fleet_summary.json")

    for root in REUSE_RESULT_DIRS:
        paths.append(root / f"F{fleet:04d}" / "fixed_fleet_summary.json")

    # 去重并保留顺序。
    unique: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        marker = str(path.resolve())
        if marker not in seen:
            unique.append(path)
            seen.add(marker)
    return unique


def load_reusable_result(fleet: int) -> tuple[dict, Path] | None:
    """寻找并验证可在本轮信用额度下安全复用的历史结果。"""
    if not REUSE_EXISTING_RESULTS:
        return None

    candidates: list[tuple[float, dict, Path]] = []
    for path in candidate_summary_paths(fleet):
        if not path.exists():
            continue
        try:
            source = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        if not isinstance(source.get("feasible"), bool):
            continue
        if int(source.get("fixed_fleet", -1)) != int(fleet):
            continue
        if abs(float(source.get("p_o", P_O)) - P_O) > 1e-9:
            continue
        if source["feasible"] and source.get("three_year_profit") is None:
            continue
        if not has_current_financing_profile(source):
            continue

        # 外部历史结果只能在信用额度完全相同的情况下复用。
        # 这保证100M实验不会混用125M/60M场景的策略结果。
        source_credit = source.get("credit_limit")
        if source_credit is None:
            continue
        if abs(float(source_credit) - CREDIT_LIMIT) > 1e-6:
            continue

        if source.get("evaluation_type") == "frozen_policy_funding_replay":
            continue
        if source["feasible"]:
            checked = replay_funding(source, CREDIT_LIMIT)
            if checked is None:
                continue
            if abs(checked["three_year_profit"] - float(source["three_year_profit"])) > 1e-4:
                continue
        else:
            # 同口径的已保存求解失败也直接续读，避免搜索中断后重复
            # 耗时失败或覆盖原诊断。它不参与利润排名。
            failed_stage = source.get("failed_stage")
            rows = source.get("stage_metrics") or []
            if (not isinstance(failed_stage, int) or not 1 <= failed_stage <= N_STAGES
                    or len(rows) != failed_stage - 1 or source.get("three_year_profit") is not None):
                continue
            checked = replay_funding(source, CREDIT_LIMIT) if rows else {
                "funding": FundingAccount.new(
                    CREDIT_LIMIT, annual_interest_rate=LOAN_ANNUAL_INTEREST_RATE,
                    periods_per_year=LOAN_PERIODS_PER_YEAR,
                ).summary(), "stage_metrics": [],
            }
            if checked is None:
                continue
        source_funding = source.get("funding") or {}
        checked_funding = checked["funding"]
        try:
            mismatched = any(
                not math.isfinite(float(source_funding[key]))
                or abs(float(source_funding[key]) - checked_funding[key]) > 1e-4
                for key in (
                    "total_draw", "outstanding_principal", "total_interest",
                    "final_cash", "final_remaining_credit",
                )
            )
            mismatched = mismatched or any(
                not math.isfinite(float(old_row[key]))
                or abs(float(old_row[key]) - new_row[key]) > 1e-4
                for old_row, new_row in zip(source.get("stage_metrics") or [], checked["stage_metrics"])
                for key in (
                    "current_profit", "interest_paid", "credit_draw", "lease_draw", "operating_draw",
                    "cash_before", "cash_after_lease", "cash_after", "remaining_credit_before",
                    "remaining_credit_after", "outstanding_principal_before", "outstanding_principal_after",
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
        if mismatched:
            continue
        # 参数完全相同且账目核对通过时，保留原始求解记录，不事后
        # 替换利润或夸大求解精度。
        normalized = copy.deepcopy(source)
        normalized["reused_without_rerun"] = True

        normalized["reused_from"] = str(path)
        # 若有多个候选，优先使用平均MIP Gap更小的结果。
        gap = float(source.get("mean_mip_gap", float("inf")))
        candidates.append((gap, normalized, path))

    if not candidates:
        return None

    candidates.sort(key=lambda item: item[0])
    _, result, source_path = candidates[0]
    return result, source_path


def save_stage_result(
    summary: dict,
    stage_dir: Path,
    reused_from: Path | None = None,
    reuse_note: str | None = None,
) -> None:
    """将求解或复用结果规范化保存到当前阶段目录。"""
    fleet = int(summary["fixed_fleet"])
    run_dir = stage_dir / f"F{fleet:04d}"
    if run_dir.exists() and any(run_dir.iterdir()):
        existing_path = run_dir / "fixed_fleet_summary.json"
        if not existing_path.exists():
            raise FileExistsError(f"候选目录已有未完成输出，请使用新目录：{run_dir}")
        existing = json.loads(existing_path.read_text(encoding="utf-8"))
        if not has_current_financing_profile(existing):
            raise FileExistsError(f"拒绝覆盖其他融资版本的结果：{run_dir}")
        if (abs(float(existing.get("credit_limit", -1.0)) - CREDIT_LIMIT) > 1e-6
                or abs(float(existing.get("p_o", -1.0)) - P_O) > 1e-9
                or existing.get("three_year_profit") != summary.get("three_year_profit")):
            raise FileExistsError(f"拒绝替换已保存的不同实验结果：{run_dir}")
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    (run_dir / "fixed_fleet_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    rows = summary.get("stage_metrics") or []
    if rows:
        with (run_dir / "fixed_fleet_stage_metrics.csv").open(
            "w", newline="", encoding="utf-8-sig"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    if reused_from is not None:
        source_text = reuse_note or str(reused_from)
        (run_dir / "reuse_info.json").write_text(
            json.dumps({
                "reused": True,
                "source": source_text,
                "target_credit_limit": CREDIT_LIMIT,
                "financing_profile": financing_profile(),
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        (run_dir / "console_output.log").write_text(
            "本结果从既有完整实验中安全复用，未重复调用Gurobi。\n"
            f"来源: {source_text}\n"
            f"目标信用额度: {CREDIT_LIMIT:,.0f}\n"
            f"贷款年利率: {LOAN_ANNUAL_INTEREST_RATE:.2%}\n",
            encoding="utf-8",
        )


def solve_or_reuse(
    fleet: int,
    stage_dir: Path,
    result_cache: dict[int, dict],
) -> dict:
    """优先复用本次运行/历史结果，不满足复用条件时才调用Gurobi。"""
    if fleet in result_cache:
        result = result_cache[fleet]
        # 粗搜索已经完成的点（如最优820对应的810/820/830）在精细阶段
        # 直接复制到当前阶段目录，不再次调用Gurobi。
        save_stage_result(
            result,
            stage_dir,
            stage_dir,  # 仅作为“这是复用结果”的标记，实际来源用reuse_note说明
            reuse_note="本次运行的粗搜索/前一阶段",
        )
        reused_profit = result.get("three_year_profit")
        reused_profit_text = (
            f"{float(reused_profit):,.2f}" if reused_profit is not None else "N/A"
        )
        print(
            f"  F={fleet:>4}  [复用本次已算结果]  利润={reused_profit_text}"
        )
        return result

    reusable = load_reusable_result(fleet)
    if reusable is not None:
        result, source_path = reusable
        save_stage_result(result, stage_dir, source_path)
        result_cache[fleet] = result
        profit_text = f"{result['three_year_profit']:,.2f}" if result.get("three_year_profit") is not None else "N/A（已保存求解失败）"
        print(
            f"  F={fleet:>4}  [复用历史结果]  "
            f"利润={profit_text}  "
            f"融资口径及额度相同"
        )
        return result

    # 只有确实需要新求解时才导入run_fixed_fleet，便于在无Gurobi环境中
    # 独立测试本脚本的结果复用与资金反推逻辑。
    from run_fixed_fleet import run_one

    print(f"  F={fleet:>4}  [新运行] 信用额度={CREDIT_LIMIT:,.0f}")
    result = run_one(fleet, stage_dir, CREDIT_LIMIT, P_O)
    result_cache[fleet] = result
    return result


def run_stage(
    label: str,
    fleets: list[int],
    output_root: Path,
    result_cache: dict[int, dict],
) -> list[dict]:
    print(f"\n{'=' * 76}")
    print(f"[{label}] 候选车队: {fleets}")
    print(f"信用额度: {CREDIT_LIMIT:,.0f}，p_o={P_O}")
    print(f"{'=' * 76}")

    stage_dir = output_root / label.lower()
    stage_dir.mkdir(parents=True, exist_ok=True)
    results = []

    for fleet in fleets:
        summary = solve_or_reuse(fleet, stage_dir, result_cache)
        results.append(summary)
        status = "可行" if summary.get("feasible") else "不可行"
        profit = summary.get("three_year_profit")
        profit_text = f"{float(profit):,.2f}" if profit is not None else "N/A"
        print(f"       → {status}，三年利润={profit_text}")

    (stage_dir / "stage_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return results


def prepare_output_config() -> None:
    """同配置可中断续读；任何实验参数变化都要求新目录。"""
    expected = {
        "credit_limit": CREDIT_LIMIT,
        "p_o": P_O,
        "financing_profile": financing_profile(),
        "coarse_min": COARSE_MIN, "coarse_max": COARSE_MAX, "coarse_step": COARSE_STEP,
        "refine_half_window": REFINE_HALF_WINDOW, "refine_step": REFINE_STEP,
        "confirm_half_window": CONFIRM_HALF_WINDOW, "confirm_step": CONFIRM_STEP,
        "plateau_tol": PLATEAU_TOL,
        "reuse_existing_results": REUSE_EXISTING_RESULTS,
        "reuse_result_dirs": [str(path) for path in REUSE_RESULT_DIRS],
    }
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    config_path = OUTPUT_ROOT / "experiment_config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != expected:
            raise FileExistsError(f"输出目录属于不同代码/数据或实验参数，请使用新目录：{OUTPUT_ROOT}")
        return
    if any(OUTPUT_ROOT.iterdir()):
        raise FileExistsError(f"输出目录已有未标注口径的文件，请使用新目录：{OUTPUT_ROOT}")
    with config_path.open("x", encoding="utf-8") as file:
        json.dump(expected, file, ensure_ascii=False, indent=2)


# =====================================================================
# 主程序
# =====================================================================

def main() -> None:
    if not math.isfinite(CREDIT_LIMIT) or CREDIT_LIMIT <= 0:
        raise ValueError("CREDIT_LIMIT必须为正数。")

    prepare_output_config()

    result_cache: dict[int, dict] = {}

    # ---- 第一层：100~1800，步长100 ----
    coarse_grid = build_grid(COARSE_MIN, COARSE_MAX, COARSE_STEP)
    coarse_results = run_stage("Coarse", coarse_grid, OUTPUT_ROOT, result_cache)
    coarse_best = best_of(coarse_results)
    if coarse_best is None:
        print("\n[结论] 第一层粗搜索范围内没有可行车队，请提高信用额度或调整范围。")
        return

    coarse_best_fleet = int(coarse_best["fixed_fleet"])
    print(
        f"\n[第一层结果] 当前最高利润车队 F={coarse_best_fleet}，"
        f"三年利润={coarse_best['three_year_profit']:,.2f}"
    )
    if coarse_best_fleet in (coarse_grid[0], coarse_grid[-1]):
        print(
            f"[警告] 第一层最优点位于边界 F={coarse_best_fleet}，"
            "全局最优可能在当前100~1800范围之外。"
        )

    # ---- 第二层：第一层最优点±100，步长10 ----
    refine_min = max(1, coarse_best_fleet - REFINE_HALF_WINDOW)
    refine_max = coarse_best_fleet + REFINE_HALF_WINDOW
    refine_grid = build_grid(refine_min, refine_max, REFINE_STEP)
    # 与第一层重合的点（如700/800/900）从result_cache直接复用，不重跑。
    refine_results = run_stage("Refine", refine_grid, OUTPUT_ROOT, result_cache)
    refine_best = best_of(refine_results) or coarse_best
    refine_best_fleet = int(refine_best["fixed_fleet"])
    print(
        f"\n[第二层结果] 当前最高利润车队 F={refine_best_fleet}，"
        f"三年利润={refine_best['three_year_profit']:,.2f}"
    )

    # ---- 第三层：第二层最优点±10，步长1 ----
    confirm_min = max(1, refine_best_fleet - CONFIRM_HALF_WINDOW)
    confirm_max = refine_best_fleet + CONFIRM_HALF_WINDOW
    confirm_grid = build_grid(confirm_min, confirm_max, CONFIRM_STEP)
    # 与第二层重合的点（中心和左右端点等）同样直接复用，不重跑。
    confirm_results = run_stage("Confirm", confirm_grid, OUTPUT_ROOT, result_cache)
    final_best = best_of(confirm_results) or refine_best

    # 汇总时按车队规模去重。
    all_by_fleet: dict[int, dict] = {}
    for row in coarse_results + refine_results + confirm_results:
        all_by_fleet[int(row["fixed_fleet"])] = row
    all_results = list(all_by_fleet.values())
    plateau = find_plateau(all_results, final_best, PLATEAU_TOL)

    final_summary = {
        "credit_limit": CREDIT_LIMIT,
        "p_o": P_O,
        "financing_profile": financing_profile(),
        "coarse_grid": coarse_grid,
        "coarse_best_fleet": coarse_best_fleet,
        "refine_grid": refine_grid,
        "refine_best_fleet": refine_best_fleet,
        "confirm_grid": confirm_grid,
        "best_fleet": int(final_best["fixed_fleet"]),
        "best_profit": final_best["three_year_profit"],
        "profit_reporting_version": PROFIT_REPORTING_VERSION,
        "best_total_interest_paid": final_best.get("total_interest_paid"),
        "best_weighted_service_rate": final_best.get("weighted_service_rate"),
        "best_final_wom": final_best.get("final_wom"),
        "best_funding_usage_rate": final_best.get("funding", {}).get("usage_rate"),
        "best_inferred_minimum_credit": final_best.get("inferred_minimum_credit"),
        "plateau_tol": PLATEAU_TOL,
        "near_optimal_fleet_range": plateau,
    }
    (OUTPUT_ROOT / "optimal_fixed_fleet.json").write_text(
        json.dumps(final_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 76)
    print("最优固定车队搜索结果")
    print("=" * 76)
    print(f"信用额度: {CREDIT_LIMIT:,.0f}，p_o={P_O}")
    print(f"第一层: {COARSE_MIN}~{COARSE_MAX}，步长={COARSE_STEP}，最优F={coarse_best_fleet}")
    print(f"第二层: {refine_min}~{refine_max}，步长={REFINE_STEP}，最优F={refine_best_fleet}")
    print(f"第三层: {confirm_min}~{confirm_max}，步长={CONFIRM_STEP}")
    print(f"最终最高利润车队: F={final_best['fixed_fleet']}")
    print(f"三年累计利润: {final_best['three_year_profit']:,.2f}")
    print(f"加权总体服务率: {final_best.get('weighted_service_rate', float('nan')):.2%}")
    print(f"最终WOM: {final_best.get('final_wom', float('nan')):.4f}")

    funding = final_best.get("funding", {})
    if funding:
        print(
            f"实际提款: {funding.get('total_draw', float('nan')):,.0f}，"
            f"融资使用率: {funding.get('usage_rate', float('nan')):.2%}"
        )
    if final_best.get("inferred_minimum_credit") is not None:
        print(
            f"该策略反推最低信用额度: "
            f"{final_best['inferred_minimum_credit']:,.0f}"
        )

    if len(plateau) > 1:
        print(
            f"近似最优区间（利润距最高值≤{PLATEAU_TOL:.1%}）: {plateau}"
        )
    print(f"\n完整结果: {OUTPUT_ROOT / 'optimal_fixed_fleet.json'}")


if __name__ == "__main__":
    main()
