"""固定车队搜索。直接运行时，比较额度 3,000 万元、竞争价 10 元的固定规模方案。

从首季租金确定可搜索的规模上限，每 50 辆粗筛。对局部峰、近优点和
可行性边界附近的区间每 10 辆复查，再围绕收益最高的五个规模逐辆确认。
各候选独立进行逐季度即期优化，按三年累计实际利润排名。所得冠军限于
已测试的规模。候选与当前需求、模型和搜索协议一致时，才从缓存续读。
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

# 批量竞争价实验用子进程的 SEARCH_* 参数覆盖这两个默认值。
CREDIT_LIMIT = float(os.environ.get("SEARCH_CREDIT_LIMIT", "30000000"))
P_O = float(os.environ.get("SEARCH_P_O", "10.0"))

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
    # 本轮首次运行时保持为空；中断后再次运行会自动读取 OUTPUT_ROOT 下
    # 已完成的 coarse/middle/fine/edge 结果。外部目录须为同协议搜索的阶段目录。
]


# 必须在导入 run_fixed_fleet/config/model 之前设置竞争价格。
os.environ["P_O"] = str(P_O)

from config import (
    GAMMA, N_STAGES, LOAN_ANNUAL_INTEREST_RATE, LOAN_PERIODS_PER_YEAR,
    LOAN_PERIOD_INTEREST_RATE, FUNDING_TIMING_VERSION, PROFIT_REPORTING_VERSION,
    DAYS_PER_STAGE, C_LEASE_BASE,
)
from funding import FundingAccount

from fixed_capital_common import (fixed_market_profile, fixed_market_tag, COARSE_STEP, FINE_RADIUS, MIDDLE_STEP, NEAR_FRACTION,
                                 SEARCH_PROTOCOL, TOP_COUNT, edge_grid, fine_grid, initial_grid,
                                 middle_grid, ranked_centers, refinement_grid, write_json)


def scenario_dir(root, p_o, credit):
    return (Path(root) / "ParaTestResult" / "fixed_top5_v1" / fixed_market_tag()
            / (f"po{p_o:g}_c{int(credit)}_"
               f"{FUNDING_TIMING_VERSION}_annual{LOAN_ANNUAL_INTEREST_RATE:g}"))


OUTPUT_ROOT = scenario_dir(BASE_DIR, P_O, CREDIT_LIMIT)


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

    # 同一配置中，只复用已完成核验的候选。
    for phase in ("coarse", "middle", "fine", "edge"):
        paths.append(OUTPUT_ROOT / phase / f"F{fleet:04d}" / "fixed_fleet_summary.json")

    for root in REUSE_RESULT_DIRS:
        other = Path(root)
        try:
            meta = json.loads((other.parent / "experiment_config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if meta == search_configuration():
            paths.append(other / f"F{fleet:04d}" / "fixed_fleet_summary.json")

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
        if source["feasible"] and (source.get("three_year_profit") is None
                                   or len(source.get("stage_metrics") or []) != N_STAGES):
            continue
        if source.get("market_profile") != fixed_market_profile() or not has_current_financing_profile(source):
            continue

        # 外部历史结果只能在信用额度完全相同的情况下复用。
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
        if existing.get("market_profile") != fixed_market_profile() or not has_current_financing_profile(existing):
            raise FileExistsError(f"拒绝覆盖其他口碑或融资版本的结果：{run_dir}")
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
        return result_cache[fleet]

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
        status = "可行" if summary.get("feasible") else summary.get("status_tag", "未取得可行结果")
        profit = summary.get("three_year_profit")
        profit_text = f"{float(profit):,.2f}" if profit is not None else "N/A"
        print(f"       → {status}，三年利润={profit_text}")

    return results


def search_configuration(credit=None, p_o=None) -> dict:
    credit = CREDIT_LIMIT if credit is None else credit
    return {
        "credit_limit": credit,
        "p_o": P_O if p_o is None else p_o,
        "market_profile": fixed_market_profile(),
        "financing_profile": financing_profile(),
        "search_protocol": SEARCH_PROTOCOL,
        "search_source_sha256": {name: hashlib.sha256((BASE_DIR / name).read_bytes()).hexdigest()
                                 for name in ("search_optimal_fixed_fleet.py", "fixed_capital_common.py")},
        "initial_upper_bound": math.floor(credit / (DAYS_PER_STAGE * C_LEASE_BASE)),
        "coarse_step": COARSE_STEP, "near_fraction": NEAR_FRACTION, "middle_step": MIDDLE_STEP,
        "top_k": TOP_COUNT, "fine_radius": FINE_RADIUS, "plateau_tol": PLATEAU_TOL,
    }


def prepare_output_config() -> None:
    """同配置可中断续读；任何实验参数变化都要求新目录。"""
    expected = search_configuration()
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

    from load_data import verify_current_demand
    verify_current_demand()
    prepare_output_config()

    upper = search_configuration()["initial_upper_bound"]
    cache: dict[int, dict] = {}
    phases: dict[str, list[int]] = {}

    def evaluate(phase, targets):
        fresh = sorted(set(targets).difference(cache))
        phases.setdefault(phase, []).extend(fresh)
        if fresh:
            run_stage(phase, fresh, OUTPUT_ROOT, cache)
            write_json(OUTPUT_ROOT / phase / "stage_results.json", [cache[n] for n in phases[phase]])

    def planning_row(fleet):
        row = cache[fleet]
        return {"fixed_fleet": fleet, "three_year_profit": row.get("three_year_profit"),
                "feasible": row["feasible"], "status_tag": row.get("status_tag") or
                ("completed_feasible" if row["feasible"] else "unresolved")}

    coarse = initial_grid(upper, COARSE_STEP) if upper > 0 else []
    evaluate("coarse", coarse)
    coarse_rows = [planning_row(n) for n in coarse]
    windows = refinement_grid(coarse_rows, upper, NEAR_FRACTION, COARSE_STEP) if coarse else []
    scan = middle_grid(windows, MIDDLE_STEP)
    evaluate("middle", scan)
    centers = ranked_centers([planning_row(n) for n in cache], TOP_COUNT)
    evaluate("fine", fine_grid(centers, upper, FINE_RADIUS) if centers else [])
    phases["edge"] = []
    while True:
        leaders = ranked_centers([planning_row(n) for n in cache], 1)
        if not leaders:
            break
        missing = set(edge_grid(leaders[0], set(cache), upper, FINE_RADIUS)).difference(cache)
        if not missing:
            break
        evaluate("edge", missing)

    final_best = cache[leaders[0]] if leaders else {}
    coarse_best = ranked_centers(coarse_rows, 1)
    plateau = find_plateau(list(cache.values()), final_best, PLATEAU_TOL) if leaders else []
    unresolved = sorted(n for n in cache if planning_row(n)["status_tag"] == "unresolved")
    final_summary = {
        **search_configuration(), "evaluated_by_phase": phases, "evaluated_fleets": sorted(cache),
        "coarse_best_fleet": coarse_best[0] if coarse_best else None,
        "refine_best_fleet": centers[0] if centers else None, "fine_centers": centers,
        "exhaustive_integer_coverage": len(cache) == upper, "global_optimum_claimed": False,
        "unresolved_fleets": unresolved, "status": ("completed_with_unresolved" if unresolved
                                                    else "completed" if leaders else "no_feasible_candidate"),
        "best_fleet": final_best.get("fixed_fleet"), "best_profit": final_best.get("three_year_profit"),
        "profit_reporting_version": PROFIT_REPORTING_VERSION,
        "best_total_interest_paid": final_best.get("total_interest_paid"),
        "best_weighted_service_rate": final_best.get("weighted_service_rate"),
        "best_final_wom": final_best.get("final_wom"),
        "best_funding_usage_rate": final_best.get("funding", {}).get("usage_rate"),
        "best_inferred_minimum_credit": final_best.get("inferred_minimum_credit"),
        "near_optimal_fleet_range": plateau,
    }
    write_json(OUTPUT_ROOT / "optimal_fixed_fleet.json", final_summary)
    print(f"已检查 {len(cache)} 个不同规模，细查中心为 {centers}。")
    if not leaders:
        print("已测规模中没有完成全部季度的可行候选。")
        return
    print(f"已测最高利润车队为 {leaders[0]} 辆，累计三年利润 {final_best['three_year_profit']:,.2f} 元。")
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
