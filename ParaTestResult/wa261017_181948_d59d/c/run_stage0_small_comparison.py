"""固定最佳快照，比较首季度 55/63/70 辆的完整前向运营结果。

不执行训练、反向更新或 Rollout 校准；所有候选独立恢复同一快照。
默认先跑 63 辆，与原最佳轨迹核对。输出独立 JSON 和日志。

这是2026年10月9日历史对照工具。新无息融资/利润报表版本不复用其
检查点；已有55/63/70结果仍有效，历史重现须使用相应冻结版本。
"""
from __future__ import annotations

import argparse
import ast
import copy
from dataclasses import asdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def policy_digest(trainer):
    state = (trainer.family_vfs, trainer.vf_bin_initialized, trainer.rollout_targets)
    return hashlib.sha256(pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "ParaTestResult/adp_stability_validation/credit10000000")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ParaTestResult/adp_stage0_small_comparison_20261009")
    parser.add_argument("--check-only", action="store_true", help="只核对配置和快照，不调用求解器")
    args = parser.parse_args()
    source = args.source_dir.resolve()
    output = args.output_dir.resolve()
    expected_config = {}
    for line in (source / "test_adp_config.txt").read_text(encoding="utf-8-sig").splitlines():
        name, separator, value = line.partition(" = ")
        if separator and name.isupper():
            expected_config[name] = ast.literal_eval(value)
    os.environ["P_O"] = str(expected_config["P_O"])
    os.environ["ADP_CREDIT_LIMIT"] = str(expected_config["ADP_CREDIT_LIMIT"])

    import config
    import adp_trainer as adp_module
    from demand import DemandModel
    from load_data import DATA_PATH, load_data
    from network import TSEN

    mismatches = {name: {"saved": value, "current": getattr(config, name, "MISSING")}
                  for name, value in expected_config.items()
                  if getattr(config, name, "MISSING") != value}
    if mismatches:
        raise RuntimeError(f"当前配置与实验配置不一致，未运行：{mismatches}")
    checkpoint_path = source / "test_adp_best_policy.pkl"
    checkpoint_bytes = checkpoint_path.read_bytes()
    snapshot = pickle.loads(checkpoint_bytes)  # 本项目生成的可信本地快照。
    # 不能用新计息模型重评无息历史策略，再贴上旧55/63/70对照标签。
    expected_financing = {
        "funding_timing_version": config.FUNDING_TIMING_VERSION,
        "credit_limit": snapshot["credit_limit"],
        "loan_annual_interest_rate": config.LOAN_ANNUAL_INTEREST_RATE,
        "loan_periods_per_year": config.LOAN_PERIODS_PER_YEAR,
        "loan_period_interest_rate": config.LOAN_PERIOD_INTEREST_RATE,
        "gamma": config.GAMMA,
        "policy_selection_metric": "undiscounted_net_profit_after_interest",
        "principal_repayment": "none", "credit_revolving": False,
    }
    if snapshot.get("financing") != expected_financing:
        raise RuntimeError("历史对照检查点与当前融资模型不同，拒绝重新求解；已有55/63/70结果继续有效。"
                           "如需历史恢复，使用对应冻结代码；新参数实验须另用新目录。")
    if (snapshot["iteration"], snapshot["phase_label"], snapshot["n_stages"],
            snapshot["credit_limit"], snapshot["p_o"]) != (3, "train", 12, 10000000.0, 10.0):
        raise RuntimeError("本次小对照要求第3轮、1000万元额度、p_o=10、12季度的最佳快照")
    if snapshot["stage_records"][0].fleet_size != 63:
        raise RuntimeError("原最佳快照的首阶段不是63辆")
    data_path = Path(DATA_PATH)
    data = load_data(str(data_path))  # 只读取，不重新生成输入数据。
    print(f"配置核对通过；快照来源=train/3，总利润={snapshot['total_profit']:.6f}")
    print(f"固定策略对照：63 -> 55 -> 70；每季度时限={config.GUROBI_TIME_LIMIT}s，MIPGap={config.MIP_GAP}")
    if args.check_only:
        return
    if output.exists():
        raise FileExistsError(f"输出目录已存在，请用 --output-dir 指定新目录：{output}")
    output.mkdir(parents=True)
    tsen = TSEN(data["tau"])
    original_optimizer = adp_module.StageOptimizer

    class FrozenTrainer(adp_module.ADPTrainer):
        def _initialize_bin_fully_by_lp(self, *args, **kwargs):
            # 此对照不允许前向访问新分箱时改变价值函数。
            raise RuntimeError("候选访问了未初始化分箱，固定快照对照已停止，需核查分箱状态")

    report = {
        "created_at": datetime.now().isoformat(),
        "source_checkpoint": str(checkpoint_path),
        "checkpoint_sha256": hashlib.sha256(checkpoint_bytes).hexdigest(),
        "data_path": str(data_path),
        "data_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "source_iteration": snapshot["iteration"],
        "source_phase": snapshot["phase_label"],
        "credit_limit": snapshot["credit_limit"],
        "p_o": snapshot["p_o"],
        "gamma": config.GAMMA,
        "time_limit_per_stage": config.GUROBI_TIME_LIMIT,
        "mip_gap_target": config.MIP_GAP,
        "original_total_profit": snapshot["total_profit"],
        "original_fleets": [r.fleet_size for r in snapshot["stage_records"]],
        "protocol": "Fresh funding and WOM; same saved VFs/reference prices; fixed Q1 fleet only; no training/calibration",
        "cases": [],
        "status": "running",
    }
    save_json(output / "comparison_summary.json", report)
    for fleet in (63, 55, 70):
        case_dir = output / f"fleet{fleet}"
        print(f"\n========== 固定首阶段 {fleet} 辆 ==========")
        with (output / f"fleet{fleet}_console.log").open("w", encoding="utf-8") as log:
            old_stdout = sys.stdout
            sys.stdout = Tee(old_stdout, log)
            try:
                trainer = FrozenTrainer(tsen, DemandModel(data), output_dir=str(case_dir),
                                        file_prefix=f"fleet{fleet}", credit_limit=snapshot["credit_limit"])
                trainer._best_policy = copy.deepcopy(snapshot)
                trainer._restore_best_policy()
                trainer.last_funding_account = None
                digest_before = policy_digest(trainer)

                class FixedFirstStageOptimizer(original_optimizer):
                    def solve(self, *solve_args, **solve_kwargs):
                        if self.stage == 0:
                            solve_kwargs["fixed_fleet"] = fleet
                        return super().solve(*solve_args, **solve_kwargs)

                started = time.monotonic()
                with patch.object(adp_module, "StageOptimizer", FixedFirstStageOptimizer):
                    records = trainer._forward_pass(None, True, label=f"fixed_Q1_{fleet}")
                elapsed = time.monotonic() - started
                if records is None or len(records) != 12:
                    raise RuntimeError(f"{fleet}辆候选未完成全部12季度")
                digest_after = policy_digest(trainer)
                if digest_before != digest_after:
                    raise RuntimeError("前向求解改变了保存的价值函数，不能作为固定策略对照")
                stages = []
                for record, event in zip(records, trainer.last_funding_account.draw_log):
                    stage = {name: value for name, value in vars(record).items()
                             if name not in ("prices", "od")}
                    stage["funding_settlement"] = asdict(event)
                    stages.append(stage)
                total_profit = sum(r.objective for r in records)
                result = {
                    "first_stage_fleet": fleet,
                    "total_profit": total_profit,
                    "q1_profit": records[0].objective,
                    "q2_to_q12_profit": sum(r.objective for r in records[1:]),
                    "discounted_total_profit": sum(config.GAMMA ** r.stage * r.objective for r in records),
                    "continuation_value_at_q2": sum(config.GAMMA ** (r.stage - 1) * r.objective for r in records[1:]),
                    "vf0_prediction": trainer.family_vfs[0].evaluate(fleet, 0.0),
                    "fleets": [r.fleet_size for r in records],
                    "q1_wom_post": records[0].wom_post,
                    "funding": trainer.last_funding_account.summary(),
                    "max_stage_mip_gap": max(r.mip_gap for r in records),
                    "policy_sha256_before": digest_before,
                    "policy_sha256_after": digest_after,
                    "elapsed_seconds": elapsed,
                    "stages": stages,
                }
                if fleet == 63:
                    result["baseline_total_profit_difference"] = total_profit - snapshot["total_profit"]
                    result["baseline_stage_profit_differences"] = [r.objective - original.objective
                                                                  for r, original in zip(records, snapshot["stage_records"])]
                    result["baseline_fleets_match"] = result["fleets"] == report["original_fleets"]
                save_json(case_dir / "result.json", result)
                report["cases"].append(result)
                save_json(output / "comparison_summary.json", report)
                print(f"[对照完成] F1={fleet}，实际总利润={total_profit:.6f}，Q1={records[0].objective:.6f}，耗时={elapsed:.1f}s")
                if fleet == 63:
                    print(f"[基准核对] 与原第3轮利润差={result['baseline_total_profit_difference']:.6f}；车队轨迹相同={result['baseline_fleets_match']}")
            finally:
                sys.stdout = old_stdout
    by_fleet = {case["first_stage_fleet"]: case for case in report["cases"]}
    comparisons = []
    for lower, upper in ((55, 63), (63, 70), (55, 70)):
        left, right = by_fleet[lower], by_fleet[upper]
        delta_fleet = upper - lower
        comparisons.append({
            "from_fleet": lower, "to_fleet": upper,
            "q1_profit_change": right["q1_profit"] - left["q1_profit"],
            "q2_to_q12_profit_change": right["q2_to_q12_profit"] - left["q2_to_q12_profit"],
            "total_profit_change": right["total_profit"] - left["total_profit"],
            "actual_future_profit_change_per_vehicle": (right["q2_to_q12_profit"] - left["q2_to_q12_profit"]) / delta_fleet,
            "actual_continuation_at_q2_change_per_vehicle": (right["continuation_value_at_q2"] - left["continuation_value_at_q2"]) / delta_fleet,
            "vf0_predicted_change_per_vehicle": (right["vf0_prediction"] - left["vf0_prediction"]) / delta_fleet,
        })
    report["comparisons"] = comparisons
    report["cases"].sort(key=lambda case: case["first_stage_fleet"])
    report["status"] = "completed"
    save_json(output / "comparison_summary.json", report)
    print(f"\n结果已保存：{output / 'comparison_summary.json'}")
    for case in report["cases"]:
        print(f"首阶段{case['first_stage_fleet']}辆：{case['total_profit'] / 10000:.4f}万元")


if __name__ == "__main__":
    main()
