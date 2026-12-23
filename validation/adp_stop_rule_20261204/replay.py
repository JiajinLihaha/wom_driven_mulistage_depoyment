"""Retrospective stopping decisions on saved ADP forwards. No optimizer imports."""
import json
import math
import re
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "ParaTestResult"
BATCHES = {
    "vfs261203": ("g2", "g3", "g5", "g6"),
    "wa261017_181948_d59d": ("ao", "ax"),
    "as261018_230205_a9d4": ("capital_500", "capital_1000", "capital_1500", "capital_2000", "capital_2500", "po_10"),
    "as261020_224015_eede": ("po_6", "po_8", "po_12", "po_14"),
    "wt261101_172718_940e": ("threshold_80", "threshold_85", "threshold_90", "threshold_95"),
}
TOLS = {"0.05%": 0.0005, "0.5%": 0.005, "1%": 0.01, "5%": 0.05}
GATES = re.compile(r"\[刷新覆盖\].*?完成轮转=(True|False),\s*当前分箱有完整策略样本=(True|False)")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def replay(batch, case):
    path = RESULTS / batch / case
    cfg = read(path / "run_manifest.json")["configuration"]
    assert (cfg["ADP_CONVERGENCE_TOL"], cfg["ADP_CONVERGENCE_PATIENCE"], cfg["ADP_MIN_ITER"],
            cfg["ROLLOUT_VF_BOOTSTRAP_ENABLED"], cfg["N_STAGES"]) == (0.01, 2, 3, True, 12)
    raw = read(path / "run_stage_records.json")
    training = [x for x in raw["forwards"] if x["phase_label"] == "train"]
    gates = GATES.findall((path / "run_stdout.log").read_text(encoding="utf-8-sig"))
    stop = read(next(path.glob("*rollout_training_diagnostics.json")))["stop"]
    assert len(training) == len(gates) == stop["iteration"]
    details, prev = [], None
    streak = dict.fromkeys(TOLS, 0)
    first_pair = dict.fromkeys(TOLS)
    first_stop = dict.fromkeys(TOLS)
    for i, (entry, (rot, ready)) in enumerate(zip(training, gates), 1):
        profit = entry["total_profit"]
        stages = entry["stage_records"]
        assert entry["iteration"] == i and len(stages) == 12
        assert math.isclose(profit, sum(q["objective"] for q in stages), rel_tol=0, abs_tol=1e-4)
        delta = None if prev is None else profit - prev
        rate = None if prev is None else abs(delta) / max(abs(prev), 1.0)
        eligible = (rot, ready) == ("True", "True") and i != 2
        for label, tol in TOLS.items():
            streak[label] = streak[label]+1 if (rate is not None and i >= cfg["ADP_MIN_ITER"] and rate < tol) else 0
            if streak[label] >= cfg["ADP_CONVERGENCE_PATIENCE"]:
                if first_pair[label] is None:
                    first_pair[label] = i
                if eligible and first_stop[label] is None:
                    first_stop[label] = i
        details.append(dict(iteration=i, profit_yuan=profit, delta_yuan=delta, relative_change=rate,
                            rotation_complete=rot=="True", active_curves_ready=ready=="True"))
        # Full calibration B takes place after the second forward. No comparison of 3 against 2.
        prev = None if i == 2 else profit
        if i == 2:
            streak = dict.fromkeys(TOLS, 0)
    assert first_stop["1%"] == stop["iteration"]
    assert math.isclose(details[-1]["relative_change"], stop["relative_change"], abs_tol=1e-14)
    return dict(batch=batch, case=case, first_profit_pair=first_pair, first_stop_in_observed_rounds=first_stop,
                rounds=details)


if __name__ == "__main__":
    runs = [replay(b, c) for b, cases in BATCHES.items() for c in cases]
    summary = {t: dict(Counter(str(s["first_stop_in_observed_rounds"][t] or "not_in_record")
                               for s in runs)) for t in TOLS}
    (HERE / "stop_replay.json").write_text(json.dumps({
        "scope": "Four latest VFA training runs and 16 unique New_Result ADP runs. Excludes greedy and fixed searches.",
        "interpretation": "null means no eligible round within the saved prefix. Future profits are unknown.",
        "tolerances": TOLS, "summary": summary, "runs": runs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "ADP 训练停止规则回放（截至各场正式训练最后保存的一轮）", "",
        "样本为最近四组价值函数训练及 New_Result 所用的 16 场独立 ADP 训练。各场均实际运行 13 轮。",
        "只使用正式训练前向求得的 12 季实际利润，不含贪心初始化、最终重评和历史最佳值序列。",
        "利润变化取与前一轮之差的绝对值除以前一轮利润的绝对值（分母最低 1 元）。",
        "第 2 轮后校准 B 重置比较；完整停止还要求轮转完成且当前使用的曲线已有样本。", "",
        "批次 / 场景\t仅利润连续两次<0.05%的首轮\t完整条件下可停轮次(0.05%)\t仅利润连续两次<0.5%的首轮\t完整条件下可停轮次(0.5%)\t第12轮绝对变化率\t第13轮绝对变化率",
    ]
    for s in runs:
        last = s["rounds"][-2:]
        fields = [s["batch"] + "/" + s["case"], str(s["first_profit_pair"]["0.05%"] or "未出现"),
                  str(s["first_stop_in_observed_rounds"]["0.05%"] or "截至第13轮未满足"),
                  str(s["first_profit_pair"]["0.5%"] or "未出现"),
                  str(s["first_stop_in_observed_rounds"]["0.5%"] or "截至第13轮未满足"),
                  *(f"{r['relative_change']:.5%}" for r in last)]
        lines.append("\t".join(fields))
    lines += ["", f"按 0.5%（代码值 0.005），{summary['0.5%'].get('13', 0)}/{len(runs)} 场在第 13 轮可停。",
              "按 1% 或代码值 0.05（即 5%），20 场均会在第 13 轮停。",
              "按 0.05%（代码值 0.0005），6 场在第 13 轮可停，其余 14 场记录不足以判断何时能停。",
              "利润平台不构成价值函数收敛证明。本次没有重跑策略或修改训练参数。"]
    (HERE / "历史停止轮次.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
    print(summary)
