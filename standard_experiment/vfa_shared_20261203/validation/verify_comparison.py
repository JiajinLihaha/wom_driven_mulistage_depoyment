"""Cross-check the joint tables, common starting data, and effective use of bins."""
import csv
import json
from pathlib import Path
from collections import Counter
from datetime import datetime
from math import isclose

ROOT = Path(__file__).resolve().parents[3] / "ParaTestResult" / "vfs261203"
OUT = ROOT / "analysis"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def near(a, b):
    if not isclose(float(a), float(b), rel_tol=0, abs_tol=.01):
        raise ValueError((a, b))


def verify():
    runs = (2, 3, 5, 6)
    exit_info = read(ROOT / "batch_exit.json")
    assert exit_info["all_completed"]
    hours = (datetime.fromisoformat(exit_info["utc"]) -
             datetime.fromisoformat(read(ROOT / "supervisor_identity.json")["utc"])).total_seconds() / 3600
    receipts = {g: read(ROOT / f"validation/g{g}_independent_audit.json") for g in runs}
    path = read(ROOT / "g1/greedy_12_quarters.json")["trajectory"]
    summaries = {int(x["group"]): x for x in table(OUT / "five_groups.csv")}
    quarterly = table(OUT / "quarterly.csv")
    assert len(quarterly) == 60 and sorted(summaries) == [1, *runs]
    near(summaries[1]["profit_yuan"], path["total_profit"])
    events, starts, analyses, base, effective = Counter(), {}, {}, {}, {}
    for g in runs:
        d = ROOT / f"g{g}"
        src = read(d / "run_stage_records.json")
        greedy = next(f for f in src["forwards"] if f["phase_label"] == "greedy_init")
        if g == 6:
            assert greedy == path
        for x, y in zip(greedy["stage_records"], path["stage_records"], strict=True):
            for key in ("fleet_size", "wom_pre", "wom_post", "objective", "total_demand", "total_served", "avg_price"):
                near(x[key], y[key])
        cert = receipts[g]
        assert cert["status"] == "verified" and cert["complete_iterations"] == int(summaries[g]["complete_train_iterations"])
        near(cert["profit_yuan"], summaries[g]["profit_yuan"])
        ledger = cert["ledger"]
        assert not ledger["selected_forward_time_limit_call_ids"] and set(ledger["entries_by_kind"]) == {"MILP"}
        events.update(ledger["terminal_events"])
        samples = table(d / "adp_rollout_all_stages.csv")
        base[g] = {(int(row["stage_idx"]), int(row["candidate_fleet"])): float(row["vf_continuation_value"])
                   for row in samples if row["round"] == "A"}
        assert len(base[g]) == cert["rollouts_by_round"]["A"] and set(base[g]) == set(base[2])
        for k, v in base[g].items():
            near(v, base[2][k])
        starts[g] = next(f["stage_records"] for f in src["forwards"] if f["phase_label"] == "train")
        if g in (3, 6):
            bins = cert["train_entry_bin_counts_by_quarter"]
            mixes = cert["train_two_curve_transitions_by_quarter"]
            effective[g] = {
                "quarters_using_multiple_entry_bins": [q for q, counts in enumerate(bins, 1) if len(counts) > 1],
                "interpolated_decisions": sum(mixes.values()),
                "updates_at_boundary": cert["complete_boundary_local_updates"],
                "nonzero_cross_bin_terms_in_train": cert["nonzero_cross_bin_terms_in_train"],
                "comparable_cross_bin_rollout_samples": cert["comparable_cross_bin_rollout_samples"],
                "cross_bin_in_selected": sum(r["wom_base_marginal"] > 0 for r in src["final_selected"]),
                "positive_demand_in_selected": sum(r["wom_demand_marginal"] > 0 for r in src["final_selected"]),
            }
    for g, s in summaries.items():
        rows = [r for r in quarterly if int(r["group"]) == g]
        assert [int(r["quarter"]) for r in rows] == list(range(1, 13))
        near(sum(float(r["profit_yuan"]) for r in rows), s["profit_yuan"])
    contrasts = table(OUT / "profit_differences.csv")
    assert len(contrasts) == 6
    for x in contrasts:
        left, right = (int(x[k]) for k in ("group", "reference"))
        ref = float(summaries[right]["profit_yuan"])
        diff = float(summaries[left]["profit_yuan"]) - ref
        near(x["profit_difference_yuan"], diff)
        near(x["relative_difference_pct"], diff / ref * 100)
        if (left, right) not in ((3, 2), (6, 5)):
            continue
        z = next(i for i, (a, b) in enumerate(zip(starts[left], starts[right]))
                 if abs(a["objective"] - b["objective"]) > .01)
        u, v = starts[left][z], starts[right][z]
        analyses[f"{left}-{right}"] = {
            "first_training_round_first_different_profit_quarter": z + 1,
            "same_pre_state_and_fleet": all(abs(u[k] - v[k]) < 1e-6 for k in
                                            ("budget", "wom_pre", "wom_o_pre", "fleet_size", "wom_marginal_value")),
            "initial_quarter_difference_yuan": u["objective"] - v["objective"],
            "quarter_proxy_gaps": [u["mip_gap"], v["mip_gap"]],
            "final_difference_yuan": diff,
        }
    result = dict(elapsed_hours=hours, common_calibration_A_samples=len(base[2]), ledger=events,
                  effective_use=effective, paired_comparisons=analyses)
    (OUT / "comparison_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    verify()
