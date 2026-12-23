"""Plot recorded ADP unit-price distributions weighted by positive platform demand."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter
import numpy as np


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def weighted_quantile(prices, weights, fraction):
    return float(prices[np.searchsorted(np.cumsum(weights), weights.sum() * fraction, side="left")])


def save_figure(figure, directory, stem):
    figure.savefig(directory / (stem + ".png"), dpi=240, facecolor="white")
    figure.savefig(directory / (stem + ".svg"), facecolor="white")
    plt.close(figure)


def recorded_policy_caption(source_manifest, input_dir):
    """Describe saved policy metadata without importing the current model/config."""
    financing = source_manifest.get("financing_parameters") or {}

    def number(mapping, names):
        for name in names:
            value = mapping.get(name)
            if value is not None:
                if isinstance(value, bool):
                    raise ValueError(f"Invalid saved numeric metadata: {name}")
                value = float(value)
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid saved numeric metadata: {name}")
                return value
        return None

    credit = number(financing, ("credit_limit", "credit_limit_yuan"))
    if credit is None:
        credit = number(source_manifest, ("credit_limit", "credit_limit_yuan"))
    credit_source = None
    if credit is None:
        # Exported files may be copied beside their frozen run manifest. Use only
        # a manifest whose hash was recorded in the price export, never live config.
        for recorded in source_manifest.get("sources", []):
            recorded_path = Path(recorded["path"])
            if recorded_path.name != "run_manifest.json":
                continue
            candidates = [Path(input_dir).parent / "run_manifest.json", recorded_path]
            for candidate in dict.fromkeys(candidates):
                if not candidate.is_file():
                    continue
                if sha256(candidate) != recorded["sha256"]:
                    if candidate == recorded_path:
                        raise ValueError("Recorded run manifest fingerprint mismatch")
                    continue
                run_manifest = json.loads(candidate.read_text(encoding="utf-8"))
                credit = number(run_manifest.get("scenario", {}), ("credit_limit", "credit_limit_yuan"))
                if credit is not None:
                    credit_source = {"path": str(candidate.resolve()), "sha256": recorded["sha256"]}
                    break
            if credit is not None:
                break

    phase = source_manifest.get("selected_phase")
    iteration = source_manifest.get("selected_iteration")
    if phase == "train" and iteration is not None:
        policy_text = f"训练第{iteration}轮选中策略"
    elif phase == "greedy_init":
        policy_text = "贪心初始化选中策略"
    elif phase == "final_eval_candidate":
        policy_text = "最终重评选中策略" + (f"（记录{iteration}）" if iteration is not None else "")
    elif phase:
        policy_text = f"{phase}选中策略" + (f"（记录{iteration}）" if iteration is not None else "")
    else:
        policy_text = "策略阶段未记录" + (f"（记录{iteration}）" if iteration is not None else "")
    credit_text = f"信用额度{credit / 10000:g}万元" if credit is not None else "信用额度未记录"
    rate = number(financing, ("loan_annual_interest_rate", "annual_interest_rate"))
    timing = financing.get("funding_timing_version", financing.get("financing_version"))
    note = source_manifest.get("historical_financing_note")
    legacy_zero_notes = {"original_no_interest_completed_baseline",
                         "original_no_interest_checkpoint_without_financing_metadata"}
    if rate is not None:
        financing_text = "无息融资" if rate == 0 else f"名义年贷款利率{rate * 100:g}%"
        if timing and str(timing).startswith("legacy"):
            financing_text += "（历史口径）"
    elif note in legacy_zero_notes:
        financing_text = "历史无息融资（旧记录）"
    else:
        financing_text = "融资利率未记录（历史/未知口径）"
    p_o = number(source_manifest, ("p_o",))
    if p_o not in (6., 8., 12., 14.):
        raise ValueError("Saved rival price missing or outside this four-scenario experiment")
    return {
        "p_o": p_o,
        "caption": "；".join((policy_text, f"竞争价格po={p_o:g}元/15分钟", credit_text, financing_text)),
        "selected_phase": phase, "selected_iteration": iteration,
        "credit_limit_yuan": credit, "loan_annual_interest_rate": rate,
        "funding_timing_version": timing, "source_financing_note": note,
        "financing_parameters": financing, "credit_source": credit_source,
    }


def build(input_dir, output_dir):
    hist_path, summary_path = input_dir / "stage_price_histogram.csv", input_dir / "stage_price_summary.csv"
    export_manifest_path = input_dir / "price_export_manifest.json"
    source_manifest = json.loads(export_manifest_path.read_text(encoding="utf-8"))
    policy_metadata = recorded_policy_caption(source_manifest, input_dir)
    source_fingerprints = {x["relative_path"]: x["sha256"] for x in source_manifest["files"]}
    for path in (hist_path, summary_path, input_dir / "positive_demand_price_quotes.csv"):
        if sha256(path) != source_fingerprints[path.name]:
            raise ValueError(f"Price export fingerprint mismatch: {path.name}")
    histogram, raw_summary = read_csv(hist_path), read_csv(summary_path)
    stages = sorted({int(x["stage"]) for x in histogram})
    if stages != list(range(1, 13)):
        raise ValueError("Expected complete quarters 1 through 12")
    levels = np.array(sorted({float(x["unit_price_yuan_per_15min"]) for x in histogram}))
    weights = np.zeros((12, len(levels)))
    positive_cells = np.zeros_like(weights, dtype=int)
    for row in histogram:
        z = int(row["stage"]) - 1
        k = list(levels).index(float(row["unit_price_yuan_per_15min"]))
        weights[z, k] = float(row["chosen_platform_demand_representative_day"])
        positive_cells[z, k] = int(row["positive_demand_quote_cells"])
    if len(histogram) != weights.size or np.any(weights < 0) or np.any(weights.sum(axis=1) <= 0):
        raise ValueError("Missing, repeated, or invalid histogram records")
    # Independent aggregation from positive-demand quote records excludes zero demand explicitly.
    detail_weights = np.zeros_like(weights)
    detail_cells = np.zeros_like(positive_cells)
    details = read_csv(input_dir / "positive_demand_price_quotes.csv")
    for row in details:
        demand = float(row["chosen_platform_demand_representative_day"])
        if demand <= 0 or row["pricing_active"] != "True":
            raise ValueError("Unexpected inactive/zero-demand quote in positive subset")
        z = int(row["stage"]) - 1
        k = list(levels).index(float(row["unit_price_yuan_per_15min"]))
        detail_weights[z, k] += demand
        detail_cells[z, k] += 1
    if not np.array_equal(weights, detail_weights) or not np.array_equal(positive_cells, detail_cells):
        raise ValueError("Demand histogram differs from underlying positive-demand quotes")
    totals = weights.sum(axis=1)
    shares = weights / totals[:, None]
    means = shares @ levels
    for z in range(12):
        original = next(x for x in raw_summary if int(x["stage"]) == z + 1)
        if abs(means[z] - float(original["chosen_demand_weighted_mean_unit_price"])) > 1e-8:
            raise ValueError("Demand-weighted mean does not match recorded export summary")
        if abs(shares[z].sum() - 1) > 1e-12:
            raise ValueError("Quarter distribution does not sum to one")
    font_path = Path("C:/Windows/Fonts/msyh.ttc")
    if not font_path.exists():
        raise FileNotFoundError("Chinese plotting font Microsoft YaHei is required")
    font_manager.fontManager.addfont(str(font_path))
    chinese_font = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.family": chinese_font, "axes.unicode_minus": False,
                         "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#A9B2BD", "axes.linewidth": 0.7,
                         "xtick.color": "#344154", "ytick.color": "#344154",
                         "text.color": "#243247", "axes.labelcolor": "#243247",
                         "svg.fonttype": "path"})
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite plots: {output_dir}")
    output_dir.mkdir(parents=True)
    data_rows, statistic_rows = [], []
    for z in range(12):
        for k, price in enumerate(levels):
            data_rows.append({"stage": z + 1, "unit_price_yuan_per_15min": float(price),
                              "positive_demand_quote_cells": int(positive_cells[z, k]),
                              "platform_demand_representative_day": float(weights[z, k]),
                              "demand_weighted_share": float(shares[z, k]),
                              "demand_weighted_percent": float(shares[z, k] * 100)})
        statistic_rows.append({"stage": z + 1, "platform_demand_representative_day": float(totals[z]),
                               "positive_demand_quote_cells": int(positive_cells[z].sum()),
                               "demand_weighted_mean_price": float(means[z]),
                               "demand_weighted_p25_price": weighted_quantile(levels, weights[z], .25),
                               "demand_weighted_median_price": weighted_quantile(levels, weights[z], .5),
                               "demand_weighted_p75_price": weighted_quantile(levels, weights[z], .75),
                               "demand_weighted_std_price": float(np.sqrt(shares[z] @ ((levels - means[z]) ** 2))),
                               "price20_demand_share": float(shares[z, list(levels).index(20.0)]),
                               "zero_demand_quotes_excluded": True})
    write_csv(output_dir / "demand_weighted_distribution.csv", data_rows)
    write_csv(output_dir / "demand_weighted_quarterly_summary.csv", statistic_rows)
    fig, axes = plt.subplots(3, 4, figsize=(17, 10.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.066, right=.985, bottom=.11, top=.865, hspace=.39, wspace=.16)
    ymax = max(30, math.ceil(float(shares.max() * 100) / 5) * 5)
    for z, ax in enumerate(axes.flat):
        ax.bar(levels, shares[z] * 100, width=.78, color="#397AAB", edgecolor="white", linewidth=.45, zorder=3)
        ax.axvline(means[z], color="#CE7930", linewidth=1.7, linestyle=(0, (4, 2)), zorder=4)
        ax.set_title(f"第{z+1}季度   需求加权均价 {means[z]:.2f}", fontsize=12.2, pad=11)
        ax.set_xlim(levels.min() - .6, levels.max() + .6)
        ax.set_ylim(0, ymax)
        ax.set_xticks(np.arange(6, 21, 2))
        ax.set_yticks(np.arange(0, ymax + .1, 10))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
        ax.grid(axis="y", color="#E2E8EF", linewidth=.65, zorder=0)
        ax.tick_params(axis="both", labelsize=10, length=3)
        if z % 4 == 0:
            ax.set_ylabel("本季度需求占比", fontsize=11)
        if z >= 8:
            ax.set_xlabel("单价（元/15分钟）", fontsize=11, labelpad=9)
    fig.suptitle("ADP最终策略：12季度需求量加权价格分布", fontsize=21, y=.975, fontweight="bold")
    fig.text(.5, .928, "按各价位对应的本平台需求量归一化；零需求报价不计入；橙色虚线为需求加权均价",
             ha="center", fontsize=12, color="#596577")
    fig.text(.067, .052, policy_metadata["caption"], fontsize=10.5, color="#596577")
    fig.text(.067, .026, "口径：季度代表日，包含未服务需求；每行图对应一年。", fontsize=10.5, color="#596577")
    save_figure(fig, output_dir, "price_distribution_12_quarters")
    fig, (ax_heat, ax_mean) = plt.subplots(1, 2, figsize=(15, 8.3), gridspec_kw={"width_ratios": [1.42, 1]})
    fig.subplots_adjust(left=.08, right=.96, bottom=.14, top=.815, wspace=.32)
    heat = ax_heat.imshow(shares * 100, origin="upper", aspect="auto", cmap="Blues", vmin=0, vmax=float(shares.max() * 100))
    ax_heat.set_xticks(range(len(levels)), [str(int(x)) for x in levels])
    ax_heat.set_yticks(range(12), [f"第{x}季度" for x in range(1, 13)])
    ax_heat.set_xlabel("单价（元/15分钟）", labelpad=12)
    ax_heat.set_title("各季度需求份额", fontsize=14, pad=15)
    ax_heat.set_xticks(np.arange(-.5, len(levels), 1), minor=True)
    ax_heat.set_yticks(np.arange(-.5, 12, 1), minor=True)
    ax_heat.grid(which="minor", color="white", linewidth=.7)
    ax_heat.tick_params(which="minor", bottom=False, left=False)
    colorbar = fig.colorbar(heat, ax=ax_heat, pad=.025, fraction=.045)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    colorbar.set_label("本季度需求占比", labelpad=12)
    quarters = np.arange(1, 13)
    ax_mean.plot(quarters, means, "o-", color="#397AAB", linewidth=2.2, markersize=6)
    q25 = [x["demand_weighted_p25_price"] for x in statistic_rows]
    q75 = [x["demand_weighted_p75_price"] for x in statistic_rows]
    ax_mean.fill_between(quarters, q25, q75, alpha=.13, color="#397AAB", label="需求加权25%—75%分位区间")
    for z, mean in enumerate(means):
        ax_mean.annotate(f"{mean:.2f}", (z+1, mean), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9.5)
    ax_mean.set_xlim(.7, 12.3)
    ax_mean.set_ylim(6, 19)
    ax_mean.set_xticks(quarters)
    ax_mean.set_xlabel("季度", labelpad=12)
    ax_mean.set_ylabel("单价（元/15分钟）", labelpad=10)
    ax_mean.set_title("需求加权均价变化", fontsize=14, pad=15)
    ax_mean.grid(axis="y", color="#E2E8EF", linewidth=.7)
    ax_mean.legend(loc="lower right", frameon=False, fontsize=9.5)
    fig.suptitle("价格变化概览", fontsize=21, y=.975, fontweight="bold")
    fig.text(.5, .921, "零需求报价已排除；每季度分别按本平台需求量加权", ha="center", fontsize=12, color="#596577")
    fig.text(.08, .065, policy_metadata["caption"], fontsize=10.5, color="#596577")
    fig.text(.08, .035, "需求包含未服务部分，不是实际成交订单分布。", fontsize=10.5, color="#596577")
    save_figure(fig, output_dir, "price_distribution_overview")
    result = {"created_utc": datetime.now(timezone.utc).isoformat(),
              "p_o": policy_metadata["p_o"],
              "selected_iteration": policy_metadata["selected_iteration"],
              "selected_phase": policy_metadata["selected_phase"],
              "policy_source_caption": policy_metadata["caption"],
              "credit_limit_yuan": policy_metadata["credit_limit_yuan"],
              "loan_annual_interest_rate": policy_metadata["loan_annual_interest_rate"],
              "funding_timing_version": policy_metadata["funding_timing_version"],
              "financing_parameters": policy_metadata["financing_parameters"],
              "source_financing_note": policy_metadata["source_financing_note"], "zero_demand_quotes_excluded": True,
              "weight": "chosen_platform_demand_representative_day", "unit_price_unit": "yuan_per_15min",
              "distribution_formula": "sum(positive_demand_at_price)/sum(all_positive_demand_in_same_quarter)",
              "weighted_quantile_method": "discrete_inverse_CDF", "quarters": stages,
              "positive_quote_rows": len(details), "quarter_demand_totals": totals.tolist(),
              "quarter_demand_weighted_means": means.tolist(), "no_solver_called": True,
              "checks": {"positive_quotes_only": True, "histogram_matches_detail_records": True,
                         "per_quarter_distribution_sums_to_one": True, "weighted_means_match_original_summary": True},
              "sources": [{"path": str(p), "sha256": sha256(p)} for p in
                          (hist_path, summary_path, input_dir / "positive_demand_price_quotes.csv", export_manifest_path, Path(__file__).resolve())],
              "files": [{"relative_path": p.relative_to(output_dir).as_posix(), "sha256": sha256(p)}
                        for p in sorted(output_dir.iterdir()) if p.is_file()]}
    if policy_metadata["credit_source"] is not None:
        result["sources"].append(policy_metadata["credit_source"])
    (output_dir / "plot_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output_directory": str(output_dir), "positive_quote_rows": len(details),
                      "quarter_demand_weighted_means": means.tolist(), "checks": result["checks"]}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build(args.input_dir.resolve(), args.output_dir.resolve())
