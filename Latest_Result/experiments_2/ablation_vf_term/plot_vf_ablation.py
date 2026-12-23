"""Ablation figure: training curves of the two value-function variants plus the greedy benchmark.

Reads only ../tables/01_scenario_totals.csv and ../tables/05_adp_training_iterations.csv.
Writes 06_vf_ablation_iterations.{png,pdf,svg} and vf_ablation_manifest.json next to this file.
Run with:  python plot_vf_ablation.py
"""
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
TABLES = ROOT.parent / "tables"
MILLION = 1e6
ADP = ("ADP_CURVE", "BASE")
COL = dict(GREEDY="#69727c", ADP_CURVE="#ad4f18", BASE="#006e86")
LABEL = dict(
    GREEDY="Greedy policy (no training)",
    ADP_CURVE=r"ADP, fleet-value curve only ($\mu_s\!=\!0$)",
    BASE=r"ADP, fleet-value curve $+$ reputation term",
)
HASHES = {}


def table(name):
    path = TABLES / name
    HASHES[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def expect(ok, msg):
    if not ok:
        raise ValueError(msg)


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-4)


def load():
    totals = {r["scenario_id"]: r for r in table("01_scenario_totals.csv")}
    expect(set(totals) == {"GREEDY", *ADP}, "Unexpected set of policies")
    profit = {s: float(r["actual_total_profit_yuan"]) / MILLION for s, r in totals.items()}
    rows = table("05_adp_training_iterations.csv")
    expect(not [r for r in rows if r["scenario_id"] == "GREEDY"], "Greedy must have no training rounds")
    curves = {}
    for s in ADP:
        seq = sorted((r for r in rows if r["scenario_id"] == s), key=lambda r: int(r["iteration"]))
        rounds = [int(r["iteration"]) for r in seq]
        values = [float(r["actual_total_profit_yuan"]) / MILLION for r in seq]
        picked = [int(r["iteration"]) for r in seq if r["selected_source"].lower() == "true"]
        expect(rounds == list(range(1, len(rounds) + 1)) and len(picked) == 1, "Bad training round index")
        expect(int(totals[s]["complete_train_count"]) == len(rounds), "Round count differs from totals table")
        expect(int(totals[s]["selected_iteration"]) == picked[0], "Selected round differs from totals table")
        expect(close(values[picked[0] - 1], profit[s]) and close(max(values), profit[s]),
               "Reported profit is not the profit of the selected round")
        curves[s] = (rounds, values, picked[0])
    return profit, curves


def style():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.linewidth": .8, "axes.edgecolor": "#59626a", "axes.labelcolor": "#263039",
                         "xtick.color": "#36434a", "ytick.color": "#36434a", "xtick.labelsize": 8.6,
                         "ytick.labelsize": 8.6, "legend.frameon": False, "svg.fonttype": "none"})


def draw(profit, curves):
    fig, (top, low) = plt.subplots(2, 1, figsize=(7.0, 4.5), sharex=True,
                                   gridspec_kw=dict(height_ratios=[3.25, 1], hspace=.07))
    for ax in (top, low):
        ax.grid(axis="y", color="#d8dee1", lw=.65)
        ax.set_axisbelow(True)
        ax.set_xlim(.5, 13.5)
    for s in ADP:
        rounds, values, picked = curves[s]
        col, filled = COL[s], s == "BASE"
        top.plot(rounds, values, color=col, marker="o" if filled else "s", linestyle="-" if filled else "--",
                 lw=1.55, ms=3.7, markeredgewidth=.9, markeredgecolor=col,
                 markerfacecolor=col if filled else "white", label=LABEL[s])
        top.scatter(picked, values[picked - 1], s=78, marker="*", facecolor=col,
                    edgecolor="white", linewidth=.55, zorder=6)
        dy = 13 if s == "BASE" else -17
        top.annotate(f"round {picked}: {values[picked - 1]:.2f}", (picked, values[picked - 1]),
                     textcoords="offset points", xytext=(9, dy), fontsize=8, color=col, ha="left",
                     arrowprops=dict(arrowstyle="-", lw=.55, color=col, shrinkA=1, shrinkB=3))
    low.axhline(profit["GREEDY"], color=COL["GREEDY"], linestyle=":", lw=1.6)
    low.annotate(f"{profit['GREEDY']:.2f}", (13.3, profit["GREEDY"]), textcoords="offset points",
                 xytext=(0, 5), fontsize=8, color=COL["GREEDY"], ha="right")
    gap = profit["BASE"] - profit["ADP_CURVE"]
    top.set_ylim(71.5, 89.5)
    low.set_ylim(profit["GREEDY"] - 2.2, profit["GREEDY"] + 2.2)
    low.set_yticks([round(profit["GREEDY"])])
    for side in ("top", "right", "bottom"):
        top.spines[side].set_visible(False)
    for side in ("top", "right"):
        low.spines[side].set_visible(False)
    top.tick_params(bottom=False)
    mark = dict(marker=[(-1, -.6), (1, .6)], markersize=7, linestyle="none", color="#59626a",
                mec="#59626a", mew=.9, clip_on=False)
    top.plot([0], [0], transform=top.transAxes, **mark)
    low.plot([0], [1], transform=low.transAxes, **mark)
    low.set_xticks(range(1, 14))
    low.set_xlabel("ADP training round", fontsize=9.2)
    fig.text(.022, .57, "Cumulative actual profit over 12 quarters (CNY million)", rotation=90,
             va="center", ha="center", fontsize=9.2, color="#263039")
    handles = [Line2D([], [], color=COL[s], marker=m, linestyle=ls, lw=1.6, markersize=4,
                      markerfacecolor=COL[s] if s == "BASE" else "white", markeredgecolor=COL[s])
               for s, m, ls in (("BASE", "o", "-"), ("ADP_CURVE", "s", "--"), ("GREEDY", "", ":"))]
    handles.append(Line2D([], [], linestyle="none", marker="*", markersize=9, color="#42494e"))
    names = [LABEL["BASE"], LABEL["ADP_CURVE"], LABEL["GREEDY"], "Selected round"]
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(.54, 1.0), ncol=2,
               fontsize=8.5, columnspacing=1.6, handletextpad=.6, borderaxespad=.2)
    fig.subplots_adjust(left=.115, right=.985, top=.845, bottom=.115)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(ROOT / f"06_vf_ablation_iterations.{ext}", dpi=360, facecolor="white")
    plt.close(fig)
    return gap


def main():
    profit, curves = load()
    style()
    gap = draw(profit, curves)
    (ROOT / "vf_ablation_manifest.json").write_text(json.dumps({
        "figure": "06_vf_ablation_iterations",
        "matplotlib": matplotlib.__version__,
        "input_sha256": HASHES,
        "profit_cny_million": {s: round(v, 4) for s, v in profit.items()},
        "selected_round": {s: curves[s][2] for s in ADP},
        "reputation_term_gain_cny_million": round(gap, 4),
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("profit (CNY million):", {s: round(v, 2) for s, v in profit.items()})
    print("selected rounds:", {s: curves[s][2] for s in ADP}, "| reputation-term gain:", round(gap, 2))


if __name__ == "__main__":
    main()
