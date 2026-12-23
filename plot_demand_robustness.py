"""Draw the two Chapter 5 figures from a completed experiment. Never runs the solver."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from chapter5.plot_style import setup_style, panel_title


def load_csv(summary, stem):
    with (summary / (stem + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(fig, folder, name, data):
    for ext in ("pdf", "svg", "png"):
        fig.savefig(folder / (name + "." + ext), dpi=600)
    fig.savefig(folder / (name + "_preview.png"), dpi=180)
    plt.close(fig)
    (folder / (name + "_data.json")).write_text(
        json.dumps(data, allow_nan=False, indent=2), encoding="utf-8")


def panels():
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.05))
    fig.subplots_adjust(left=.096, right=.985, bottom=.1, top=.878, hspace=.56, wspace=.29)
    for axis in axes.flat:
        axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
        axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    return fig, axes


def plot_random(folder, paths):
    fig, axes = panels()
    panels_info = [
        ("total_profit_yuan", 1e-6, "(a) Total profit", "Total profit (million CNY)"),
        ("service_rate", 100, "(b) Fulfillment rate", "Fulfillment rate (%)"),
        ("terminal_relative_wom", 1, "(c) Terminal relative reputation", r"$r_{13}-r^{\mathrm{o}}_{13}$"),
        ("draw_yuan", 1e-6, "(d) Drawdown of initial capital", "Drawdown (million CNY)"),
    ]
    source = {}
    groups = ("R05", "R10", "R20", "R30")
    for axis, (key, scale, title, label) in zip(axes.flat, panels_info):
        base = float(paths["base"][key]) * scale
        values = [[float(paths[f"{s}_{j:02d}"][key])*scale for j in range(1, 101)] for s in groups]
        source[key] = {"baseline": base, "by_scenario": dict(zip(groups, values))}
        boxes = axis.boxplot(values, widths=.48, patch_artist=True, showmeans=True,
                             medianprops=dict(color="#112D46", linewidth=1.1),
                             boxprops=dict(edgecolor="#346898", linewidth=.75),
                             capprops=dict(color="#346898", linewidth=.75),
                             whiskerprops=dict(color="#346898", linewidth=.75),
                             flierprops=dict(marker="o", markeredgecolor="#346898",
                                             markerfacecolor="white", markersize=2.8, markeredgewidth=.6),
                             meanprops=dict(marker="D", markeredgecolor="white", markeredgewidth=.45,
                                            markerfacecolor="#C44E4E", markersize=4, zorder=4))
        for item, color in zip(boxes["boxes"], ("#C6D5E5", "#9CB8D4", "#729BC3", "#4A7EAF")):
            item.set_facecolor(color)
        axis.axhline(base, color="#666666", linestyle=":", linewidth=1, zorder=3)
        axis.set_xticks(range(1, 5), ["±5%", "±10%", "±20%", "±30%"])
        axis.set_xlabel("Demand fluctuation range")
        axis.set_ylabel(label)
        panel_title(axis, title)
        axis.margins(y=.11)
    fig.legend(handles=[
        Line2D([], [], ls=":", color="#666666", label="Zero-shock baseline"),
        Line2D([], [], color="#112D46", label="Median"),
        Line2D([], [], marker="D", color="#C44E4E", ls="", ms=3.5, label="Mean"),
    ], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(.5,.995))
    save(fig, folder, "random_fluctuations", source)


def plot_shocks(folder, quarterly):
    fig, axes = panels()
    data = {}
    for col, (sign, shock) in enumerate((("p", "+30%"), ("m", "−30%"))):
        for row, (key, scale, title, label) in enumerate((
                ("relative_wom_delta", 1., "Relative reputation", "Change in relative reputation"),
                ("cumulative_profit_delta_yuan", 1e-6, "Cumulative profit", "Profit change (million CNY)"))):
            axis = axes[row, col]
            axis.axhline(0, color="#8A8A8A", ls=":", lw=.85)
            for q, color, marker, style in ((2, "#346898", "o", "-"),
                                            (6, "#C44E4E", "s", "--"), (10, "#338171", "^", "-.")):
                scenario = f"S{q:02d}{sign}"
                values = [float(quarterly[scenario, i][key]) * scale for i in range(1, 13)]
                data.setdefault(scenario, {})[key] = values
                axis.plot(range(1, 13), values, color=color, marker=marker, ls=style, lw=1.,
                          ms=2.3, mew=.6, mfc="white" if q == 6 else color, label=f"Shock in Q{q}")
            axis.set_xticks([1, 3, 5, 7, 9, 12])
            axis.set_xlim(.5, 12.5)
            axis.set_xlabel("Quarter")
            axis.set_ylabel(label)
            axis.margins(y=.1)
            panel_title(axis, f"({'abcd'[2*row+col]}) {title}, {shock} shock")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               frameon=False, ncol=3, bbox_to_anchor=(.5, .995))
    save(fig, folder, "one_quarter_shocks", data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--folder", default="figures")
    args = parser.parse_args()
    state = json.loads((args.batch / "state.json").read_text(encoding="utf-8"))
    if state["status"] != "completed" or state["checked"] != 407:
        parser.error("Only complete, verified paths can be plotted")
    summary = args.batch / state["summary"]
    folder = args.batch / args.folder
    folder.mkdir(exist_ok=False)
    setup_style()
    plot_random(folder, {r["path_id"]: r for r in load_csv(summary, "01_path_totals")})
    plot_shocks(folder, {(r["scenario"], int(r["quarter"])): r
                         for r in load_csv(summary, "04_quarterly")})
    shutil.copyfile(__file__, folder / "plot_demand_robustness.py")
    (folder / "chapter5").mkdir()
    shutil.copyfile(Path(__file__).parent / "chapter5/plot_style.py", folder / "chapter5/plot_style.py")


if __name__ == "__main__":
    main()
