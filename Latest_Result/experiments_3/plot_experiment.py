"""Rebuild the credit-sensitivity figures from the two local CSV tables.

Run as python plot_experiment.py in an archived copy, or pass an archive root.
Amounts in the input tables are in units of CNY 10,000. All monetary axes
except the unit price are in CNY million. No model or solver is loaded.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter

LEVELS = (400, 600, 800, 1000, 1200)
IDS = tuple(f"C{n}" for n in LEVELS)
X = [n / 100 for n in LEVELS]
Q = list(range(1, 13))
STYLES = [
    ("#59646c", "s", (0, (3, 1.5))),
    ("#ad5c19", "^", (0, (5, 1.5, 1.2, 1.5))),
    ("#238365", "D", (0, (1.2, 1.35))),
    ("#74538f", "v", (0, (6, 2))),
    ("#005778", "o", "-"),
]
INK = "#253d4a"
ACCENT = "#086d84"
REVERSE = "#b04f28"
TABLES = ("01_scenario_totals.csv", "02_quarterly_metrics.csv")
FIGURES = ("01_profit_and_increment", "02_quarterly_operations", "03_credit_use")


def check(test, message):
    if not test:
        raise ValueError(message)


def num(row, column):
    v = float(row[column])
    check(math.isfinite(v), f"Non-finite {column} in {row['scenario_id']}")
    return v


def eq(x, y):
    return math.isclose(x, y, abs_tol=1e-5, rel_tol=1e-9)


def load(root):
    records = []
    for name in TABLES:
        with (root / "tables" / name).open(encoding="utf-8-sig", newline="") as src:
            records.append(list(csv.DictReader(src)))
    totals, quarters = records
    check(len(totals) == 5 and len(quarters) == 60, "Need five scenarios of 12 quarters each")
    by_id = {r["scenario_id"]: r for r in totals}
    check(set(by_id) == set(IDS), "The five credit limits do not match the experiment")
    trajectories = []
    for sid, limit in zip(IDS, LEVELS):
        total = by_id[sid]
        rows = sorted((r for r in quarters if r["scenario_id"] == sid), key=lambda r: num(r, "quarter"))
        check([num(r, "quarter") for r in rows] == Q, f"Quarter sequence mismatch in {sid}")
        profit = draw = 0.0
        for q, r in enumerate(rows, 1):
            check(num(r, "credit_wan") == limit and num(total, "credit_wan") == limit, f"Wrong limit for {sid}")
            profit += num(r, "profit_wan")
            draw += num(r, "draw_wan")
            check(num(r, "draw_wan") >= -1e-5 and num(r, "remaining_wan") >= -1e-5 and
                  eq(draw, num(r, "cumulative_draw_wan")) and eq(draw + num(r, "remaining_wan"), limit)
                  and eq(profit, num(r, "cumulative_profit_wan")), f"Funding or profit mismatch in {sid} Q{q}")
            check(-1e-7 <= num(r, "service_rate") <= 1 + 1e-7, "Service rates must be fractions")
        check(eq(profit, num(total, "profit_wan")) and eq(draw, num(total, "draw_wan")) and
              eq(limit - draw, num(total, "remaining_wan")), f"Quarter sums disagree with totals in {sid}")
        trajectories.append(rows)
    return [by_id[s] for s in IDS], trajectories


def frame(ax, title, ylabel, quarter=False):
    ax.set_title(title, loc="left", pad=8, fontsize=10.2, fontweight="semibold", color=INK)
    ax.set_ylabel(ylabel, labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6dee2", linewidth=.58)
    ax.tick_params(axis="both", length=3, width=.62, pad=4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
    if quarter:
        ax.set(xlabel="Quarter", xlim=(.7, 12.3), xticks=Q)
    else:
        ax.tick_params(axis="x", length=0, pad=6)


def style(i):
    color, marker, ls = STYLES[i]
    return dict(color=color, lw=1.35, marker=marker, ms=3.8 if i != 4 else 3.3,
                mec=color, mfc="white" if i != 4 else color, mew=.9, linestyle=ls)


def legend(fig):
    handles = [Line2D([], [], **style(i)) for i in range(len(IDS))]
    fig.legend(handles, [f"{x:.0f}" for x in X], title="Credit limit (CNY million)",
               ncol=5, loc="upper center", bbox_to_anchor=(.50, 1.0), frameon=False,
               columnspacing=2.0, handletextpad=.65, handlelength=2.9, fontsize=9, title_fontsize=9)


def save(fig, folder, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(folder / f"{name}.{ext}", dpi=340, facecolor="white")
    plt.close(fig)


def profit_figure(folder, totals):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.6, 3.45))
    fig.subplots_adjust(left=.089, right=.98, top=.865, bottom=.185, wspace=.35)
    v = [num(r, "profit_wan") / 100 for r in totals]
    diff = [r - l for l, r in zip(v, v[1:])]
    frame(a, "(a)  Net profit over 12 quarters", "Net profit (CNY million)")
    a.plot(X, v, color=ACCENT, marker="o", lw=1.8, ms=5.1, mfc="white", mew=1.5)
    span = max(max(v) - min(v), .1)
    a.set(xticks=X, xlim=(3.1, 12.9), ylim=(min(v)-span*.16, max(v)+span*.23),
          xlabel="Credit limit (CNY million)")
    for x, y in zip(X, v):
        a.annotate(f"{y:,.2f}", (x, y), xytext=(-6 if x == X[0] else 0, 8), textcoords="offset points",
                   ha="center", va="bottom", fontsize=8.4, color=INK)
    frame(b, "(b)  Change from the preceding limit", "Change in net profit (CNY million)")
    bars = b.bar(range(4), diff, width=.62, color=[ACCENT if d >= 0 else REVERSE for d in diff])
    b.axhline(0, lw=.8, color=INK)
    small, big = min([0]+diff), max([0]+diff)
    span = max(big-small, .1)
    b.set_ylim(small-(.2*span if small < 0 else 0), big+span*.20)
    b.set_xticks(range(4), [f"{x:g}–{y:g}" for x, y in zip(X, X[1:])])
    b.set_xlabel("Credit limit interval (CNY million)")
    b.bar_label(bars, labels=[f"{d:+.3f}".replace("-", "−") for d in diff], padding=4, fontsize=8.4, color=INK)
    save(fig, folder, FIGURES[0])


def quarterly_figure(folder, trajectories):
    fig, axes = plt.subplots(3, 2, figsize=(8.65, 8.85))
    fig.subplots_adjust(left=.094, right=.982, top=.888, bottom=.064, wspace=.31, hspace=.65)
    legend(fig)
    items = [
        ("fleet", 1, "(a)  Deployed fleet", "Vehicles"),
        ("profit_wan", .01, "(b)  Quarterly net profit", "CNY million"),
        ("avg_price", 1, "(c)  Service-weighted price", "CNY per 15 min"),
        ("service_rate", 100, "(d)  Operator demand served", "Service rate (%)"),
        ("wom_post", 1, "(e)  Operator reputation", "End-of-quarter WOM"),
        ("cumulative_profit_wan", .01, "(f)  Cumulative net profit", "CNY million"),
    ]
    for ax, (col, scale, title, unit) in zip(axes.flat, items):
        frame(ax, title, unit, True)
        for i, rows in enumerate(trajectories):
            ax.plot(Q, [num(r, col)*scale for r in rows], **style(i))
        ax.margins(y=.09)
        if col == "fleet":
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if "profit" in col:
            ax.axhline(0, lw=.64, color="#77868e", zorder=1)
        if col == "service_rate":
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3, steps=[1, 2, 5, 10]))
    save(fig, folder, FIGURES[1])


def funding_figure(folder, totals, trajectories):
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.65, 3.95))
    fig.subplots_adjust(left=.088, right=.98, top=.75, bottom=.16, wspace=.32)
    legend(fig)
    frame(a, "(a)  Cumulative borrowing", "Credit drawn (CNY million)", True)
    for i, rows in enumerate(trajectories):
        a.plot(Q, [num(r, "cumulative_draw_wan")/100 for r in rows], **style(i))
    a.set_ylim(bottom=0, top=max(X)*1.06)
    a.set_yticks([0, 2, 4, 6, 8, 10, 12])
    frame(b, "(b)  Unused credit after 12 quarters", "Unused credit (CNY million)")
    unused = [max(0, num(r, "remaining_wan")/100) for r in totals]
    bars = b.bar(X, unused, width=1.15, color=[s[0] for s in STYLES])
    b.set(xticks=X, xlabel="Credit limit (CNY million)", ylim=(0, max(max(unused)*1.21, .0005)))
    b.bar_label(bars, labels=[f"{u:.4f}" for u in unused], padding=3, fontsize=8.1, color=INK)
    save(fig, folder, FIGURES[2])


def main(root):
    totals, trajectories = load(root)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8.6, "axes.labelsize": 9,
                         "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#77868e",
                         "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .7,
                         "axes.spines.top": False, "axes.spines.right": False, "svg.fonttype": "none",
                         "pdf.fonttype": 42, "axes.formatter.useoffset": False}):
        profit_figure(out, totals)
        quarterly_figure(out, trajectories)
        funding_figure(out, totals, trajectories)
    sums = lambda paths: {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    manifest = dict(scenarios=IDS, quarters=len(Q), currency="CNY million", price_unit="CNY per 15 minutes",
                    source_sha256=sums(root / "tables" / n for n in TABLES),
                    figure_sha256=sums(out / f"{n}.{ext}" for n in FIGURES for ext in ("png", "pdf", "svg")))
    (out / "plot_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    main(cli.parse_args().root.resolve())
