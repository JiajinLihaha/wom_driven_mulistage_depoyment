"""Plot five reputation-feedback thresholds from the published experiment 5 tables.

Run python plot_experiment.py in the archive or pass its directory as the argument.
Raw amount columns with the suffix _wan are in ten thousand CNY. The axes use
million CNY. The threshold is the zero of the current feedback term before decay.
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


LEVELS = (75, 80, 85, 90, 95)
IDS = tuple(f"T{i}" for i in LEVELS)
Q = list(range(1, 13))
DECAY = .10
BASE = 85
LIMITS_WAN = {'T75': 2000, 'T80': 2000, 'T85': 3000, 'T90': 1200, 'T95': 1200}
INK = "#253d4a"
ACCENT = "#005778"
STYLES = [
    ("#59646c", "s", (0, (3, 1.5))),
    ("#ad5c19", "^", (0, (5, 1.5, 1.2, 1.5))),
    (ACCENT, "o", "-"),
    ("#74538f", "v", (0, (6, 2))),
    ("#238365", "D", (0, (1.2, 1.35))),
]
TABLES = ("01_scenario_totals.csv", "02_quarterly_metrics.csv")
FIGURES = ("01_profit_and_service", "02_operations_and_financing", "03_reputation_dynamics")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def num(r, key):
    x = float(r[key])
    require(math.isfinite(x), f"Non-finite {key} in {r['scenario_id']}")
    return x


def same(x, y, desc):
    require(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-5), f"Inconsistent {desc}: {x} vs. {y}")


def load(root):
    def read(name):
        with (root / "tables" / name).open(encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream))
    totals, quarterly = map(read, TABLES)
    by_id = {r["scenario_id"]: r for r in totals}
    require(len(totals) == 5 and set(by_id) == set(IDS) and len(quarterly) == 60,
            "Expected five threshold scenarios with 12 selected quarters each")
    series = []
    for sid, pct in zip(IDS, LEVELS):
        total = by_id[sid]
        limit = LIMITS_WAN[sid]
        rows = sorted((r for r in quarterly if r["scenario_id"] == sid), key=lambda r: num(r, "quarter"))
        require([num(r, "quarter") for r in rows] == Q, f"Incorrect quarter sequence for {sid}")
        for r in [total, *rows]:
            require((num(r,"threshold_pct"), num(r,"lambda_1"), num(r,"lambda_2"))
                    == (pct, 20-pct/5, pct/5), f"Incorrect threshold or coefficients for {sid}")
        profit = draw = demand = served = 0.
        prev = 0.
        for i, r in enumerate(rows, 1):
            desc = f"{sid} Q{i}"
            same(num(r, "credit_wan"), limit, desc+" configured credit limit")
            x, u, k = (num(r, key) for key in ("total_served", "total_unmet", "kappa"))
            require(k > 0 and min(x, u) >= -1e-5, f"Invalid demand in {desc}")
            same(x+u, num(r, "total_demand"), desc+" demand")
            if x+u > 0:
                same(x/(x+u), num(r, "service_rate"), desc+" service rate")
            current = (num(r, "lambda_1") * x - num(r, "lambda_2") * u) / k
            pre, post = num(r, "wom_pre"), num(r, "wom_post")
            same(pre, prev, desc+" opening reputation")
            same((1-DECAY)*pre + current, post, desc+" closing reputation")
            r["current_feedback"] = current
            r["net_change"] = post - pre
            prev = post
            demand += x+u
            served += x
            profit += num(r, "profit_wan")
            draw += num(r, "draw_wan")
            require(num(r, "draw_wan") >= -1e-5 and num(r, "remaining_wan") >= -1e-5,
                    f"Invalid credit balance in {desc}")
            same(profit, num(r, "cumulative_profit_wan"), desc+" cumulative profit")
            same(draw, num(r, "cumulative_draw_wan"), desc+" cumulative borrowing")
            same(draw + num(r, "remaining_wan"), limit, desc+" credit limit")
        same(profit, num(total, "profit_wan"), sid+" 12-quarter profit")
        same(draw, num(total, "draw_wan"), sid+" total borrowing")
        require(demand > 0, f"Undefined aggregate service rate for {sid}")
        same(served/demand, num(total, "service_rate"), sid+" weighted service rate")
        series.append(rows)
    return [by_id[sid] for sid in IDS], series


def frame(ax, title, unit, quarterly=True):
    ax.set_title(title, loc="left", fontsize=10.2, color=INK, fontweight="semibold", pad=8)
    ax.set_ylabel(unit, labelpad=5)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d6dee2", linewidth=.58)
    ax.tick_params(length=3, width=.62, pad=4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    if quarterly:
        ax.set(xlabel="Quarter", xlim=(.65, 12.35), xticks=Q)
    else:
        ax.set(xlabel="Reputation feedback threshold (%)", xlim=(72.2,97.8), xticks=LEVELS)


def save(fig, out, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=340, facecolor="white")
    plt.close(fig)


def overview(out, totals):
    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.72))
    fig.subplots_adjust(left=.092, right=.98, top=.875, bottom=.216, wspace=.40)
    charts = [
        ("profit_wan", .01, "(a)  Net profit over 12 quarters", "Net profit (CNY million)", .1),
        ("service_rate", 100, "(b)  Share of demand served", "Service rate (%)", .04),
    ]
    for ax, (key, scale, title, unit, min_span) in zip(axes, charts):
        frame(ax, title, unit, False)
        y = [num(r, key)*scale for r in totals]
        span = max(max(y)-min(y), min_span)
        ax.set_ylim(min(y)-.22*span, max(y)+.27*span)
        if key == "service_rate":
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.2f}" if span < 3 else "{x:.1f}"))
        ax.set_xticks(LEVELS, [f"{p}%" if p != BASE else "85%\n(baseline)" for p in LEVELS])
        ax.set_xlabel("Reputation feedback threshold")
        ax.plot(LEVELS, y, linestyle="none", color=ACCENT, marker="o", ms=5.1, mfc="white", mew=1.35)
        ax.plot([BASE], [y[LEVELS.index(BASE)]], color=ACCENT, marker="o", ms=5.6)
        for i, (threshold, value) in enumerate(zip(LEVELS, y)):
            neighbors = y[max(0,i-1):i] + y[i+1:i+2]
            below = value < min(neighbors)
            ax.annotate(f"{value:.2f}", (threshold, value), textcoords="offset points",
                        xytext=(0, -8 if below else 8), ha="center", va="top" if below else "bottom",
                        fontsize=8.3, color=INK, fontweight="bold" if threshold == BASE else "normal")
    save(fig, out, FIGURES[0])


def style(i):
    color, marker, line = STYLES[i]
    base = LEVELS[i] == BASE
    return dict(color=color, marker=marker, ms=3.5 if base else 3.9, mfc=color if base else "white",
                mew=.85, mec=color, lw=1.6 if base else 1.25, linestyle=line, zorder=4 if base else 3)


def panels(out, series, name, items):
    rows = len(items)//2
    fig, axes = plt.subplots(rows, 2, figsize=(8.78, 2.73*rows+.72))
    fig.subplots_adjust(left=.103, right=.979, top=1-.98/fig.get_figheight(), bottom=.56/fig.get_figheight(),
                        wspace=.362, hspace=.63)
    handles = [Line2D([], [], **style(i)) for i in range(len(IDS))]
    fig.legend(handles, [f"{p}%" if p != BASE else "85% (baseline)" for p in LEVELS],
               title="Reputation feedback threshold", ncol=5, loc="upper center", frameon=False,
               bbox_to_anchor=(.5,1.0), columnspacing=1.8, handletextpad=.55, handlelength=2.9,
               fontsize=9, title_fontsize=9)
    for ax, (col, scale, title, ylabel) in zip(axes.flat, items):
        frame(ax, title, ylabel)
        for i, trajectory in enumerate(series):
            values = [num(r, col)*scale if r[col] not in ("",None) else math.nan for r in trajectory]
            ax.plot(Q, values, **style(i))
        ax.margins(y=.095)
        if col in ("profit_wan", "current_feedback", "net_change"):
            ax.axhline(0, lw=.7, color="#7c898f", zorder=1)
        if col in ("fleet", "total_served", "total_unmet"):
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        if col == "cumulative_draw_wan":
            peak = max(num(r, col)*scale for trajectory in series for r in trajectory)
            ax.set_ylim(0, peak*1.1 if peak > 0 else 1)
    save(fig, out, name)


def main(root):
    totals, series = load(root)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8.6,"axes.labelsize":9,
                         "text.color":INK,"axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,
                         "axes.edgecolor":"#77868e","axes.linewidth":.7,"axes.spines.top":False,
                         "axes.spines.right":False,"svg.fonttype":"none","pdf.fonttype":42,
                         "axes.formatter.useoffset":False}):
        overview(out, totals)
        panels(out, series, FIGURES[1], [
            ("fleet",1,"(a)  Deployed fleet","Vehicles"),
            ("profit_wan",.01,"(b)  Quarterly net profit","CNY million"),
            ("total_served",1,"(c)  Served demand","Trips per representative day"),
            ("total_unmet",1,"(d)  Unserved demand","Trips per representative day"),
            ("avg_price",1,"(e)  Service-weighted price","CNY per 15 min"),
            ("cumulative_draw_wan",.01,"(f)  Cumulative borrowing","Credit drawn (CNY million)"),
        ])
        panels(out, series, FIGURES[2], [
            ("current_feedback",1,"(a)  Feedback before decay","Reputation points"),
            ("net_change",1,"(b)  Net change after decay","Reputation points"),
            ("wom_post",1,"(c)  Operator reputation","End-of-quarter WOM"),
            ("wom_o_post",1,"(d)  Competitor reputation","End-of-quarter WOM"),
        ])
    sums = lambda paths: {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    metadata = dict(scenarios=IDS,threshold_percent=LEVELS,baseline_percent=BASE,
                    service_rate="Sum of served trips divided by sum of operator demand across 12 representative days",
                    current_feedback="(lambda_1 * total_served - lambda_2 * total_unmet) / kappa",
                    net_change="current_feedback - 0.10 * wom_pre",
                    credit_limit_yuan={sid: limit*10000 for sid, limit in LIMITS_WAN.items()},
                    same_credit_limit=False,
                    comparison_note="T75 and T80 use CNY 20 million, T85 uses CNY 30 million, and T90 and T95 use CNY 12 million. Comparisons across credit limits do not isolate the threshold effect.",
                    borrowing="Actual cumulative credit drawn at quarter end, in CNY million",
                    currency="CNY million",price_unit="CNY per 15 minutes",quarters=len(Q),
                    source_sha256=sums(root/"tables"/file for file in TABLES),
                    figure_sha256=sums(out/f"{name}.{ext}" for name in FIGURES for ext in ("png","svg","pdf")))
    (out/"plot_manifest.json").write_text(json.dumps(metadata,indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    main(cli.parse_args().root.resolve())
