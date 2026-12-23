"""Replot Experiment 4 from its archived summary and quarterly CSV files.

CSV monetary amounts named *_wan are in CNY 10,000. Rival prices and
service-weighted operator prices are in CNY per 15-minute travel period.
No training, model import, interpolation of untested prices, or external
result files are required.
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


LEVELS = (6, 8, 10, 12, 14)
Q = tuple(range(1, 13))
IDS = [f"P{n}" for n in LEVELS]
STYLES = [("#5d6570", "s", (0, (4, 2))), ("#ae6821", "^", (0, (5, 1.6, 1.4, 1.6))),
          ("#005c76", "o", "-"), ("#5d7c3b", "D", (0, (1.4, 1.3))),
          ("#834f86", "v", (0, (6, 2)))]
INK = "#253d4a"
TABLES = ("01_scenario_totals.csv", "02_quarterly_metrics.csv")
NAMES = ("01_net_profit", "02_quarterly_market_response", "03_fleet_and_borrowing")


def close(a, b):
    return math.isclose(a, b, abs_tol=.00001, rel_tol=1e-9)


def num(row, key):
    val = float(row[key])
    if not math.isfinite(val):
        raise ValueError(f"Invalid {key} in {row['scenario_id']}")
    return val


def require(condition, why):
    if not condition:
        raise ValueError(why)


def load(root):
    tables = []
    for name in TABLES:
        with (root / "tables" / name).open(encoding="utf-8-sig", newline="") as f:
            tables.append(list(csv.DictReader(f)))
    totals, quarters = tables
    require(len(totals)==5 and len(quarters)==60, "Expected 5 selected policies and 60 quarter records")
    by_id = {r["scenario_id"]:r for r in totals}
    require(set(by_id)==set(IDS), "Competitor price scenarios disagree with experiment design")
    series = []
    for sid, level in zip(IDS, LEVELS):
        rows = sorted((r for r in quarters if r["scenario_id"] == sid), key=lambda r:num(r, "quarter"))
        t = by_id[sid]
        require([num(r, "quarter") for r in rows] == list(Q), f"Quarter sequence mismatch for {sid}")
        require(all(num(r, "p_o")==level and num(r, "credit_wan")==3000 for r in [t,*rows]),
                f"Price or credit limit mismatch for {sid}")
        cumul = 0
        for r in rows:
            cumul += num(r, "draw_wan")
            d,s=num(r, "total_demand"),num(r, "total_served")
            require(d>0 and 0<=s<=d and close(num(r, "service_rate"),s/d), f"Quarterly service mismatch {sid}")
            require(close(cumul,num(r,"cumulative_draw_wan")) and -.000001 <= cumul <= 3000.000001,
                    f"Quarterly credit draw mismatch {sid}")
        demand=sum(num(r,"total_demand") for r in rows)
        served=sum(num(r,"total_served") for r in rows)
        weighted=sum(num(r,"total_served")*num(r,"avg_price") for r in rows)
        checks = {"representative_day_demand_sum":demand,"representative_day_served_sum":served,
                  "avg_price":weighted/served,"service_rate":served/demand,"draw_wan":cumul,
                  "profit_wan":sum(num(r,"profit_wan") for r in rows)}
        require(all(close(num(t,k),v) for k,v in checks.items()),f"Source totals mismatch for {sid}")
        series.append(rows)
    return [by_id[s] for s in IDS],series


def frame(ax,title,unit,x):
    ax.set_title(title, loc="left", pad=9, color=INK, fontsize=10.3, fontweight="semibold")
    ax.set_ylabel(unit, labelpad=6)
    ax.grid(axis="y", linewidth=.65, color="#d7dfe3")
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=.65, pad=4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
    if x=="price":
        ax.set(xticks=LEVELS, xlim=(5.15,14.85), xlabel="Rival price (CNY per 15 min)")
    else:
        ax.set(xticks=Q, xlim=(.73,12.27), xlabel="Quarter")


def style(i):
    color,marker,ls=STYLES[i]
    return dict(lw=1.9 if i==2 else 1.35, color=color, marker=marker, ls=ls, ms=4.1 if i==2 else 3.8,
                mec=color,mfc=color if i==2 else "white",mew=.85,zorder=6 if i==2 else 3)


def legend(fig):
    handles=[Line2D([],[],**style(i)) for i in range(5)]
    fig.legend(handles,["6","8","10 (baseline)","12","14"],title="Rival price (CNY per 15 min)",
               loc="upper center",bbox_to_anchor=(.5,1.0),ncol=5,frameon=False,columnspacing=1.6,
               handlelength=2.7,handletextpad=.55,title_fontsize=9)


def plot_series(ax,rows,key,scale=1):
    for i,group in enumerate(rows):
        ax.plot(Q,[num(r,key)*scale for r in group],**style(i))


def save(fig,root,name):
    for ext in ("png","pdf","svg"):
        fig.savefig(root/f"{name}.{ext}", dpi=340, facecolor="white")
    plt.close(fig)


def profit(root,totals,rows):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.6,3.55))
    fig.subplots_adjust(left=.083,right=.982,bottom=.17,top=.87,wspace=.30)
    frame(a,"(a)  Net profit over 12 quarters","Net profit (CNY million)","price")
    y=[num(r,"profit_wan")*.01 for r in totals]
    bars=a.bar(LEVELS,y,width=1.19,color=[s[0] if i==2 else "#a6bec7" for i,s in enumerate(STYLES)])
    a.bar_label(bars,labels=[f"{v:,.2f}" for v in y],padding=3,color=INK,fontsize=8.2)
    a.set_ylim(0,max(y)*1.16)
    frame(b,"(b)  Net profit by operating year","Net profit (CNY million)","price")
    for i,(color,marker,ls) in enumerate([("#818c91","s","--"),("#44766e","^","-."),("#154f66","o","-")]):
        v = [sum(num(r,"profit_wan") for r in group[4*i:4*i+4])*.01 for group in rows]
        b.plot(LEVELS,v,marker=marker,ls=ls,color=color,mfc="white" if i<2 else color,ms=4.5,lw=1.6,label=f"Year {i+1}")
    b.axhline(0,color="#78878a",linewidth=.65)
    b.legend(frameon=False,loc="upper left",fontsize=8.5)
    save(fig,root,NAMES[0])


def market(root,rows):
    fig,axes=plt.subplots(2,2,figsize=(8.65,6.55))
    fig.subplots_adjust(left=.097,right=.981,bottom=.077,top=.862,wspace=.31,hspace=.54)
    legend(fig)
    settings = [
        ("(a)  Operator demand","Trips per representative day","total_demand",1),
        ("(b)  Operator price","Service-weighted price (CNY per 15 min)","avg_price",1),
        ("(c)  Demand served","Service rate (%)","service_rate",100),
        ("(d)  Operator reputation","End-of-quarter WOM","wom_post",1),
    ]
    for ax,(title,unit,key,scale) in zip(axes.flat,settings):
        frame(ax,title,unit,"quarter")
        plot_series(ax,rows,key,scale)
        if key=="total_demand":
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        if key=="service_rate": ax.set_ylim(top=100.65)
        if key=="wom_post": ax.set_ylim(bottom=0)
    save(fig,root,NAMES[1])


def fleet(root,rows):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.65,3.95))
    fig.subplots_adjust(left=.087,right=.981,bottom=.16,top=.755,wspace=.31)
    legend(fig)
    frame(a,"(a)  Deployed fleet","Vehicles","quarter")
    plot_series(a,rows,"fleet")
    a.set_ylim(bottom=0)
    a.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    frame(b,"(b)  Credit drawn","Cumulative draw (CNY million)","quarter")
    plot_series(b,rows,"cumulative_draw_wan",.01)
    b.set_ylim(bottom=0)
    save(fig,root,NAMES[2])


def sha(paths):
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def main(root):
    totals,rows=load(root)
    out=root/"figures"
    out.mkdir(exist_ok=True)
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":8.6,"axes.labelsize":9,
                         "text.color":INK,"axes.labelcolor":INK,"axes.edgecolor":"#788991",
                         "xtick.color":INK,"ytick.color":INK,"axes.linewidth":.7,
                         "axes.spines.top":False,"axes.spines.right":False,"svg.fonttype":"none",
                         "pdf.fonttype":42,"axes.formatter.useoffset":False}):
        profit(out,totals,rows)
        market(out,rows)
        fleet(out,rows)
    m=dict(scenarios=IDS,baseline="P10",quarters=12,credit_limit_yuan=30000000,
           price_unit="CNY per 15 minutes",monetary_axes="CNY million",
           demand_unit="Trips per representative day of the quarter",
           source_sha256=sha(root/"tables"/n for n in TABLES),
           figure_sha256=sha(out/f"{n}.{ext}" for n in NAMES for ext in ("png","pdf","svg")))
    (out/"plot_manifest.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",nargs="?",type=Path,default=Path(__file__).resolve().parent)
    main(parser.parse_args().root.resolve())
