"""Replot the three verified strategies. Only reads CSV files shipped alongside this script."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, StrMethodFormatter

ROOT = Path(__file__).resolve().parent
TABLES, OUT = ROOT / "tables", ROOT / "figures"
FILES = dict(total="01_scenario_totals.csv", quarter="02_quarterly_metrics.csv",
             annual="03_annual_metrics.csv", training="05_adp_training_iterations.csv",
             prices="09_price_distribution.csv")
IDS = ("GREEDY", "ADP_CURVE", "BASE")
ADP = ("BASE", "ADP_CURVE")
MILLION = 1e6
COL = dict(GREEDY="#69727c", ADP_CURVE="#ad4f18", BASE="#006e86")
MARK = dict(GREEDY="^", ADP_CURVE="s", BASE="o")
LINE = dict(GREEDY=":", ADP_CURVE="--", BASE="-")
LABEL = dict(GREEDY="Greedy", ADP_CURVE="Fleet-curve ADP", BASE="Fleet-curve ADP + WOM term")
TABLE_HASHES = {}


def table(key):
    path = TABLES / FILES[key]
    TABLE_HASHES[FILES[key]] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def expect(ok, msg):
    if not ok:
        raise ValueError(msg)


def series(data, key, scale=1.):
    values = [float(r[key])/scale for r in data]
    expect(all(math.isfinite(v) for v in values), "Non-finite value in "+key)
    return values


def same(a, b):
    return math.isclose(a,b,rel_tol=1e-9,abs_tol=.0001)


def by_id(rows, order):
    return {s: sorted((r for r in rows if r["scenario_id"] == s),key=order) for s in IDS}


def load():
    totals = table("total")
    total = {r["scenario_id"]: float(r["actual_total_profit_yuan"]) for r in totals}
    expect(len(totals)==3 and set(total)==set(IDS),"Unexpected policies")
    counts = lambda k: lambda r: int(r[k])
    qq = by_id(table("quarter"),counts("quarter"))
    aa = by_id(table("annual"),counts("year"))
    tr = by_id(table("training"),counts("iteration"))
    pp = by_id(table("prices"), lambda r:(int(r["quarter"]),float(r["price_yuan_per_15min"])))
    expect(not tr["GREEDY"],"Unexpected greedy training rounds")
    curves, dist = {}, {}
    for s in IDS:
        q,a,t=qq[s], aa[s], tr[s]
        expect([int(row["quarter"]) for row in q]==list(range(1,13)) and
               [int(row["year"]) for row in a]==[1,2,3], "Incomplete time series for "+s)
        money = series(q, "actual_profit_yuan")
        expect(same(sum(money),total[s]) and all(
            same(sum(money[4*i:4*i+4]),yr) for i,yr in enumerate(series(a,"actual_profit_yuan"))),
            "Annual or total profit differs from quarter sums")
        if s in ADP:
            rounds, profits = list(map(counts("iteration"),t)), series(t,"actual_total_profit_yuan")
            selected=[i for i,r in zip(rounds,t) if r["selected_source"].lower()=="true"]
            expect(rounds==list(range(1,14)) and len(selected)==1 and same(profits[selected[0]-1],max(profits))
                   and same(total[s],max(profits)), "Training data or selected round mismatch")
            curves[s] = rounds, profits, selected[0]
        byq = defaultdict(list)
        for r in pp[s]:
            byq[int(r["quarter"])].append(r)
        aggregate = defaultdict(float)
        expect(set(byq)==set(range(1,13)), "Incomplete price quarters")
        for i,r in enumerate(q,1):
            prices,flows=series(byq[i],"price_yuan_per_15min"),series(byq[i],"actual_service_flow")
            expect(prices==list(range(6,21)), "Incomplete price levels")
            expect(all(x>=-1e-6 for x in flows) and same(sum(flows),float(r["total_served_representative_day"])),
                   "Service volume does not match the price table")
            if sum(flows)>0:
                expect(same(sum(p*f for p,f in zip(prices,flows))/sum(flows),
                            float(r["service_weighted_avg_price_yuan_per_15min"])), "Inconsistent weighted price")
            for p,f in zip(prices,flows):
                aggregate[p] += f
        den=sum(aggregate.values()); expect(den>0,"Missing served demand")
        dist[s] = [100*aggregate[p]/den for p in range(6,21)]
    return total, qq, aa, curves, dist


def draw(ax, x, y, s, **kwargs):
    style=dict(linestyle=LINE[s],color=COL[s],marker=MARK[s],lw=1.55,ms=3.6,
               markerfacecolor=COL[s] if s=="BASE" else "white",markeredgewidth=.85)
    style.update(kwargs)
    return ax.plot(x,y,**style)[0]


def frame(ax, title, ylabel, quarter=False):
    ax.set_title(title, loc="left", fontsize=10.3, fontweight="semibold", pad=7)
    ax.set_ylabel(ylabel, fontsize=9); ax.grid(axis="y", color="#d9dee1", lw=.6)
    ax.tick_params(length=3, width=.65)
    ax.set_axisbelow(True)
    if quarter:
        ax.set(xlabel="Quarter",xticks=[1,3,5,7,9,12],xlim=(.65,12.35))


def key(fig):
    hs=[Line2D([],[],linestyle=LINE[s],color=COL[s],marker=MARK[s],markersize=4,lw=1.7,
               markerfacecolor=COL[s] if s=="BASE" else "white") for s in IDS]
    fig.legend(hs, [LABEL[s] for s in IDS],loc="upper center",bbox_to_anchor=(.5,.995),
               frameon=False,ncol=3,columnspacing=1.7,handletextpad=.5,fontsize=9)


def export(fig, name, pdf=False):
    for ext in (("png","svg","pdf") if pdf else ("png","svg")):
        fig.savefig(OUT / f"{name}.{ext}",dpi=340,facecolor="white")
    plt.close(fig)


def profits(total,annual):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.8),gridspec_kw={"width_ratios":[.95,1.13]})
    fig.subplots_adjust(left=.095,right=.985,top=.77,bottom=.16,wspace=.35)
    from matplotlib.patches import Patch
    fig.legend([Patch(facecolor=COL[s]) for s in IDS],[LABEL[s] for s in IDS],
               ncol=3,loc="upper center",bbox_to_anchor=(.5,.99),frameon=False)
    frame(a,"(a)  Total over 12 quarters","Actual net profit (CNY million)")
    frame(b,"(b)  Annual totals","Actual net profit (CNY million)")
    vals=[total[s]/MILLION for s in IDS]
    ba=a.bar(range(3),vals,color=[COL[s] for s in IDS],width=.62)
    a.bar_label(ba,fmt="%.2f",padding=3,fontsize=8.6);a.set_ylim(0,max(vals)*1.16)
    a.set_xticks(range(3),["Greedy","Fleet curve","Fleet curve\n+ WOM"])
    for j,s in enumerate(IDS):
        vals=series(annual[s],"actual_profit_yuan",MILLION)
        bar=b.bar([yr+(j-1)*.245 for yr in (1,2,3)],vals,width=.235,color=COL[s])
        b.bar_label(bar,fmt="%.1f",padding=2,fontsize=7.3)
    b.set(xticks=[1,2,3],xticklabels=["Year 1","Year 2","Year 3"])
    b.set_ylim(0,b.get_ylim()[1]*1.08);export(fig,"01_total_and_annual_profit")


def trajectory(quarter):
    fig,axes=plt.subplots(3,2,figsize=(8.4,8.1))
    fig.subplots_adjust(left=.104,right=.981,top=.909,bottom=.067,hspace=.70,wspace=.35);key(fig)
    panels=[("fleet",1,"(a)  Fleet deployed","Vehicles"),
            ("actual_profit_yuan",MILLION,"(b)  Quarterly net profit","CNY million"),
            ("total_demand_representative_day",1000,"(c)  Demand choosing the operator","Trips per representative day (000s)"),
            ("service_rate",.01,"(d)  Demand served","Share of operator demand (%)"),
            ("wom_post",1,"(e)  Operator WOM","End-of-quarter WOM"),
            ("wom_o_post",1,"(f)  Competitor WOM","End-of-quarter WOM")]
    for ax,(metric,scale,title,label) in zip(axes.flat,panels):
        frame(ax,title,label,True)
        for s in IDS:
            draw(ax,range(1,13),series(quarter[s],metric,scale),s)
        if metric=="service_rate": ax.set_ylim(-3,104)
        if metric in ("actual_profit_yuan","wom_post"): ax.axhline(0,lw=.65,color="#a9b2b8",zorder=0)
    export(fig,"02_quarterly_deployment_demand_wom")


def funding(quarter):
    fig,(a,b)=plt.subplots(1,2,figsize=(8.4,3.7))
    fig.subplots_adjust(left=.095,right=.98,top=.77,bottom=.17,wspace=.31);key(fig)
    for ax,col,title in [(a,"credit_draw_yuan","(a)  New credit drawn in the quarter"),
                         (b,"total_lease_cost_yuan","(b)  Upfront fleet rent")]:
        frame(ax,title,"CNY million",True)
        for s in IDS:draw(ax,range(1,13),series(quarter[s],col,MILLION),s)
        ax.margins(y=.08)
    export(fig,"03_financing_and_rent")


def train_prices(quarter,curves,dist):
    fig=plt.figure(figsize=(8.4,6.25));grid=fig.add_gridspec(2,2)
    a,b,c=fig.add_subplot(grid[0,0]),fig.add_subplot(grid[0,1]),fig.add_subplot(grid[1,:])
    fig.subplots_adjust(left=.095,right=.98,top=.865,bottom=.097,hspace=.68,wspace=.34);key(fig)
    frame(a,"(a)  ADP training","12-quarter profit (CNY million)")
    a.set(xlabel="Training round",xticks=range(1,14,2),xlim=(.65,13.35))
    for s in ADP:
        x,y,chosen=curves[s]; draw(a,x,[p/MILLION for p in y],s)
        a.scatter(chosen,y[chosen-1]/MILLION,s=75,c=COL[s],marker="*",edgecolors="white",linewidth=.55,zorder=6)
    a.text(.38,.06,"Stars mark selected rounds",ha="left",transform=a.transAxes,size=7.7,color="#48525b")
    a.margins(y=.10)
    frame(b,"(b)  Average price of served trips","CNY per 15 minutes",True)
    for s in IDS: draw(b,range(1,13),series(quarter[s],"service_weighted_avg_price_yuan_per_15min"),s)
    frame(c,"(c)  Prices of served trips across all 12 representative days","Share of served trips (%)")
    for s in IDS: draw(c,range(6,21),dist[s],s)
    c.set(xlabel="Price (CNY per 15 minutes)",xticks=range(6,21),xlim=(5.7,20.3))
    export(fig,"04_training_and_prices")

def training_detail(data,greedy):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":0.7,
        "axes.edgecolor":"#59626a","axes.labelcolor":"#263039","xtick.color":"#36434a",
        "ytick.color":"#36434a","legend.frameon":False,"svg.fonttype":"none"})
    fig,(a,b)=plt.subplots(1,2,figsize=(8.15,3.75), gridspec_kw={"width_ratios":[1.08,1]})
    fig.subplots_adjust(left=.083,right=.985,bottom=.245,top=.76,wspace=.37)
    schemes={"BASE":("#006e86","o","-","Fleet curve + next-quarter demand effect of WOM"),
             "ADP_CURVE":("#ad4f18","s","--","Fleet curve only")}
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis="y",color="#d8dee1",lw=.65)
        ax.tick_params(length=3,width=.7)
        ax.set_xlabel("ADP training round",labelpad=4)
    for name in ADP:
        x,y,selected = data[name]
        col,m,ls,label=schemes[name]
        opts=dict(color=col,marker=m,linestyle=ls,lw=1.5,markersize=3.65,
                  markeredgewidth=.9,markerfacecolor=col if name=="BASE" else "white",
                  markeredgecolor=col,clip_on=True)
        a.plot(x,[v/1e6 for v in y],label=label,**opts)
        b.plot(x[2:],[100*(v/max(y)-1) for v in y[2:]],**opts)
        for ax,ordinate in [(a,max(y)/1e6),(b,0)]:
            ax.scatter(selected,ordinate,s=77,marker="*",facecolor=col,edgecolor="white",linewidth=.55,zorder=5)
        a.annotate(f"Round {selected}",xy=(selected,max(y)/1e6),
                   xytext=(4,10) if name=="BASE" else (2,-17),
                   textcoords="offset points",fontsize=7.8,color=col,ha="left",
                   arrowprops=dict(arrowstyle="-",linewidth=.55,color=col,shrinkA=1,shrinkB=3))
    a.set(xlim=(.55,13.45),xticks=list(range(1,14,2)),ylim=(72.1,89.9),
          yticks=[74,78,82,86],ylabel="12-quarter actual profit (CNY million)")
    low = min(100*(p/max(y)-1) for _,y,_ in data.values() for p in y[2:])
    b.set(xlim=(2.65,13.35),xticks=list(range(3,14,2)),ylim=(min(-.65,low-.06),.065),
          yticks=[0,-.15,-.30,-.45,-.60],ylabel="Difference from own best profit (%)")
    b.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:"0" if x==0 else f"{x:.2f}"))
    a.set_title("(a)  Profit by training round",loc="left",pad=9,fontsize=10.2,fontweight="semibold")
    b.set_title("(b)  Detail from round 3 onward",loc="left",pad=9,fontsize=10.2,fontweight="semibold")
    handles,labels=a.get_legend_handles_labels()
    selected_key=plt.Line2D([],[],linestyle="none",marker="*",markersize=9,color="#42494e")
    fig.legend(handles+[selected_key],labels+["Selected round"],loc="upper center",
               bbox_to_anchor=(.5,.987),ncol=3,fontsize=8.6,columnspacing=1.3,handletextpad=.55)
    fig.add_artist(plt.Line2D([.04,.985],[.105,.105],transform=fig.transFigure,color="#cbd2d6",lw=.7))
    fig.text(.043,.047,f"Greedy benchmark (no training rounds)     CNY {greedy/1e6:.2f} million over 12 quarters.",
             size=8.6,color="#34424a")
    for ext in ("png","pdf","svg"):
        fig.savefig(OUT / ("05_training_profit_iterations."+ext),dpi=360,facecolor="white")
    plt.close(fig)



def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
        "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.7,
        "axes.edgecolor":"#59626a","axes.labelcolor":"#263039","xtick.color":"#36434a",
        "ytick.color":"#36434a","legend.frameon":False,"svg.fonttype":"none","svg.hashsalt":"aev-exp2"})
    total,q,a,tr,dist = load()
    profits(total,a); trajectory(q); funding(q); train_prices(q,tr,dist); training_detail(tr,total["GREEDY"])
    m=dict(source="tables CSV",matplotlib_version=matplotlib.__version__,scenarios=list(IDS),
           training_rounds={s:len(tr[s][0]) for s in ADP},selected_round={s:tr[s][2] for s in ADP},
           greedy_training_rounds=0,source_tables_sha256=TABLE_HASHES,solver_calls=0,
           outputs=[p.name for p in sorted(OUT.iterdir()) if p.suffix in (".png",".svg",".pdf")],
           price_weights="saved service flow at each price; each quarter represents the same 90 days")
    (OUT/"plot_manifest.json").write_text(json.dumps(m,indent=2)+"\n",encoding="utf-8")
    print("Wrote five figures to", OUT)

if __name__=="__main__":
    main()
