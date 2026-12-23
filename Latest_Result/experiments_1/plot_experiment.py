"""Redraw the published four-arm profit chart from the local verified totals."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


def draw(root):
    with (root/"tables/01_scenario_totals.csv").open(encoding="utf-8-sig",newline="") as f:
        rows={r["scenario_id"]:r for r in csv.DictReader(f)}
    fig,ax=plt.subplots(figsize=(7.0,3.7))
    fig.subplots_adjust(left=.135,right=.97,top=.83,bottom=.245)
    colors=["#88a2b6","#165870"]; vals=[]
    for j,suffix in enumerate(("OFF","ON")):
        y=[float(rows[method+"_"+suffix]["actual_total_profit_yuan"])/1e6 for method in ("ADP","FIX")]
        at=[i+(j-.5)*.3 for i in (0,1)]
        bars=ax.bar(at,y,.275,color=colors[j],edgecolor="#324854",lw=.6,hatch="//" if j==0 else "")
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9);vals.extend(y)
    lo,hi=min(0,*vals),max(0,*vals);span=max(hi-lo,1e-9)
    ax.set(ylim=(lo-(.15*span if lo<0 else 0),hi+.13*span),xlim=(-.53,1.53),
           ylabel="12-quarter net profit (CNY million)",xticks=[0,1])
    ax.set_xticklabels([f"{lab}\nCredit limit: CNY {float(rows[m+'_ON']['credit_limit_yuan'])/1e6:g} million"
                        for lab,m in (("Dynamic fleet (ADP)","ADP"),("Fixed fleet (myopic pricing)","FIX"))])
    ax.spines[["top","right"]].set_visible(False); ax.tick_params(axis="x",length=0,pad=8)
    ax.set_axisbelow(True);ax.grid(axis="y",linewidth=.5,color="#d5dade"); ax.axhline(0,color="#43525a",lw=.75)
    ax.legend([Patch(facecolor=colors[0],hatch="//",edgecolor="#324854"),Patch(facecolor=colors[1])],
              ["WOM feedback off","WOM feedback on"],loc="lower center",bbox_to_anchor=(.5,1.01),ncol=2,frameon=False)
    fig.text(.52,.038,"Credit limits and pricing horizons differ across deployment methods.",ha="center",fontsize=8)
    out=root/"figures";out.mkdir(exist_ok=True)
    for ext in ("png","svg","pdf"):
        fig.savefig(out/("01_profit_by_deployment_and_feedback."+ext),dpi=320)
    plt.close(fig)

if __name__=="__main__":draw(Path(__file__).resolve().parent)
