"""Plot archived forward-policy profits. No optimizer or training modules are imported."""
import hashlib
import json
from math import isclose
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[2] / "ParaTestResult" / "vfs261203"
OUTPUT = ROOT / "analysis" / "iteration_figures"
GROUPS = (2, 3, 5, 6)
STYLE = {2: ("#285888", "-", "o"), 3: ("#26939C", "--", "s"),
         5: ("#B4521A", "-", "o"), 6: ("#885787", "--", "s")}
DARK, GREY = "#223245", "#62717E"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def close(x, y):
    if not isclose(x, y, rel_tol=0, abs_tol=0.01):
        raise ValueError((x, y))


def profits():
    archived = {}
    def read(rel):
        p = ROOT / rel
        archived[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
        return load_json(p)
    def value(record):
        rows = record["stage_records"]
        assert [r["stage"] for r in rows] == list(range(12))
        total = sum(r["objective"] for r in rows)
        close(total, record["total_profit"])
        return total
    greedy = value(read("g1/greedy_12_quarters.json")["trajectory"])
    rounds, selected = {}, {}
    for g in GROUPS:
        s = read(f"g{g}/run_stage_records.json")
        g0, = [r for r in s["forwards"] if r["phase_label"] == "greedy_init"]
        close(greedy, value(g0))
        training = [r for r in s["forwards"] if r["phase_label"] == "train"]
        assert [r["iteration"] for r in training] == list(range(1, 14))
        ys = [value(r) for r in [g0, *training]]
        pick = s["selection"]
        t = pick["selected_iteration"]
        assert pick["selected_phase"] == "train"
        close(ys[t], pick["selected_total_profit"])
        close(ys[t], max(ys))
        rounds[g], selected[g] = ys, t
    return greedy, rounds, selected, archived


def plot(lang, greedy, profits_yuan, selected):
    zh = lang == "zh"
    def tr(chinese, english):
        return chinese if zh else english
    labels = {
        1: tr("贪心基线", "Greedy baseline"),
        2: tr("单条曲线", "Single curve"),
        3: tr("口碑索引曲线", "WOM-indexed curves"),
        5: tr("单条曲线＋口碑项", "Single + WOM term"),
        6: tr("索引曲线＋口碑项", "Indexed + WOM term"),
    }
    plt.rcParams.update({"font.family":"sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "DejaVu Sans"] if zh else ["DejaVu Sans"],
        "font.size":9, "axes.unicode_minus":False, "text.color":DARK,
        "axes.labelcolor":DARK, "xtick.color":GREY, "ytick.color":GREY,
        "svg.fonttype":"path", "axes.axisbelow":True})
    fig = plt.figure(figsize=(10.0, 7.0), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=.09, right=.978, top=.785, bottom=.148,
                          wspace=.22, hspace=.64, height_ratios=(1.1, 1))
    top = fig.add_subplot(gs[0,:])
    left = fig.add_subplot(gs[1,0])
    right = fig.add_subplot(gs[1,1])
    def fmt(y,_):
        return f"{y:,.0f}"
    def panel(ax, letter, title):
        ax.set_title(f"({letter})  {title}", loc="left", fontsize=11.5,
                     fontweight="bold", pad=9)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#C9D1D5")
        ax.tick_params(length=0, pad=5, labelsize=8.4)
        ax.grid(axis="y", lw=.7, color="#DCE3E6")
        ax.yaxis.set_major_formatter(FuncFormatter(fmt))
    panel(top, "a", tr("贪心基线与四组训练轨迹", "Greedy baseline and all four training runs"))
    panel(left,"b",tr("无显式口碑项 · 第 3–13 轮", "Without the WOM term, iterations 3–13"))
    panel(right,"c",tr("有显式口碑项 · 第 3–13 轮", "With the WOM term, iterations 3–13"))
    scale = 1e4
    top.set(xticks=range(14), xlim=(-.2,13.25), ylim=(3000,13750), yticks=[4000,7000,10000,13000])
    top.axhline(greedy/scale,color="#74818B",lw=1.4,ls=(0,(4,3)))
    top.axvline(2.5,color="#97A4AB",lw=.9,ls=":")
    top.text(2.68, 7150, tr("第 2 轮后完成 B 校准", "B calibration after iteration 2"),
             fontsize=8.6, color=GREY, va="bottom")
    top.text(12.98,greedy/scale+280,tr("贪心  3,932.40", "Greedy  3,932.40"),
             ha="right",color=GREY,fontsize=8.8)
    def line(ax,g,first):
        col, ls, mk = STYLE[g]
        ax.plot(range(first,14),[v/scale for v in profits_yuan[g][first:]],
                color=col,ls=ls,lw=1.7,marker=mk,ms=3.3 if first==0 else 4.4,
                markeredgewidth=.75, markerfacecolor=col if ls=="-" else "white")
    for g in GROUPS:
        line(top,g,0)
    def zoom(ax,gs,ymin):
        ax.set(xlim=(2.75,13.28),xticks=range(3,14),ylim=(ymin, ymin+160),
               yticks=range(ymin, ymin+161,40))
        ax.set_xlabel(tr("训练轮次", "Training iteration"), fontsize=9.3,labelpad=6)
        for g in gs:
            line(ax,g,3)
        for g in gs:
            i = selected[g]
            ax.plot(i,profits_yuan[g][i]/scale,marker="*",ms=13,
                    mfc=STYLE[g][0],mec=DARK,mew=.65,ls="",clip_on=False)
    zoom(left,(2,3),12500)
    zoom(right,(5,6),12820)
    fig.text(.09,.955,tr("五种策略的迭代利润", "Policy profit across training iterations"),
             fontsize=20, weight="bold",va="top")
    fig.text(.09,.90,tr("纵轴为各轮策略的 12 季度实际净利润合计（万元）",
                          "Vertical axes show realized net profit over 12 quarters (CNY 10,000)."),
             fontsize=10.2,color=GREY,va="top")
    handles=[Line2D([],[],color="#74818B",ls=(0,(4,3)),lw=1.6)]
    for col,ls,mk in STYLE.values():
        handles.append(Line2D([],[],color=col,ls=ls,marker=mk,ms=4,
                              mfc=col if ls=="-" else "white"))
    fig.legend(handles,[f"{g}  {labels[g]}" for g in (1,*GROUPS)],ncol=5,frameon=False,
               loc="center left",bbox_to_anchor=(.087,.849),handlelength=2.2,
               fontsize=8.8 if zh else 8.4,columnspacing=1.4,borderaxespad=0)
    fig.text(.09,.064,tr("第 0 轮为共同的贪心初始化。下方两图放大校准后的训练轨迹，纵轴跨度均为 160 万元。",
                           "Iteration 0 is the shared greedy initialization. Both lower panels span CNY 1.60 million."),
             color=GREY,fontsize=8.8)
    fig.text(.09,.032,tr("星号标出最终选用的轮次。折线显示每轮实际利润，允许回落。",
                           "Stars mark the selected iterations. Lines show realized profit in each iteration."),
             color=GREY,fontsize=8.8)
    p=OUTPUT/f"iteration_profit_{lang}"
    fig.savefig(p.with_suffix(".png"),dpi=215,facecolor="white")
    fig.savefig(p.with_suffix(".svg"),facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    greedy, ys, selected, hashes = profits()
    OUTPUT.mkdir(parents=True,exist_ok=True)
    for lang in ("zh","en"):
        plot(lang,greedy,ys,selected)
    (OUTPUT/"plotted_data.json").write_text(json.dumps(
        dict(batch=ROOT.name,greedy_yuan=greedy,iterations=list(range(14)),
             realized_profit_yuan=ys,selected_iterations=selected,sha256=hashes),
        ensure_ascii=False,indent=2),encoding="utf-8")
