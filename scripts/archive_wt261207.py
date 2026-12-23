"""Experiment 5. Combine four new runs with the verified local G5 main reference, entirely offline."""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import uuid
import zipfile
import numpy as np

from archive_20261205_ablation_details import matrices, copy_checked, table, write_json
from archive_cr261206 import TABLES, NODE_DIR, csvread, digest_map, metrics
from analyze_base_ablation import digest, read, same, require

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ParaTestResult/wt261207"
FINAL = ROOT / "Latest_Result/experiments_5"
WORK = ROOT / "validation/wt261207_mainbase"
TOOLS = ROOT / "scripts"
IDS = ("T75","T80","T85","T90","T95")


def source(sid):
    return SRC.parent/"vfs261204_w85_q1_gap_stop0p5"/"g5" if sid=="T85" else SRC/sid


def exit_file(sid):
    src=source(sid)
    return src/"worker_exit.json" if sid=="T85" else src.parent/"dispatch"/(src.name+"_exit.json")




def bundle_capsules(sid, folder, raw, run, ref):
    # Reuse the previous archive's flow/accounting checks. Load only the selected NPZ arrays.
    recs=[]
    for i in range(1,13):
        path=source(sid)/"selected_capsules"/f"q{i:02d}.npz"
        with np.load(path,allow_pickle=False) as cap:
            recs.append(SimpleNamespace(prices=cap["prices"],od=cap["od"],
                flows=dict(zip(map(int,cap["arc_ids"]),cap["flows"],strict=True))))
    matrices(sid,dict(manifest=run,folder=source(sid)),folder,
             dict(stage_records=recs,total_profit=raw["selection"]["selected_total_profit"]),
             raw["final_selected"],ref)


def extract(sid, out, data, sources):
    src=source(sid)
    folder=out/"details"/sid
    origin=folder/"original"
    origin.mkdir(parents=True)
    run,raw,state=[read(src/name) for name in ("run_manifest.json","run_stage_records.json","run_state.json")]
    if sid=="T85":
        require(read(exit_file(sid))["returncode"]==0 and state["status"]=="completed","G5 not complete")
        done=dict(checkpoint_sha256=digest(src/"adp_best_policy.pkl"),complete_train_count=state["successful_train_forward_count"])
    else:
        done=read(src/"completion.json")
    limit=raw["selection"]["financing"]["credit_limit"]
    require(limit==(30000000 if sid=="T85" else 12000000),sid+" credit mismatch")
    pct=int(sid[1:])
    ids=dict(scenario_id=sid,credit_wan=int(limit/10000),threshold_pct=pct,lambda_1=20-pct//5,lambda_2=pct//5)
    sel=raw["selection"]
    traj=raw["final_selected"]
    ref=dict(source_batch=src.parent.name,source_scenario=src.name,reused=sid=="T85",phase=sel["selected_phase"],iteration=sel["selected_iteration"],sha256=done["checkpoint_sha256"],
             checkpoint=(src/"adp_best_policy.pkl").relative_to(ROOT).as_posix(),
             capsule_index=(src/"selected_capsules/index.json").relative_to(ROOT).as_posix(),
             capsule_index_sha256=digest(src/"selected_capsules/index.json"),
             capsule_usage="Selected ADP policy, all 12 quarters",
             stage_records=(src/"run_stage_records.json").relative_to(ROOT).as_posix(),
             stage_records_sha256=digest(src/"run_stage_records.json"))
    sources[sid]=ref
    for p in sorted(src.iterdir()):
        if p.is_file() and p.suffix in (".json",".jsonl",".txt",".pkl",".csv",".xlsx"):
            copy_checked(p,origin/p.name)
    for p in ([src/"run_stdout.log"] if sid=="T85" else [exit_file(sid),src.parent/"dispatch"/f"{src.name}.log"]):
        copy_checked(p,origin/p.name)
    tr=[]
    peak=prev=None
    for f in raw["forwards"]:
        if f["phase_label"]!="train": continue
        a=f["stage_records"]
        require([x["stage"] for x in a]==list(range(12)),f"Incomplete training trajectory {sid}")
        val=sum(r["objective"] for r in a)
        same(val,f["total_profit"],"training total",.01)
        peak=val if peak is None else max(val,peak)
        tr.append(dict(**ids,iteration=f["iteration"],actual_total_profit_yuan=val,profit_wan=val/10000,
            relative_change=abs(val-prev)/max(abs(prev),1) if prev is not None else None,
            best_so_far_wan=peak/10000,drawdown_wan=(peak-val)/10000,first_quarter_fleet=a[0]["fleet_size"],
            selected_source=ref["phase"]=="train" and ref["iteration"]==f["iteration"]))
        prev=val
    require(len(tr)==done["complete_train_count"]>0,f"Training count {sid}")
    data[5].extend(tr)
    table(folder/"training_iterations.csv",tr)
    qs=[]
    cumulative=0
    for i,r in enumerate(traj,1):
        cumulative+=r["objective"]
        quarter=dict(**ids,quarter=i)
        q=dict(**quarter,year=1+(i-1)//4,quarter_in_year=(i-1)%4+1,fleet=r["fleet_size"],
            profit_wan=r["objective"]/10000,cumulative_profit_wan=cumulative/10000,
            draw_wan=r["credit_draw"]/10000,cumulative_draw_wan=r["cumulative_credit_draw"]/10000,
            remaining_wan=r["remaining_credit_after"]/10000,actual_profit_yuan=r["objective"],
            service_rate=r["total_served"]/r["total_demand"] if r["total_demand"] else None,
            source_phase=ref["phase"],source_iteration=ref["iteration"],**r)
        q["operating_feedback"]=(ids["lambda_1"]*r["total_served"]-ids["lambda_2"]*r["total_unmet"])/r["kappa"]
        q["net_wom_change"]=r["wom_post"]-r["wom_pre"]
        same(q["operating_feedback"]+.9*r["wom_pre"],r["wom_post"],"WOM transition",1e-6)
        qs.append(q)
        data[7].append(dict(**quarter,cash_before_wan=r["cash_before"]/10000,rent_wan=r["total_lease_cost"]/10000,
            lease_draw_wan=r["lease_draw"]/10000,operating_draw_wan=r["operating_draw"]/10000,
            draw_wan=q["draw_wan"],cumulative_draw_wan=q["cumulative_draw_wan"],remaining_wan=q["remaining_wan"],
            cash_after_wan=r["cash_after"]/10000,lease_budget_slack_yuan=r["budget"]-r["total_lease_cost"],
            cash_identity_error_yuan=r["cash_after"]-r["cash_before"]-r["objective"]-r["credit_draw"],
            cumulative_profit_error_yuan=r["cash_after"]-r["outstanding_principal_after"]-cumulative))
        data[8].append({k:q[k] for k in ("scenario_id","credit_wan","threshold_pct","quarter","status","mip_gap","mip_gap_basis",
            "proxy_objective","obj_bound","absolute_gap","objective_offset","solve_time","source_phase","source_iteration")})
    data[2].extend(qs)
    table(folder/"selected_quarterly_metrics.csv",qs)
    for i in range(3):
        data[3].append(dict(**ids,year=i+1,**metrics(traj[i*4:i*4+4])))
    totals=dict(**ids,**metrics(traj),credit_limit_yuan=ids["credit_wan"]*10000,
        actual_total_profit_yuan=cumulative,total_credit_draw_yuan=traj[-1]["cumulative_credit_draw"],
        final_remaining_credit_yuan=traj[-1]["remaining_credit_after"],
        utilization=traj[-1]["cumulative_credit_draw"]/(ids["credit_wan"]*10000),
        last_draw_quarter=max((r["stage"]+1 for r in traj if r["credit_draw"]>.001),default=0),
        selected_phase=ref["phase"],selected_iteration=ref["iteration"],training_rounds=len(tr),
        stop_reason=state["training_stop_diagnostic"]["reason"],elapsed_seconds=state["elapsed_seconds"],
        solve_count=state["solve_count"],last_train_profit_wan=tr[-1]["profit_wan"],
        max_train_drawdown_wan=max(v["drawdown_wan"] for v in tr),feedback_threshold=pct/100,p_o=10,
        source_run_directory=src.relative_to(ROOT).as_posix())
    data[1].append(totals)
    write_json(folder/"result_summary.json",totals)
    bundle_capsules(sid,folder,raw,run,ref)
    m=read(folder/"matrix_availability.json")
    dist=csvread(folder/"price_distribution.csv")
    for q in qs:
        prices=[x for x in dist if int(x["quarter"])==q["quarter"]]
        require(len(prices)==15,"Price levels")
        same(sum(float(x["actual_service_flow"]) for x in prices),q["total_served"],"Service")
        same(sum(float(x["platform_demand"]) for x in prices),q["total_demand"],"Demand")
        if q["total_served"]:
            same(sum(float(x["price_yuan_per_15min"])*float(x["actual_service_flow"]) for x in prices)/q["total_served"],
                 q["avg_price"],"Service-weighted mean price")
    data[9].extend(dist)
    data[10].append(dict(**ids,complete_quarters=len(m["quarterly"]),price_matrix_positions=m["price_matrix_positions"],
        arc_rows=m["arc_rows"],source_phase=ref["phase"],source_iteration=ref["iteration"],
        max_node_imbalance=max(q["max_time_space_node_imbalance"] for q in m["quarterly"]),
        max_regional_difference=max(q["max_regional_start_end_difference"] for q in m["quarterly"]),
        max_profit_difference_yuan=max(abs(q["actual_profit_difference_yuan"]) for q in m["quarterly"]),
        capsule_index=ref["capsule_index"],checkpoint_sha256=ref["sha256"]))


def prepare(out,ids):
    from audit_wt261207_mainbase import audit
    audit_result=audit(ROOT,list(ids))
    prov=out/"provenance"
    prov.mkdir(parents=True)
    t=out/"tables"
    t.mkdir()
    data={n:[] for n in range(1,11)}
    sources={}
    for sid in ids:
        extract(sid,out,data,sources)
    base=next(row for row in data[1] if row["scenario_id"]=="T85")
    for row in data[1]:
        check=audit_result["scenarios"][row["scenario_id"]]
        for k in ("threshold_pct","lambda_1","lambda_2","selected_phase","selected_iteration"):
            require(row[k]==check[k],"Mismatch for "+k)
        diff=row["profit_wan"]-base["profit_wan"]
        data[4].append(dict(scenario_id=row["scenario_id"],threshold_pct=row["threshold_pct"],base_threshold_pct=85,
            profit_wan=row["profit_wan"],profit_change_wan=diff,profit_change_ratio=diff/base["profit_wan"],
            draw_change_wan=row["draw_wan"]-base["draw_wan"],avg_price_change=row["avg_price"]-base["avg_price"],
            end_wom_change=row["end_wom"]-base["end_wom"],
            service_rate_change_pp=100*(row["service_rate"]-base["service_rate"])))
    require(len(data[2])==len(ids)*12 and len(data[3])==len(ids)*3 and len(data[9])==len(ids)*180,"Incomplete archive")
    for n,name in enumerate(TABLES,1):
        rows=data[n]
        # Preserve original funding fields in the raw quarterly records and financing audit only.
        if n not in (2,7):
            omit={"credit_wan","credit_limit_yuan","remaining_wan","final_remaining_credit_yuan","utilization"}
            rows=[{k:v for k,v in row.items() if k not in omit} for row in rows]
        table(t/(name+".csv"),rows,["no_records"] if n==6 else None)
    write_json(prov/"selected_policy_sources.json",sources)
    write_json(prov/"verification.json",audit_result)
    for p in (SRC/"batch_exit.json",SRC/"pkg/PACKAGE_SHA256.json",SRC/"pkg/engine/data/demand_manifest.json"):
        copy_checked(p,prov/p.name)
    # These two frozen files describe the original launch, not the later choice of reference.
    launch=prov/"original_launch"
    launch.mkdir()
    for p in (SRC/"batch_manifest.json",SRC/"pkg/plan.json"):
        copy_checked(p,launch/p.name)
    copy_checked(source("T85").parent/"batch_manifest.json",prov/"G5_batch_manifest.json")
    copy_checked(source("T85").parent/"analysis_base_ablation/BASE/reference.json",prov/"G5_reference.json")
    write_json(prov/"plan.json",dict(baseline="T85",same_credit_limit=False,
        comparison="Descriptive comparisons to the main G5 policy. Credit also differs from T85.",
        source_runs=[dict(scenario_id=r["scenario_id"],source=r["source_run_directory"],
            credit_limit_yuan=r["credit_limit_yuan"],threshold_pct=r["threshold_pct"],
            selected_iteration=r["selected_iteration"]) for r in data[1]]))
    copy_checked(TOOLS/"plot_wt261207_mainbase.py",out/"plot_experiment.py")
    return data


def bookdata(data):
    sheets=[]
    def sheet(name,title,subtitle,rows,cols):
        sheets.append(dict(name=name,title=title,subtitle=subtitle,headers=[x[1] for x in cols],
                           formats=[x[2] for x in cols],widths=[x[3] for x in cols],
                           rows=[[r[k] for k,_,_,_ in cols] for r in rows]))
    n="#,##0"; m="#,##0.00"; p="0.00%"; w="#,##0.000"
    cr=("threshold_pct","阈值（%）",n,107)
    q=("quarter","季度",n,70)
    profit=("profit_wan","净利润（万元）",m,138)
    draw=("draw_wan","提款（万元）",m,122)
    sr=("service_rate","服务率",p,90)
    price=("avg_price","均价（元/15分钟）",m,165)
    sheet("总览","口碑反馈阈值与 12 季经营结果","85% 档采用主实验第 6 轮策略。各档竞争价均为 10 元/15 分钟。比较口径见 README.txt。",data[1],
          [cr,("lambda_1","奖励系数 λ₁",n,112),("lambda_2","惩罚系数 λ₂",n,112),profit,draw,sr,price,
           ("end_wom","末季口碑",w,102),("selected_iteration","选用轮次",n,96),("training_rounds","训练轮数",n,96)])
    sheet("对比85%","各档与 85% 基准的差异","各档结果减去 85% 档结果。利润变化率以基准利润为分母，服务率差以百分点计。",data[4],
          [cr,profit,("profit_change_wan","净利润变化（万元）",m,172),("profit_change_ratio","净利润变化率",p,125),
           ("draw_change_wan","提款变化（万元）",m,152),("service_rate_change_pp","服务率变化（百分点）","0.000",190),
           ("avg_price_change","均价变化（元/15分钟）",w,190),("end_wom_change","末季口碑变化",w,126)])
    sheet("口碑","运营反馈与口碑净变化","当季运营反馈取决于服务与未服务需求。季末口碑等于季初口碑的 90% 加当季运营反馈。",data[2],
          [cr,q,sr,("total_served","服务量",n,98),("total_unmet","未服务量",n,106),
           ("wom_pre","季初口碑",w,104),("operating_feedback","运营反馈",w,104),
           ("net_wom_change","口碑净变化",w,110),("wom_post","季末口碑",w,104),("wom_o_post","对手季末口碑",w,125)])
    sheet("年度","分年度经营与融资","每年含四个季度。年度均价按服务量加权，车队规模和余额取年末值。",data[3],
          [cr,("year","年度",n,72),profit,draw,("end_cash_wan","年末现金（万元）",m,152),
           ("end_fleet","年末车数",n,100),sr,price,("end_wom","年末口碑",w,96)])
    sheet("季度","最终选中策略的逐季表现","需求和服务量取每季代表日，季度利润按 90 天计。",data[2],
          [cr,q,("fleet","车队规模",n,98),profit,("cumulative_profit_wan","累计净利润（万元）",m,172),
           ("total_demand","需求量",n,92),("total_served","服务量",n,92),sr,price,
           ("wom_post","季末口碑",w,100),("wom_o_post","对手季末口碑",w,120)])
    sheet("资金","逐季租金与提款","季初先付租金。贷款无息，不还本，已用额度不恢复。",data[7],
          [cr,q,("cash_before_wan","期初现金（万元）",m,156),("rent_wan","租金（万元）",m,130),
           ("lease_draw_wan","付租提款（万元）",w,158),("operating_draw_wan","运营提款（万元）",w,160),
           draw,("cumulative_draw_wan","累计提款（万元）",w,152),("cash_after_wan","期末现金（万元）",m,156)])
    train=[dict(r,mark="选用" if r["selected_source"] else None) for r in data[5]]
    sheet("训练","各轮 12 季实际净利润","仅统计完整训练轮次。相邻变化取绝对值，第一轮没有对照值。",train,
          [cr,("iteration","训练轮次",n,102),profit,("relative_change","相邻变化","0.000%",106),
           ("best_so_far_wan","截至该轮最高利润（万元）",m,214),("drawdown_wan","距最高值（万元）",m,155),
           ("first_quarter_fleet","首季车数",n,96),("mark","最终选用",None,98)])
    sheet("求解质量","选中策略的季度求解记录","单季 MIP Gap 衡量该季代理目标的求解精度，不能作为 12 季实际利润的误差界。",data[8],
          [cr,q,("status","求解状态",None,120),("mip_gap","相对 MIP Gap","0.000%",135),
           ("solve_time","求解用时（秒）",m,135),("proxy_objective","代理目标（元）",m,155),
           ("obj_bound","求解界（元）",m,142),("absolute_gap","绝对差额（元）",m,134)])
    return {"sheets":sheets}


def workbook(out,data,validation):
    session=Path.home()/".codex/visualizations/2026/12/01/01a23123-ed27-7e42-88fa-1a73d25663ee/cr261206_archive"
    builder=session/"archive_cr261206_workbook.mjs"
    copy_checked(TOOLS/builder.name,builder)
    # The input and the previews are kept outside the published result folder.
    book=validation/"book"
    book.mkdir()
    write_json(book/"workbook_input.json",bookdata(data))
    subprocess.run([NODE_DIR/"bin/node.exe",builder,book],cwd=session,check=True)
    copy_checked(book/"paper_tables.xlsx",out/"paper_tables.xlsx")
    copy_checked(book/".preview/workbook_check.json",out/"provenance/workbook_check.json")
    with zipfile.ZipFile(out/"paper_tables.xlsx") as z:
        require(z.testzip() is None and "xl/workbook.xml" in z.namelist(),"Workbook ZIP integrity")


def notes(out,data):
    totals=data[1]
    text=["# 实验 5　口碑反馈阈值敏感性","",
          "85% 档采用主实验第 6 轮策略。竞争价为 10 元/15 分钟，金额单位为万元。各档参数见 README.txt。","",
          "| 反馈阈值 | λ₁ | λ₂ | 12 季净利润 | 较 85% 档 | 累计提款 | 服务率 | 末季口碑 | 选用轮次 |",
          "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r,d in zip(totals,data[4],strict=True):
        text.append(f"| {r['threshold_pct']}% | {r['lambda_1']} | {r['lambda_2']} | {r['profit_wan']:,.2f} | "
                    f"{d['profit_change_wan']:+,.2f} | {r['draw_wan']:,.2f} | {r['service_rate']:.2%} | "
                    f"{r['end_wom']:.3f} | {r['selected_iteration']} |")
    text.extend(["","## 比较口径","",
        "有本方需求时，服务率达到阈值意味着当季运营反馈为零。季末口碑还受 10% 衰减影响。阈值不限制每季必须完成的服务量。","",
        "各档均使用最终选中的完整策略。与主基准的差额用于描述场景差异，不能单独归因于阈值变化。",""])
    (out/"summary_zh.md").write_text("\n".join(text),encoding="utf-8")
    (out/"README.txt").write_text("""实验 5　口碑反馈阈值敏感性

先看 paper_tables.xlsx 或 summary_zh.md。85% 档采用本机主实验 G5 第 6 轮策略，信用额度 3,000 万元，与实验 1 的 ADP_ON、实验 2 的 BASE、实验 4 的 P10 同源。75%、80%、90%、95% 均保留本批已完成的 1,200 万元结果。\n\n各档与 85% 主基准相比，反馈阈值和信用额度同时变化。相对差额仅作场景对比，不能单独归因于阈值。其余四档互比时信用额度相同。工作簿及汇总表省略额度列，提款按实际发生额报告。季度原始字段及资金核对表保留真实金额。

五档使用相同的成都需求数据。口碑反馈开启，奖励与惩罚系数之和固定为 20，竞争价为 10 元/15 分钟。每个区域日初与日末的车数相同。ADP 使用单条车队曲线和下一季新增需求口碑项。前向与回放的相对 MIP Gap 分别为 0.5% 和 1%，均无单季时限。

12 季实际净利润直接加总。每季 90 天，租金在季初先付。贷款无息，不还本，不恢复额度。提款不计作收入，期末现金减未偿本金等于累计净利润。需求和服务量取各季代表日。服务率按合计服务量除以合计需求量计算，均价按实际服务量加权。跨季代表日数量合计不能当作三年总订单数。

工作簿为静态实验记录。tables 内 01 至 05 依次为总表、季度、年度、相对 85% 的比较和完整训练轮次。06 为兼容模板而保留的空表，本实验没有固定车队搜索。07 至 10 分别记录资金核对、求解质量、价位分布和矩阵核对。金额字段中 wan 表示万元，yuan 表示元。季度表同时保留原始记录，stage 从 0 开始，quarter 从 1 开始。

details 各档目录保留原始文件、季度决策矩阵、价格与 OD 需求以及逐弧车辆流。CSV 压缩明细中的区域与时段编号从 0 开始。识别有效报价请使用 is_real_quote，价格矩阵包含默认填充值。provenance 记录选中轮次、原始路径、文件指纹及核对结果。新增四档位于 ParaTestResult/wt261207。85% 原始结果位于 ParaTestResult/vfs261204_w85_q1_gap_stop0p5/g5。当前对照以 provenance/plan.json 为准。provenance/original_launch 仅留存当时的批次启动记录，其中的旧基准未计入本次汇总。

figures 内含论文图。使用安装了 Matplotlib 和 NumPy 的 Python 环境运行 plot_experiment.py 即可从本目录的 tables 重绘。
""",encoding="utf-8")


def verify_existing(folder=FINAL):
    hashes=read(folder/"provenance/release_manifest.json")["files"]
    require(all(digest(folder/n)==h for n,h in hashes.items()),"Published archive fingerprint mismatch")
    rows=csvread(folder/"tables/01_scenario_totals.csv")
    require([r["scenario_id"] for r in rows]==list(IDS),"Incorrect treatment list")
    require(len(csvread(folder/"tables/02_quarterly_metrics.csv"))==60,"Missing selected quarters")
    require(not set(rows[0]).intersection({"credit_wan","credit_limit_yuan","remaining_wan","final_remaining_credit_yuan","utilization"}),"Summary includes credit field")
    from audit_wt261207_mainbase import audit
    verified=audit(ROOT,list(IDS))["scenarios"]
    diffs=csvread(folder/"tables/04_strategy_comparison.csv")
    require([r["scenario_id"] for r in diffs]==list(IDS),"Incorrect comparison list")
    baseline=verified["T85"]["actual_profit_yuan"]
    for r,d in zip(rows,diffs,strict=True):
        sid=r["scenario_id"]
        src=verified[sid]
        require(r["source_run_directory"]==src["source_path"],"Wrong source path")
        for k,col in (("profit_wan","actual_profit_yuan"),("draw_wan","credit_draw_yuan")):
            same(float(r[k])*10000,src[col],col,.01)
        same(float(d["profit_change_wan"])*10000,src["actual_profit_yuan"]-baseline,"profit difference",.01)
        same(float(d["profit_change_ratio"]),src["actual_profit_yuan"]/baseline-1,"profit change",1e-9)
        raw=read(source(sid)/"run_stage_records.json")["final_selected"]
        same(float(r["service_rate"]),sum(x["total_served"] for x in raw)/sum(x["total_demand"] for x in raw),"service",1e-9)
        same(float(r["end_wom"]),raw[-1]["wom_post"],"WOM",1e-9)
        require(int(r["selected_iteration"])==src["selected_iteration"],"Source round")
    plots=read(folder/"figures/plot_manifest.json")
    for target, key in (("tables","source_sha256"),("figures","figure_sha256")):
        require(all(digest(folder/target/n)==h for n,h in plots[key].items()),target+" checksum")
    return dict(status="verified",path=str(folder),files=len(hashes)+1)


def build():
    run=WORK/("release_"+uuid.uuid4().hex[:8])
    out=run/"archive"
    data=prepare(out,IDS)
    notes(out,data)
    workbook(out,data,run)
    subprocess.run([sys.executable,"-B","-X","utf8",out/"plot_experiment.py"],cwd=out,check=True)
    for suffix in ("png","pdf","svg"):
        figs=list((out/"figures").glob("*."+suffix))
        require(len(figs)==3 and all(f.stat().st_size>1000 for f in figs),"Missing figure "+suffix)
    write_json(out/"provenance/release_manifest.json",dict(batch="wt261207",baseline="vfs261204_w85_q1_gap_stop0p5/g5",
        same_credit_limit=False,scenarios=IDS,prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        trial=False,files=digest_map(out)))
    return verify_existing(out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",action="store_true",help="Build in validation without overwriting the published release")
    args=parser.parse_args()
    WORK.mkdir(parents=True,exist_ok=True)
    print(json.dumps(build() if args.stage else verify_existing(),ensure_ascii=False))


if __name__=="__main__":
    main()
