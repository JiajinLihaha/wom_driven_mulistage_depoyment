"""Publish the five competition-price scenarios offline, using experiment 1 for P10."""
from __future__ import annotations
import argparse
import datetime as dt
import json
import subprocess
import sys
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from archive_cr261206 import (ROOT, TOOLS, TABLES, NODE_DIR, csvread, digest_map, metrics,
                              matrices, copy_checked, table, write_json, digest, read, same, require)

FINAL = ROOT/"Latest_Result/experiments_4"
EXP1 = ROOT/"Latest_Result/experiments_1"
WORK = ROOT/"validation/price4_archive"
IDS = ("P6","P8","P10","P12","P14")


def bundle_capsules(sid, folder, raw, run, ref, src):
    # Reuse the previous archive's flow/accounting checks. Load only the selected NPZ arrays.
    recs=[]
    for i in range(1,13):
        path=src/"selected_capsules"/f"q{i:02d}.npz"
        with np.load(path,allow_pickle=False) as cap:
            recs.append(SimpleNamespace(prices=cap["prices"],od=cap["od"],
                flows=dict(zip(map(int,cap["arc_ids"]),cap["flows"],strict=True))))
    matrices(sid,dict(manifest=run,folder=src),folder,
             dict(stage_records=recs,total_profit=raw["selection"]["selected_total_profit"]),
             raw["final_selected"],ref)


def extract(sid,src,out,data,sources):
    folder=out/"details"/sid
    origin=folder/"original"
    origin.mkdir(parents=True)
    run,raw,state=[read(src/name) for name in ("run_manifest.json","run_stage_records.json","run_state.json")]
    ids=dict(scenario_id=sid,p_o=int(sid[1:]),credit_wan=3000)
    sel=raw["selection"]
    traj=raw["final_selected"]
    require(len(traj)==12 and run["configuration"]["P_O"]==ids["p_o"],sid+" price or horizon")
    prefix=folder.relative_to(out).as_posix()
    ref=dict(phase=sel["selected_phase"],iteration=sel["selected_iteration"],sha256=digest(src/"adp_best_policy.pkl"),
             source_group="experiments_1/ADP_ON" if sid=="P10" else "AEV_Sensitivity_13/returned",
             source_run_directory=src.relative_to(ROOT).as_posix() if sid=="P10" else "AEV_Sensitivity_13/results/"+sid,
             checkpoint=prefix+"/original/adp_best_policy.pkl",
             capsule_index=prefix+"/selected_capsules/index.json",
             capsule_index_sha256=digest(src/"selected_capsules/index.json"),
             capsule_usage="Selected ADP policy, all 12 quarters",
             stage_records=prefix+"/original/run_stage_records.json",
             stage_records_sha256=digest(src/"run_stage_records.json"),
             run_manifest_sha256=digest(src/"run_manifest.json"))
    sources[sid]=ref
    # Preserve source checkpoints as opaque files. Only JSON, CSV and numeric NPZ are read.
    for p in sorted(src.iterdir()):
        if p.is_file() and not p.is_symlink() and p.suffix in (".json",".jsonl",".txt",".pkl",".csv",".xlsx",".log"):
            copy_checked(p,origin/p.name)
    if sid!="P10":
        launch=src.parent/"_launcher"
        receipt=launch/f"{sid}.exit.json"
        runid=read(receipt)["run_id"]
        require(runid=="20261204T153630Z_e82b34ba","Unexpected external run")
        ref["run_id"]=runid
        for p in (receipt,launch/f"{runid}_{sid}.log"):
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
    require(len(tr)==state["successful_train_forward_count"]>0,f"Training count {sid}")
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
        qs.append(q)
        data[7].append(dict(**quarter,cash_before_wan=r["cash_before"]/10000,rent_wan=r["total_lease_cost"]/10000,
            lease_draw_wan=r["lease_draw"]/10000,operating_draw_wan=r["operating_draw"]/10000,
            draw_wan=q["draw_wan"],cumulative_draw_wan=q["cumulative_draw_wan"],remaining_wan=q["remaining_wan"],
            cash_after_wan=r["cash_after"]/10000,lease_budget_slack_yuan=r["budget"]-r["total_lease_cost"],
            cash_identity_error_yuan=r["cash_after"]-r["cash_before"]-r["objective"]-r["credit_draw"],
            cumulative_profit_error_yuan=r["cash_after"]-r["outstanding_principal_after"]-cumulative))
        data[8].append({k:q[k] for k in ("scenario_id","p_o","credit_wan","quarter","status","mip_gap","mip_gap_basis",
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
        max_train_drawdown_wan=max(v["drawdown_wan"] for v in tr),feedback_threshold=.85,source_group=ref["source_group"],
        source_run_directory=ref["source_run_directory"])
    data[1].append(totals)
    write_json(folder/"result_summary.json",totals)
    bundle_capsules(sid,folder,raw,run,ref,src)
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
    data[9].extend(dict(x,p_o=ids["p_o"],credit_wan=3000) for x in dist)
    data[10].append(dict(**ids,complete_quarters=len(m["quarterly"]),price_matrix_positions=m["price_matrix_positions"],
        arc_rows=m["arc_rows"],source_phase=ref["phase"],source_iteration=ref["iteration"],
        max_node_imbalance=max(q["max_time_space_node_imbalance"] for q in m["quarterly"]),
        max_regional_difference=max(q["max_regional_start_end_difference"] for q in m["quarterly"]),
        max_profit_difference_yuan=max(abs(q["actual_profit_difference_yuan"]) for q in m["quarterly"]),
        capsule_index=ref["capsule_index"],checkpoint_sha256=ref["sha256"]))



def crosscheck(data):
    def baseline(rows):
        return [r for r in rows if r["scenario_id"] in ("P10","ADP_ON")]
    previous=baseline(csvread(EXP1/"tables/01_scenario_totals.csv"))
    require(len(previous)==1 and float(previous[0]["competitor_price"])==10,"Experiment 1 baseline")
    base=baseline(data[1])[0]
    for k in ("actual_total_profit_yuan","credit_limit_yuan","selected_iteration","service_rate"):
        same(float(previous[0][k]),base[k],k,1e-6)
    old=baseline(csvread(EXP1/"tables/02_quarterly_metrics.csv"))
    cols={"fleet":"fleet","quarter":"quarter","actual_profit_yuan":"actual_profit_yuan","draw_yuan":"credit_draw",
          "remaining_credit_yuan":"remaining_credit_after","closing_cash_yuan":"cash_after",
          "representative_day_demand":"total_demand","representative_day_served":"total_served",
          "representative_day_unmet":"total_unmet","service_rate":"service_rate","lease_cost_yuan":"total_lease_cost",
          "new_leases":"r_new","renewals":"r_cont","outstanding_principal_yuan":"outstanding_principal_after",
          "own_wom_before":"wom_pre","rival_wom_before":"wom_o_pre","reported_stage_proxy_gap":"mip_gap",
          "served_weighted_price_yuan_per_15min":"avg_price","own_wom_after":"wom_post","rival_wom_after":"wom_o_post"}
    for a,b in zip(old,baseline(data[2]),strict=True):
        require(a["wom_feedback_enabled"]=="True" and a["status"]==b["status"],"Baseline mode / status")
        same(float(a["credit_limit_yuan"]),b["credit_wan"]*10000,"Credit limit")
        same(float(a["cumulative_actual_profit_yuan"]),b["cumulative_profit_wan"]*10000,"Cumulative profit",.01)
        for k,v in cols.items():
            same(float(a[k]),b[v],"Experiment 1 P10 "+k,1e-6)
    for x in data[1]:
        diff=x["profit_wan"]-base["profit_wan"]
        data[4].append(dict(scenario_id=x["scenario_id"],p_o=x["p_o"],credit_wan=x["credit_wan"],
            baseline="P10",profit_wan=x["profit_wan"],profit_change_wan=diff,
            profit_change_ratio=diff/base["profit_wan"],price_change=x["avg_price"]-base["avg_price"],
            demand_change=x["representative_day_demand_sum"]-base["representative_day_demand_sum"],
            service_rate_change_pp=100*(x["service_rate"]-base["service_rate"]),
            end_fleet_change=x["end_fleet"]-base["end_fleet"],draw_change_wan=x["draw_wan"]-base["draw_wan"]))
    return dict(reference="experiments_1/ADP_ON",quarters_verified=len(old),matched_fields=cols)


def prepare(out,external):
    prov=out/"provenance"
    prov.mkdir(parents=True)
    t=out/"tables"
    t.mkdir()
    exp=read(EXP1/"provenance/selected_policy_sources.json")["scenarios"]
    base,=[x for x in exp if x["scenario_id"]=="ADP_ON"]
    paths={k:ROOT/base["case_directory"] if k=="P10" else external/k for k in IDS}
    data={n:[] for n in range(1,11)}
    sources={}
    for sid in IDS:
        print("Checking decisions and exporting",sid,flush=True)
        extract(sid,paths[sid],out,data,sources)
    write_json(prov/"experiment_1_ADP_ON.json",base)
    write_json(prov/"baseline_check.json",crosscheck(data))
    require([len(x) for x in data.values()]==[5,60,15,5,65,0,60,60,900,5],"Record counts")
    for n,name in enumerate(TABLES,1):
        table(t/(name+".csv"),data[n],["no_records"] if n==6 else None)
    write_json(prov/"selected_policy_sources.json",sources)
    for p in (ROOT/"AEV_Sensitivity_13/PACKAGE_SHA256.json",ROOT/"AEV_Sensitivity_13/engine/data/demand_manifest.json"):
        if p.is_file(): copy_checked(p,prov/p.name)
    return data,paths


def bookdata(data):
    sheets=[]
    def sheet(name,title,subtitle,rows,cols):
        sheets.append(dict(name=name,title=title,subtitle=subtitle,headers=[x[1] for x in cols],
                           formats=[x[2] for x in cols],widths=[x[3] for x in cols],
                           rows=[[r[k] for k,_,_,_ in cols] for r in rows]))
    n="#,##0"; m="#,##0.00"; p="0.00%"; w="#,##0.000"
    cr=("p_o","竞争价（元/15分钟）",n,174)
    q=("quarter","季度",n,70)
    profit=("profit_wan","净利润（万元）",m,138)
    draw=("draw_wan","提款（万元）",m,122)
    rem=("remaining_wan","剩余额度（万元）",w,154)
    sr=("service_rate","服务率",p,90)
    price=("avg_price","本方均价（元/15分钟）",m,185)
    sheet("总览","实验 4　竞争对手定价与本方 12 季经营结果","各档信用额度均为 3,000 万元。竞争价 10 元沿用本机实验一的口碑开启动态 ADP，其余四档来自另一台电脑。",data[1],
          [cr,profit,price,sr,("representative_day_demand_sum","代表日需求合计",n,145),
           ("representative_day_served_sum","代表日服务合计",n,145),draw,("first_fleet","首季车数",n,95),
           ("end_fleet","末季车数",n,95),("selected_iteration","选用轮次",n,95),("training_rounds","训练轮数",n,95)])
    sheet("与P10比较","各档相对 P10 的变化","各档减去 P10。利润变化率以 P10 的净利润为分母，需求变化取 12 个代表日的合计差额。",data[4],
          [cr,("profit_change_wan","净利润变化（万元）",m,172),("profit_change_ratio","利润变化率",p,115),
           ("price_change","本方均价变化（元/15分钟）",m,215),("demand_change","需求变化（单）",n,145),
           ("service_rate_change_pp","服务率变化（百分点）","0.000",190),
           ("end_fleet_change","末季车数变化（辆）",n,175),("draw_change_wan","提款变化（万元）",m,152)])
    sheet("年度","分年度经营与融资","每年含四个季度。年度均价按服务量加权，车队规模和余额取年末值。",data[3],
          [cr,("year","年度",n,72),profit,draw,rem,("end_cash_wan","年末现金（万元）",m,152),
           ("end_fleet","年末车数",n,100),sr,price,("end_wom","年末口碑",w,96)])
    sheet("季度","最终选中策略的逐季表现","需求和服务量取每季代表日，季度利润按 90 天计。",data[2],
          [cr,q,("fleet","车队规模",n,98),profit,("cumulative_profit_wan","累计净利润（万元）",m,172),
           ("total_demand","需求量",n,92),("total_served","服务量",n,92),sr,price,
           ("wom_post","季末口碑",w,100),("wom_o_post","对手季末口碑",w,120)])
    sheet("资金","逐季租金与信用额度使用","季初先付租金。贷款无息，不还本，已用额度不恢复。",data[7],
          [cr,q,("cash_before_wan","期初现金（万元）",m,156),("rent_wan","租金（万元）",m,130),
           ("lease_draw_wan","付租提款（万元）",w,158),("operating_draw_wan","运营提款（万元）",w,160),
           draw,("cumulative_draw_wan","累计提款（万元）",w,152),rem,("cash_after_wan","期末现金（万元）",m,156)])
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
    session=ROOT/"tmp/cr261206_workbook_test"/validation.name
    session.mkdir(parents=True)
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
    readme="""实验 4　竞争对手定价敏感性

打开 paper_tables.xlsx 查看七张汇总表，或先读 summary_zh.md。P6、P8、P10、P12、P14 分别代表竞争方按每 15 分钟收取 6、8、10、12、14 元。本方报价由各档策略自行确定。

P6、P8、P12、P14 取自回传的 AEV_Sensitivity_13/results 同名目录。P10 按本次指定采用本机实验一口碑开启的动态 ADP（ADP_ON），取第 6 轮选中策略及其最终 12 季记录。外机 BASE 未纳入。本次只整理现有结果。两台机器的运行环境有差异，不能用五档耗时评价计算效率，也未做同价跨机器重复性检验。

五档信用额度均为 3,000 万元，采用相同的成都需求数据，口碑反馈阈值为 85%，要求各区域日初与日末车辆数相等。各季使用单条车队价值曲线和下一季新增需求口碑项。前向和训练回放的相对 MIP Gap 分别为 0.5% 和 1%，均无单季时限。每档使用选中策略的实际表现，保留全部训练轮次。

净利润直接加总 12 季，每季 90 天，已扣租金。租金季初先付，贷款无息，不还本，不恢复额度，提款不计入利润。需求和服务量按每季代表日统计，12 个代表日的合计不能当作三年订单总量。服务率按合计服务量除以合计需求量计算，本方均价按实际服务量加权。价格单位为元/15 分钟。

工作簿是静态记录。tables 中 01 至 05 分别为总表、季度、年度、相对 P10 的变化、训练轮次。06 仅含表头，沿用既有目录格式，本实验不涉及固定车队搜索。07 至 10 分别为资金核对、求解质量、价位分布和矩阵核对。p_o 为竞争价，wan 表示万元，yuan 表示元，stage 从 0 起算，quarter 从 1 起算。

details 各档目录保留 original 原始输出、selected_capsules 季度决策矩阵、价格与 OD 需求、逐弧车辆流。区域与时段编号从 0 起算，is_real_quote 区分有效报价和默认填充值。provenance 保存来源、文件指纹及核对记录。无需打开或加载原始策略文件即可查阅表格与图形。

figures 内含三组论文图，金额以百万元表示。安装 Matplotlib 和 NumPy 后可运行 plot_experiment.py 从 tables 重绘。
"""
    (out/"README.txt").write_text(readme,encoding="utf-8-sig")
    lines=["# 实验 4　竞争对手定价敏感性","",
        "五档信用额度均为 **3,000 万元**。P10 采用本机实验一口碑开启的多阶段动态 ADP，其他四档取自回传结果。各档均完成 13 轮训练，表中列出最终选中策略的 12 季表现。","",
        "| 竞争价（元/15 分钟） | 净利润（万元） | 较 P10 变化 | 本方均价（元/15 分钟） | 服务率 | 首季 → 末季车数 | 累计提款（万元） | 选中轮次 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r,d in zip(data[1],data[4],strict=True):
        diff="基准" if r["scenario_id"]=="P10" else f"{d['profit_change_ratio']:+.2%}"
        lines.append(f"| {r['p_o']} | {r['profit_wan']:,.2f} | {diff} | {r['avg_price']:.2f} | {r['service_rate']:.2%} | "
                     f"{r['first_fleet']:,} → {r['end_fleet']:,} | {r['draw_wan']:,.2f} | {r['selected_iteration']} |")
    _,_,c,d,e=data[1]
    last=[r for r in data[2] if r["quarter"]==12]
    lines += ["","## 主要结果","",
        f"在这五档中，竞争价越高，本方净利润、本方服务量加权均价和末季车队规模越大。以 P10 为基准，竞争价下调至 8 元时，本方净利润减少 {abs(data[4][1]['profit_change_wan']):,.2f} 万元。上调至 12 元时，净利润增加 {data[4][3]['profit_change_wan']:,.2f} 万元。","",
        f"服务率在 P10 最高。P14 的 12 个代表日合计服务 {e['representative_day_served_sum']:,.0f} 单，超过 P10 的 {c['representative_day_served_sum']:,.0f} 单，但服务率低 {abs(data[4][4]['service_rate_change_pp']):.2f} 个百分点。累计提款在 P12 最高，P14 比 P12 少提取 {d['draw_wan']-e['draw_wan']:,.2f} 万元。","",
        f"第 12 季的服务率在五档中均为各自最低值。P6 全期服务率为 {data[1][0]['service_rate']:.2%}，末季降至 {last[0]['service_rate']:.2%}。该季代表日有 {last[0]['total_unmet']:,.0f} 单未满足，占 P6 全部代表日未满足需求的 {last[0]['total_unmet']/data[1][0]['representative_day_unmet_sum']:.1%}。","",
        "## 比较口径","",
        "同一份成都需求数据，口碑开启，反馈阈值为 85%。五档的有效配置仅竞争方价格不同。P10 与实验一的 12 季记录逐季核对一致。各档在两台电脑上分别完成，未检验同一场景跨机器求解的差异。以上变化只描述已测试的五档。","",
        "净利润按 12 季实际值加总，提款不计入收入。服务率为各季代表日服务量之和除以需求量之和。各档的相对变化根据未舍入值计算。","",
        "[Excel 汇总](paper_tables.xlsx) · [净利润](figures/01_net_profit.png) · [需求、价格、服务率和口碑](figures/02_quarterly_market_response.png) · [车队与提款](figures/03_fleet_and_borrowing.png)"]
    (out/"summary_zh.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def verify_existing(folder=FINAL):
    hashes=read(folder/"provenance/release_manifest.json")["files"]
    require(all(digest(folder/n)==h for n,h in hashes.items()),"Archive fingerprint mismatch")
    refs=read(folder/"provenance/selected_policy_sources.json")
    require(refs["P10"]["source_group"]=="experiments_1/ADP_ON","Wrong baseline")
    totals=csvread(folder/"tables/01_scenario_totals.csv")
    require([r["scenario_id"] for r in totals]==list(IDS),"Wrong scenario order")
    for r in totals:
        sid=r["scenario_id"]
        require(float(r["credit_limit_yuan"])==30000000 and float(r["p_o"])==int(sid[1:]),sid)
        ref=refs[sid]
        for k,h in (("stage_records","stage_records_sha256"),("checkpoint","sha256"),("capsule_index","capsule_index_sha256")):
            require(hashes[ref[k]]==ref[h],sid+" "+k)
        raw=read(folder/ref["stage_records"])
        same(raw["selection"]["selected_total_profit"],float(r["profit_wan"])*10000,sid,.01)
        same(raw["final_selected"][-1]["cumulative_credit_draw"],float(r["draw_wan"])*10000,sid,.01)
    return dict(status="verified",path=str(folder),files=len(hashes)+1)


def finish(out,data,paths):
    from audit_price4 import audit
    result=audit(ROOT,paths)
    require(result["verified"] and result["varied_configuration_fields"]==["P_O"],"Experiment controls")
    refs=read(out/"provenance/selected_policy_sources.json")
    for row in data[1]:
        sid=row["scenario_id"]
        proof=result["scenarios"][sid]
        proof["source_path"]=refs[sid]["source_run_directory"]
        proof.get("external_environment",{}).pop("host",None)
        for k,col in (("actual_profit_yuan","actual_profit_yuan"),("credit_draw_yuan","credit_draw_yuan"),
                      ("avg_price","price_wavg"),("service_rate","service_rate"),("selected_iteration","selected_iteration")):
            same(row[k],proof[col],sid+" "+col,1e-6)
        for name,sha in proof["files_sha256"].items():
            sub="" if name.startswith("selected_capsules/") else "original"
            require(digest(out/"details"/sid/sub/name)==sha,sid+" archive integrity "+name)
    write_json(out/"provenance/verification.json",result)
    notes(out,data)
    copy_checked(TOOLS/"plot_price4.py",out/"plot_experiment.py")
    subprocess.run([sys.executable,"-B","-X","utf8",out/"plot_experiment.py"],cwd=out,check=True)
    for ext in ("png","pdf","svg"):
        figs=list((out/"figures").glob("*."+ext))
        require(len(figs)==3 and all(p.stat().st_size>1000 for p in figs),"Figure files "+ext)
    write_json(out/"provenance/release_manifest.json",dict(experiment=4,scenarios=IDS,
        baseline="P10 = experiments_1/ADP_ON",prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        files=digest_map(out)))
    verify_existing(out)
    require(not FINAL.exists(),"Destination already exists")
    out.rename(FINAL)
    report=verify_existing()
    write_json(WORK/"published.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,help="Returned AEV_Sensitivity_13/results directory")
    args=parser.parse_args()
    if FINAL.exists():
        print(verify_existing())
        return
    if not args.results: parser.error("--results is required on first publication")
    run=WORK/("release_"+uuid.uuid4().hex[:8])
    out=run/"archive"
    data,paths=prepare(out,args.results.resolve())
    workbook(out,data,run)
    print(json.dumps(finish(out,data,paths),ensure_ascii=False))


if __name__=="__main__":
    main()
