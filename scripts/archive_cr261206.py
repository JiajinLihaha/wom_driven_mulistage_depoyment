"""Offline, single-publication archive for the five local ADP credit treatments."""
from __future__ import annotations
import argparse
import csv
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
from analyze_base_ablation import digest, read, same, require

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "ParaTestResult/cr261206"
FINAL = ROOT / "Latest_Result/experiments_3"
WORK = ROOT / "validation/cr261206_archive"
TOOLS = ROOT / "scripts"
IDS = ("C400","C600","C800","C1000","C1200")
TABLES = ["01_scenario_totals","02_quarterly_metrics","03_annual_metrics","04_strategy_comparison",
          "05_adp_training_iterations","06_fixed_search_scan","07_funding_audit",
          "08_selected_solver_quality","09_price_distribution","10_matrix_availability"]
NODE_DIR = Path("C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1205-35-0_26.1205.35.0_x64__3k8sg7r9htsxt/dependencies/node")


def csvread(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def digest_map(folder):
    return {p.relative_to(folder).as_posix():digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def bundle_capsules(sid, folder, raw, run, ref):
    # Reuse the previous archive's flow/accounting checks. Load only the selected NPZ arrays.
    recs=[]
    for i in range(1,13):
        path=SRC/sid/"selected_capsules"/f"q{i:02d}.npz"
        with np.load(path,allow_pickle=False) as cap:
            recs.append(SimpleNamespace(prices=cap["prices"],od=cap["od"],
                flows=dict(zip(map(int,cap["arc_ids"]),cap["flows"],strict=True))))
    matrices(sid,dict(manifest=run,folder=SRC/sid),folder,
             dict(stage_records=recs,total_profit=raw["selection"]["selected_total_profit"]),
             raw["final_selected"],ref)


def metrics(a):
    amt=lambda k:sum(r[k] for r in a)
    last=a[-1]
    served,demand=amt("total_served"),amt("total_demand")
    return dict(actual_profit_yuan=amt("objective"),profit_wan=amt("objective")/10000,
        credit_draw_yuan=amt("credit_draw"),draw_wan=amt("credit_draw")/10000,
        remaining_wan=last["remaining_credit_after"]/10000,end_cash_wan=last["cash_after"]/10000,
        end_principal_wan=last["outstanding_principal_after"]/10000,
        rent_wan=amt("total_lease_cost")/10000,representative_day_demand_sum=demand,
        representative_day_served_sum=served,representative_day_unmet_sum=amt("total_unmet"),
        service_rate=served/demand if demand else None,
        avg_price=sum(r["avg_price"]*r["total_served"] for r in a)/served if served else None,
        first_fleet=a[0]["fleet_size"],end_fleet=last["fleet_size"],end_wom=last["wom_post"],
        end_competitor_wom=last["wom_o_post"])


def extract(sid, out, data, sources):
    src=SRC/sid
    folder=out/"details"/sid
    origin=folder/"original"
    origin.mkdir(parents=True)
    run,raw,state,done=[read(src/name) for name in ("run_manifest.json","run_stage_records.json","run_state.json","completion.json")]
    ids=dict(scenario_id=sid,credit_wan=int(sid[1:]))
    sel=raw["selection"]
    traj=raw["final_selected"]
    ref=dict(phase=sel["selected_phase"],iteration=sel["selected_iteration"],sha256=done["checkpoint_sha256"],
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
    for p in (SRC/"dispatch"/f"{sid}_exit.json",SRC/"dispatch"/f"{sid}.log"):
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
        qs.append(q)
        data[7].append(dict(**quarter,cash_before_wan=r["cash_before"]/10000,rent_wan=r["total_lease_cost"]/10000,
            lease_draw_wan=r["lease_draw"]/10000,operating_draw_wan=r["operating_draw"]/10000,
            draw_wan=q["draw_wan"],cumulative_draw_wan=q["cumulative_draw_wan"],remaining_wan=q["remaining_wan"],
            cash_after_wan=r["cash_after"]/10000,lease_budget_slack_yuan=r["budget"]-r["total_lease_cost"],
            cash_identity_error_yuan=r["cash_after"]-r["cash_before"]-r["objective"]-r["credit_draw"],
            cumulative_profit_error_yuan=r["cash_after"]-r["outstanding_principal_after"]-cumulative))
        data[8].append({k:q[k] for k in ("scenario_id","credit_wan","quarter","status","mip_gap","mip_gap_basis",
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
        max_train_drawdown_wan=max(v["drawdown_wan"] for v in tr),feedback_threshold=.85,p_o=10,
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
    from audit_cr261206 import audit
    audit_result=audit(ROOT,list(ids))
    prov=out/"provenance"
    prov.mkdir(parents=True)
    t=out/"tables"
    t.mkdir()
    data={n:[] for n in range(1,11)}
    sources={}
    for sid in ids:
        extract(sid,out,data,sources)
    for low,high in zip(data[1],data[1][1:]):
        diff=high["profit_wan"]-low["profit_wan"]
        data[4].append(dict(from_credit_wan=low["credit_wan"],to_credit_wan=high["credit_wan"],
            from_profit_wan=low["profit_wan"],to_profit_wan=high["profit_wan"],profit_change_wan=diff,
            profit_change_ratio=diff/low["profit_wan"] if low["profit_wan"] else None,
            draw_change_wan=high["draw_wan"]-low["draw_wan"],
            service_rate_change_pp=100*(high["service_rate"]-low["service_rate"])))
    require(len(data[2])==len(ids)*12 and len(data[3])==len(ids)*3 and len(data[9])==len(ids)*180,"Incomplete archive")
    for n,name in enumerate(TABLES,1):
        table(t/(name+".csv"),data[n],["no_records"] if n==6 else None)
    write_json(prov/"selected_policy_sources.json",sources)
    write_json(prov/"verification.json",audit_result)
    for p in (SRC/"batch_manifest.json",SRC/"batch_exit.json",SRC/"pkg/plan.json",SRC/"pkg/PACKAGE_SHA256.json",SRC/"pkg/engine/data/demand_manifest.json"):
        if p.exists(): copy_checked(p,prov/p.name)
    copy_checked(TOOLS/"plot_cr261206.py",out/"plot_experiment.py")
    return data


def bookdata(data):
    sheets=[]
    def sheet(name,title,subtitle,rows,cols):
        sheets.append(dict(name=name,title=title,subtitle=subtitle,headers=[x[1] for x in cols],
                           formats=[x[2] for x in cols],widths=[x[3] for x in cols],
                           rows=[[r[k] for k,_,_,_ in cols] for r in rows]))
    n="#,##0"; m="#,##0.00"; p="0.00%"; w="#,##0.000"
    cr=("credit_wan","额度（万元）",n,115)
    q=("quarter","季度",n,70)
    profit=("profit_wan","净利润（万元）",m,138)
    draw=("draw_wan","提款（万元）",m,122)
    rem=("remaining_wan","剩余额度（万元）",w,154)
    sr=("service_rate","服务率",p,90)
    price=("avg_price","均价（元/15分钟）",m,165)
    sheet("总览","信用额度与 12 季经营结果","金额以万元计。净利润已扣租金，提款不计入利润。",data[1],
          [cr,profit,draw,rem,("utilization","额度使用率",p,108),sr,price,("first_fleet","首季车数",n,95),
           ("end_fleet","末季车数",n,95),("selected_iteration","选用轮次",n,95),("training_rounds","训练轮数",n,95)])
    sheet("相邻档比较","信用额度每增加 200 万元的变化","净利润增幅以前一档净利润为分母，服务率差用百分点表示。",data[4],
          [("from_credit_wan","原额度（万元）",n,132),("to_credit_wan","新额度（万元）",n,132),
           ("profit_change_wan","净利润变化（万元）",m,172),("profit_change_ratio","净利润增幅",p,115),
           ("draw_change_wan","提款变化（万元）",m,152),("service_rate_change_pp","服务率变化（百分点）","0.000",190)])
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
    text=["# 实验 3　信用额度敏感性","",
          "金额单位为万元。各档使用本机独立训练后最终选中的 12 季策略。","",
          "| 信用额度 | 实际净利润 | 累计提款 | 剩余额度 | 服务率 | 选用轮次 |",
          "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r in totals:
        text.append(f"| {r['credit_wan']:,} | {r['profit_wan']:,.2f} | {r['draw_wan']:,.2f} | "
                    f"{r['remaining_wan']:,.3f} | {r['service_rate']:.2%} | {r['selected_iteration']} |")
    text.extend(["","## 相邻额度的比较",""])
    for r in data[4]:
        text.append(f"- 从 {r['from_credit_wan']:,} 万元提高到 {r['to_credit_wan']:,} 万元，"
                    f"12 季净利润变化为 {r['profit_change_wan']:+,.2f} 万元（{r['profit_change_ratio']:+.2%}）。")
    text.extend(["","本组比较的是各档独立训练得到的策略。相邻档的差额不能直接解释为额外资金的理论边际价值。"
                 "各档固定竞争价为 10 元/15 分钟，口碑反馈阈值为 85%。",""])
    (out/"summary_zh.md").write_text("\n".join(text),encoding="utf-8")
    (out/"README.txt").write_text("""实验 3　信用额度敏感性

先看 paper_tables.xlsx 或 summary_zh.md。正式对比只包含 400、600、800、1,000、1,200 万元。每档单独训练，采用最终选中的完整策略。3,000 万元基准仍留在实验 2，未计入五档。

五档使用相同的成都需求数据。口碑反馈开启，阈值为 85%，竞争价为 10 元/15 分钟。每个区域日初与日末的车数相同。ADP 使用单条车队曲线和下一季新增需求口碑项。前向与回放的相对 MIP Gap 分别为 0.5% 和 1%，均无单季时限。

12 季实际净利润直接加总。每季 90 天，租金在季初先付。贷款无息，不还本，不恢复额度。提款不计作收入，期末现金减未偿本金等于累计净利润。需求和服务量取各季代表日。服务率按合计服务量除以合计需求量计算，均价按实际服务量加权。跨季代表日数量合计不能当作三年总订单数。

工作簿为静态实验记录。tables 内 01 至 05 依次为总表、季度、年度、相邻额度比较和完整训练轮次。06 为兼容模板而保留的空表，本实验没有固定车队搜索。07 至 10 分别记录资金核对、求解质量、价位分布和矩阵核对。金额字段中 wan 表示万元，yuan 表示元。季度表同时保留原始记录，stage 从 0 开始，quarter 从 1 开始。

details 各档目录保留原始文件、季度决策矩阵、价格与 OD 需求以及逐弧车辆流。CSV 压缩明细中的区域与时段编号从 0 开始。识别有效报价请使用 is_real_quote，价格矩阵包含默认填充值。provenance 记录选中轮次、原始路径、文件指纹及核对结果。原批次位于 ParaTestResult/cr261206。

figures 内含论文图。使用安装了 Matplotlib 和 NumPy 的 Python 环境运行 plot_experiment.py 即可从本目录的 tables 重绘。
""",encoding="utf-8")


def verify_existing(folder=FINAL):
    hashes=read(folder/"provenance/release_manifest.json")["files"]
    require(all(digest(folder/n)==h for n,h in hashes.items()),"Published archive fingerprint mismatch")
    rows=csvread(folder/"tables/01_scenario_totals.csv")
    require([r["scenario_id"] for r in rows]==list(IDS),"Incorrect treatment list")
    require(len(csvread(folder/"tables/02_quarterly_metrics.csv"))==60,"Missing selected quarters")
    for r in rows:
        src=read(SRC/"dispatch"/(r["scenario_id"]+"_exit.json"))
        require(src["ok"],"Scenario has not finished normally")
        for k,col in (("profit_wan","actual_profit_yuan"),("draw_wan","credit_draw_yuan"),("remaining_wan","remaining_credit_yuan")):
            same(float(r[k])*10000,src[col],col,.01)
    return dict(status="verified",path=str(folder),files=len(hashes)+1)


def build(trial=False):
    WORK.mkdir(parents=True,exist_ok=True)
    if FINAL.exists() and not trial: return verify_existing()
    if trial:
        ids=tuple(s for s in IDS if (SRC/"dispatch"/(s+"_exit.json")).is_file() and read(SRC/"dispatch"/(s+"_exit.json"))["ok"])
        require(len(ids)>=2,"Need at least two complete scenarios to test the export")
    else:
        if not (SRC/"batch_exit.json").exists(): return dict(status="waiting")
        require(read(SRC/"batch_exit.json")["all_completed"],"A training run failed. Check dispatch exit records.")
        ids=IDS
    run=WORK/(("test_" if trial else "release_")+uuid.uuid4().hex[:8])
    out=run/"archive"
    data=prepare(out,ids)
    notes(out,data)
    workbook(out,data,run)
    if not trial or len(ids)==5:
        subprocess.run([sys.executable,"-B","-X","utf8",out/"plot_experiment.py"],cwd=out,check=True)
        for suffix in ("png","pdf","svg"):
            figs=list((out/"figures").glob("*."+suffix))
            require(len(figs)>=3 and all(f.stat().st_size>1000 for f in figs),"Missing or empty figure "+suffix)
    hashes=digest_map(out)
    write_json(out/"provenance/release_manifest.json",dict(batch="cr261206",scenarios=ids,
        prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(),trial=trial,files=hashes))
    if trial:
        return dict(status="trial_only",location=str(run),ids=ids)
    verify_existing(out)
    require(not FINAL.exists(),"Destination already exists")
    out.rename(FINAL)
    return verify_existing()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",action="store_true",help="Test completed records only in validation, never publish")
    parser.add_argument("--on-exit",action="store_true",help="Wait for the original dispatcher to finish, without polling model state")
    args=parser.parse_args()
    if args.on_exit and not (SRC/"batch_exit.json").exists():
        import psutil
        rec=read(SRC/"dispatch/supervisor.json")
        try:
            proc=psutil.Process(rec["pid"])
            require(abs(proc.create_time()-rec["create_time"])<.001 and
                str(SRC/"dispatch.py") in proc.cmdline() and "drive" in proc.cmdline(),"Unexpected supervisor")
            print("Waiting for the verified local queue to exit",rec["pid"],flush=True)
            proc.wait()
        except psutil.NoSuchProcess:
            require((SRC/"batch_exit.json").exists(),"Queue exited without batch receipt")
    WORK.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(SRC/"pkg"))
    from launcher_support.locks import exclusive
    with exclusive(WORK/"publish.lock"):
        report=build(args.trial)
        print(json.dumps(report,ensure_ascii=False),flush=True)
        if not args.trial and report["status"]=="verified":
            write_json(WORK/"published.json",report)


if __name__=="__main__":
    main()
