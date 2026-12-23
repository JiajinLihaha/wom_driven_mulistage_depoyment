"""Publish only a complete audited four-arm report. This module has no solver imports."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET

HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[2]
BATCH=ROOT/"ParaTestResult/dp261205"; DEST=ROOT/"Latest_Result/experiments_1"
IDS=("ADP_ON","ADP_OFF","FIX_ON","FIX_OFF")
NAMES={"ADP_ON":"动态部署，有口碑","ADP_OFF":"动态部署，无口碑","FIX_ON":"固定车队，有口碑","FIX_OFF":"固定车队，无口碑"}
FILES=("scenario_totals.csv","quarterly.csv","comparisons.csv","fixed_candidates.csv","fixed_search_scope.json","summary_zh.md")
def need(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
def csvrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def csvwrite(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def close(x,y):return math.isclose(float(x),float(y),rel_tol=0,abs_tol=.001)
def rel(p):
    try:return Path(os.path.relpath(p,ROOT)).as_posix()
    except ValueError:return Path(p).as_posix()  # Explicitly supplied cross-volume fixture.

def inputs(batch):
    src=batch/"analysis_result";v=read(src/"verification.json")
    need(v["status"]=="complete_four_cell_report" and v["counts"]["scenarios"]==4
         and v["counts"]["quarters"]==48 and set(v["sources"])==set(IDS),"四组和48季尚未核实")
    need(sha(batch/"batch_manifest.json")==v["batch_manifest_sha256"],"批次来源指纹不匹配")
    digests=v["output_sha256"]
    need(set(digests)==set(FILES) and all(sha(src/n)==digests[n] for n in FILES),"分析文件缺失或自核验后已改变")
    t=csvrows(src/FILES[0]);q=csvrows(src/FILES[1]);cmp=csvrows(src/FILES[2]);cand=csvrows(src/FILES[3]);scope=read(src/FILES[4])
    need(len(t)==4 and {r["scenario_id"] for r in t}==set(IDS) and len(q)==48,"场景数或季度数不符")
    totals={r["scenario_id"]:r for r in t}
    for sid in IDS:
        rec=[r for r in q if r["scenario_id"]==sid]; row=totals[sid]
        need(sorted(int(r["quarter"]) for r in rec)==list(range(1,13)) and
             close(sum(float(r["actual_profit_yuan"]) for r in rec),row["actual_total_profit_yuan"]),"季度与总利润不符")
        need(float(row["credit_limit_yuan"])==(3e7 if sid.startswith("ADP") else 8e7) and
             row["wom_feedback_enabled"].lower()==str(sid.endswith("ON")).lower(),"方法、额度或口碑设定不符")
        need(row["raw_stage_source"]==v["sources"][sid]["stage_records"],"选中轨迹来源不符")
        if sid.startswith("FIX"):
            sample=[r for r in cand if r["scenario_id"]==sid];s=scope[sid]
            picked=[r for r in sample if r["selected"].lower()=="true"]
            need(len(sample)==s["evaluated_count"]==v["counts"]["unique_fixed_candidates_by_arm"][sid]
                and len(picked)==1 and int(picked[0]["fixed_fleet"])==s["best_fleet"]
                and close(picked[0]["actual_total_profit_yuan"],row["actual_total_profit_yuan"]) and
                s["global_optimum_claimed"] is False,"固定车队范围或选中候选不符")
    expect={("ADP_OFF","ADP_ON","within_method_feedback"),("FIX_OFF","FIX_ON","within_method_feedback"),
            ("FIX_ON","ADP_ON","cross_method_descriptive"),("FIX_OFF","ADP_OFF","cross_method_descriptive")}
    need(len(cmp)==4 and {(r["from_scenario"],r["to_scenario"],r["comparison"]) for r in cmp}==expect,"方法内外对照不符")
    for r in cmp:
        x,y=totals[r["from_scenario"]],totals[r["to_scenario"]]
        need(close(float(y["actual_total_profit_yuan"])-float(x["actual_total_profit_yuan"]),r["profit_difference_yuan"]),"利润差额不符")
    return src,v,t,q,cmp,cand,scope

def sheet(name,title,note,rows,columns):
    def val(k,typ,r):
        x=r.get(k)
        if x in ("",None):return None
        if typ=="n":return NAMES[x]
        if typ in ("m","f","p","i","w"):return float(x)/(10000 if typ=="w" else 1)
        return str(x)
    return dict(name=name,title=title,note=note,headers=[s[1] for s in columns],types=[s[2] for s in columns],
                rows=[[val(k,typ,r) for k,_,typ in columns] for r in rows])

def book_tables(t,q,cmp,cand,scope):
    c=lambda x:[tuple(s.split("|")) for s in x.split(";")]
    t0=sheet("四组结果","部署和口碑反馈的四组实验","金额为万元。12 季实际净利润直接相加。",t,
        c("scenario_id|策略|n;credit_limit_yuan|信用额度（万元）|w;actual_total_profit_wan|12 季净利润（万元）|m;service_rate|需求服务率|p;first_fleet|首季车队（辆）|i;last_fleet|末季车队（辆）|i;served_weighted_price_yuan_per_15min|成交均价（元/15分钟）|f"))
    comparisons=c("from_scenario|起点策略|n;to_scenario|对照策略|n;from_credit_yuan|起点额度（万元）|w;to_credit_yuan|对照额度（万元）|w;profit_difference_wan|利润变化（万元）|m;profit_change_fraction|相对变化|p;service_rate_difference_pp|服务率变化（百分点）|f")
    selected=[sheet("方法内口碑","同一方法开启口碑反馈的变化","每行都在相同额度下比较。差额为对照策略减去起点策略。",
            [r for r in cmp if r["comparison"]=="within_method_feedback"],comparisons),
        sheet("跨方法对照","从固定车队到动态部署的综合差异","额度和定价前瞻同时不同，不能将差额归因于单一因素。",
            [r for r in cmp if r["comparison"]=="cross_method_descriptive"],comparisons)]
    return [t0,*selected,
        sheet("季度明细","四组策略的 48 季运营结果","需求和服务量均为代表日计数。金额为万元。",q,
          c("scenario_id|策略|n;quarter|季度|i;fleet|车队（辆）|i;actual_profit_yuan|季度净利润（万元）|w;cumulative_actual_profit_yuan|累计净利润（万元）|w;representative_day_demand|代表日本方需求|i;representative_day_served|代表日服务量|i;service_rate|服务率|p;served_weighted_price_yuan_per_15min|成交均价（元/15分钟）|f;lease_cost_yuan|租金（万元）|w;draw_yuan|新提款（万元）|w;closing_cash_yuan|期末现金（万元）|w;remaining_credit_yuan|剩余额度（万元）|w;own_wom_after|本方期末口碑|f;rival_wom_after|对手期末口碑|f")),
        sheet("固定搜索范围","两种固定车队搜索的覆盖情况","最佳车队仅指已测且取得完整轨迹的规模。",[
           {**v,"scenario_id":k} for k,v in scope.items()],c("scenario_id|策略|n;domain_lower|最小规模（辆）|i;domain_upper|最大规模（辆）|i;evaluated_count|已测规模|i;feasible_count|完整可行|i;budget_precheck_count|预算预检未过|i;unresolved_count|未解决|i;untested_count|未测|i;best_fleet|已测最佳（辆）|i")),
        sheet("固定候选","固定车队所有已测候选","利润留空表示没有完整可行的 12 季轨迹。",cand,
              c("scenario_id|策略|n;fixed_fleet|固定规模（辆）|i;phase|搜索阶段|s;status_tag|求解状态|s;complete_quarters|完成季度数|i;actual_total_profit_yuan|12 季净利润（万元）|w;selected|是否选中|s"))]

def workbook(tabs,output,qa):
    # CODEX_PRIMARY_DEPS optionally points to the 'dependencies' returned by
    # the desktop workspace-dependencies tool. Cached first-party runtime is the fallback.
    root=Path(os.environ.get("CODEX_PRIMARY_DEPS",str(Path.home()/".cache/codex-runtimes/codex-primary-runtime/dependencies")))
    node=root/"node/bin"/("node.exe" if os.name=="nt" else "node"); packages=root/"node/node_modules"
    py=root/"python"/("python.exe" if os.name=="nt" else "bin/python3")
    skill=Path(os.environ.get("AEV_SPREADSHEETS_SKILL",str(Path.home()/".codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1203.11240/skills/spreadsheets")))
    need(node.is_file() and (packages/"@oai/artifact-tool").is_dir() and py.is_file(),
         "未找到工作区电子表格运行库，请将 CODEX_PRIMARY_DEPS 指向其 dependencies 目录")
    helper=skill/"container_tools";need((helper/"set_default_font.py").is_file(),"未找到工作簿检查工具，可设置 AEV_SPREADSHEETS_SKILL")
    with tempfile.TemporaryDirectory(prefix="exp1_wb_") as tmp:
        p=Path(tmp); data=p/"sheets.json";dump(data,tabs); shutil.copyfile(HERE/"publish_tables.mjs",p/"build.mjs")
        xlsx=p/"paper_tables.xlsx"
        junction=p/"node_modules"
        if os.name=="nt":
            subprocess.run(["cmd","/d","/c","mklink","/J",str(junction),str(packages)],check=True,stdout=subprocess.DEVNULL)
        else:junction.symlink_to(packages,target_is_directory=True)
        try:
            subprocess.run([str(node),str(p/"build.mjs"),str(data),str(xlsx),str(qa)],check=True,cwd=p)
        finally:
            if os.name=="nt":junction.rmdir()
            else:junction.unlink()
        from string import ascii_uppercase
        role=sum((["--print-output" if i<3 else "--print-support",r["name"]] for i,r in enumerate(tabs)),[])
        checks=sum((["--title",r["name"]+"!B2:"+ascii_uppercase[len(r["headers"])]+"2","--gutter",r["name"]+"!A"]
                    for r in tabs),[])
        for script,args in (("set_default_font.py",["--middle",*role]),("check_style.py",["--middle",*role,*checks]),("check_formulas.py",[])):
            bootstrap=[]
            if os.name=="nt" and script=="set_default_font.py":
                # The formatter preserves POSIX fd permissions. Windows exposes only the
                # read-only bit; both newly generated files must already have that same bit.
                bootstrap=["-c","import os,sys,stat,runpy\ndef winmode(fd,mode):\n"
                   " if bool(os.fstat(fd).st_mode & stat.S_IWRITE)!=bool(mode & stat.S_IWRITE): raise OSError('Read-only bit mismatch')\n"
                   "if not hasattr(os,'fchmod'): os.fchmod=winmode\nsys.argv=sys.argv[1:]; "
                   "sys.path.insert(0,os.path.dirname(sys.argv[0]));runpy.run_path(sys.argv[0],run_name='__main__')"]
            subprocess.run([str(py),*bootstrap,str(helper/script),str(xlsx),*args],check=True)
        shutil.copyfile(xlsx,output)
    # Independently check actual typed amounts in the saved plain Excel archive.
    ns={"x":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(output) as f:
        for i,tab in enumerate(tabs,1):
            doc=ET.fromstring(f.read(f"xl/worksheets/sheet{i}.xml"));cells={c.get("r"):c for c in doc.findall(".//x:c",ns)}
            for n,row in enumerate(tab["rows"],8):
                for j,value in enumerate(row,1):
                    if isinstance(value,(int,float)):
                        cell=cells.get(chr(65+j)+str(n));need(cell is not None and cell.get("t","n")=="n"
                           and math.isclose(float(cell.findtext("x:v",namespaces=ns)),value,rel_tol=1e-12,abs_tol=1e-9),
                           f"工作簿数值与源表不符 {tab['name']} {n}")

def publish(batch,dest,check=False):
    src,v,t,q,cmp,cand,scope=inputs(batch)
    if check:return src
    need(not dest.exists(),"结果目录已存在，拒绝覆盖")
    need(batch==BATCH or dest!=DEST,"自定义批次不能发布到正式结果目录")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".exp1_") as tmp:
        temp=Path(tmp);out=temp/"ready";tables=out/"tables";prov=out/"provenance";tables.mkdir(parents=True);prov.mkdir()
        for a,b in (("scenario_totals.csv","01_scenario_totals.csv"),("quarterly.csv","02_quarterly_metrics.csv"),
                    ("fixed_candidates.csv","05_fixed_candidates.csv"),("fixed_search_scope.json","06_fixed_search_scope.json")):
            shutil.copyfile(src/a,tables/b)
        csvwrite(tables/"03_within_method_feedback.csv",[r for r in cmp if r["comparison"]=="within_method_feedback"])
        csvwrite(tables/"04_cross_method_descriptive.csv",[r for r in cmp if r["comparison"]=="cross_method_descriptive"])
        shutil.copyfile(src/"comparisons.csv",prov/"comparisons.csv");shutil.copyfile(src/"verification.json",prov/"verification.json")
        shutil.copyfile(src/"summary_zh.md",out/"summary_zh.md")
        # Preserve movable paths for the selected policy, using the original workspace tree.
        locations=[]
        for r in t:
            sid=r["scenario_id"];ref=v["sources"][sid];raw,section=ref["stage_records"].split("#")
            original=(batch/raw).resolve()
            if sid=="ADP_ON" and not original.is_file():
                original=(ROOT/read(batch/"batch_manifest.json")["base_batch"]/"g5/run_stage_records.json").resolve()
            modeldir=original.parent
            need(original.is_file() and sha(original)==ref.get("run_stage_records_sha256",ref.get("selected_summary_sha256")),
                 "选中季度轨迹不可定位或指纹不匹配")
            locations.append(dict(scenario_id=sid,strategy=NAMES[sid],case_directory=rel(modeldir),stage_records=rel(original),
                selected_section=section,selected_iteration=ref.get("selected_iteration"),stage_source_fingerprints=ref,
                selected_policy=rel(modeldir/("adp_best_policy.pkl" if sid.startswith("ADP") else "fixed_fleet_summary.json")),
                matrix_source=rel(modeldir/"selected_capsules/index.json" if sid.startswith("ADP") else modeldir/"q01.npz"),
                matrix_note="固定车队的12份季度矩阵与选中候选位于同一目录" if sid.startswith("FIX") else "index.json 列有12季文件路径及指纹"))
        dump(prov/"selected_policy_sources.json",dict(paths_relative_to="项目根目录",scenarios=locations))
        from publish_plot import draw
        shutil.copyfile(HERE/"publish_plot.py",out/"plot_experiment.py");draw(out)
        qa=temp/"previews";qa.mkdir();workbook(book_tables(t,q,cmp,cand,scope),out/"paper_tables.xlsx",qa)
        (out/"README.txt").write_text(
            "实验 1　部署方式与口碑反馈\n\n先读 summary_zh.md 或打开 paper_tables.xlsx。各组均统计 12 季实际净利润。"
            "动态车队的信用额度为 3,000 万元，固定车队的信用额度为 8,000 万元。\n\n"
            "tables/03 是方法内、相同额度的口碑开关比较。tables/04 是跨方法比较，同时改变了额度、部署方法与定价前瞻。"
            "固定车队的冠军仅在取得完整轨迹的已测候选中比较，未解决与未测规模均见 tables/06。\n\n"
            "figures 提供 PNG、SVG 和 PDF。在含 Matplotlib 的 Python 环境运行 python plot_experiment.py 可从本目录 tables 重绘。"
            " Excel 工作簿是已核实结果的静态摘录，CSV 保留完整字段及精度。provenance/selected_policy_sources.json"
            " 提供相对于项目根目录的选中策略、季度轨迹与矩阵位置。全部候选的大矩阵保存在原批次。\n",
            encoding="utf-8")
        dump(prov/"release_manifest.json",dict(source_batch=rel(batch),
             source_analysis_sha256={**v["output_sha256"],"verification.json":sha(src/"verification.json")},
             published_files_sha256={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob("*")) if p.is_file()}))
        out.rename(dest)
    return dest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--batch",type=Path,default=BATCH)
    p.add_argument("--output",type=Path,default=DEST);p.add_argument("--check",action="store_true")
    args=p.parse_args()
    try:print(publish(args.batch.resolve(),args.output.resolve(),args.check))
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as ex:p.exit(2,f"未发布。{ex}\n")
