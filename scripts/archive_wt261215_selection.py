"""Offline selection for experiment 5. Keep each result tied to its actual training run."""
from pathlib import Path
import argparse
import datetime as dt
import gzip
import subprocess
import sys

import archive_wt261207 as old
import archive_wt261214 as new
import audit_wt261207_mainbase as old_audit
import audit_wt261214 as new_audit
from archive_wt261214 import (ROOT, FINAL, IDS, TABLES, RELEASE, copy_checked, table, write_json,
                              read, same, require, digest, digest_map, csvread)

WORK = ROOT / "validation/wt261215_selection"
OUT = WORK / "archive"
BACKUP = WORK / "previous_wt261207"
TAG = "wt261215_selection"
UPDATED = ("T75", "T80")
KEPT = ("T85", "T90", "T95")
AMOUNTS = dict(zip(IDS, (2000, 2000, 3000, 1200, 1200), strict=True))
CHOICES = dict(zip(IDS, (9, 4, 6, 11, 12), strict=True))
NOTE = ("75% 和 80% 组采用 2,000 万元额度的重跑结果。85% 沿用 3,000 万元主基准。"
        "90% 和 95% 组沿用 1,200 万元的原结果。跨额度差异不能单独归因于口碑反馈阈值。")


def selection():
    a = new_audit.audit(ROOT, list(UPDATED) + ["T85"])
    b = old_audit.audit(ROOT, list(KEPT))
    require(a["data_sha256"] == b["data_sha256"], "Demand mismatch")
    require(a["scenarios"]["T85"]["files_sha256"] == b["scenarios"]["T85"]["files_sha256"],
            "Baseline changed")
    end = read(new.SRC / "batch_exit.json")
    require(end == read(WORK / "cancel_receipt.json")["supervisor_exit"] and
            [(r["scenario"], r["ok"]) for r in end["scenarios"]] ==
            [("T75", True), ("T80", True), ("T90", False), ("T95", False)], "Unexpected exit records")
    checked = {}
    for sid in IDS:
        item = dict((a if sid in UPDATED else b)["scenarios"][sid])
        require(item["credit_yuan"] == AMOUNTS[sid]*10000 and item["selected_iteration"] == CHOICES[sid]
                and item["selected_phase"] == "train", "Selection mismatch " + sid)
        item["reused"] = sid in KEPT
        checked[sid] = item
    return dict(status="verified", selection_id=TAG, scenario_count=5, quarter_count=60,
                data_sha256=a["data_sha256"], same_credit_limit=False, solver_called=False,
                scenarios=checked, excluded_incomplete_runs=["wt261214/T90", "wt261214/T95"])


def guard_prior(path):
    require(path.resolve() in (ROOT/"Latest_Result/experiments_5", ROOT/"validation/wt261215_selection/previous_wt261207"),
            "Unexpected archive location")
    original = read(new.SRC/"batch_manifest.json")["prior_archive_manifest_sha256"]
    require(digest(path/RELEASE) == original and read(path/RELEASE)["batch"] == "wt261207",
            "Unexpected source archive")
    expected = {**read(path/RELEASE)["files"], RELEASE.as_posix(): original}
    actual = digest_map(path)
    changed = sorted(k for k in expected if expected[k] != actual.get(k))
    extra = sorted(set(actual) - set(expected))
    require(not changed and not extra, f"Review changed files {changed} and extra files {extra}")


def prepare():
    guard_prior(FINAL)
    audit = selection()
    prov = OUT/"provenance"
    prov.mkdir(parents=True, exist_ok=False)
    (OUT/"tables").mkdir()
    data = {n: [] for n in range(1, 11)}
    sources = {}
    for sid in IDS:
        module = new if sid in UPDATED else old
        module.extract(sid, OUT, data, sources)
        sources[sid]["reused"] = sid in KEPT
        expected = audit["scenarios"][sid]
        actual = data[1][-1]
        require(actual["source_run_directory"] == expected["source_path"] and
                actual["credit_limit_yuan"] == expected["credit_yuan"] and
                sources[sid]["sha256"] == expected["files_sha256"]["adp_best_policy.pkl"], sid)
        same(actual["actual_total_profit_yuan"], expected["actual_profit_yuan"], sid+" profit", .01)
        same(actual["total_credit_draw_yuan"], expected["credit_draw_yuan"], sid+" draw", .01)
        if sid in KEPT:
            # Preserve the retained archives byte-for-byte, including gzip header timestamps.
            org = FINAL/"details"/sid
            dest = OUT/"details"/sid
            original, regenerated = digest_map(org), digest_map(dest)
            require(original.keys() == regenerated.keys(), sid+" retained file set changed")
            for name in original:
                if original[name] != regenerated[name]:
                    require(name.endswith(".gz") and
                            gzip.decompress((org/name).read_bytes()) == gzip.decompress((dest/name).read_bytes()),
                            "Review regenerated file " + sid + "/" + name)
                    copy_checked(org/name, dest/name)
            require(digest_map(dest) == original, "Retained treatment changed " + sid)
    ref = next(x for x in data[1] if x["scenario_id"] == "T85")
    for r in data[1]:
        diff = r["profit_wan"]-ref["profit_wan"]
        data[4].append(dict(scenario_id=r["scenario_id"], threshold_pct=r["threshold_pct"],
                            base_threshold_pct=85, profit_wan=r["profit_wan"], profit_change_wan=diff,
                            profit_change_ratio=diff/ref["profit_wan"], draw_change_wan=r["draw_wan"]-ref["draw_wan"],
                            avg_price_change=r["avg_price"]-ref["avg_price"], end_wom_change=r["end_wom"]-ref["end_wom"],
                            service_rate_change_pp=100*(r["service_rate"]-ref["service_rate"])))
    require([len(v) for v in data.values()] == [5,60,15,5,65,0,60,60,900,5], "Incomplete experiment")
    for n, name in enumerate(TABLES, 1):
        omit = set() if n in (2,7) else {"credit_wan","credit_limit_yuan","remaining_wan","final_remaining_credit_yuan","utilization"}
        rows = [{k:v for k,v in r.items() if k not in omit} for r in data[n]]
        table(OUT/"tables"/(name+".csv"), rows, ["no_records"] if n==6 else None)
    write_json(prov/"verification.json", audit)
    write_json(prov/"selected_policy_sources.json", sources)
    write_json(WORK/"table_data.json", data)
    print("Verified 60 selected quarters and 65 training rounds.")


def document():
    prov = OUT/"provenance"
    refs = read(prov/"verification.json")["scenarios"]
    require(refs == selection()["scenarios"], "Staged data changed")
    first = new.source("T85").parent
    copy_checked(first/"batch_manifest.json", prov/"G5_batch_manifest.json")
    copy_checked(first/"analysis_base_ablation/BASE/reference.json", prov/"G5_reference.json")
    copy_checked(new.SRC/"pkg/engine/data/demand_manifest.json", prov/"demand_manifest.json")
    for src in (old.SRC, new.SRC):
        dest = prov/"original_launch"/src.name
        dest.mkdir(parents=True, exist_ok=True)
        for name in ("batch_manifest.json","batch_exit.json","pkg/plan.json","pkg/PACKAGE_SHA256.json"):
            copy_checked(src/name,dest/Path(name).name)
    copy_checked(WORK/"cancel_receipt.json",prov/"original_launch/wt261214/cancel_receipt.json")
    write_json(prov/"plan.json",dict(selection_id=TAG,baseline="T85",same_credit_limit=False,
        comparison=NOTE,source_runs=[dict(scenario_id=k,source=v["source_path"],credit_limit_yuan=v["credit_yuan"],
        threshold_pct=v["threshold_pct"],selected_iteration=v["selected_iteration"],reused=v["reused"])
        for k,v in refs.items()]))
    data = read(WORK/"table_data.json")
    lines = ["# 实验 5　口碑反馈阈值敏感性", "",
        "各档取最终选中的 12 季策略。金额单位为万元，竞争价为 10 元/15 分钟。", "",
        "| 反馈阈值 | λ₁ | λ₂ | 12 季净利润 | 较 85% 档 | 累计提款 | 服务率 | 末季口碑 | 选用轮次 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for r,d in zip(data["1"],data["4"],strict=True):
        lines.append(f"| {r['threshold_pct']}% | {r['lambda_1']} | {r['lambda_2']} | {r['profit_wan']:,.2f} | "
                     f"{d['profit_change_wan']:+,.2f} | {r['draw_wan']:,.2f} | {r['service_rate']:.2%} | "
                     f"{r['end_wom']:.3f} | {r['selected_iteration']} |")
    lines += ["","## 比较口径","",
        "75% 和 80% 采用重新训练的结果，85% 沿用主实验第 6 轮策略，90% 和 95% 保留原结果。"
        "仅 75% 与 80%、90% 与 95% 分别在相同信用额度下训练。其余差额用于描述场景差异，不能单独归因于阈值。",
        "", "本方有需求时，服务率达到阈值意味着当季运营反馈为零。口碑还会按季衰减 10%。",
        "", "详见[参数与来源](README.txt)和[资金约束核验](provenance/credit_review_zh.md)。",""]
    (OUT/"summary_zh.md").write_text("\n".join(lines),encoding="utf-8")
    (OUT/"README.txt").write_text(f"""实验 5　口碑反馈阈值敏感性

五档结果见 paper_tables.xlsx 和 summary_zh.md。{NOTE}
相同额度下可分别比较 75% 与 80%、90% 与 95%。85% 采用主实验 G5 第 6 轮策略。工作簿和汇总表列出实际提款，额度见本说明、季度记录和资金核对表。

2026 年 12 月 15 日按研究方案调整来源。75% 和 80% 取 ParaTestResult/wt261214，85% 取 ParaTestResult/vfs261204_w85_q1_gap_stop0p5/g5，90% 和 95% 取 ParaTestResult/wt261207。wt261214 中的 90% 和 95% 已按要求结束，未采用其中的初始化、校准或训练数据。旧 90% 和 95% 最终轨迹均有资金余量，但校准可行范围受额度影响。资金核验见 provenance/credit_review_zh.md。

各档均使用同一份成都需求数据，开启口碑反馈。奖励和惩罚系数之和为 20，竞争价为 10 元/15 分钟，每个区域的日末车辆数等于日初。ADP 使用单条车队价值曲线和下一季新增需求口碑项。前向求解和训练回放的相对 MIP Gap 分别为 0.5% 和 1%，均无单季时限。

净利润为 12 季实际净利润之和。每季 90 天，季初先付租金，现金不足时提款。贷款无息，不还本，已用额度不恢复。提款不计作收入。服务率按各季代表日的服务总量除以需求总量计算，均价按服务量加权。代表日数据相加不代表三年的实际人次。

工作簿为静态记录。tables 中 01 至 05 依次为总表、季度、年度、相对主基准的差额和训练轮次。06 是沿用模板的固定车队空表。07 至 10 分别记录资金、求解质量、价位分布和矩阵核对结果。wan 为万元，yuan 为元。quarter 从 1 开始，stage 从 0 开始。

details 存放各档原始记录、决策矩阵、价格、OD 需求与车辆流。区域与时段编号从 0 开始，is_real_quote 标识有效报价。figures 保存三幅图的 PNG、PDF 和 SVG 版本。使用装有 Matplotlib 的 Python 运行 plot_experiment.py 可从表格重绘。

provenance/plan.json 列出本次采用的五个来源。verification.json 和 release_manifest.json 分别用于核对轨迹与归档文件。original_launch 保留两批当时的计划和真实退出记录。原计划中的候选基准和未完成的重跑不作为本次选用依据。
""",encoding="utf-8")
    # The exported plotting utility is standalone. Retain the prior layout and change its design checks.
    source = (ROOT/"scripts/plot_wt261214.py").read_text(encoding="utf-8")
    old_limits = 'LIMITS_WAN = {f"T{pct}": 3000 if pct == BASE else 2000 for pct in LEVELS}'
    old_note = "T85 uses the main baseline at CNY 30 million. The other four scenarios use CNY 20 million. Comparisons with T85 do not isolate the threshold effect."
    require(source.count(old_limits)==source.count(old_note)==1, "Unexpected graph template")
    source = source.replace(old_limits, f"LIMITS_WAN = {AMOUNTS!r}").replace(old_note,
        "T75 and T80 use CNY 20 million, T85 uses CNY 30 million, and T90 and T95 use CNY 12 million. "
        "Comparisons across credit limits do not isolate the threshold effect.")
    (OUT/"plot_experiment.py").write_text(source,encoding="utf-8")
    subprocess.run([sys.executable,"-B","-X","utf8",str(OUT/"plot_experiment.py")],cwd=OUT,check=True)


def verify(folder):
    report = read(folder/RELEASE)
    require(report["batch"] == TAG and not report["trial"] and not report["same_credit_limit"]
            and report["scenarios"] == list(IDS), "Unexpected release")
    require(digest_map(folder) == {**report["files"], RELEASE.as_posix():digest(folder/RELEASE)},
            "Release files differ from manifest")
    audit = selection()
    require(read(folder/"provenance/verification.json") == audit, "Verification record mismatch")
    sel = audit["scenarios"]
    previous = BACKUP if BACKUP.exists() else FINAL
    for sid in KEPT:
        require(digest_map(folder/"details"/sid) == digest_map(previous/"details"/sid), "Unexpected changes " + sid)
    files = [folder/"tables"/(name+".csv") for name in TABLES]
    tables = {i:csvread(p) for i,p in enumerate(files,1)}
    require([len(t) for t in tables.values()] == [5,60,15,5,65,0,60,60,900,5], "Row counts")
    require([r["scenario_id"] for r in tables[1]] == list(IDS), "Missing or duplicate case")
    require(not {"credit_wan","credit_limit_yuan","remaining_wan","final_remaining_credit_yuan","utilization"}
            .intersection(tables[1][0]), "Unexpected summary columns")
    baseline = sel["T85"]["actual_profit_yuan"]
    for row,delta,plan in zip(tables[1],tables[4],read(folder/"provenance/plan.json")["source_runs"],strict=True):
        sid = row["scenario_id"]
        v = sel[sid]
        require(sid == delta["scenario_id"] == plan["scenario_id"] and
                row["source_run_directory"] == v["source_path"] == plan["source"] and
                int(row["selected_iteration"]) == plan["selected_iteration"] == CHOICES[sid] and
                plan["credit_limit_yuan"] == v["credit_yuan"], "Scenario provenance " + sid)
        base = folder/"details"/sid/"original"
        for file in ("adp_best_policy.pkl", "run_stage_records.json", "run_manifest.json"):
            require(digest(base/file) == v["files_sha256"][file],sid+" selected record " + file)
        raw = read(base/"run_stage_records.json")["final_selected"]
        vals = [r for r in tables[2] if r["scenario_id"] == sid]
        for q,r,original in zip(range(1,13), vals, raw, strict=True):
            require(int(r["quarter"]) == q and int(r["credit_wan"]) == AMOUNTS[sid] and
                    int(r["source_iteration"]) == CHOICES[sid], sid+" quarter")
            for k in ("objective","fleet_size","total_demand","total_served","wom_post","credit_draw","avg_price"):
                same(float(r[k]),original[k],sid+f" Q{q} "+k,1e-6)
        same(float(row["profit_wan"])*1e4, v["actual_profit_yuan"],sid+" total profit",.01)
        same(float(row["draw_wan"])*1e4, v["credit_draw_yuan"],sid+" total draw",.01)
        same(float(delta["profit_change_wan"])*1e4,v["actual_profit_yuan"]-baseline,sid+" change",.01)
        same(float(row["service_rate"]),sum(r["total_served"] for r in raw)/sum(r["total_demand"] for r in raw),
             sid+" service",1e-9)
        same(float(row["end_wom"]),raw[-1]["wom_post"],sid+" terminal WOM",1e-9)
    plots = read(folder/"figures/plot_manifest.json")
    require(plots["credit_limit_yuan"] == {k:v*10000 for k,v in AMOUNTS.items()} and
            len(plots["figure_sha256"]) == 9, "Graph sources")
    for sub, keys in (("figures","figure_sha256"),("tables","source_sha256")):
        require(all(digest(folder/sub/k) == sha for k,sha in plots[keys].items()), "Figure checksum")
    sheets = read(folder/"provenance/workbook_check.json")["sheets"]
    require(len(sheets) == 8 and sum(s["verifiedCells"] for s in sheets)==3025, "Excel checks")
    return dict(status="verified", batch=TAG, files=len(report["files"])+1,
                quarters=60, retained_unchanged=KEPT, workbook_sha256=digest(folder/"paper_tables.xlsx"))


def seal():
    require(not (OUT/RELEASE).exists(),"Already sealed")
    for rel in ("paper_tables.xlsx","provenance/workbook_check.json"):
        copy_checked(WORK/"sheet_output"/rel,OUT/rel)
    copy_checked(WORK/"credit_review_zh.md",OUT/"provenance/credit_review_zh.md")
    write_json(OUT/RELEASE,dict(batch=TAG, baseline="vfs261204_w85_q1_gap_stop0p5/g5",
        source_batches={k:v["source_batch"] for k,v in selection()["scenarios"].items()},
        same_credit_limit=False,scenarios=IDS,prepared_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        trial=False,files=digest_map(OUT)))
    print(verify(OUT))


def publish():
    # All three locations must be physical directories on the project volume.
    for target,rel in [(FINAL,"Latest_Result/experiments_5"),
                       (OUT,"validation/wt261215_selection/archive"),
                       (BACKUP,"validation/wt261215_selection/previous_wt261207")]:
        require(target.resolve()==ROOT/rel and target.resolve().is_relative_to(ROOT),"Unsafe location")
    require(not BACKUP.exists() and FINAL.is_dir() and OUT.is_dir(),"Already switched or unexpected destination")
    proof = verify(OUT)
    guard_prior(FINAL)
    FINAL.rename(BACKUP)
    try:
        guard_prior(BACKUP)
        OUT.rename(FINAL)
        require(verify(FINAL)==proof,"Post-publication checks failed")
    except BaseException:
        if FINAL.is_dir() and not OUT.exists():
            FINAL.rename(OUT)
        if not FINAL.exists():
            BACKUP.rename(FINAL)
        raise
    write_json(WORK/"published.json",dict(**proof,backup=str(BACKUP),path=str(FINAL),
               published_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
    print(proof)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",nargs="?",choices=["prepare","document","seal","publish","verify"],default="verify")
    action=cli.parse_args().action
    if action=="verify":
        print(verify(FINAL))
    else:
        {"prepare":prepare,"document":document,"seal":seal,"publish":publish}[action]()
