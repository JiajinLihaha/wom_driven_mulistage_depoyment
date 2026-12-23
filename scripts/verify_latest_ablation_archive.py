"""Record the sources of the three-strategy archive and check the published files, without solving."""
import argparse
import csv
import gzip
import hashlib
import json
import math
import shutil
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "ParaTestResult/vfs261204_w85_q1_gap_stop0p5"
OUT = ROOT / "Latest_Result/experiments_2"
PROV = OUT / "provenance"
POLICIES = ("GREEDY", "ADP_CURVE", "BASE")
CSV_ROWS = [3, 36, 9, 3, 26, 0, 36, 36, 540, 3]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(test, message):
    if not test:
        raise ValueError(message)


def source_catalog():
    PROV.mkdir(exist_ok=True, parents=True)
    audit = read_json(BATCH / "analysis_base_ablation/verification.json")
    batch = read_json(BATCH / "batch_manifest.json")
    done = read_json(BATCH / "batch_exit.json")
    check(audit["status"] == "complete_verified" and done["all_completed"] and
          done["group_returncodes"] == {"5": 0, "2": 0}, "Incomplete source batch")
    files = set()

    def bind(rel, expected):
        src = BATCH / rel
        check(digest(src) == expected, f"Source fingerprint changed: {src}")
        files.add(src)

    bind("batch_manifest.json", audit["batch_manifest_sha256"])
    for rel, expected in batch["frozen_sha256"].items():
        bind(rel, expected)
    for rel, expected in batch["run_manifest_sha256"].items():
        bind(rel + "/run_manifest.json", expected)
    mirrored = {"batch_manifest.json": "batch_manifest.json", "batch_exit.json": "batch_exit.json",
                "analysis_base_ablation/verification.json": "source_result_verification.json",
                "analysis_base_ablation/BASE/reference.json": "local_base_reference.json",
                "analysis/greedy_audit.json": "greedy_audit.json",
                "analysis/g5_complete_audit.json": "g5_complete_audit.json",
                "c/data/demand_manifest.json": "demand_manifest.json"}
    for rel, new in mirrored.items():
        src = BATCH / rel
        shutil.copyfile(src, PROV / new)
        check(digest(src) == digest(PROV / new), rel)
        files.add(src)
    selected = []
    for key in POLICIES:
        item = audit["sources_relative_to_batch"][key]
        group = item["group"]
        for k, h in [("checkpoint", "sha256"), ("capsule_index","capsule_index_sha256")]:
            bind(item[k], item[h])
        bind(group + "/run_stage_records.json", item["run_stage_records_sha256"])
        bind(group + "/run_manifest.json", item["run_manifest_sha256"])
        index = read_json(BATCH / item["capsule_index"])
        for q in index["stages"]:
            bind(group + "/" + q["capsule_file"], q["sha256"])
        files.update(BATCH / group / f for f in ("run_state.json", "solve_calls.jsonl",
            "worker_exit.json", "adp_financing_config.json", "adp_policy_selection.json"))
        selected.append({"scenario_id": key, "source_run": (BATCH / group).relative_to(ROOT).as_posix(),
                         "source_batch": BATCH.name, "source_phase": item["phase"],
                         "source_iteration": item["iteration"], "checkpoint_in_batch": Path(item["checkpoint"]).as_posix(),
                         "checkpoint_sha256": item["sha256"], "archive_details": f"details/{key}",
                         "quarterly_matrix_source": ("本策略独立保存的贪心检查点。共用 G5 的网络弧定义和潜在需求。"
                                   if key == "GREEDY" else "本策略训练中选用的完整检查点及其 12 个季度数据文件。")})
    files.update(x for x in (BATCH/"analysis_base_ablation").glob("*.csv"))
    write_json(PROV / "source_catalog.json", selected)
    write_csv(PROV / "source_files.csv", ["source_from_project_root","bytes","sha256"],
              ({"source_from_project_root": x.relative_to(ROOT).as_posix(),
                "bytes": x.stat().st_size, "sha256": digest(x)} for x in sorted(files)))


def check_workbook(path):
    ns = {"s":"http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as z:
        check(z.testzip() is None and not any(s.startswith("xl/externalLinks/") for s in z.namelist()), "Workbook ZIP or external links")
        sheets = [e.attrib["name"] for e in ET.fromstring(z.read("xl/workbook.xml")).findall("s:sheets/s:sheet", ns)]
        vals = []
        for p in [s for s in z.namelist() if s.startswith("xl/worksheets/") and s.endswith(".xml")]:
            for cell in ET.fromstring(z.read(p)).findall(".//s:c", ns):
                check(cell.get("t") != "e", f"Workbook error at {p} {cell.get('r')}")
                raw = cell.findtext("s:v", namespaces=ns)
                if raw is not None and cell.get("t") in (None, "n"):
                    vals.append(float(raw))
    return sheets, vals


def verify_archive():
    source_totals = {r["strategy"]:float(r["actual_profit_yuan"]) for r in
                     csv_rows(BATCH / "analysis_base_ablation/strategy_totals.csv")}
    table_dir = OUT / "tables"
    catalog = []
    tables = {}
    for i, expected in enumerate(CSV_ROWS, 1):
        paths = list(table_dir.glob(f"{i:02d}_*.csv"))
        check(len(paths) == 1, f"Missing or duplicate table {i}")
        p = paths[0]
        with p.open(newline="",encoding="utf-8-sig") as f:
            r = csv.DictReader(f)
            data = list(r)
            check(len(data) == expected and bool(r.fieldnames), f"Invalid dimensions {p}, {len(data)}")
            catalog.append(dict(experiment=2,file=p.relative_to(OUT).as_posix(),rows=len(data),
                                columns=len(r.fieldnames),sha256=digest(p)))
        tables[i] = data
    sheets, cells = check_workbook(OUT / "paper_tables.xlsx")
    template_sheets, _ = check_workbook(ROOT/"New_Result/experiment_2/paper_tables.xlsx")
    check(len(sheets) >= len(template_sheets), "Workbook has fewer sheets than its template")
    def matched(row, key):
        return any(row.get(name)==key for name in ("scenario_id","strategy","strategy_id","source_scenario"))
    for key in POLICIES:
        total = source_totals[key]
        check(any(math.isclose(n, total, rel_tol=0, abs_tol=.001) or
                  math.isclose(n, total/10000, rel_tol=0, abs_tol=.00001) for n in cells),
              f"Workbook misses verified total {key}")
        rows = [r for r in tables[2] if matched(r, key)]
        check(len(rows)==12 and sorted(int(r["quarter"]) for r in rows)==list(range(1,13)), f"Bad quarters {key}")
        check(math.isclose(sum(float(r["actual_profit_yuan"]) for r in rows), total, abs_tol=.001, rel_tol=0),
              f"Quarterly sum differs {key}")
        summary = [r for r in tables[1] if matched(r, key)]
        check(len(summary)==1 and math.isclose(float(summary[0]["actual_total_profit_yuan"]),total,
              abs_tol=.001, rel_tol=0), f"Scenario total differs {key}")
        annual = {int(r["year"]):float(r["actual_profit_yuan"]) for r in tables[3] if matched(r,key)}
        for year in range(1,4):
            four = sum(float(r["actual_profit_yuan"]) for r in rows if (int(r["quarter"])-1)//4+1==year)
            check(math.isclose(four,annual[year],abs_tol=.001,rel_tol=0), f"Annual sum differs {key} Y{year}")
        folder = OUT/"details"/key
        for name, count in (("selected_price_OD_service.csv.gz",76800),("selected_arc_flows.csv.gz",147576)):
            with gzip.open(folder/name, "rt", newline="", encoding="utf-8-sig") as f:
                rows = csv.reader(f)
                next(rows)
                check(sum(1 for _ in rows)==count, f"Incomplete detail {key}/{name}")
        check(len(csv_rows(folder/"training_iterations.csv"))==(0 if key=="GREEDY" else 13), f"Training count {key}")
    for pair in tables[4]:
        x,y = [source_totals[pair[k]] for k in ("from_scenario","to_scenario")]
        check(math.isclose(y-x,float(pair["actual_profit_difference_yuan"]),abs_tol=.001,rel_tol=0) and
              math.isclose((y-x)/abs(x),float(pair["profit_difference_fraction"]),rel_tol=1e-10),
              "Pairwise profit comparison differs")
    figures = sorted((OUT/"figures").glob("*.png"))
    check(len(figures)>=4 and all(p.with_suffix(".svg").is_file() and
          p.read_bytes().startswith(b"\x89PNG") for p in figures), "Missing figures")
    write_csv(PROV/"table_catalog.csv", ["experiment","file","rows","columns","sha256"], catalog)
    write_json(PROV/"archive_checks.json", dict(source_batch=BATCH.name,
        scenario_ids=list(POLICIES),original_profit_yuan=source_totals,worksheet_names=sheets,
        number_of_quarters=36,number_of_adp_training_rows=26,price_od_rows_per_strategy=76800,
        arc_flow_rows_per_strategy=147576,plots=[p.name for p in figures],
        checked=["source file hashes","table dimensions","workbook totals and cell errors",
                 "annual and 12-quarter profits per strategy against verified source totals",
                 "pairwise profit comparisons",
                 "compressed price/OD and arc-flow row counts","saved figure pairs"],
        formal_solves_started_by_archive=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources-only",action="store_true")
    args = p.parse_args()
    source_catalog()
    if not args.sources_only:
        verify_archive()
    print("Source catalog verified." if args.sources_only else "Archive verified.")
