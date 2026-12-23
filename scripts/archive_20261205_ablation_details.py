"""Archive actual saved decisions for the local three-strategy ablation, without solving."""
import csv
from collections import Counter, defaultdict
from contextlib import contextmanager
import gzip
import io
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "standard_experiment/five_experiment_plan_20261204"))
import analyze_base_ablation as audit

BATCH = ROOT / "ParaTestResult/vfs261204_w85_q1_gap_stop0p5"
DEST = ROOT / "Latest_Result/experiments_2/details"
ARMS = {"GREEDY": "g5", "ADP_CURVE": "g2", "BASE": "g5"}
PRICE = "scenario_id quarter origin_index0 dest_index0 departure_index0 price_yuan_per_15min own_platform_demand actual_service_flow potential_demand_UN service_arc_exists is_real_quote positive_demand_quote".split()
FLOW = "scenario_id quarter arc_id arc_type_code arc_type origin_index0 dest_index0 departure_index0 arrival_index0 vehicle_flow".split()
META = "arc_id arc_type_code origin_index0 dest_index0 departure_index0 arrival_index0".split()
TYPES = "service rebalance wait charge source sink".split()
TRAIN = ("strategy iteration train_profit_yuan train_profit_wan relative_change_from_previous_train "
         "best_train_profit_yuan first_quarter_fleet selected_training_iteration wall_seconds").split()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def table(path, rows, fields=None):
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields or list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@contextmanager
def zipped_table(path, fields):
    with path.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz, \
            io.TextIOWrapper(gz, encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        yield writer


def copy_checked(src, dst):
    shutil.copyfile(src, dst)
    h = audit.digest(src)
    audit.require(audit.digest(dst) == h, f"Copy mismatch: {src.name}")
    return h


def balance_nodes(meta, flows, cfg):
    residual = defaultdict(float)
    for (_, typ, i, j, t, u), value in zip(meta, flows, strict=True):
        if typ == 4:
            residual[j, u] += value
        elif typ == 5:
            residual[i, t] -= value
        elif typ in (0, 1):
            d = max(1, math.ceil(cfg["ENERGY_PER_PERIOD"] * (u-t) / (.25*cfg["CHARGE_POWER_KW"])))
            residual[i, t] -= value
            residual["post", j, u, d] += value
        elif typ == 2:
            residual[i, t] -= value
            residual[j, u] += value
        elif typ == 3:
            residual["post", i, t, u-t] -= value
            residual[j, u] += value
    gap = float(max(abs(v) for v in residual.values()))
    audit.require(gap <= 1e-4, f"Local time-space flow balance residual {gap}")
    return gap


def matrices(arm, scene, folder, saved, raw, cap_ref):
    greedy = arm == "GREEDY"
    cfg = scene["manifest"]["configuration"]
    src_caps = scene["folder"] / "selected_capsules"
    index = audit.read(src_caps / "index.json")
    caps = folder / "selected_capsules"
    caps.mkdir()
    derived = dict(source="Offline serialization of saved greedy_init iteration 0 decisions",
                   metadata_source="G5 quarterly capsule arc_ids, arc_meta and potential_demand only",
                   checkpoint_sha256=cap_ref["sha256"], source_G5_index_sha256=audit.digest(src_caps/"index.json"),
                   selected_phase="greedy_init", selected_iteration=0, selected_total_profit=saved["total_profit"],
                   data_sha256=audit.DATA, arc_meta_columns=META, arc_type_codes=dict(enumerate(TYPES)), stages=[])
    qs, dist = [], []
    with zipped_table(folder / "selected_price_OD_service.csv.gz", PRICE) as pw, zipped_table(folder / "selected_arc_flows.csv.gz", FLOW) as fw:
        for z, (r, rec, ix) in enumerate(zip(raw, saved["stage_records"], index["stages"], strict=True)):
            q = z+1
            file = f"q{q:02d}.npz"
            source = src_caps / file
            audit.require(audit.digest(source) == ix["sha256"], f"Quarter {q} hash mismatch")
            with np.load(source, allow_pickle=False) as capsule:
                # In the greedy arm these three decision-independent fields are the only
                # arrays read from a trained strategy. All decisions below come from rec.
                meta, ids, un = (capsule[k] for k in ("arc_meta", "arc_ids", "potential_demand"))
            prices, od = rec.prices, rec.od
            flow = np.array([rec.flows[int(i)] for i in ids], dtype=float)
            if greedy:
                np.savez_compressed(caps/file, prices=prices, od=od, flows=flow, arc_ids=ids,
                                    arc_meta=meta, potential_demand=un, stage_idx=np.asarray(z),
                                    wom_feedback_enabled=np.asarray(True), model_variant=np.asarray(scene["manifest"]["model_variant"]))
                h = audit.digest(caps/file)
                derived["stages"].append(dict(stage=z, capsule_file="selected_capsules/"+file,
                                              sha256=h, shared_metadata_source_sha256=ix["sha256"]))
            else:
                h = copy_checked(source, caps/file)
            region = audit.check_arrays(r, meta, flow, prices, od, cfg)
            residual = balance_nodes(meta, flow, cfg)
            service = meta[:,1] == 0
            sm = meta[service]
            idx = sm[:,2], sm[:,3], sm[:,4]
            mask = np.zeros(od.shape, bool)
            mask[idx] = True
            served = np.zeros(od.shape)
            np.add.at(served, idx, flow[service])
            real = mask & (un > .5) & (r["fleet_size"] > 0)
            pos = real & (od > 0)
            audit.same(float(od[real].sum()), r["total_demand"], "All demand assigned to real quotes")
            audit.same(float(served[real].sum()), r["total_served"], "All service assigned to real quotes")
            pw.writerows((arm,q,i,j,t,float(prices[i,j,t]),float(od[i,j,t]),float(served[i,j,t]),
                          float(un[i,j,t]),bool(mask[i,j,t]),bool(real[i,j,t]),bool(pos[i,j,t]))
                         for i,j,t in np.ndindex(prices.shape))
            fw.writerows((arm,q,int(a),int(k),TYPES[k],int(i),int(j),int(t),int(u),float(f))
                         for (a,k,i,j,t,u),f in zip(meta,flow,strict=True))
            for rate in np.linspace(cfg["P_MIN"], cfg["P_MAX"], cfg["K_PRICE_LEVELS"]):
                hit = real & (prices == rate)
                demand, units = float(od[hit].sum()), float(served[hit].sum())
                dist.append(dict(scenario_id=arm, quarter=q, price_yuan_per_15min=float(rate),
                                 real_quote_count=int(hit.sum()), positive_demand_quote_count=int((hit&pos).sum()),
                                 platform_demand=demand, actual_service_flow=units,
                                 within_quarter_demand_weight=demand/r["total_demand"] if r["total_demand"] else None,
                                 within_quarter_service_weight=units/r["total_served"] if r["total_served"] else None))
            duration = meta[:,5]-meta[:,4]
            reb = meta[:,1] == 1
            gross = float((duration[service] * prices[idx]) @ flow[service])
            reposition = cfg["C_A"] * float(duration[reb] @ flow[reb])
            energy = cfg["ENERGY_PER_PERIOD"] * cfg["ELECTRICITY_COST"] * float(duration[reb|service] @ flow[reb|service])
            profit = (gross-reposition-energy) * cfg["DAYS_PER_STAGE"] - r["total_lease_cost"] - r["interest_paid"]
            audit.same(profit, r["objective"], "Quarter actual profit reconstructed from saved flows", .1)
            qs.append(dict(quarter=q, price_matrix_positions=prices.size, real_quotes=int(real.sum()),
                           positive_demand_quotes=int(pos.sum()), arc_rows=flow.size, capsule_sha256=h,
                           shared_metadata_source_capsule_sha256=ix["sha256"], observed_served=float(served.sum()),
                           observed_platform_demand=float(od.sum()), raw_actual_profit_yuan=r["objective"],
                           actual_profit_from_flows_yuan=profit, actual_profit_difference_yuan=profit-r["objective"],
                           max_time_space_node_imbalance=residual, max_regional_start_end_difference=region))
    if greedy:
        write_json(caps/"index.json", derived)
    else:
        copy_checked(src_caps/"index.json", caps/"index.json")
    table(folder/"price_distribution.csv", dist)
    audit.require(len(qs)==12 and len(dist)==180, "Incomplete quarters or prices")
    info = dict(available=True, source=cap_ref["capsule_usage"], source_checkpoint=cap_ref["checkpoint"],
                source_checkpoint_sha256=cap_ref["sha256"], shared_metadata_source=cap_ref["capsule_index"],
                shared_metadata_source_sha256=cap_ref["capsule_index_sha256"],
                price_matrix_positions=sum(x["price_matrix_positions"] for x in qs), arc_rows=sum(x["arc_rows"] for x in qs),
                arc_meta_columns=META, quarter_numbering="1..12; zone and slot indices are zero-based",
                price_masks="is_real_quote requires a service arc, potential demand > 0.5, and a positive fleet. Other matrix positions carry defaults.",
                service_unit="Saved representative-day passenger service flow. This counts served trips; platform demand also includes unserved trips.",
                quarterly=qs)
    write_json(folder/"matrix_availability.json", info)


def archive_arm(arm, group, scene, dest, verified):
    folder = dest/arm
    folder.mkdir()
    original = folder/"original"
    original.mkdir()
    src = scene["folder"]
    summary_rows, ref = audit.trajectory(scene, arm)
    vref = verified["sources_relative_to_batch"][arm]
    audit.matches(vref, ref, arm+" existing verification")
    pk = "adp_greedy_policy.pkl" if arm == "GREEDY" else "adp_best_policy.pkl"
    saved = audit.read_policy(src/pk)
    summary = audit.total(summary_rows)
    if arm == "GREEDY":
        f, = [f for f in scene["raw"]["forwards"] if f["phase_label"]=="greedy_init" and f["iteration"]==0]
        raw, training = f["stage_records"], []
        write_json(folder/"original_greedy_forward.json", f)
        files = ["run_manifest.json", "adp_financing_config.json", pk]
        # The solve ledger includes calibration/training. Extract just this forward.
        with (src/"solve_calls.jsonl").open(encoding="utf-8") as log:
            greedy_calls = [line for line in log if json.loads(line)["phase"]=="greedy_init"]
        (original/"greedy_init_solve_calls.jsonl").write_text("".join(greedy_calls), encoding="utf-8")
    else:
        raw, training = scene["raw"]["final_selected"], audit.training(scene, arm)
        wall = {x["iteration"]:x["wall_time"] for x in scene["raw"]["logs"] if x["phase_label"]=="train"}
        for r in training:
            r["wall_seconds"] = wall[r["iteration"]]
        files = [pk,"adp_config.txt","adp_financing_config.json","adp_funding_summary.json","adp_model_variant.json",
                 "adp_policy_selection.json","adp_rollout_all_stages.csv","adp_rollout_training_diagnostics.json",
                 "adp_training_log.xlsx","adp_value_functions.txt","adp_value_functions_final.txt","run_manifest.json",
                 "run_stage_records.json","run_state.json","solve_calls.jsonl","worker_exit.json"]
    hashes = {f:copy_checked(src/f, original/f) for f in files}
    matrices(arm, scene, folder, saved, raw, ref)
    table(folder/"selected_quarterly_metrics.csv", [{**x, **y} for x,y in zip(summary_rows,raw,strict=True)])
    table(folder/"training_iterations.csv", training, TRAIN)
    summary.update(scenario_id=arm, kind="greedy" if arm == "GREEDY" else "adp",
                   actual_total_profit_yuan=summary["actual_profit_yuan"],
                   actual_total_profit_wan=summary["actual_profit_wan"], source_group=group,
                   complete_train_count=len(training), training_status="no_train" if not training else "completed",
                   selected_phase=ref["phase"], selected_iteration=ref["iteration"], source_batch=BATCH.name,
                   credit_limit_yuan=30000000, competitor_price=10, wom_feedback_threshold=.85,
                   source_directory=src.relative_to(ROOT).as_posix(), source_sha256=hashes,
                   source_run_stage_records_sha256=vref["run_stage_records_sha256"],
                   matrix_availability="complete_12_quarters", reporting="sum of 12 actual quarterly profits in yuan",
                   solver_quality_selected_12_quarters=dict(status_counts=dict(Counter(r["status"] for r in raw)),
                       max_stage_mip_gap=max(r["mip_gap"] for r in raw), relative_gap_basis=sorted(set(r["mip_gap_basis"] for r in raw)),
                       stage_solver_runtime_seconds=sum(r["solve_time"] for r in raw),
                       meaning="Stage proxy objective bound only; no bound on total policy profit."))
    write_json(folder/"result_summary.json", summary)
    print(arm, len(training), summary["actual_profit_yuan"], summary["solver_quality_selected_12_quarters"], flush=True)


def main():
    plan = audit.frozen(BATCH)
    verified = audit.read(BATCH/"analysis_base_ablation/verification.json")
    audit.require(verified["status"]=="complete_verified" and all(s["ready"] for s in audit.status(BATCH).values()),
                  "Requires completed, verified strategies")
    DEST.mkdir(parents=True,exist_ok=True)
    for arm in ARMS:
        audit.require(not (DEST/arm).exists(), f"Refusing to overwrite {DEST/arm}")
    with tempfile.TemporaryDirectory(prefix=".export_",dir=DEST) as path:
        work = Path(path)
        for arm,group in ARMS.items():
            archive_arm(arm, group, audit.scene(BATCH,group,plan), work, verified)
        for arm in ARMS:
            (work/arm).rename(DEST/arm)


if __name__=="__main__":
    main()
