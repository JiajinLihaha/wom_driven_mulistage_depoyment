"""Read-only experiment 5 audit with experiment 2 BASE as a separate-credit reference."""
from __future__ import annotations

from pathlib import Path

if __package__:
    from . import audit_wt261207 as wt
else:
    import audit_wt261207 as wt


BASE_BATCH = "vfs261204_w85_q1_gap_stop0p5"
BASE_BATCH_SHA = "f17c63ca7f117d92b8c471991184a39f7b96f86b4c3d271b6be2ea6a057cc2f4"
REFERENCE_SHA = "a5ec76870b0e6c16726e7bbe056e682d9abdd7e52db8b3ec11a78472050c91ff"
BASE_CREDIT = 30_000_000
CASES = dict(wt.CASES, T85=dict(wt.CASES["T85"], credit_yuan=BASE_CREDIT))
_sha, _json, _check, _equal = wt._sha, wt._json, wt._check, wt._equal


def _main_base(root, batch):
    old = batch.parent / BASE_BATCH
    folder = old / "g5"
    reference = old / "analysis_base_ablation/BASE/reference.json"
    archive = root / "Latest_Result/experiments_2/provenance/local_base_reference.json"
    _check(_sha(reference) == REFERENCE_SHA == _sha(archive)
           and _sha(old / "batch_manifest.json") == BASE_BATCH_SHA, "experiment 2 BASE provenance")
    base, original, end = (_json(p) for p in (reference, old / "batch_manifest.json", old / "batch_exit.json"))
    proof = base["source"]
    _check(base["status"] == "complete_verified" and base["task_id"] == "BASE"
           and Path(base["batch_directory"]) == old and proof["group"] == "g5"
           and (proof["phase"], proof["iteration"]) == ("train", 6)
           and base["market_wom"] is True and base["credit_limit_yuan"] == BASE_CREDIT
           and base["feedback_threshold"] == .85 and base["competitor_price"] == 10
           and original["batch_id"] == BASE_BATCH and end["all_completed"] is True
           and end["group_returncodes"]["5"] == 0, "experiment 2 selected G5 and exit")
    for name, digest in original["frozen_sha256"].items():
        _check(_sha(old / name) == digest, "G5 frozen file " + name)
    files = {name: _sha(folder / name) for name in (
        "run_manifest.json", "run_state.json", "run_stage_records.json", "adp_best_policy.pkl",
        "adp_greedy_policy.pkl", "selected_capsules/index.json",
        *(f"selected_capsules/q{n:02d}.npz" for n in range(1, 13)))}
    for name, digest in {
        "run_manifest.json": proof["run_manifest_sha256"],
        "run_stage_records.json": proof["run_stage_records_sha256"],
        "adp_best_policy.pkl": proof["sha256"],
        "selected_capsules/index.json": proof["capsule_index_sha256"],
        "run_state.json": "e84ca5ec3c325f4f711a26d088158f9d29e31e3f1997cfe9225798a74b15e946",
        "adp_greedy_policy.pkl": "ba5a82d2636e4a8dea56209435e236c4d27f9769d01f7eb672c0180a8a9a480e",
    }.items():
        _check(files[name] == digest, "experiment 2 fingerprint " + name)
    m, state, raw, index, worker = (_json(folder / name) for name in (
        "run_manifest.json", "run_state.json", "run_stage_records.json",
        "selected_capsules/index.json", "worker_exit.json"))
    pkg = batch / "pkg"
    _check(_sha(pkg / "PACKAGE_SHA256.json") == wt.PKG_SHA, "threshold release identity")
    portable = _json(pkg / "PACKAGE_SHA256.json")["sha256"]
    _check(_sha(pkg / "engine/g5_reference.json") == portable["engine/g5_reference.json"],
           "portable G5 reference")
    ref = _json(pkg / "engine/g5_reference.json")
    _check(m["batch_id"] == BASE_BATCH and Path(m["scenario"]["run_directory"]) == folder
           and m["scenario"]["group"] == 5 and m["scenario"]["credit_limit"] == BASE_CREDIT
           and m["scenario"]["p_o"] == 10 and m["vfa_variant"] == "single_demand"
           and m["wom_feedback_enabled"] is True and m["source_sha256"] == original["source_sha256"]
           and m["data_sha256"] == base["demand_sha256"] == wt.credit.DATA_SHA == _sha(old / "c/data/real_data.npz")
           and worker["run_manifest_sha256"] == files["run_manifest.json"] == original["run_manifest_sha256"]["g5"]
           == ref["provenance"]["g5_run_manifest_sha256"]
           and all(m[k] == v for k,v in ref.items() if k not in
                   ("source_sha256", "demand_manifest_sha256", "scenario", "provenance"))
           and [k for k,v in ref["source_sha256"].items() if m["source_sha256"][k] != v] == ["config.py"],
           "G5 configuration and threshold engine")
    cfg = m["configuration"]
    _check((cfg["ADP_CREDIT_LIMIT"], cfg["P_O"], cfg["LAMBDA_1"], cfg["LAMBDA_2"]) ==
           (BASE_CREDIT, 10, 3, 17), "T85 market and credit")
    identity = {k:m[k] for k in ("batch_id","scenario","configuration","source_sha256","data_sha256","model_profile")}
    _check(worker["returncode"] == 0 and worker["pid"] == state["pid"]
           and state["status"] == "completed" and state["phase"] == "finished"
           and state["has_complete_selected_policy"] and index["experiment_identity"] == identity
           and index["data_sha256"] == wt.credit.DATA_SHA, "G5 completion and selected decisions")
    choice, rows = raw["selection"], raw["final_selected"]
    _check(choice == state["final_policy_selection"] == _json(folder / "adp_policy_selection.json")
           and choice["financing"]["credit_limit"] == BASE_CREDIT and choice["reevaluation_status"] == "completed"
           and choice["selected_iteration"] == index["selected_iteration"] == state["best"]["iteration"] == 6
           and choice["selected_phase"] == index["selected_phase"] == state["best"]["phase_label"] == "train",
           "G5 policy selection")
    train = [r for r in raw["forwards"] if r["phase_label"] == "train"
             and [s["stage"] for s in r["stage_records"]] == wt.credit.QUARTERS]
    _check(len(train) == state["successful_train_forward_count"] == 13, "G5 complete train count")
    profit, draw, balance, error = wt.credit._ledger(folder, rows, index, cfg, files)
    for source in (train, raw["logs"]):
        [entry] = [x for x in source if x["phase_label"] == "train" and x["iteration"] == 6]
        _check(entry["stage_records"] == rows, "G5 iteration 6 trajectory")
        _equal(entry["total_profit"], profit, "G5 iteration 6 profit")
    for amount in (choice["selected_total_profit"], choice["reevaluated_total_profit"],
                   state["best"]["total_profit"], index["selected_total_profit"], base["actual_profit_yuan"]):
        _equal(amount, profit, "G5 selected profit")
    for n, r in enumerate(rows, 1):
        keep = 1 - cfg["WOM_DECAY_RATE"]
        own = 20 * (r["total_served"] - .85 * r["total_demand"]) / r["kappa"]
        other = cfg["LAMBDA_O"] * (r["comp_demand_total"] + r["total_unmet"]) / r["kappa"]
        _equal(r["wom_post"], keep*r["wom_pre"] + own, f"T85 Q{n} feedback", 1e-5)
        _equal(r["wom_o_post"], keep*r["wom_o_pre"] + other, f"T85 Q{n} competitor", 1e-5)
    return dict(CASES["T85"], source_path=folder.relative_to(root).as_posix(), source_scenario="g5",
                source_batch=BASE_BATCH, source_batch_manifest_sha256=BASE_BATCH_SHA, reused=True,
                archive_scenario="BASE", selected_phase="train", selected_iteration=6, complete_train_count=len(train),
                actual_profit_yuan=profit, credit_draw_yuan=draw, remaining_credit_yuan=balance,
                max_abs_matrix_profit_error_yuan=error, files_sha256=files,
                completion_path=reference.relative_to(root).as_posix(), completion_sha256=REFERENCE_SHA,
                dispatch_exit_path=(folder / "worker_exit.json").relative_to(root).as_posix(),
                dispatch_exit_sha256=_sha(folder / "worker_exit.json"))


def audit(root, ids):
    """Check selected scenarios without changing either the frozen plan or its original receipts."""
    root, ids = Path(root).resolve(), list(ids)
    _check(ids and len(set(ids)) == len(ids) and set(ids) <= CASES.keys(), "requested scenarios")
    batch = root / "ParaTestResult/wt261207"
    new = [sid for sid in ids if sid in wt.NEW]
    if new:
        result = wt.audit(root, new)
    else:
        _check(_sha(batch / "batch_manifest.json") == wt.BATCH_SHA, "threshold batch")
        result = dict(status="verified", batch_id=batch.name, release=wt.RELEASE, package_sha256=wt.PKG_SHA,
                      batch_manifest_sha256=wt.BATCH_SHA, data_sha256=wt.credit.DATA_SHA, scenarios={},
                      solver_called=False, checkpoints_read_as_bytes_only=True)
    checked = result["scenarios"]
    if "T85" in ids:
        checked["T85"] = _main_base(root, batch)
    full_batch = set(new) == set(wt.NEW)
    if full_batch:
        end = _json(batch / "batch_exit.json")
        receipts = [_json(batch / "dispatch" / f"{sid}_exit.json") for sid in wt.NEW]
        _check(end["all_completed"] is True and end["scenarios"] == receipts
               and all(checked[s]["dispatch_exit_sha256"] == _sha(batch / "dispatch" / f"{s}_exit.json")
                       for s in wt.NEW), "threshold batch exit and all four receipts")
    return dict(result, scenarios={s:checked[s] for s in ids}, scenario_count=len(ids),
                quarter_count=12*len(ids), batch_exit_verified=full_batch,
                same_credit_limit=len({v["credit_yuan"] for v in checked.values()}) == 1,
                reference_design="experiment_2_BASE_30000000_vs_threshold_runs_12000000")
