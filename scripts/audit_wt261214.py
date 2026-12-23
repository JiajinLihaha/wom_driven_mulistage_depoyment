"""Read-only experiment 5 checks for the four 20m runs and the 30m G5 reference.

This module only reads model files. The PKL checkpoints are checked as byte streams.
"""
from __future__ import annotations

from pathlib import Path

if __package__:
    from .audit_cr261206 import DATA_SHA, QUARTERS, _equal, _json, _ledger, _sha
else:
    from audit_cr261206 import DATA_SHA, QUARTERS, _equal, _json, _ledger, _sha


BATCH = "wt261214"
RELEASE = "local_threshold4_" + BATCH
BASE_BATCH = "vfs261204_w85_q1_gap_stop0p5"
BASE_BATCH_SHA = "f17c63ca7f117d92b8c471991184a39f7b96f86b4c3d271b6be2ea6a057cc2f4"
REFERENCE_SHA = "a5ec76870b0e6c16726e7bbe056e682d9abdd7e52db8b3ec11a78472050c91ff"
G5_SHA = "794b3cf13f7b4a77b0c096b8801dccf4bcb4b839ebf5b9406179c0cab0c429e8"
BATCH_SHA = "ab626fb833815cdbd46a91993038e8c6aaefd458d9077250cfbf7818ce4b6a79"
PKG_SHA = "2fcd7e4fa7bc58da2dd4eea9c287fcdf4c9791a6e9ce0f2d5e915fb2e2c76719"
DISPATCH_SHA = "fa592c3ffa6c8eedc00869c026b8b7711bd2b506b232fc7717b515432f4c9ce8"
BASE = "T85"
LIMIT = 20_000_000
BASE_CREDIT = 30_000_000
CASES = {f"T{t}": dict(id=f"T{t}", threshold_pct=t, lambda_1=20-t//5, lambda_2=t//5,
                       credit_yuan=BASE_CREDIT if t == 85 else LIMIT, price=10)
         for t in (75, 80, 85, 90, 95)}
NEW = tuple(sid for sid in CASES if sid != BASE)
FILES = ("run_manifest.json", "run_state.json", "run_stage_records.json", "adp_best_policy.pkl",
         "adp_greedy_policy.pkl", "selected_capsules/index.json",
         *(f"selected_capsules/q{n:02d}.npz" for n in range(1, 13)))


def _check(ok, message):
    if not ok:
        raise ValueError(f"{BATCH} verification failed: {message}")


def _frozen(batch):
    pkg = batch / "pkg"
    _check(_sha(batch / "batch_manifest.json") == BATCH_SHA and
           _sha(pkg / "PACKAGE_SHA256.json") == PKG_SHA and
           _sha(batch / "dispatch.py") == DISPATCH_SHA, "batch and dispatcher fingerprints")
    m = _json(batch / "batch_manifest.json")
    _check(m["id"] == BATCH and m["release"] == RELEASE and m["order"] == list(NEW)
           and m["pkg_manifest_sha256"] == PKG_SHA and m["dispatcher_sha256"] == DISPATCH_SHA
           and m["threshold_pct"] == [r["threshold_pct"] for r in CASES.values()]
           and m["same_credit_limit"] is False and m["only_varied"] == "wom_feedback_threshold"
           and m["credit_yuan"] == LIMIT and m["max_parallel"] == 2 and m["gurobi_threads_per_worker"] == 6,
           "batch identity and limits")
    hashes = _json(pkg / "PACKAGE_SHA256.json")["sha256"]
    for name, digest in hashes.items():
        _check(_sha(pkg / name) == digest, "frozen input " + name)
    ref = _json(pkg / "engine/g5_reference.json")
    _check(hashes["engine/g5_reference.json"] == G5_SHA
           and ref["data_sha256"] == DATA_SHA == hashes["engine/data/real_data.npz"]
           and ref["runner_sha256"] == hashes["engine/run_baseline_budgeted.py"]
           and ref["demand_manifest_sha256"] == hashes["engine/data/demand_manifest.json"]
           and all(hashes["engine/"+name] == sha for name,sha in ref["source_sha256"].items()),
           "G5 model, training engine and demand")
    plan = _json(pkg / "plan.json")
    _check(plan["release"] == RELEASE and plan["scenarios"] == [CASES[s] for s in NEW]
           and plan["tables"]["threshold"] == [dict(value=v["threshold_pct"], scenario=s)
                                               for s,v in CASES.items()]
           and plan["reuse"] == {BASE:m["reused_baseline"]}, "five-arm plan")
    return ref, hashes, m["reused_baseline"]


def _base_receipts(root, folder, hashes, ref, reuse):
    source = folder.parent
    reference = source / "analysis_base_ablation/BASE/reference.json"
    archive = root / "Latest_Result/experiments_2/provenance/local_base_reference.json"
    _check(_sha(reference) == REFERENCE_SHA == _sha(archive)
           and _sha(source / "batch_manifest.json") == BASE_BATCH_SHA, "G5 provenance")
    base, original, end = (_json(p) for p in (reference, source / "batch_manifest.json", source / "batch_exit.json"))
    proof = base["source"]
    _check(base["status"] == "complete_verified" and base["task_id"] == "BASE"
           and Path(base["batch_directory"]) == source and proof["group"] == "g5"
           and (proof["phase"], proof["iteration"]) == ("train", 6)
           and base["market_wom"] is True and base["credit_limit_yuan"] == BASE_CREDIT
           and base["feedback_threshold"] == .85 and base["competitor_price"] == 10
           and base["demand_sha256"] == DATA_SHA == _sha(source / "c/data/real_data.npz")
           and original["batch_id"] == BASE_BATCH and end["all_completed"] is True
           and end["group_returncodes"]["5"] == 0, "G5 main reference")
    for name, digest in original["frozen_sha256"].items():
        _check(_sha(source / name) == digest, "G5 frozen file " + name)
    _check(proof["run_manifest_sha256"] == hashes["run_manifest.json"] == original["run_manifest_sha256"]["g5"]
           == ref["provenance"]["g5_run_manifest_sha256"]
           and proof["run_stage_records_sha256"] == hashes["run_stage_records.json"]
           and proof["sha256"] == hashes["adp_best_policy.pkl"]
           and proof["capsule_index_sha256"] == hashes["selected_capsules/index.json"], "G5 file fingerprints")
    _check(reuse["path"] == folder.relative_to(root).as_posix() and reuse["credit_yuan"] == BASE_CREDIT
           and reuse["scenario_id"] == "g5" and reuse["label"] == BASE and reuse["rerun"] is False
           and reuse["completion_path"] == reference.relative_to(root).as_posix()
           and reuse["completion_sha256"] == REFERENCE_SHA
           and reuse["selected_iteration"] == 6 and reuse["hashes"] == hashes, "reused G5 record")
    return reference, folder / "worker_exit.json", base["actual_profit_yuan"]


def _case(root, batch, sid, ref, package, reuse):
    row = CASES[sid]
    baseline = sid == BASE
    folder = batch.parent / BASE_BATCH / "g5" if baseline else batch / sid
    hashes = {name:_sha(folder / name) for name in FILES}
    m, state, raw, index = (_json(folder / FILES[i]) for i in (0, 1, 2, 5))
    cfg = dict(ref["configuration"], ADP_CREDIT_LIMIT=row["credit_yuan"], P_O=10,
               LAMBDA_1=row["lambda_1"], LAMBDA_2=row["lambda_2"])
    scene = dict(ref["scenario"], run_directory=str(folder), credit_limit=row["credit_yuan"])
    if baseline:
        proof, exit_path, total = _base_receipts(root, folder, hashes, ref, reuse)
        receipt = _json(exit_path)
        _check(m["batch_id"] == BASE_BATCH and receipt["returncode"] == 0 and receipt["pid"] == state["pid"]
               and receipt["run_manifest_sha256"] == hashes["run_manifest.json"], "G5 worker exit")
        count, phase, it = 13, "train", 6
    else:
        proof = folder / "completion.json"
        exit_path = batch / "dispatch" / f"{sid}_exit.json"
        receipt, done = _json(exit_path), _json(proof)
        launch, intent = (_json(exit_path.parent / f"{sid}_{name}.json") for name in ("launch", "intent"))
        argv = [str(batch / "pkg/scenario_worker.py"), "--scenario", sid, "--out", str(folder)]
        _check(launch["scenario"] == intent["scenario"] == receipt["scenario"] == done["scenario_id"] == sid
               and launch["argv"] == intent["argv"] == argv and launch["pid"] == state["pid"]
               and receipt["ok"] is True and receipt["returncode"] in (0, None)
               and receipt["credit_yuan"] == LIMIT and receipt["threshold_pct"] == row["threshold_pct"]
               and done["status"] == "completed" and state["finished_at_utc"] == done["finished_at_utc"]
               and all(done[k] == v for k,v in row.items()), sid + " launch, completion and exit")
        _check(done["files_sha256"] == hashes and done["run_manifest_sha256"] == hashes["run_manifest.json"]
               and done["checkpoint_sha256"] == hashes["adp_best_policy.pkl"], sid + " saved checksums")
        portable = {Path(n).name:package[n] for n in
                    ("plan.json","engine/g5_reference.json","scenario_worker.py","worker_support.py")}
        scene.update(id=sid, threshold_pct=row["threshold_pct"], lambda_1=row["lambda_1"], lambda_2=row["lambda_2"])
        _check(m["batch_id"] == RELEASE and m["batch_directory"] == str(batch) and m["portable_sha256"] == portable
               and all(m[k] == v for k,v in ref.items() if k not in ("configuration","scenario")),
               sid + " frozen worker")
        count, phase, it = (done[k] for k in ("complete_train_count", "selected_phase", "selected_iteration"))
        _check((count,phase,it) == (receipt["complete_train_count"], receipt["selected_phase"],
                                    receipt["selected_iteration"]), sid + " selected iteration receipt")
        total = done["actual_total_profit_yuan"]
    identity = {k:m[k] for k in ("batch_id","scenario","configuration","source_sha256","data_sha256","model_profile")}
    _check(m["configuration"] == cfg and m["scenario"] == scene and state["status"] == "completed"
           and state["phase"] == "finished" and state["has_complete_selected_policy"]
           and index["experiment_identity"] == identity and m["data_sha256"] == index["data_sha256"] == DATA_SHA,
           sid + " effective configuration and saved decisions")
    choice, selected = raw["selection"], raw["final_selected"]
    _check(choice == state["final_policy_selection"] == _json(folder / "adp_policy_selection.json")
           and choice["financing"]["credit_limit"] == row["credit_yuan"]
           and all((obj["selected_phase"],obj["selected_iteration"]) == (phase,it) for obj in (index,choice)),
           sid + " policy identity")
    log = [x for x in raw["logs"] if (x["phase_label"],x["iteration"]) == (phase,it)]
    _check(len(log)==1 and log[0]["stage_records"] == selected
           and any(x["phase_label"] == phase and x["stage_records"] == selected
                   and (x["iteration"] == it or phase == "final_eval_candidate") for x in raw["forwards"]),
           sid + " complete selected trajectory")
    train = [x for x in raw["forwards"] if x["phase_label"] == "train" and len(x["stage_records"]) == 12]
    _check(0 < len(train) == count == state["successful_train_forward_count"], sid + " training count")
    for rec in train:
        _check([r["stage"] for r in rec["stage_records"]] == QUARTERS, sid + " training stage sequence")
        _equal(sum(r["objective"] for r in rec["stage_records"]), rec["total_profit"], sid + " training profit")
    profit, draw, balance, error = _ledger(folder, selected, index, cfg, hashes)
    for i,r in enumerate(selected, 1):
        own = 20*(r["total_served"]-row["threshold_pct"]*.01*r["total_demand"])/r["kappa"]
        other = cfg["LAMBDA_O"]*(r["comp_demand_total"] + r["total_unmet"])/r["kappa"]
        keep = 1 - cfg["WOM_DECAY_RATE"]
        _equal(r["wom_post"], keep*r["wom_pre"] + own, f"{sid} Q{i} feedback", 1e-5)
        _equal(r["wom_o_post"], keep*r["wom_o_pre"] + other, f"{sid} Q{i} competitor", 1e-5)
    for amount in (log[0]["total_profit"], choice["selected_total_profit"], index["selected_total_profit"], total):
        _equal(profit, amount, sid + " selected total")
    if not baseline:
        _equal(profit, receipt["actual_profit_yuan"], sid + " receipt profit")
        _equal(draw, receipt["credit_draw_yuan"], sid + " draw")
        _equal(balance, receipt["remaining_credit_yuan"], sid + " remaining credit")
    info = dict(row, source_path=folder.relative_to(root).as_posix(), source_scenario=folder.name,
                source_batch=folder.parent.name, source_batch_manifest_sha256=BASE_BATCH_SHA if baseline else BATCH_SHA,
                selected_phase=phase, selected_iteration=it, complete_train_count=count, reused=baseline,
                actual_profit_yuan=profit, credit_draw_yuan=draw, remaining_credit_yuan=balance,
                max_abs_matrix_profit_error_yuan=error, files_sha256=hashes,
                completion_path=proof.relative_to(root).as_posix(), completion_sha256=_sha(proof),
                dispatch_exit_path=exit_path.relative_to(root).as_posix(), dispatch_exit_sha256=_sha(exit_path))
    if baseline:
        info["archive_scenario"] = "BASE"
    return info, receipt


def audit(root, ids):
    """Verify the requested completed rows in caller order, including any reused G5 reference."""
    root, ids = Path(root).resolve(), list(ids)
    _check(ids and len(set(ids)) == len(ids) and set(ids) <= CASES.keys(), "requested scenarios")
    batch = root / "ParaTestResult" / BATCH
    ref, hashes, reuse = _frozen(batch)
    checked, receipts = {}, {}
    for sid in ids:
        checked[sid], receipts[sid] = _case(root, batch, sid, ref, hashes, reuse)
    full = set(NEW) <= set(ids) and (BASE in ids or (batch / "batch_exit.json").is_file())
    if full:
        end = _json(batch / "batch_exit.json")
        _check(end["all_completed"] is True and end["scenarios"] == [receipts[s] for s in NEW],
               "batch exit and all four worker receipts")
    return dict(status="verified", batch_id=batch.name, release=RELEASE, scenario_count=len(ids),
                quarter_count=12*len(ids), batch_exit_verified=full, package_sha256=PKG_SHA,
                batch_manifest_sha256=BATCH_SHA, data_sha256=DATA_SHA, scenarios=checked,
                same_credit_limit=len({v["credit_yuan"] for v in checked.values()}) == 1,
                reference_design="experiment_2_BASE_30000000_vs_threshold_runs_20000000",
                solver_called=False, checkpoints_read_as_bytes_only=True)
