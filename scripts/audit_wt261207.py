"""Offline checks for four local threshold runs and the unchanged 85% credit-study policy."""
from __future__ import annotations

from pathlib import Path

if __package__:
    from . import audit_cr261206 as credit
else:
    import audit_cr261206 as credit


RELEASE = "local_threshold4_wt261207"
BATCH_SHA = "2d7f335ad04b3d57ba0dd36d70b246575ffec29271ef37135175d5533415ae45"
PKG_SHA = "3df601005e9f79b84e9ec3e8950b0a84b0262d2bd81a4c472724660ec6343419"
DISPATCH_SHA = "57147c2f0a470d6b78e67d52ac5857b377f09cb7485d0cb542707e763f3f52ae"
BASE = "T85"
LIMIT = 12_000_000
CASES = {f"T{t}": dict(id=f"T{t}", threshold_pct=t, lambda_1=20-t//5, lambda_2=t//5,
                       credit_yuan=LIMIT, price=10) for t in (75, 80, 85, 90, 95)}
NEW = tuple(s for s in CASES if s != BASE)
_sha, _json, _equal = credit._sha, credit._json, credit._equal


def _check(ok, message):
    if not ok:
        raise ValueError(f"wt261207 verification failed: {message}")


def _market(folder, sid, selected):
    """The two feedback coefficients vary together. Competitor response stays unchanged."""
    cfg = _json(folder / "run_manifest.json")["configuration"]
    row = CASES[sid]
    _check((cfg["ADP_CREDIT_LIMIT"], cfg["P_O"], cfg["LAMBDA_1"], cfg["LAMBDA_2"]) ==
           (LIMIT, 10, row["lambda_1"], row["lambda_2"]), sid + " market")
    for i, r in enumerate(selected, 1):
        _check(r["kappa"] > 0, f"{sid} Q{i} demand normalization")
        own = (20*r["total_served"] - row["threshold_pct"]/5*r["total_demand"]) / r["kappa"]
        other = cfg["LAMBDA_O"]*(r["comp_demand_total"] + r["total_unmet"]) / r["kappa"]
        retention = 1 - cfg["WOM_DECAY_RATE"]
        _equal(r["wom_post"], retention*r["wom_pre"] + own, f"{sid} Q{i} feedback", 1e-5)
        _equal(r["wom_o_post"], retention*r["wom_o_pre"] + other, f"{sid} Q{i} competitor", 1e-5)


def _baseline(root, reuse):
    """The original worker and all saved matrices keep their C1200 identity."""
    prior = credit.audit(root, ["C1200"])
    result = prior["scenarios"]["C1200"]
    expected = dict(path="ParaTestResult/cr261206/C1200", scenario_id="C1200", label=BASE,
                    threshold_pct=85, credit_yuan=LIMIT, price=10, lambda_1=3, lambda_2=17,
                    rerun=False, selected_iteration=8, completion_sha256=result["completion_sha256"],
                    hashes=result["files_sha256"])
    _check(reuse == expected and result["source_path"] == expected["path"]
           and result["selected_iteration"] == 8 and result["selected_phase"] == "train",
           "T85 frozen baseline")
    folder = root / expected["path"]
    _market(folder, BASE, _json(folder / "run_stage_records.json")["final_selected"])
    return dict(result, source_scenario="C1200", source_batch=prior["batch_id"],
                source_batch_manifest_sha256=prior["batch_manifest_sha256"], reused=True)


def _new_case(root, batch, sid, ref, source_hashes):
    row = CASES[sid]
    folder = batch / sid
    control = batch / "dispatch"
    launch, intent, receipt = (_json(control / f"{sid}_{part}.json") for part in ("launch", "intent", "exit"))
    done = _json(folder / "completion.json")
    files = done["files_sha256"]
    required = {"run_manifest.json", "run_state.json", "run_stage_records.json", "adp_best_policy.pkl",
                "adp_greedy_policy.pkl", "selected_capsules/index.json",
                *(f"selected_capsules/q{i:02d}.npz" for i in range(1,13))}
    _check(set(files) == required, sid + " files")
    for name in sorted(required):
        _check(_sha(folder / name) == files[name], sid + " file fingerprint " + name)
    _check(done["run_manifest_sha256"] == files["run_manifest.json"]
           and done["checkpoint_sha256"] == files["adp_best_policy.pkl"], sid + " checkpoint and manifest")
    state, m, raw, index = (_json(folder / name) for name in
        ("run_state.json", "run_manifest.json", "run_stage_records.json", "selected_capsules/index.json"))
    argv = [str(batch / "pkg/scenario_worker.py"), "--scenario", sid, "--out", str(folder)]
    _check(launch["scenario"] == intent["scenario"] == receipt["scenario"] == done["scenario_id"] == sid
           and launch["argv"] == intent["argv"] == argv and launch["pid"] == state["pid"]
           and receipt["ok"] is True and receipt["returncode"] in (0, None)
           and receipt["credit_yuan"] == LIMIT and receipt["threshold_pct"] == row["threshold_pct"]
           and state["has_complete_selected_policy"] and state["status"] == done["status"] == "completed"
           and state["phase"] == "finished" and state["finished_at_utc"] == done["finished_at_utc"]
           and all(done[k] == v for k,v in row.items()), sid + " launch, exit and completion")
    cfg = dict(ref["configuration"], ADP_CREDIT_LIMIT=LIMIT, P_O=10,
               LAMBDA_1=row["lambda_1"], LAMBDA_2=row["lambda_2"])
    scene = dict(ref["scenario"], id=sid, credit_limit=LIMIT, p_o=10, run_directory=str(folder),
                 threshold_pct=row["threshold_pct"], lambda_1=row["lambda_1"], lambda_2=row["lambda_2"])
    portable = {Path(n).name:source_hashes[n] for n in
                ("plan.json", "engine/g5_reference.json", "scenario_worker.py", "worker_support.py")}
    _check(m["batch_id"] == RELEASE and m["configuration"] == cfg and m["scenario"] == scene
           and m["portable_sha256"] == portable and m["batch_directory"] == str(batch)
           and all(m[k] == v for k,v in ref.items() if k not in ("configuration","scenario")),
           sid + " effective frozen configuration")
    identity = {k:m[k] for k in ("batch_id","scenario","configuration","source_sha256","data_sha256","model_profile")}
    _check(index["experiment_identity"] == identity and index["data_sha256"] == credit.DATA_SHA,
           sid + " decisions identity")
    choice, selected = raw["selection"], raw["final_selected"]
    phase, iteration = choice["selected_phase"], choice["selected_iteration"]
    _check(choice == state["final_policy_selection"] and choice["financing"]["credit_limit"] == LIMIT
           and all((obj["selected_phase"], obj["selected_iteration"]) == (phase, iteration)
                   for obj in (index, done, receipt)), sid + " selected policy")
    log = [x for x in raw["logs"] if (x["phase_label"], x["iteration"]) == (phase, iteration)]
    _check(len(log) == 1 and log[0]["stage_records"] == selected
           and any(x["phase_label"] == phase and x["stage_records"] == selected
                   and (x["iteration"] == iteration or phase == "final_eval_candidate")
                   for x in raw["forwards"]), sid + " selected trajectory")
    train = [x for x in raw["forwards"] if x["phase_label"] == "train" and len(x["stage_records"]) == 12]
    _check(0 < len(train) == state["successful_train_forward_count"] == done["complete_train_count"]
           == receipt["complete_train_count"], sid + " training count")
    for rec in train:
        _check([r["stage"] for r in rec["stage_records"]] == credit.QUARTERS, sid + " training trajectory")
        _equal(sum(r["objective"] for r in rec["stage_records"]), rec["total_profit"], sid + " training profit")
    # Recompute all fiscal accounts, vehicle balance and fare-derived profits from the saved NPZs.
    profit, draw, balance, error = credit._ledger(folder, selected, index, cfg, files)
    _market(folder, sid, selected)
    for amount in (log[0]["total_profit"], choice["selected_total_profit"], index["selected_total_profit"],
                   done["actual_total_profit_yuan"], receipt["actual_profit_yuan"]):
        _equal(profit, amount, sid + " actual total")
    _equal(draw, receipt["credit_draw_yuan"], sid + " draw")
    _equal(balance, receipt["remaining_credit_yuan"], sid + " remaining credit")
    return dict(source_path=folder.relative_to(root).as_posix(), source_scenario=sid, source_batch=batch.name,
                selected_phase=phase, selected_iteration=iteration, complete_train_count=len(train), reused=False,
                credit_yuan=LIMIT, actual_profit_yuan=profit, credit_draw_yuan=draw, remaining_credit_yuan=balance,
                max_abs_matrix_profit_error_yuan=error, completion_sha256=_sha(folder / "completion.json"),
                dispatch_exit_sha256=_sha(control / f"{sid}_exit.json"), files_sha256=files), receipt


def audit(root, ids):
    """Verify any finished subset. A full release must cover the four actual dispatches and old T85."""
    root = Path(root).resolve()
    ids = list(ids)
    _check(ids and len(set(ids)) == len(ids) and set(ids) <= CASES.keys(), "requested scenarios")
    batch = root / "ParaTestResult/wt261207"
    pkg = batch / "pkg"
    manifest = _json(batch / "batch_manifest.json")
    _check(_sha(batch / "batch_manifest.json") == BATCH_SHA and manifest["id"] == batch.name
           and manifest["release"] == RELEASE and manifest["order"] == list(NEW)
           and manifest["threshold_pct"] == [v["threshold_pct"] for v in CASES.values()]
           and manifest["credit_yuan"] == LIMIT and manifest["only_varied"] == "wom_feedback_threshold"
           and manifest["pkg_manifest_sha256"] == PKG_SHA == _sha(pkg / "PACKAGE_SHA256.json")
           and manifest["dispatcher_sha256"] == DISPATCH_SHA == _sha(batch / "dispatch.py"), "batch identity")
    hashes = _json(pkg / "PACKAGE_SHA256.json")["sha256"]
    for n,h in hashes.items():
        _check(_sha(pkg / n) == h, "frozen input " + n)
    plan, ref = _json(pkg / "plan.json"), _json(pkg / "engine/g5_reference.json")
    original = batch.parent / "cr261206/pkg"
    original_hashes = _json(original / "PACKAGE_SHA256.json")["sha256"]
    engine = lambda files: {k:v for k,v in files.items() if k.startswith("engine/")}
    _check(_sha(original / "PACKAGE_SHA256.json") == credit.PKG_SHA and engine(hashes) == engine(original_hashes)
           and ref["data_sha256"] == credit.DATA_SHA == hashes["engine/data/real_data.npz"]
           and all(hashes["engine/"+n] == h for n,h in ref["source_sha256"].items())
           and plan["model"] == _json(original / "plan.json")["model"], "same engine and demand as C1200")
    _check(plan["release"] == RELEASE and plan["scenarios"] == [CASES[s] for s in NEW]
           and plan["tables"]["threshold"] == [dict(value=v["threshold_pct"],scenario=s) for s,v in CASES.items()]
           and plan["reuse"] == {BASE:manifest["reused_baseline"]}, "treatment plan")
    checked, receipts = {}, {}
    for sid in ids:
        if sid == BASE:
            entry = _baseline(root,manifest["reused_baseline"])
        else:
            entry, receipts[sid] = _new_case(root,batch,sid,ref,hashes)
        checked[sid] = dict(entry, **CASES[sid])
    full = set(ids) == set(CASES)
    if full:
        end = _json(batch / "batch_exit.json")
        _check(end["all_completed"] is True and end["scenarios"] == [receipts[s] for s in NEW],
               "new worker receipts and batch exit")
    return dict(status="verified", batch_id=batch.name, release=RELEASE, scenario_count=len(ids),
                quarter_count=len(ids)*12, batch_exit_verified=full, package_sha256=PKG_SHA,
                batch_manifest_sha256=BATCH_SHA, data_sha256=credit.DATA_SHA,
                scenarios=checked, solver_called=False, checkpoints_read_as_bytes_only=True)
