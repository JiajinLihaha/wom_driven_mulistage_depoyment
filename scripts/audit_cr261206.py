"""Read-only audit for the local five-credit study. Never imports the training engine."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np


LIMITS = {f"C{x}": x * 10_000 for x in (400, 600, 800, 1000, 1200)}
RELEASE = "local_credit5_cr261206"
PKG_SHA = "f6d34d6e15614adc2ef4053e090e8f9f3a774674f441711e502c581ec03311d8"
DISPATCH_SHA = "673e1469ac5d6b9680089e62e24af514c49a36354241474c3ad86257448055e1"
DATA_SHA = "17bdefdb7caa00d2242821b66b9a483fa9ef7d7b3d22761cdf8452614dafdc44"
QUARTERS = list(range(12))


def _check(condition, label):
    if not condition:
        raise ValueError(f"cr261206 verification failed: {label}")


def _equal(amount, expected, label, tolerance=.01):
    _check(math.isfinite(amount) and math.isfinite(expected)
           and math.isclose(amount, expected, abs_tol=tolerance, rel_tol=0),
           f"{label}: {amount} vs {expected}")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _matrix(path, item, row, cfg):
    """Reconstruct the selected quarterly objective from flow, fare and lease records."""
    label = str(path)
    z = row["stage"]
    shape = (cfg["N_REGIONS"], cfg["N_REGIONS"], cfg["T_PERIODS"])
    _check(item["stage"] == z and item["size_bytes"] == path.stat().st_size
           and tuple(item["matrix_shape"]) == shape, label + " index")
    with np.load(path, allow_pickle=False) as data:
        _check(int(data["stage_idx"].item()) == z and bool(data["wom_feedback_enabled"].item())
               and str(data["model_variant"].item()) == cfg["MODEL_VARIANT"], label + " identity")
        prices, od, potential = data["prices"], data["od"], data["potential_demand"]
        flow, meta, ids = data["flows"], data["arc_meta"], data["arc_ids"]
    _check(prices.shape == od.shape == potential.shape == shape
           and meta.shape == (item["arc_count"], 6) and flow.shape == ids.shape == (len(meta),)
           and np.array_equal(meta[:, 0], ids) and len(np.unique(ids)) == len(ids),
           label + " dimensions and arc IDs")
    _check(all(np.isfinite(a).all() and a.min() >= -1e-6 for a in (prices, od, potential, flow)),
           label + " finite and nonnegative values")
    kind = meta[:, 1]
    _check(np.isin(kind, np.arange(6)).all(), label + " arc types")
    for code in (4, 5):
        _check(np.array_equal(np.sort(meta[kind == code, 2]), np.arange(shape[0])), label + " region IDs")
    start, end = (np.bincount(meta[kind == code, 2], weights=flow[kind == code], minlength=shape[0])
                  for code in (4, 5))
    _check(np.allclose(start, end, atol=1e-5, rtol=0), label + " regional daily balance")
    _equal(float(start.sum()), row["fleet_size"], label + " fleet")
    service, move = kind == 0, kind == 1
    keys = tuple(meta[service, 2:5].T)
    _check(all(np.all((k >= 0) & (k < n)) for k, n in zip(keys, shape)), label + " service indices")
    volumes = flow[service]
    fares = prices[keys]
    _check(np.all(volumes <= od[keys] + 1e-5), label + " service exceeds OD")
    _equal(float(od.sum()), row["total_demand"], label + " demand")
    served = float(volumes.sum())
    _equal(served, row["total_served"], label + " served")
    _equal(float(fares @ volumes) / served if served > 1e-9 else 0,
           row["avg_price"], label + " service-weighted price", 1e-6)
    duration = meta[:, 5] - meta[:, 4]
    revenue = float(duration[service] @ (fares * volumes))
    relocation = float(duration[move] @ flow[move])
    travel = float(duration[service] @ volumes) + relocation
    energy = cfg["ENERGY_PER_PERIOD"] * cfg["ELECTRICITY_COST"] * travel
    operating = cfg["DAYS_PER_STAGE"] * (revenue - cfg["C_A"] * relocation - energy)
    _equal(operating, row["operating_profit_before_lease"], label + " operating profit")
    delta = operating - row["total_lease_cost"] - row["objective"]
    _equal(delta, 0, label + " actual profit")
    return abs(delta)


def _ledger(folder, rows, index, cfg, hashes):
    limit = cfg["ADP_CREDIT_LIMIT"]
    cash = principal = fleet = profit = wom = other = 0
    errors = []
    _check([r["stage"] for r in rows] == QUARTERS and len(index["stages"]) == 12,
           folder.name + " 12 selected quarters")
    _check(index["arc_meta_columns"] == ["arc_id", "arc_type_code", "origin_index0", "dest_index0",
                                       "departure_index0", "arrival_index0"]
           and index["arc_type_codes"] == dict(enumerated_types()), folder.name + " network schema")
    for z, (row, item) in enumerate(zip(rows, index["stages"])):
        label = f"{folder.name} Q{z+1} "
        filename = f"selected_capsules/q{z+1:02d}.npz"
        _check(item["capsule_file"] == filename and item["sha256"] == hashes[filename], label + " source")
        errors.append(_matrix(folder / filename, item, row, cfg))
        _check(row["financing_version"] == cfg["FUNDING_TIMING_VERSION"]
               and row["fleet_size"] >= int(z == 0) and row["r_new"] >= 0
               and 0 <= row["r_cont"] <= fleet, label + " lease feasibility")
        rent = (row["r_new"] + row["r_cont"] * cfg["LEASE_RENEWAL_RATE"]) * cfg["C_LEASE_BASE"] * cfg["DAYS_PER_STAGE"]
        draw = max(0., rent - cash)
        op_draw = max(0., -(cash + draw + row["objective"]))
        _check(min(row["total_served"], row["total_unmet"]) >= -1e-5, label + " service counts")
        for k, expected in {
            "total_lease_cost": rent, "fleet_size": row["r_new"] + row["r_cont"],
            "delta_fleet": row["fleet_size"] - fleet, "cash_before": cash,
            "remaining_credit_before": limit - principal, "outstanding_principal_before": principal,
            "budget": cash + limit - principal, "lease_draw": draw, "cash_after_lease": cash + draw - rent,
            "operating_draw": op_draw, "credit_draw": draw + op_draw, "interest_paid": 0.,
            "loan_annual_interest_rate": 0., "cumulative_interest_paid": 0.,
            "profit_before_interest": row["objective"], "total_demand": row["total_served"] + row["total_unmet"]
        }.items():
            _equal(row[k], expected, label + k)
        _equal(row["wom_pre"], wom, label + "own WOM", 1e-6)
        _equal(row["wom_o_pre"], other, label + "competitor WOM", 1e-6)
        feedback = (cfg["LAMBDA_1"] * row["total_served"] - cfg["LAMBDA_2"] * row["total_unmet"]) / row["kappa"]
        _equal(row["wom_post"], (1 - cfg["WOM_DECAY_RATE"]) * wom + feedback, label + "feedback", 1e-5)
        fleet, wom, other = row["fleet_size"], row["wom_post"], row["wom_o_post"]
        profit += row["objective"]
        principal += draw + op_draw
        cash += row["objective"] + draw + op_draw
        _check(min(limit - principal, cash, row["cash_after_lease"]) >= -.01, label + "funding feasibility")
        for k, expected in {"cash_after": cash, "outstanding_principal_after": principal,
                            "cumulative_credit_draw": principal, "remaining_credit_after": limit - principal}.items():
            _equal(row[k], expected, label + k)
        _equal(row["cash_after"] - row["outstanding_principal_after"], profit, label + "net cash")
    return profit, principal, limit - principal, max(errors)


def enumerated_types():
    return ((str(n), label) for n, label in enumerate(("service", "rebalance", "wait", "charge", "source", "sink")))


def _one(root, batch, sid, row, ref, source_hashes):
    folder = batch / sid
    control = batch / "dispatch"
    launch, intent, receipt = (_json(control / f"{sid}_{name}.json") for name in ("launch", "intent", "exit"))
    done = _json(folder / "completion.json")
    hashes = done["files_sha256"]
    required = {"run_manifest.json", "run_state.json", "run_stage_records.json", "adp_best_policy.pkl",
                "adp_greedy_policy.pkl", "selected_capsules/index.json",
                *(f"selected_capsules/q{i:02d}.npz" for i in range(1, 13))}
    _check(set(hashes) == required, sid + " results manifest")
    for name in sorted(required):
        _check(_sha(folder / name) == hashes[name], sid + " checksum " + name)
    _check(done["run_manifest_sha256"] == hashes["run_manifest.json"] and
           done["checkpoint_sha256"] == hashes["adp_best_policy.pkl"], sid + " checkpoint digest")
    state, manifest, records, index = (_json(folder / n) for n in
        ("run_state.json","run_manifest.json","run_stage_records.json","selected_capsules/index.json"))
    argv = [str(batch / "pkg/scenario_worker.py"), "--scenario", sid, "--out", str(folder)]
    _check(launch["scenario"] == intent["scenario"] == receipt["scenario"] == done["scenario_id"] == sid
           and launch["argv"] == intent["argv"] == argv and launch["pid"] == state["pid"]
           and receipt["ok"] is True and receipt["returncode"] in (0, None)
           and receipt["credit_yuan"] == LIMITS[sid] and state["has_complete_selected_policy"]
           and state["status"] == done["status"] == "completed" and state["phase"] == "finished"
           and state["finished_at_utc"] == done["finished_at_utc"]
           and all(done[k] == v for k, v in row.items()), sid + " launch, exit and training status")
    cfg = dict(ref["configuration"], ADP_CREDIT_LIMIT=LIMITS[sid])
    scene = dict(ref["scenario"], id=sid, credit_limit=LIMITS[sid], run_directory=str(folder),
                 threshold_pct=85, lambda_1=3, lambda_2=17)
    portable = {Path(k).name: source_hashes[k] for k in
                ("plan.json", "engine/g5_reference.json", "scenario_worker.py", "worker_support.py")}
    _check(manifest["batch_id"] == RELEASE and manifest["configuration"] == cfg
           and manifest["scenario"] == scene and manifest["portable_sha256"] == portable
           and all(manifest[k] == v for k, v in ref.items() if k not in ("configuration", "scenario")),
           sid + " effective frozen model configuration")
    ident = {k: manifest[k] for k in ("batch_id","scenario","configuration","source_sha256","data_sha256","model_profile")}
    _check(index["experiment_identity"] == ident and index["data_sha256"] == DATA_SHA,
           sid + " quarterly files identity")
    choice = records["selection"]
    _check(choice == state["final_policy_selection"] and choice["financing"]["credit_limit"] == LIMITS[sid]
           and all(choice[k] == obj[k] for obj in (index, done, receipt)
                   for k in ("selected_iteration", "selected_phase")), sid + " selected policy identity")
    selected = records["final_selected"]
    phase, iteration = choice["selected_phase"], choice["selected_iteration"]
    forwards = records["forwards"]
    matches = [x for x in records["logs"] if x["phase_label"] == phase and x["iteration"] == iteration]
    _check(len(matches) == 1 and matches[0]["stage_records"] == selected
           and any(x["phase_label"] == phase and x["stage_records"] == selected
                   and (x["iteration"] == iteration or phase == "final_eval_candidate") for x in forwards),
           sid + " selected iteration source")
    count = sum(1 for x in forwards if x["phase_label"] == "train" and len(x["stage_records"]) == 12)
    _check(count > 0 and count == state["successful_train_forward_count"] == done["complete_train_count"]
           == receipt["complete_train_count"], sid + " training count")
    profit, draw, balance, error = _ledger(folder, selected, index, cfg, hashes)
    for amount in (matches[0]["total_profit"], choice["selected_total_profit"], index["selected_total_profit"],
                   done["actual_total_profit_yuan"], receipt["actual_profit_yuan"]):
        _equal(profit, amount, sid + " selected total")
    _equal(draw, receipt["credit_draw_yuan"], sid + " draw")
    _equal(balance, receipt["remaining_credit_yuan"], sid + " balance")
    return dict(source_path=folder.relative_to(root).as_posix(), selected_phase=phase, selected_iteration=iteration,
                complete_train_count=count, credit_yuan=LIMITS[sid], actual_profit_yuan=profit, credit_draw_yuan=draw,
                remaining_credit_yuan=balance, max_abs_matrix_profit_error_yuan=error,
                completion_sha256=_sha(folder / "completion.json"), dispatch_exit_sha256=_sha(control / f"{sid}_exit.json"),
                files_sha256=hashes), receipt


def audit(root, ids):
    """Audit only finished scenarios. A five-case release also requires a successful batch exit."""
    root = Path(root).resolve()
    ids = list(ids)
    _check(ids and len(set(ids)) == len(ids) and set(ids) <= LIMITS.keys(), "requested scenarios")
    batch = root / "ParaTestResult/cr261206"
    pkg = batch / "pkg"
    manifest = _json(batch / "batch_manifest.json")
    _check(manifest["id"] == batch.name and manifest["release"] == RELEASE and manifest["order"] == list(LIMITS)
           and manifest["credit_limits_yuan"] == list(LIMITS.values()) and manifest["only_varied"] == "credit_limit"
           and manifest["pkg_manifest_sha256"] == PKG_SHA == _sha(pkg / "PACKAGE_SHA256.json")
           and manifest["dispatcher_sha256"] == DISPATCH_SHA == _sha(batch / "dispatch.py"), "batch identity")
    source_hashes = _json(pkg / "PACKAGE_SHA256.json")["sha256"]
    for name, expected in source_hashes.items():
        _check(_sha(pkg / name) == expected, "frozen input " + name)
    ref = _json(pkg / "engine/g5_reference.json")
    plan = _json(pkg / "plan.json")
    cases = {k:dict(id=k, credit_yuan=v, price=10, threshold_pct=85, lambda_1=3, lambda_2=17) for k,v in LIMITS.items()}
    _check(plan["release"] == RELEASE and plan["scenarios"] == list(cases.values())
           and ref["data_sha256"] == DATA_SHA == source_hashes["engine/data/real_data.npz"]
           and all(source_hashes["engine/"+n] == h for n,h in ref["source_sha256"].items()),
           "frozen scientific sources and credit levels")
    checked, receipts = {}, {}
    for sid in ids:
        checked[sid], receipts[sid] = _one(root, batch, sid, cases[sid], ref, source_hashes)
    full = set(ids) == set(LIMITS)
    if full:
        end = _json(batch / "batch_exit.json")
        _check(end["all_completed"] is True and end["scenarios"] == [receipts[s] for s in LIMITS],
               "batch exit and individual receipts")
    return dict(status="verified", batch_id=batch.name, release=RELEASE, scenario_count=len(ids),
                quarter_count=len(ids) * 12, batch_exit_verified=full, package_sha256=PKG_SHA,
                batch_manifest_sha256=_sha(batch / "batch_manifest.json"), data_sha256=DATA_SHA,
                scenarios=checked, solver_called=False, checkpoints_read_as_bytes_only=True)
