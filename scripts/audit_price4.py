"""Read-only cross-machine verification for the five competitor-price scenarios."""
from __future__ import annotations

import csv
import math
from pathlib import Path, PureWindowsPath

if __package__:
    from .audit_cr261206 import _json, _ledger, _sha
else:
    from audit_cr261206 import _json, _ledger, _sha


PRICES = {f"P{x}": x for x in (6, 8, 10, 12, 14)}
FILES = ("run_manifest.json", "run_state.json", "run_stage_records.json",
         "adp_best_policy.pkl", "adp_greedy_policy.pkl", "selected_capsules/index.json",
         *(f"selected_capsules/q{n:02d}.npz" for n in range(1, 13)))
PKG_SHA = "99d7115ff43c370925399ae7cba68b0e889ccabc6745c92261fd92523a62275d"


def check(condition, label):
    if not condition:
        raise ValueError(f"price sensitivity verification failed: {label}")


def equal(value, expected, label, tol=.01):
    check(math.isclose(float(value), float(expected), rel_tol=0, abs_tol=tol),
          f"{label} ({value} vs {expected})")


def audit(root, sources):
    """Return a JSON-serializable audit; raise on missing runs or inconsistent results.

    PKL files are opaque byte streams for checksum purposes. Only the local audit
    library is imported and numerical arrays are read with allow_pickle=False.
    """
    root = Path(root).resolve()
    check(set(sources) == set(PRICES), "required five prices")
    sources = {k: Path(v).resolve(strict=True) for k, v in sources.items()}
    e1 = root / "Latest_Result/experiments_1"
    provfile = e1 / "provenance/selected_policy_sources.json"
    totalsfile = e1 / "tables/01_scenario_totals.csv"
    with totalsfile.open(encoding="utf-8-sig", newline="") as f:
        [published] = [x for x in csv.DictReader(f) if x["scenario_id"] == "ADP_ON"]
    [base] = [x for x in _json(provfile)["scenarios"] if x["scenario_id"] == "ADP_ON"]
    local = sources["P10"]
    check(local == (root / base["case_directory"]).resolve() and base["selected_section"] == "final_selected",
          "P10 experiment 1 selected archive source")
    for key, file in (("stage_records", FILES[2]), ("selected_policy", FILES[3]), ("matrix_source", FILES[5])):
        check((root / base[key]).resolve() == local / file, "P10 archive source " + key)
    baseline = _json(local / FILES[0])
    pkg = root / "AEV_Sensitivity_13"
    check(_sha(pkg / "PACKAGE_SHA256.json") == PKG_SHA, "released package manifest")
    files = _json(pkg / "PACKAGE_SHA256.json")["sha256"]
    for name, digest in files.items():
        check(_sha(pkg / name) == digest, "released package file " + name)
    ref = _json(pkg / "engine/g5_reference.json")
    checks = {Path(name).name: files[name] for name in ("plan.json", "engine/g5_reference.json",
                                                        "scenario_worker.py", "worker_support.py")}
    check(_sha(local / FILES[0]) == ref["provenance"]["g5_run_manifest_sha256"], "released reference P10")
    for key in ("data_sha256", "runner_sha256", "source_xlsx_sha256", "configuration", "vfa_version",
                "daily_fleet_balance_version", "model_profile", "model_variant", "wom_feedback_enabled",
                "financing", "financing_profile", "profit_reporting_version", "selection_metric", "vfa_variant"):
        check(baseline[key] == ref[key], "portable vs local reference " + key)
    check(_sha(Path(baseline["data_file"])) == files["engine/data/real_data.npz"] == baseline["data_sha256"]
          and baseline["runner_sha256"] == files["engine/run_baseline_budgeted.py"], "data and runner hashes")
    different_core_files = []
    for name, digest in ref["source_sha256"].items():
        check(files["engine/" + name] == digest and
              _sha(Path(baseline["source_dir"]) / name) == baseline["source_sha256"][name], "core " + name)
        if digest != baseline["source_sha256"][name]:
            different_core_files.append(name)
    check(different_core_files == ["config.py"], "declared portable config adapter")
    expected = ref["configuration"]
    check((expected["ADP_CREDIT_LIMIT"], expected["P_O"], expected["LAMBDA_1"], expected["LAMBDA_2"]) ==
          (30000000, 10, 3, 17) and ref["wom_feedback_enabled"] and ref["vfa_variant"] == "single_demand",
          "common experiment design")
    verified = {}
    for sid, price in PRICES.items():
        folder = sources[sid]
        hashes = {name: _sha(folder / name) for name in FILES}
        m, state, records, index = (_json(folder / FILES[i]) for i in (0, 1, 2, 5))
        cfg = m["configuration"]
        check(cfg == dict(expected, P_O=price) and m["scenario"]["p_o"] == price and
              m["scenario"]["credit_limit"] == 30000000, sid + " effective study settings")
        identity = {k: m[k] for k in ("batch_id", "scenario", "configuration", "source_sha256", "data_sha256", "model_profile")}
        check(index["experiment_identity"] == identity and index["data_sha256"] == m["data_sha256"], sid + " capsule identity")
        check(state["status"] == "completed" and state["phase"] == "finished" and state["has_complete_selected_policy"],
              sid + " completed run")
        choice, rows = records["selection"], records["final_selected"]
        phase, it = choice["selected_phase"], choice["selected_iteration"]
        check(choice == state["final_policy_selection"] and phase == "train" and choice["reevaluation_status"] == "completed"
              and choice["financing"]["credit_limit"] == 30000000 and index["selected_iteration"] == it
              and index["selected_phase"] == phase, sid + " selected policy")
        [entry] = [x for x in records["logs"] if x["phase_label"] == phase and x["iteration"] == it]
        trains = [x for x in records["forwards"] if x["phase_label"] == "train" and
                  [y["stage"] for y in x["stage_records"]] == list(range(12))]
        [training] = [x for x in trains if x["iteration"] == it]
        count = len(trains)
        check(count == state["successful_train_forward_count"] and entry["stage_records"] == rows == training["stage_records"],
              sid + " complete selected training forward")
        profit, draw, balance, err = _ledger(folder, rows, index, cfg, hashes)
        for value in (entry["total_profit"], choice["selected_total_profit"], choice["reevaluated_total_profit"],
                      index["selected_total_profit"], state["best"]["total_profit"]):
            equal(value, profit, sid + " selected trajectory total")
        serv, dem = (sum(x[k] for x in rows) for k in ("total_served", "total_demand"))
        weighted = sum(x["avg_price"] * x["total_served"] for x in rows) / serv
        if sid == "P10":
            proof = base["stage_source_fingerprints"]
            for key, name in (("run_manifest_sha256", FILES[0]), ("checkpoint_sha256", FILES[3]),
                              ("capsule_index_sha256", FILES[5]), ("run_stage_records_sha256", FILES[2])):
                check(proof[key] == hashes[name], sid + " experiment 1 fingerprint " + key)
            check(base["selected_iteration"] == proof["selected_iteration"] == it and proof["policy_source"] == phase
                  and proof["complete_train_iterations"] == count, sid + " experiment 1 selection")
            for key, value in {"credit_limit_yuan":30000000, "competitor_price":10, "actual_total_profit_yuan":profit,
                               "cumulative_draw_yuan":draw, "final_credit_left_yuan":balance,
                               "representative_days_demand":dem, "representative_days_served":serv,
                               "served_weighted_price_yuan_per_15min":weighted, "service_rate":serv/dem}.items():
                equal(published[key], value, sid + " experiment 1 table " + key, 1e-6)
            receiptfile = folder / "worker_exit.json"
            receipt = _json(receiptfile)
            check(receipt["run_manifest_sha256"] == hashes[FILES[0]] and receipt["returncode"] == 0
                  and receipt["pid"] == state["pid"], sid + " completed local worker")
            proof_info = dict(origin="experiment_1_ADP_ON", experiment_1_provenance_sha256=_sha(provfile),
                              experiment_1_totals_sha256=_sha(totalsfile), worker_exit_sha256=_sha(receiptfile))
        else:
            scene = dict(ref["scenario"], id=sid, p_o=price, threshold_pct=85, lambda_1=3, lambda_2=17,
                         run_directory=m["scenario"]["run_directory"])
            check(m["scenario"] == scene and PureWindowsPath(scene["run_directory"]).name == sid and
                  all(m[k] == v for k, v in ref.items() if k not in ("configuration", "scenario")) and
                  m["batch_id"] == "sensitivity13_20261204" and m["portable_sha256"] == checks, sid + " release reference")
            donefile = folder / "completion.json"
            done = _json(donefile)
            check(done["files_sha256"] == hashes and done["run_manifest_sha256"] == hashes[FILES[0]] and
                  done["checkpoint_sha256"] == hashes[FILES[3]], sid + " complete file manifest")
            check(done["status"] == "completed" and done["scenario_id"] == done["id"] == sid and
                  (done["price"], done["credit_yuan"], done["threshold_pct"], done["lambda_1"], done["lambda_2"]) ==
                  (price, 30000000, 85, 3, 17) and done["complete_train_count"] == count and
                  done["selected_iteration"] == it and done["selected_phase"] == phase and
                  state["finished_at_utc"] == done["finished_at_utc"], sid + " completed external training")
            equal(done["actual_total_profit_yuan"], profit, sid + " completion total")
            launcher = folder.parent / "_launcher"
            receiptfile = launcher / (sid + ".exit.json")
            receipt = _json(receiptfile)
            rid = receipt["run_id"]
            check(isinstance(rid, str) and all(c.isascii() and (c.isalnum() or c == "_") for c in rid)
                  and receipt["scenario_id"] == sid and receipt["status"] == "completed" and receipt["returncode"] == 0,
                  sid + " external worker exit")
            envfile = launcher / (rid + ".json")
            env = _json(envfile)
            check(env["release"] == m["batch_id"] and env["package_sha256"] == PKG_SHA and env["verified_files"] == len(files),
                  sid + " launcher package receipt")
            proof_info = dict(origin="external", completion_sha256=_sha(donefile), worker_exit_sha256=_sha(receiptfile),
                              launcher_sha256=_sha(envfile), launcher_run_id=rid,
                              external_environment={k: env[k] for k in ("host","system","python_version","gurobi_version",
                                                                        "max_workers","threads_per_worker","blas_threads_per_worker")})
        verified[sid] = dict(source_path=str(folder), competitor_price=price, credit_yuan=30000000,
                             selected_phase=phase, selected_iteration=it, complete_train_count=count,
                             actual_profit_yuan=profit, credit_draw_yuan=draw, remaining_credit_yuan=balance,
                             representative_days_demand=dem, representative_days_served=serv, service_rate=serv/dem,
                             price_wavg=weighted, max_abs_matrix_profit_error_yuan=err,
                             files_sha256=hashes, **proof_info)
    for case in verified.values():
        case["actual_profit_difference_vs_P10_yuan"] = case["actual_profit_yuan"] - verified["P10"]["actual_profit_yuan"]
    return dict(verified=True, scenarios=verified, varied_configuration_fields=["P_O"], training_version=ref["vfa_version"],
                data_sha256=ref["data_sha256"], source_xlsx_sha256=ref["source_xlsx_sha256"],
                runner_sha256=ref["runner_sha256"], portable_package_sha256=PKG_SHA,
                portable_vs_P10_differences=dict(core_source_files=different_core_files,
                    configuration_adapter=ref["provenance"]["config_change"],
                    local_demand_manifest_sha256=baseline["demand_manifest_sha256"],
                    portable_demand_manifest_sha256=ref["demand_manifest_sha256"]))
