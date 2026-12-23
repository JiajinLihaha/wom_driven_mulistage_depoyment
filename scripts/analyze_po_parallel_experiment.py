"""Read-only verification of four ADP competitor-price scenarios at 5000万元.

No optimizer, project research module, or pickle loader is imported. The saved
baseline analyzer is reused for rollout/projection diagnostics, not as a
historical-price comparison or a substitute for exact trajectory validation.
"""
from __future__ import annotations

import argparse
import ast
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys

PRICES = (6, 8, 12, 14)
CREDIT = 50_000_000.
FINANCING = {"funding_timing_version": "lease_upfront_interest_v1", "loan_annual_interest_rate": .03,
             "loan_periods_per_year": 4, "loan_period_interest_rate": .0075, "gamma": .99}


def _logical(path):
    value = os.fspath(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    return Path(value).resolve()


def _fs(path):
    value = str(_logical(path))
    if os.name == "nt":
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def _reference():
    directory = _logical(__file__).parent
    filename = "baseline_analysis_reference.py" if directory.name in ("tools", "tool_snapshot") else "analyze_baseline_run.py"
    path = directory / filename
    if not _fs(path).is_file():
        raise FileNotFoundError("Missing frozen baseline analysis reference: " + str(path))
    spec = importlib.util.spec_from_file_location("_po_parallel_analysis_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reference = _reference()


def _read(path):
    return json.loads(_fs(path).read_text(encoding="utf-8-sig"))


def _sha(path):
    digest = hashlib.sha256()
    with _fs(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _number(value, label):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("Nonfinite " + label)
    return result


def _equal(actual, expected, label):
    if not math.isclose(_number(actual, label), _number(expected, label), abs_tol=.001, rel_tol=1e-10):
        raise ValueError(label + " differs from saved scenario/ledger")


def _child(directory, path):
    path = Path(path)
    path = _logical(path if path.is_absolute() else directory / path)
    if not path.is_relative_to(_logical(directory)):
        raise ValueError("Artifact path escaped its scenario/batch")
    return path


def _capture(path, sources):
    path = _logical(path)
    sources[str(path)] = _sha(path)
    return sources[str(path)]


def _validate_profile(value):
    version = value.get("funding_timing_version", value.get("financing_version"))
    if version not in (FINANCING["funding_timing_version"], "lease_upfront_no_interest_v1"):
        raise ValueError("Saved financing version differs")
    expected_profile = dict(FINANCING)
    if version == "lease_upfront_no_interest_v1":
        expected_profile.update(loan_annual_interest_rate=0., loan_period_interest_rate=0.)
    for key, expected in expected_profile.items():
        if key != "funding_timing_version":
            _equal(value.get(key, value.get("value_function_gamma") if key == "gamma" else None), expected, "saved financing " + key)


def _validate_batch(batch, plan, sources):
    prices = sorted((s["name"], float(s["p_o"]), float(s["credit_limit"])) for s in plan["scenarios"])
    if prices != sorted((f"po_{price}", float(price), CREDIT) for price in PRICES):
        raise ValueError("Batch is not the authorized po6/8/12/14 at 5000万元")
    root = _child(batch, plan["source_dir"])
    for name, digest in plan["source_sha256"].items():
        if _capture(_child(root, name), sources) != digest:
            raise ValueError("Shared frozen source hash differs: " + name)
    if _capture(_child(batch, plan["data_file"]), sources) != plan["data_sha256"]:
        raise ValueError("Shared frozen data hash differs")
    reference_digest = None
    for name, digest in plan.get("dependencies_sha256", {}).items():
        if _capture(_child(batch, name), sources) != digest:
            raise ValueError("Frozen analysis/control dependency differs: " + name)
        if Path(name).name == "baseline_analysis_reference.py":
            reference_digest = digest
    if reference_digest is None or _sha(reference.__file__) != reference_digest:
        raise ValueError("Loaded baseline analysis reference is not authenticated")
    _validate_profile(plan["financing"])
    configurations = plan["scenario_configuration"]
    normalized = []
    for scene in plan["scenarios"]:
        config = configurations[scene["name"]]
        if scene.get("configuration", config) != config:
            raise ValueError("Scenario configuration mapping differs")
        rate = 0. if plan["financing"].get("funding_timing_version") == "lease_upfront_no_interest_v1" else .0075
        for key, value in (("P_O", scene["p_o"]), ("ADP_CREDIT_LIMIT", CREDIT), ("N_STAGES", 12),
                           ("GAMMA", .99), ("LOAN_ANNUAL_INTEREST_RATE", rate * 4), ("LOAN_PERIOD_INTEREST_RATE", rate)):
            _equal(config[key], value, "frozen configuration " + key)
        normalized.append({key: value for key, value in config.items()
                           if key not in ("P_O", "ADP_OUTPUT_DIR", "ADP_FILE_PREFIX")})
    if any(config != normalized[0] for config in normalized[1:]):
        raise ValueError("Research/solver parameters differ beyond competitor price")


def _records(entry, profile):
    rows = entry.get("stage_records", [])
    if len(rows) != 12 or [r.get("stage") for r in rows] != list(range(12)):
        raise ValueError("Forward is not twelve ordered exact quarters")
    _equal(rows[0]["cash_before"], 0, "initial cash")
    _equal(rows[0]["outstanding_principal_before"], 0, "initial principal")
    _equal(rows[0]["remaining_credit_before"], CREDIT, "initial unused credit")
    own, rival, previous_fleet = 0., 0., 0.
    for i, row in enumerate(rows):
        fleet = _number(row["fleet_size"], "fleet")
        if fleet != int(fleet) or fleet < (1 if i == 0 else 0):
            raise ValueError("Invalid positive initial/subsequent fleet")
        _equal(row["wom_pre"], own, "own WOM continuity")
        _equal(row["wom_o_pre"], rival, "rival WOM continuity")
        own, rival = _number(row["wom_post"], "own WOM"), _number(row["wom_o_post"], "rival WOM")
        demand, served, unmet = (_number(row[name], name) for name in ("total_demand", "total_served", "total_unmet"))
        if min(demand, served, unmet) < 0:
            raise ValueError("Negative representative-day counts")
        _equal(demand, served + unmet, "demand identity")
        _number(row["avg_price"], "service-flow-weighted price")
        renewed, new = _number(row["r_cont"], "renewal"), _number(row["r_new"], "new leases")
        if min(renewed, new) < 0 or renewed > previous_fleet + .001:
            raise ValueError("Invalid leasing composition")
        _equal(renewed + new, fleet, "fleet leasing composition")
        _equal(row["total_lease_cost"], 90 * (240 * renewed + 300 * new), "lease cost")
        previous_fleet = fleet
        for name in ("cash_before", "remaining_credit_before", "outstanding_principal_before", "budget", "cash_after_lease",
                     "cash_after", "remaining_credit_after", "outstanding_principal_after", "credit_draw", "lease_draw", "operating_draw",
                     "interest_paid", "profit_before_interest", "operating_profit_before_lease", "objective"):
            _number(row[name], name)
        _equal(row["objective"], row["profit_before_interest"] - row["interest_paid"], "actual profit after interest")
        _equal(row["profit_before_interest"], row["operating_profit_before_lease"] - row["total_lease_cost"], "actual profit after rent")
    normalized = reference.scalar_record(entry, 12, .99, CREDIT, "authenticated_atomic_forward", profile)
    if not normalized or not normalized.get("funding") or not normalized["funding"].get("recorded_financing_checks_passed"):
        raise ValueError("Exact forward funding reconciliation failed")
    if abs(normalized["reported_sum_difference"]) > .001:
        raise ValueError("Reported forward total differs from quarter profits")
    return normalized


def _drawdown(profits):
    peak, maximum = profits[0], 0.
    for value in profits:
        peak = max(peak, value)
        maximum = max(maximum, peak - value)
    return maximum


def _vf_evidence(path, rows, updates, selected_iteration):
    """Read rounded saved text; do not unpickle a policy or assert sample completeness."""
    if not _fs(path).is_file():
        return {"available": False, "selected_active_bins_full_samples_certified": False, "tail_extrapolation": None}
    stages, stage = {}, None
    for line in _fs(path).read_text(encoding="utf-8-sig").splitlines():
        match = re.match(r"=== 阶段 (\d+)", line)
        if match:
            stage = int(match[1]); stages.setdefault(stage, {})
        match = re.search(r"\[ω=(\d+)\] 断点范围: \[([^,]+), ([^\]]+)\].*已真实初始化: (True|False)", line)
        if match and stage is not None:
            stages[stage][int(match[1])] = {"minimum": float(match[2]), "maximum": float(match[3]), "initialized": match[4] == "True"}
    evidence = []
    for row in rows:
        stage, omega = row["stage"], row.get("wom_bin")
        vf = stages.get(stage, {}).get(omega)
        refresh = [change for batch in updates if batch.get("iteration", float("inf")) < selected_iteration
                   for change in batch.get("updates", []) if change.get("stage") == stage and change.get("omega") == omega]
        evidence.append({"quarter": stage + 1, "recorded_wom_bin": omega, "fleet": row["fleet_size"], "saved_grid": vf,
                         "tail_extrapolation_observed": row["fleet_size"] > vf["maximum"] + .01 if vf else None,
                         "successful_local_refreshes_before_selected_forward": len(refresh),
                         "initialized_flag_is_not_full_rollout_sample_proof": True})
    observed = [e["tail_extrapolation_observed"] for e in evidence if e["tail_extrapolation_observed"] is not None]
    return {"available": True, "tail_extrapolation": any(observed) if observed else None, "quarter_evidence": evidence,
            "selected_active_bins_full_samples_certified": False,
            "notes": "Saved VF text is rounded; selected bin uses the exact recorded index. Initialization/terminal coverage cannot certify full targets for an earlier selected forward. No pickle loaded."}


def _scene(batch, plan, scene, sources):
    name, price = scene["name"], float(scene["p_o"])
    run = batch / name
    manifest = _read(run / "run_manifest.json")
    _capture(run / "run_manifest.json", sources)
    if manifest["scenario"]["name"] != name:
        raise ValueError("Saved scene name differs")
    _equal(manifest["scenario"]["p_o"], price, "saved competitor price")
    _equal(manifest["scenario"]["credit_limit"], CREDIT, "saved credit")
    expected = plan["scenario_configuration"][name]
    if manifest.get("configuration") != expected or manifest["source_sha256"] != plan["source_sha256"] or manifest["data_sha256"] != plan["data_sha256"]:
        raise ValueError("Saved scenario configuration/source/data differs from frozen batch")
    if _logical(manifest["source_dir"]) != _logical(plan["source_dir"]) or _logical(manifest["data_file"]) != _logical(plan["data_file"]):
        raise ValueError("Saved source/data path differs from this batch")
    _validate_profile(manifest["financing"])
    state = _read(run / "run_state.json")
    _capture(run / "run_state.json", sources)
    selected_dir = _child(run, state.get("selected_results_dir") or run)
    if not _fs(selected_dir).is_dir():
        raise ValueError("Selected-results directory is not present")
    for directory in set((run, selected_dir)):
        for filename in ("run_stage_records.json", "scenario_result.json", "scenario_result_error.json", "adp_config.txt", "adp_financing_config.json",
                         "adp_funding_summary.json", "adp_policy_selection.json", "adp_rollout_training_diagnostics.json", "adp_rollout_all_stages.csv",
                         "adp_value_functions.txt", "adp_value_functions_final.txt", "adp_training_log.xlsx", "adp_best_policy.pkl"):
            if _fs(directory / filename).is_file():
                _capture(directory / filename, sources)
    configuration = reference.read_config(_fs(selected_dir / "adp_config.txt"), [])
    if not configuration:
        configuration = reference.read_config(_fs(run / "adp_config.txt"), [])
    for key, value in expected.items():
        if key not in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX") and configuration.get(key) != value:
            raise ValueError("Saved runtime configuration differs: " + key)
    actual_finance = _read(selected_dir / "adp_financing_config.json")
    _validate_profile(actual_finance)
    _equal(actual_finance["credit_limit"], CREDIT, "runtime financing credit")
    payload = _read(run / "run_stage_records.json")
    selected_payload = _read(selected_dir / "run_stage_records.json") if selected_dir != run else payload
    selection = _read(selected_dir / "adp_policy_selection.json")
    _validate_profile(selection["financing"])
    _equal(selection["financing"]["credit_limit"], CREDIT, "selected financing credit")
    profile = reference.financing_profile(manifest=manifest, actual=actual_finance)
    discount = reference.reports_discounted_profit(profile)
    forwards = []
    for entry in payload.get("forwards", []):
        if len(entry.get("stage_records", [])) == 12:
            forwards.append(_records(entry, profile))
    if selected_payload is not payload:
        for entry in selected_payload.get("forwards", []):
            if len(entry.get("stage_records", [])) == 12 and not any(f["iteration"] == entry["iteration"] and f["phase"] == entry["phase_label"] for f in forwards):
                forwards.append(_records(entry, profile))
    selected_rows = selected_payload.get("final_selected")
    if not selected_rows:
        raise ValueError("No complete saved selected trajectory")
    selected_entry = {"iteration": selection["selected_iteration"], "phase_label": selection["selected_phase"],
                      "total_profit": selection["selected_total_profit"], "stage_records": selected_rows}
    selected = _records(selected_entry, profile)
    match = [forward for forward in forwards if forward["phase"] == selection["selected_phase"] and forward["iteration"] == selection["selected_iteration"]]
    if not match or not any(f["stages"] == selected["stages"] for f in match):
        raise ValueError("Selected policy is not its recorded complete source forward")
    if any(f["total_profit"] > selected["total_profit"] + .001 for f in forwards if f["phase"] in ("train", "greedy_init", "final_eval_candidate")):
        raise ValueError("Selection did not preserve the highest recorded complete policy")
    training = sorted((f for f in forwards if f["phase"] == "train"), key=lambda f: f["iteration"])
    if len({f["iteration"] for f in training}) != len(training):
        raise ValueError("Repeated training iterations")
    funding = _read(selected_dir / "adp_funding_summary.json")
    _equal(funding["credit_limit_total"], CREDIT, "funding summary credit")
    saved_profile = reference.financing_profile(summary=funding)
    if {k: v for k, v in (saved_profile or {}).items() if k != "profit_reporting_version"} != {k: v for k, v in profile.items() if k != "profit_reporting_version"}:
        raise ValueError("Selected funding metadata differs from saved financing profile")
    for key in ("total_draw", "outstanding_principal", "total_interest", "final_cash", "final_remaining_credit"):
        _equal(funding[key], selected["funding"][key], "selected funding " + key)
    # Scientific approximation diagnostics come from frozen read-only code.
    detail = reference.analyze_run(_fs(run), "adp")
    diagnostics = _read(run / "adp_rollout_training_diagnostics.json") if _fs(run / "adp_rollout_training_diagnostics.json").is_file() else {}
    stop = diagnostics.get("stop") or state.get("training_stop_diagnostic") or {"reason": state.get("status")}
    if diagnostics.get("stop") and state.get("training_stop_diagnostic") and diagnostics["stop"] != state["training_stop_diagnostic"]:
        raise ValueError("Training stop metadata disagrees")
    collected = _read(run / "scenario_result.json") if _fs(run / "scenario_result.json").is_file() else None
    if collected:
        _equal(collected["p_o"], price, "collected competitor price")
        _equal(collected["credit_limit_yuan"], CREDIT, "collected credit")
        if collected.get("integrity_error"):
            raise ValueError("Collected scene result has an integrity error")
        for key, value in (("actual_total_profit_yuan", selected["total_profit"]),
                           *([("discounted_total_profit_yuan", selected["discounted_total_profit"])] if discount else []),
                           ("total_credit_draw_yuan", funding["total_draw"]), ("total_interest_yuan", funding["total_interest"]),
                           ("final_cash_yuan", funding["final_cash"]), ("final_remaining_credit_yuan", funding["final_remaining_credit"])):
            _equal(collected[key], value, "collected result " + key)
        if collected["successful_training_forwards"] != len(training) or collected["selected_iteration"] != selection["selected_iteration"] or collected["selected_phase"] != selection["selected_phase"]:
            raise ValueError("Collected training/selection metadata differs")
    profits = [f["total_profit"] for f in training]
    best = max(training, key=lambda f: f["total_profit"], default=None)
    last = training[-1] if training else None
    quarters = [{"scenario": name, "p_o": price, "credit_limit_yuan": CREDIT, "quarter": i + 1,
                 **row, "actual_profit_yuan": row["objective"], **({"discounted_profit_yuan": .99**i * row["objective"]} if discount else {}),
                 "lease_budget_slack_yuan": row["budget"] - row["total_lease_cost"]} for i, row in enumerate(selected_rows)]
    slack_row = min(quarters, key=lambda r: r["lease_budget_slack_yuan"])
    demand, served = sum(r["total_demand"] for r in quarters), sum(r["total_served"] for r in quarters)
    curves = detail["rollout"]["groups"]
    distortion = {}
    for label in ("A", "B"):
        groups = [g for g in curves if str(g["round"]).lower() in (label.lower(), "calibration_" + label.lower()) and g.get("fit")]
        fits = [g["fit"] for g in groups]
        positive = [reference.projected_fit({float(sample["fleet"]): sample["residual_continuation"] for sample in group["raw_samples"] if float(sample["fleet"]) > 0}, detail["value_projection"]["width_weighted"]) for group in groups]
        positive = [fit for fit in positive if fit]
        distortion[label] = {"curve_count": len(fits), "max_point_value_distortion_yuan": max((f["max_value_distortion"] for f in fits), default=None),
                             "raw_nonconcave_curve_count": sum(f["raw_nonconcave"] for f in fits),
                             "positive_domain_max_point_value_distortion_yuan": max((f["max_value_distortion"] for f in positive), default=None),
                             "positive_domain_raw_nonconcave_curve_count": sum(f["raw_nonconcave"] for f in positive)}
    slopes = [{"iteration": update.get("iteration"), **change} for update in diagnostics.get("updates", []) for change in update.get("updates", [])]
    vf = _vf_evidence(selected_dir / "adp_value_functions_final.txt", selected_rows, diagnostics.get("updates", []), selection["selected_iteration"])
    metric = {"scenario": name, "p_o": price, "credit_limit_yuan": CREDIT, "valid": True,
              "status": collected.get("status") if collected else state.get("status"), "worker_status": state.get("status"),
              "complete_ADP_training": bool(training and state.get("status") == "completed"), "baseline_only": not training,
              "actual_total_profit_yuan": selected["total_profit"], **({"discounted_total_profit_yuan": selected["discounted_total_profit"]} if discount else {}),
              "selected_phase": selection["selected_phase"], "selected_iteration": selection["selected_iteration"], "reevaluation_status": selection.get("reevaluation_status"),
              "complete_train_count": len(training), "best_train_iteration": best["iteration"] if best else None,
              "best_train_profit_yuan": best["total_profit"] if best else None, "last_train_profit_yuan": last["total_profit"] if last else None,
              "last_below_best_yuan": best["total_profit"] - last["total_profit"] if best and last else None,
              "max_train_drawdown_yuan": _drawdown(profits) if profits else None,
              "stop_reason": stop.get("reason"), "rotation_complete": stop.get("rotation_complete"), "active_bins_ready": stop.get("active_bins_ready"),
              "total_credit_draw_yuan": funding["total_draw"], "outstanding_principal_yuan": funding["outstanding_principal"], "total_interest_yuan": funding["total_interest"],
              "final_cash_yuan": funding["final_cash"], "final_remaining_credit_yuan": funding["final_remaining_credit"], "credit_usage_fraction": funding["total_draw"] / CREDIT,
              "min_upfront_lease_budget_slack_yuan": slack_row["lease_budget_slack_yuan"], "min_slack_quarter": slack_row["quarter"],
              "min_lease_budget_slack_fraction": min(r["lease_budget_slack_yuan"] / max(r["budget"], 1.) for r in quarters),
              "weighted_service_rate": served / demand if demand else 0., "sum_representative_day_demand": demand, "sum_representative_day_served": served,
              "service_flow_weighted_avg_price": sum(r["avg_price"] * r["total_served"] for r in quarters) / served if served else 0.,
              "first_quarter_fleet": quarters[0]["fleet_size"], "final_quarter_fleet": quarters[-1]["fleet_size"],
              "elapsed_seconds": state.get("elapsed_seconds"), "solve_count": state.get("solve_count"),
              "gurobi_threads": expected.get("GUROBI_THREADS"), "selected_path_gurobi_runtime_sec": sum(r.get("solve_time_sec", r.get("solve_time", 0.)) or 0. for r in quarters),
              "selected_tail_extrapolation_observed": vf["tail_extrapolation"], "bellman_convergence_claimed": False, "global_optimum_claimed": False,
              "run_directory": str(run), "selected_results_directory": str(selected_dir)}
    iterations = [{"scenario": name, "p_o": price, "credit_limit_yuan": CREDIT, "iteration": f["iteration"], "actual_total_profit_yuan": f["total_profit"],
                   **({"discounted_total_profit_yuan": f["discounted_total_profit"]} if discount else {}), "selected_source": selection["selected_phase"] == "train" and f["iteration"] == selection["selected_iteration"]} for f in training]
    annual = []
    for year in range(1, 4):
        subset = quarters[(year - 1)*4:year*4]
        annual.append({"scenario": name, "p_o": price, "credit_limit_yuan": CREDIT, "year": year,
                       "actual_profit_yuan": sum(r["objective"] for r in subset), **({"discounted_profit_yuan": sum(r["discounted_profit_yuan"] for r in subset)} if discount else {}),
                       "credit_draw_yuan": sum(r["credit_draw"] for r in subset), "interest_paid_yuan": sum(r["interest_paid"] for r in subset),
                       "end_fleet": subset[-1]["fleet_size"], "end_wom": subset[-1]["wom_post"], "end_wom_o": subset[-1]["wom_o_post"],
                       "end_cash_yuan": subset[-1]["cash_after"], "end_remaining_credit_yuan": subset[-1]["remaining_credit_after"]})
    evidence = {"training_stop": stop, "A_B_projection_distortion": distortion, "local_slope_updates": slopes, "selected_VF_evidence": vf,
                "rollout": detail["rollout"], "value_projection": detail["value_projection"], "forward_quality": detail["forward_quality"], "warnings": detail["warnings"],
                "solve_count_basis": "Saved run_state model calls include MILP and LP. Successful rollout quality rows omit failed paths/LP; selected/forward rows can repeat solves.",
                "missing_solve_count_or_failed_call_timing_is_unavailable_not_zero": True,
                "selected_records": selected_rows}
    return metric, quarters, annual, iterations, evidence


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key, value in row.items() if not isinstance(value, (dict, list))))
    with _fs(path).open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); writer.writerows(rows)


def _write_json(path, value):
    _fs(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def analyze(batch_dir, output_dir=None):
    batch = _logical(batch_dir)
    output = _logical(output_dir) if output_dir else batch / "analysis"
    if output == batch or not output.is_relative_to(batch):
        raise ValueError("Analysis output must be a new subdirectory of this batch")
    if _fs(output).exists():
        raise FileExistsError("Preserving previous analysis; choose a new --output-dir")
    sources = {}
    plan = _read(batch / "batch_manifest.json")
    discount = plan.get("financing", {}).get("funding_timing_version") != "lease_upfront_no_interest_v1"
    _capture(batch / "batch_manifest.json", sources)
    _validate_batch(batch, plan, sources)
    metrics, quarters, annual, iterations, details, errors = [], [], [], [], {}, []
    for scene in plan["scenarios"]:
        try:
            metric, q, a, t, detail = _scene(batch, plan, scene, sources)
            metrics.append(metric); quarters.extend(q); annual.extend(a); iterations.extend(t); details[scene["name"]] = detail
        except Exception as error:
            metric = {"scenario": scene["name"], "p_o": scene["p_o"], "credit_limit_yuan": CREDIT, "valid": False, "status": "validation_failed_or_no_complete_saved_policy", "error": str(error)}
            metrics.append(metric); errors.append(metric)
    for path, digest in sources.items():
        if _sha(path) != digest:
            raise ValueError("Source changed during read-only analysis: " + path)
    completed = not errors and all(r["complete_ADP_training"] for r in metrics)
    result = {"status": "completed" if completed else "partial_or_validation_errors", "generated_at_utc": datetime.now(timezone.utc).isoformat(),
              "batch_id": plan.get("batch_id"), "batch_directory": str(batch), "no_solver_or_pickle_loaded": True,
              "results": metrics, "errors": errors, "scenario_diagnostics": details,
              "only_competitor_price_varies_in_frozen_research_configuration": True, "historical_po10_is_controlled_pair": False,
              "Bellman_convergence_or_global_optimum_claimed": False,
              "unit_notes": {"profit": "CNY after upfront lease and cash loan interest, excludes loan draw", "cash": "includes loans",
                             "demand_service": "each quarter's 64-slot representative day, not three-year actual trips",
                             "avg_price": "served-flow-weighted CNY/15min, not demand-weighted quote distribution",
                             "discount": "quarter gamma=.99; selection remains undiscounted actual profit"}}
    lines = ["# 5000万元额度：竞争价格6/8/12/14元ADP结果", "", "四组均使用保存的5000万元授信、12季度、gamma=0.99和名义年利率3%（季度0.75%），同批冻结研究算法、数据与求解参数，只有竞争价格改变。下列利润为扣租扣息实际利润，借款不是收入。",
             "", "|竞争价/元每15分钟|实际利润/万元|" + ("折扣利润/万元|" if discount else "") + "选中来源|完整训练轮数|停止原因|",
             "|---:|---:|" + ("---:|" if discount else "") + "---|---:|---|"]
    for row in metrics:
        if row["valid"]:
            discounted_text = f"{row['discounted_total_profit_yuan']/10000:.4f}|" if discount else ""
            lines.append(f"|{row['p_o']:g}|{row['actual_total_profit_yuan']/10000:.4f}|{discounted_text}{row['selected_phase']} {row['selected_iteration']}|{row['complete_train_count']}|{row['stop_reason']}|")
        else:
            lines.append(f"|{row['p_o']:g}|未发布|" + ("未发布|" if discount else "") + f"核验未通过|—|{row['status']}|")
    for row in metrics:
        if not row["valid"]:
            lines += ["", f"{row['scenario']}：{row['error']}。该组未发布利润，不影响其他已核验组。"]
            continue
        cash_text = "期初租金预算接近绑定" if row["min_lease_budget_slack_fraction"] < .01 else "所选路径期初租金预算留有余量"
        lines += ["", f"竞争价{row['p_o']:g}：累计真实提款/未偿本金{row['total_credit_draw_yuan']/10000:.4f}万元，累计利息{row['total_interest_yuan']/10000:.4f}万元，末未提额度{row['final_remaining_credit_yuan']/10000:.4f}万元；第{row['min_slack_quarter']}季度最小租金预算余量{row['min_upfront_lease_budget_slack_yuan']/10000:.4f}万元。{cash_text}，不能只凭5000万元称充分资金或无约束最优。",
                  f"最佳训练轮{row['best_train_iteration']}，末轮比最佳低{(row['last_below_best_yuan'] or 0)/10000:.4f}万元；最大训练回撤{(row['max_train_drawdown_yuan'] or 0)/10000:.4f}万元。停止时轮转覆盖={row['rotation_complete']}、活跃分箱就绪={row['active_bins_ready']}；这些条件和历史最优保护不是Bellman收敛。",
                  f"记录模型调用{row['solve_count']}次、运行墙钟{row['elapsed_seconds']}秒，所选12季度Gurobi Runtime合计{row['selected_path_gurobi_runtime_sec']:.2f}秒；不能将成功回放CSV行数当总调用成本。所选策略保存VF文字观察到尾段外推={row['selected_tail_extrapolation_observed']}，详细斜率/投影与样本范围见该组诊断。"]
        if row["baseline_only"]:
            lines.append("该组只有完整贪心兜底，没有完整ADP训练；不得称完成ADP。")
        elif not row["complete_ADP_training"]:
            lines.append("该组是中断/失败后已核验保存策略，训练未正常完成；结果明确标为partial。")
    lines += ["", "原始、平滑、投影斜率及A/B点值失真保留在scenario_summary.json的scenario_diagnostics和各组详细JSON。初始化标记、训练结束时分箱就绪，不能追溯证明早期选中策略的所有箱均有同预算/竞争方WOM/策略下完整样本；文字VF边界带有输出舍入误差，不加载pickle。",
              "逐期代理Gap和ObjBound不是12季度实际利润误差界。不同完整训练轮数、选中轮、MILP近似和状态压缩仍影响比较；价值函数未显式包含预算与竞争方口碑。历史po10的额度不同，只作为历史记录，不生成受控配对或把全部利润差归因竞争价。",
              "需求、服务、未服务是每季度64时段代表日，48行季度之和不是四组实际三年订单；季度利润已计90天，现金含贷款、纯利润不含贷款。均价为服务流加权元/15分钟；完整报价及正需求加权图由独立只读价格导出保存，不能用均价代替报价分布。",
              "本工具只写新的analysis目录，拒绝覆盖；原始运行、失败组与历史结果保持。"]
    if not discount:
        result["unit_notes"].pop("discount", None)
        result["unit_notes"].update(profit="CNY after upfront lease, no interest; excludes loans", total_profit="sum of 12 stage profits; gamma=.99 retained only in value-function training")
        lines = [line.replace("和名义年利率3%（季度0.75%）", "，贷款不计利息").replace("扣租扣息", "扣租") for line in lines]
    _fs(output).mkdir(parents=True)
    _write_json(output / "scenario_summary.json", result)
    _write_csv(output / "scenario_metrics.csv", metrics)
    _write_csv(output / "quarterly_metrics.csv", quarters)
    _write_csv(output / "annual_metrics.csv", annual)
    _write_csv(output / "training_iterations.csv", iterations)
    for name, detail in details.items():
        _write_json(output / (name + "_diagnostics.json"), detail)
    _fs(output / "brief_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    _write_json(output / "analysis_manifest.json", {"no_solver_or_pickle_loaded": True, "script_sha256": _sha(__file__), "source_files_sha256": sources,
               "files": [{"relative_path": path.name, "sha256": _sha(path)} for path in sorted(_fs(output).iterdir()) if path.is_file()]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        result = analyze(args.batch_dir, args.output_dir)
        print(result["status"], flush=True)
        return 0 if result["status"] == "completed" else 2
    except Exception as error:
        print(str(error), file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
