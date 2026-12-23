"""Read saved ADP sensitivity results; never import research code or unpickle policies.

The authenticated WOM analyzer is a frozen, read-only dependency.  Its four-case
entry point is deliberately unused.  Output is created exclusively in a new
directory inside the new batch; the old 30m reference is never written.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path

REFERENCE_ANALYSIS_SHA256 = "9f9a299130cba734213bb0d1e6a87a5e1ba4d0153746265924e81b79fcac30ba"
BASELINE_BATCH_SHA256 = "63e5323ab414b1e4f9cd4008d44f0f69249dc50226ef24a49892cff673f640ce"
RESEARCH_FILES = ("config.py", "adp_trainer.py", "demand.py", "funding.py", "load_data.py",
                  "model.py", "network.py", "profit_reporting.py", "value_function.py")
CASES = {**{f"capital_{i}": ("capital", i * 10000, 10.) for i in (500, 1000, 1500, 2000, 2500)},
         **{f"po_{i}": ("price", 50000000, float(i)) for i in (10, 6, 8, 12, 14)}}
CONFIGURATION_EXCEPTIONS = {"ADP_CREDIT_LIMIT", "P_O", "ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR"}
QUALITY_FIELDS = ("mip_gap", "obj_bound", "absolute_gap", "objective", "objective_offset", "solve_time_sec")


def logical(path):
    value = os.fspath(path)
    if value.startswith("\\\\?\\UNC\\"):
        value = "\\\\" + value[8:]
    elif value.startswith("\\\\?\\"):
        value = value[4:]
    return Path(value).resolve()


def fs_path(path):
    value = str(logical(path))
    if os.name == "nt":
        value = "\\\\?\\UNC\\" + value[2:] if value.startswith("\\\\") else "\\\\?\\" + value
    return Path(value)


def sha256(path):
    digest = hashlib.sha256()
    with fs_path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    """JSON literals retain nonfinite values and distinguish them from absence."""
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(item) for item in value]
    return value


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def nonfinite_literal(value):
    if isinstance(value, float) and not math.isfinite(value):
        return safe(value)
    if isinstance(value, str) and value.strip().lower() in ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity", "nan", "+nan", "-nan"):
        return value
    return None


def read_json(path):
    return json.loads(fs_path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_reference(batch, plan, sources):
    """Authenticate the dependency before executing its standard-library imports."""
    path = logical(batch) / "t/wom_analysis_reference.py"
    declared = plan.get("analysis_dependencies_sha256", {})
    require(declared.get(path.name) == REFERENCE_ANALYSIS_SHA256, "Missing authenticated analysis dependency")
    require(sha256(path) == REFERENCE_ANALYSIS_SHA256, "Frozen analysis dependency fingerprint differs")
    sources[str(path)] = REFERENCE_ANALYSIS_SHA256
    spec = importlib.util.spec_from_file_location("_saved_wom_analysis_reference", fs_path(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_configuration(reference, cfg, canonical, scene):
    require(set(cfg) == set(canonical), "Scenario configuration keys differ")
    for key, value in canonical.items():
        if key not in CONFIGURATION_EXCEPTIONS:
            require(cfg[key] == value, "Research/solver configuration differs: " + key)
    for key, wanted in (("P_O", scene["p_o"]), ("ADP_CREDIT_LIMIT", scene["credit_limit"]),
                        ("N_STAGES", 12), ("N_ADP_ITER", 30), ("GAMMA", .99),
                        ("GUROBI_THREADS", 6), ("LOAN_ANNUAL_INTEREST_RATE", 0.),
                        ("LOAN_PERIOD_INTEREST_RATE", 0.)):
        reference.equal(cfg.get(key), wanted, "scenario " + key)
    require(cfg.get("WOM_FEEDBACK_ENABLED") is True and cfg.get("MODEL_VARIANT") == "wom_feedback_on_v1", "Scenario WOM switch differs")
    require(cfg.get("FUNDING_TIMING_VERSION") == reference.FINANCING_VERSION and
            cfg.get("PROFIT_REPORTING_VERSION") == reference.REPORTING_VERSION, "Scenario finance/profit version differs")


def strict_profile(reference, value):
    reference.profile(value)
    require(value.get("principal_repayment") is False and value.get("revolving_credit") is False,
            "Repayment/revolving-credit contract differs")
    require(value.get("gamma_usage") == "value_function_training_only", "Gamma reporting use differs")


def validate_batch(batch, plan, reference, sources):
    scenes = plan["scenarios"]
    require(len(scenes) == 10 and [s["name"] for s in scenes] == list(CASES), "Exactly ten ordered authorized new scenes are required")
    require(plan.get("max_parallel") == 2 and plan.get("threads_per_worker") == 6 and plan.get("blas_threads_per_worker") == 1,
            "Expected at most two workers, Gurobi6/BLAS1")
    require(all(plan.get(key) is None for key in ("time_budget", "soft_stop_utc", "hard_stop_utc", "delivery_deadline_utc")), "Unexpected overall deadline")
    strict_profile(reference, plan.get("financing_profile", plan.get("financing", {})))
    code = reference.child(batch, plan.get("source_dir", plan.get("code_directory")))
    require(all(name in plan["source_sha256"] for name in RESEARCH_FILES), "Missing frozen research sources")
    for filename, digest in plan["source_sha256"].items():
        require(Path(filename).name == filename, "Unsafe frozen source name")
        require(reference.capture(reference.child(code, filename), sources) == digest, "Frozen source fingerprint differs: " + filename)
    for filename, digest in plan.get("control_source_sha256", {}).items():
        require(reference.capture(reference.child(code, filename), sources) == digest, "Frozen controller fingerprint differs")
    for filename, digest in plan.get("control_dependencies_sha256", {}).items():
        require(Path(filename).name == filename and
                reference.capture(reference.child(batch / "t", filename), sources) == digest, "Frozen inherited controller fingerprint differs")
    require(reference.capture(reference.child(batch, plan["data_file"]), sources) == plan["data_sha256"], "Frozen data fingerprint differs")
    for key, hash_key in (("worker_script", "runner_sha256"), ("analysis_script", "analysis_sha256")):
        require(reference.capture(reference.child(batch, plan[key]), sources) == plan[hash_key], "Frozen tool fingerprint differs: " + key)
    require(sha256(__file__) == plan["analysis_sha256"], "Loaded analyzer differs from the frozen tool")
    for scene in scenes:
        series, credit, po = CASES[scene["name"]]
        require(scene.get("series") == series and scene.get("kind") == "adp", "Scene series/kind differs")
        reference.equal(scene["credit_limit"], credit, "authorized credit")
        reference.equal(scene["p_o"], po, "authorized rival price")
        reference.model_profile(scene, True)
        reference.child(batch, scene["run_directory"])


def validate_scene(batch, plan, scene, reference, sources):
    run = reference.child(batch, scene["run_directory"])
    manifest = reference._load(run / "run_manifest.json", sources)
    require(manifest["scenario"] == scene, "Scene manifest identity differs")
    reference.model_profile(manifest, True)
    reference.model_profile(manifest.get("model_profile", {}), True)
    for key in ("source_sha256", "data_sha256", "runner_sha256", "worker_script", "data_file"):
        require(manifest.get(key) == plan[key], "Scene frozen source/tool identity differs: " + key)
    require(reference.child(batch, manifest.get("source_dir", manifest.get("code_directory"))) ==
            reference.child(batch, plan.get("source_dir", plan.get("code_directory"))), "Scene source directory differs")
    require(all(manifest.get(key) is None for key in ("time_budget", "soft_stop_utc", "hard_stop_utc", "delivery_deadline_utc")), "Scene deadline differs")
    strict_profile(reference, manifest.get("financing_profile", manifest.get("financing", {})))
    validate_configuration(reference, manifest["configuration"], plan["configuration"], scene)
    return run, manifest


def validate_baseline(plan, reference, sources):
    saved = plan["baseline_reference"]
    run = logical(saved["run_directory"])
    path = logical(saved["batch_manifest"])
    require(saved["batch_manifest_sha256"] == BASELINE_BATCH_SHA256 and
            reference.capture(path, sources) == BASELINE_BATCH_SHA256, "Authorized baseline batch manifest fingerprint differs")
    old_plan = read_json(path)
    file_fields = (("run_manifest.json", "run_manifest_sha256"), ("scenario_result.json", "scenario_result_sha256"),
                   ("run_stage_records.json", "stage_records_sha256"),
                   (saved.get("selected_checkpoint", "adp_best_policy.pkl"), "selected_checkpoint_sha256"),
                   (saved.get("selected_capsule_index", "selected_capsules/index.json"), "selected_capsule_index_sha256"))
    for filename, digest_key in file_fields:
        require(reference.capture(reference.child(run, filename), sources) == saved[digest_key], "Baseline saved artifact fingerprint differs: " + filename)
    manifest = read_json(run / "run_manifest.json")
    scene = manifest["scenario"]
    require(reference.child(path.parent, scene["run_directory"]) == run, "Baseline scene path differs")
    require(scene["name"] == "adp_wom_on" and scene["kind"] == "adp", "Baseline is not the original WOM-on ADP")
    reference.model_profile(scene, True)
    reference.model_profile(manifest.get("model_profile", manifest), True)
    reference.equal(scene["credit_limit"], 30000000, "reference credit")
    reference.equal(scene["p_o"], 10, "reference rival price")
    require(manifest["source_sha256"] == saved["source_sha256"] == old_plan["source_sha256"], "Baseline source inventory differs")
    require(manifest["data_sha256"] == saved["data_sha256"] == old_plan["data_sha256"] == plan["data_sha256"], "Reference/new-batch dataset differs")
    code = reference.child(path.parent, manifest.get("source_dir", manifest.get("code_directory")))
    for filename, digest in saved["source_sha256"].items():
        require(reference.capture(reference.child(code, filename), sources) == digest, "Baseline frozen source differs: " + filename)
    for filename in RESEARCH_FILES:
        require(saved["source_sha256"].get(filename) == plan["source_sha256"].get(filename), "Reference/new-batch research source differs: " + filename)
    require(manifest["runner_sha256"] == plan["runner_sha256"], "Reference/new-batch solver worker differs")
    require(reference.capture(reference.child(path.parent, manifest["worker_script"]), sources) == plan["runner_sha256"], "Baseline solver worker fingerprint differs")
    require(reference.capture(reference.child(path.parent, manifest["data_file"]), sources) == plan["data_sha256"], "Baseline frozen data differs")
    strict_profile(reference, manifest.get("financing_profile", manifest.get("financing", {})))
    validate_configuration(reference, manifest["configuration"], plan["configuration"], scene)
    collected = read_json(run / "scenario_result.json")
    require(collected.get("status") == "completed_ADP" and collected.get("worker_returncode") == 0, "Reference was not normally completed")
    for key in ("selected_phase", "selected_iteration"):
        require(collected.get(key) == saved[key], "Reference saved selection identity differs: " + key)
    reference.equal(collected["actual_total_profit_yuan"], saved["actual_total_profit_yuan"], "Reference saved selection profit")
    return run, manifest, scene


def inspect_quality(value, path, pointer, output, *, line=None, column=None, expected=True):
    source = {"source_file": str(logical(path)), "source_json_pointer": pointer}
    if line is not None:
        source["source_line"] = line
    if column is not None:
        source["source_csv_column"] = column
    if not isinstance(value, dict) or not value:
        output["unavailable_quality"].append({**source, "raw_quality": safe(value), "expected_numeric_quality": expected})
        return
    output["status_counts"][str(value.get("status", "unknown"))] += 1
    before = len(output["nonfinite_fields"])
    def walk(item, location):
        literal = nonfinite_literal(item)
        if literal is not None:
            output["nonfinite_fields"].append({**source, "source_json_pointer": location,
                "original_type": type(item).__name__, "original_literal": literal})
        elif item is None:
            output["missing_fields"].append({**source, "source_json_pointer": location, "absence_kind": "null"})
        elif isinstance(item, dict):
            for key, child_value in item.items():
                walk(child_value, location + "/" + str(key).replace("~", "~0").replace("/", "~1"))
        elif isinstance(item, list):
            for index, child_value in enumerate(item):
                walk(child_value, location + "/" + str(index))
    walk(value, pointer)
    if expected:
        for key in QUALITY_FIELDS:
            if key not in value:
                output["missing_fields"].append({**source, "source_json_pointer": pointer + "/" + key, "absence_kind": "missing_key"})
    if value.get("status") not in (None, "OPTIMAL") or len(output["nonfinite_fields"]) > before:
        output["special_quality_objects"].append({**source, "raw_quality": safe(value)})


def quality_container():
    return {"status_counts": Counter(), "nonfinite_fields": [], "missing_fields": [],
            "unavailable_quality": [], "special_quality_objects": []}


def scan_saved_quality(run, reference, sources):
    result = quality_container()
    path = run / "run_stage_records.json"
    payload = reference._load(path, sources)
    for pointer, rows in [("/final_selected", payload.get("final_selected", []))] + [
            (f"/forwards/{index}/stage_records", entry.get("stage_records", []))
            for index, entry in enumerate(payload.get("forwards", []))]:
        for index, row in enumerate(rows):
            quality = {key: row[key] for key in ("status", "mip_gap", "obj_bound", "absolute_gap", "proxy_objective", "objective_offset", "solve_time") if key in row}
            inspect_quality(quality, path, pointer + f"/{index}", result, expected=False)
    path = run / "adp_rollout_all_stages.csv"
    if fs_path(path).is_file():
        reference.capture(path, sources)
        with fs_path(path).open(encoding="utf-8-sig", newline="") as stream:
            for line, row in enumerate(csv.DictReader(stream), 2):
                for column in ("current_quality", "stage_rows"):
                    if not row.get(column):
                        continue
                    value = json.loads(row[column])
                    items = [("", value)] if column == "current_quality" else [
                        (f"/{index}/quality", item.get("quality")) for index, item in enumerate(value)]
                    for pointer, quality in items:
                        inspect_quality(quality, path, pointer, result, line=line, column=column)
    result["records_are_not_distinct_optimizer_calls"] = True
    return result


def audit_ledger(run, state, cfg, reference, sources):
    """Account every call once; empty LP quality never creates a fictitious Runtime."""
    path = run / "solve_calls.jsonl"
    result = {"available": fs_path(path).is_file(), "source_file": str(path), "calls": [],
              "issues": [], "unmatched_start_ids": [], "orphan_terminal_ids": [], "quality": quality_container()}
    if not result["available"]:
        result.update(is_complete_cost_accounting=False, reason="No invocation ledger saved")
        return result
    reference.capture(path, sources)
    starts, terminals = {}, {}
    with fs_path(path).open(encoding="utf-8-sig") as stream:
        for line, text in enumerate(stream, 1):
            try:
                entry = json.loads(text)
            except json.JSONDecodeError:
                result["issues"].append({"source_line": line, "issue": "unparseable_line", "raw_line": text.rstrip("\r\n")})
                continue
            event, identity = entry.get("event"), entry.get("call_id")
            target = starts if event == "started" else terminals if event in ("returned_result", "no_result", "exception") else None
            if target is None or identity is None:
                result["issues"].append({"source_line": line, "issue": "unknown_event_or_missing_call_id", "entry": safe(entry)})
                continue
            if identity in target:
                result["issues"].append({"source_line": line, "issue": "duplicate_" + event, "call_id": identity})
            target[identity] = (line, entry)
    result["unmatched_start_ids"] = sorted(set(starts) - set(terminals))
    result["orphan_terminal_ids"] = sorted(set(terminals) - set(starts))
    classes, kinds, outcomes = Counter(), Counter(), Counter()
    wall_values, runtime_values = [], []
    for identity, (start_line, start) in starts.items():
        kind = start.get("kind", "unknown")
        terminal_line, terminal = terminals.get(identity, (None, {}))
        outcome = terminal.get("event", "outcome_unknown")
        if terminal and any(terminal.get(key) != start.get(key) for key in ("kind", "stage", "phase", "budget", "fixed_fleet")):
            result["issues"].append({"call_id": identity, "issue": "terminal_identity_differs", "source_line": terminal_line})
        initial_minimum = (start.get("stage") == 0 and start.get("fixed_fleet") is not None and
                           start["fixed_fleet"] < cfg.get("MIN_INITIAL_FLEET", 1))
        precheck = start.get("budget_precheck_would_skip") is True or initial_minimum
        quality = terminal.get("quality")
        if precheck and outcome == "no_result":
            classification = "known_no_model_precheck"
        elif outcome in ("returned_result", "no_result") and kind in ("MILP", "LP") and not precheck:
            classification = "source_attested_" + kind + "_optimization_return"
        else:
            classification = "optimization_outcome_unknown"
        if precheck and outcome == "returned_result":
            result["issues"].append({"call_id": identity, "issue": "precheck_returned_result_contradiction", "source_line": terminal_line})
        classes[classification] += 1; kinds[kind] += 1; outcomes[outcome] += 1
        if terminal:
            inspect_quality(quality, path, "/quality", result["quality"], line=terminal_line,
                            expected=kind == "MILP" and outcome == "returned_result")
        wall, runtime = terminal.get("wall_seconds"), quality.get("solve_time_sec") if isinstance(quality, dict) else None
        if finite(wall):
            wall_values.append(wall)
        if finite(runtime):
            runtime_values.append(runtime)
        result["calls"].append({"call_id": identity, "kind": kind, "outcome": outcome, "classification": classification,
            "started_source_line": start_line, "terminal_source_line": terminal_line, "stage0": start.get("stage"),
            "phase": start.get("phase"), "budget_precheck_would_skip": start.get("budget_precheck_would_skip"),
            "minimum_initial_fleet_precheck": initial_minimum, "wall_seconds": safe(wall),
            "wall_seconds_availability": "finite_recorded" if finite(wall) else "nonfinite" if nonfinite_literal(wall) is not None else "not_recorded",
            "reported_Gurobi_runtime_seconds": safe(runtime),
            "Gurobi_runtime_availability": "finite_recorded" if finite(runtime) else "nonfinite" if nonfinite_literal(runtime) is not None else "not_recorded",
            "quality_status": quality.get("status") if isinstance(quality, dict) else None})
    complete = not (result["issues"] or result["unmatched_start_ids"] or result["orphan_terminal_ids"] or
                    state.get("solve_ledger_cost_may_be_incomplete") or state.get("solve_ledger_write_errors"))
    if state.get("solve_entry_attempt_count") != len(starts):
        complete = False
        result["issues"].append({"issue": "saved_entry_attempt_count_differs", "saved": state.get("solve_entry_attempt_count"), "read": len(starts)})
    result.update(invocation_entries=len(starts), by_kind=dict(kinds), outcomes=dict(outcomes), classifications=dict(classes),
        finite_invocation_wall_seconds=sum(wall_values) if wall_values else None, finite_wall_record_count=len(wall_values),
        finite_reported_Gurobi_runtime_seconds=sum(runtime_values) if runtime_values else None, finite_runtime_record_count=len(runtime_values),
        is_complete_cost_accounting=complete, saved_model_call_count=state.get("solve_count"),
        saved_entry_attempt_count=state.get("solve_entry_attempt_count"), ledger_write_errors=state.get("solve_ledger_write_errors", 0),
        ledger_cost_may_be_incomplete=bool(state.get("solve_ledger_cost_may_be_incomplete")),
        source_attestation="The baseline-authenticated model/worker return only after optimize except explicit minimum-fleet/upfront-rent prechecks. Exceptions and unmatched starts retain unknown outcome.",
        limits="LP float returns carry no solver quality/Runtime in this worker. Counts do not manufacture those fields. Invocation wall and solver Runtime are separate and not batch elapsed.")
    return result


def saved_od_active_threshold(model_path, reference, sources):
    """Read the saved class constant as syntax; never import the model."""
    reference.capture(model_path, sources)
    tree = ast.parse(fs_path(model_path).read_text(encoding="utf-8-sig"))
    values = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "StageOptimizer":
            for statement in node.body:
                if isinstance(statement, ast.Assign) and any(isinstance(target, ast.Name) and
                        target.id == "OD_ACTIVE_THRESHOLD" for target in statement.targets):
                    values.append(ast.literal_eval(statement.value))
    require(len(values) == 1 and finite(values[0]) and values[0] >= 0,
            "Saved active-OD threshold is unavailable or ambiguous")
    return float(values[0])


def potential_demand_normalization(potential, arc_meta, threshold):
    """Match model.solve's unique service OD, threshold, sum-then-floor rule.

    The full UN matrix also includes positions without service arcs and inactive
    demands.  Neither its total nor sum(floor(UN)) is the model's kappa.
    """
    services = sorted(arc_meta[arc_meta[:, 1] == 0], key=lambda row: int(row[0]))
    keys = dict.fromkeys((int(row[2]), int(row[3]), int(row[4])) for row in services)
    caps = []
    for key in keys:
        require(all(0 <= coordinate < potential.shape[axis] for axis, coordinate in enumerate(key)),
                "Potential-demand service index outside saved matrix")
        cap = max(0., float(potential[key]))
        if cap > threshold:
            caps.append(cap)
    active_total = sum(caps)
    kappa = math.floor(active_total)
    if kappa <= 1e-9:
        kappa = 1.
    return {"kappa": kappa, "active_service_OD_count": len(caps),
            "active_service_potential_sum_before_floor": active_total,
            "rule": "max(1, floor(sum(max(UN[key],0) for unique service-arc OD keys with cap > saved OD_ACTIVE_THRESHOLD)))",
            "summation_order": "Python float sum, ascending service arc ID, first occurrence of each OD key",
            "OD_ACTIVE_THRESHOLD": threshold}


def collect_scene(run, scene, manifest, plan, reference, sources, *, reused=False):
    totals, quarters, training, _, diagnostics, artifacts = reference._adp(run, scene, manifest["configuration"], manifest, sources)
    state = reference._load(run / "run_state.json", sources)
    selected_dir = reference.child(run, state.get("selected_results_dir") or run)
    index = reference._load(selected_dir / "selected_capsules/index.json", sources)
    expected_identity = {"batch_id": manifest["batch_id"], "scenario": manifest["scenario"],
        "configuration": manifest["configuration"], "source_sha256": manifest["source_sha256"],
        "data_sha256": manifest["data_sha256"], "model_profile": manifest["model_profile"]}
    require(index.get("experiment_identity") == expected_identity, "Selected capsule experiment identity differs")
    model_path = logical(manifest.get("source_dir", manifest.get("code_directory"))) / "model.py"
    threshold = saved_od_active_threshold(model_path, reference, sources)
    import numpy as np
    for artifact, row in zip(artifacts, diagnostics["selected_records"]):
        with fs_path(artifact["path"]).open("rb") as stream, np.load(stream, allow_pickle=False) as arrays:
            require("potential_demand" in arrays, "Selected execution capsule lacks potential_demand")
            potential = arrays["potential_demand"]
            require(potential.shape == arrays["od"].shape and np.isfinite(potential).all() and (potential >= 0).all(),
                    "Selected potential demand shape/value differs")
            normalization = potential_demand_normalization(potential, arrays["arc_meta"], threshold)
            reference.equal(normalization["kappa"], row["kappa"], "Selected active-service-OD normalization")
        artifact["potential_demand_checks_passed"] = True
        artifact["potential_demand_normalization"] = normalization
    collected = reference._load(run / "scenario_result.json", sources)
    reference.model_profile(collected, True)
    reference.equal(collected.get("credit_limit_yuan", collected.get("credit_limit")), scene["credit_limit"], "Collected credit")
    reference.equal(collected["p_o"], scene["p_o"], "Collected rival price")
    reference.equal(collected["actual_total_profit_yuan"], totals["actual_total_profit_yuan"], "Collected selected profit")
    for key in ("selected_phase", "selected_iteration"):
        require(collected.get(key) == totals[key], "Collected selection differs: " + key)
    require(not collected.get("integrity_error"), "Collected integrity error")
    if collected.get("status") != "completed_ADP" or collected.get("worker_returncode") != 0:
        totals.update(complete_training=False, status="partial_ADP")
    require(not any("discount" in key.lower() for key in collected), "Unexpected discounted-profit output")
    checkpoint = reference.child(run, collected.get("selected_checkpoint", "adp_best_policy.pkl"))
    checkpoint_hash = reference.capture(checkpoint, sources)
    ledger = audit_ledger(run, state, manifest["configuration"], reference, sources)
    diagnostics["solve_invocation_cost"] = ledger
    diagnostics["source_position_quality"] = scan_saved_quality(run, reference, sources)
    diagnostics["VF_diagnostic_sources"] = []
    for filename in ("adp_value_functions.txt", "adp_value_functions_final.txt", "adp_rollout_training_diagnostics.json"):
        path = run / filename
        if fs_path(path).is_file():
            diagnostics["VF_diagnostic_sources"].append({"file": str(path), "sha256": reference.capture(path, sources)})
    diagnostics["extrapolation_scope"] = "Saved VF/rollout diagnostics are authenticated and preserved; no policy pickle is loaded to certify all selected grid/sample/entry-context matches. Do not interpret absence of a flag as no extrapolation."
    totals.update(cost_accounting_complete=ledger["is_complete_cost_accounting"],
                  selected_checkpoint=str(checkpoint), selected_checkpoint_sha256=checkpoint_hash,
                  new_experiment_cost_included=not reused,
                  first_quarter_fleet=quarters[0]["fleet"], final_quarter_fleet=quarters[-1]["fleet"],
                  final_own_wom=quarters[-1]["wom_post"], final_competitor_wom=quarters[-1]["wom_o_post"])
    return totals, quarters, training, diagnostics, artifacts


def aggregate_costs(details, reused):
    ledgers = [item["solve_invocation_cost"] for item in details.values() if item.get("reused_reference") is reused]
    def total(key):
        values = [ledger.get(key) for ledger in ledgers if finite(ledger.get(key))]
        return sum(values) if values else None
    classes, kinds, outcomes = Counter(), Counter(), Counter()
    for ledger in ledgers:
        classes.update(ledger.get("classifications", {})); kinds.update(ledger.get("by_kind", {})); outcomes.update(ledger.get("outcomes", {}))
    return {"scene_count": len(ledgers), "invocation_entries": total("invocation_entries"),
        "classifications": dict(classes), "by_kind": dict(kinds), "outcomes": dict(outcomes),
        "available_invocation_wall_seconds": total("finite_invocation_wall_seconds"),
        "available_reported_Gurobi_runtime_seconds": total("finite_reported_Gurobi_runtime_seconds"),
        "all_scene_ledgers_complete": bool(ledgers) and all(item.get("is_complete_cost_accounting") for item in ledgers),
        "unavailable_values_filled_with_zero": False, "worker_time_sum_is_batch_elapsed": False,
        "is_reused_reference_cost": reused, "included_in_new_experiment_cost": not reused}


def analyze(batch_dir, output_dir=None, *, partial=False):
    batch = logical(batch_dir)
    output = logical(output_dir) if output_dir else batch / "analysis"
    require(output != batch and output.is_relative_to(batch), "Analysis output must be a new directory inside this batch")
    if fs_path(output).exists():
        raise FileExistsError("Preserving previous analysis; choose a new output directory")
    plan = read_json(batch / "batch_manifest.json")
    sources = {str(batch / "batch_manifest.json"): sha256(batch / "batch_manifest.json")}
    reference = load_reference(batch, plan, sources)
    validate_batch(batch, plan, reference, sources)
    metrics, quarters, annual, training, artifacts, calls, details, errors = [], [], [], [], [], [], {}, []
    jobs = [(scene, False) for scene in plan["scenarios"]] + [({"name": "capital_3000", "series": "capital",
        "kind": "adp", "credit_limit": 30000000, "p_o": 10., "wom_feedback_enabled": True, "model_variant": "wom_feedback_on_v1"}, True)]
    for scene, reused in jobs:
        name = scene["name"]
        base = {"scenario": name, "series": scene["series"], "kind": "adp", "credit_limit_yuan": scene["credit_limit"],
                "p_o": scene["p_o"], "wom_feedback_enabled": True, "model_variant": "wom_feedback_on_v1", "reused_reference": reused}
        run = None
        authenticated_manifest = None
        try:
            if reused:
                run, manifest, source_scene = validate_baseline(plan, reference, sources)
            else:
                run, manifest = validate_scene(batch, plan, scene, reference, sources)
                source_scene = scene
            authenticated_manifest = manifest
            totals, qrows, trows, evidence, arows = collect_scene(run, source_scene, manifest, plan, reference, sources, reused=reused)
            metric = {**base, "valid": True, **totals, "source_run_directory": str(run), "value_function_gamma": .99,
                      "profit_reporting_version": reference.REPORTING_VERSION, "bellman_convergence_claimed": False, "global_optimum_claimed": False}
            evidence["reused_reference"] = reused
            details[name] = evidence
            metrics.append(metric)
            quarters.extend({**base, **row} for row in qrows)
            training.extend({**base, **row} for row in trows)
            artifacts.extend({**base, **row} for row in arows)
            calls.extend({**base, **row} for row in evidence["solve_invocation_cost"].get("calls", []))
            for year in range(1, 4):
                subset = qrows[(year - 1) * 4:year * 4]
                annual.append({**base, "year": year, "actual_profit_yuan": sum(row["actual_profit_yuan"] for row in subset),
                    "credit_draw_yuan": sum(row["credit_draw_yuan"] for row in subset), "end_fleet": subset[-1]["fleet"],
                    "end_wom": subset[-1]["wom_post"], "end_wom_o": subset[-1]["wom_o_post"],
                    "end_cash_yuan": subset[-1]["cash_after_yuan"], "end_remaining_credit_yuan": subset[-1]["remaining_credit_after_yuan"]})
        except Exception as error:
            metric = {**base, "valid": False, "status": "validation_failed_or_no_complete_saved_policy", "error": str(error)}
            metrics.append(metric); errors.append(metric)
            # A failed/incomplete forward need not have any final selected
            # policy.  Its authenticated invocation costs still belong to the
            # experiment and must not disappear with the missing policy.
            if run is not None and authenticated_manifest is not None:
                try:
                    state_path = run / "run_state.json"
                    cost_state = reference._load(state_path, sources) if fs_path(state_path).is_file() else {}
                    ledger = audit_ledger(run, cost_state, authenticated_manifest["configuration"], reference, sources)
                    details[name] = {"reused_reference": reused, "policy_validation_error": str(error),
                        "cost_only_no_verified_policy": True, "solve_invocation_cost": ledger}
                    calls.extend({**base, **row} for row in ledger.get("calls", []))
                except Exception as cost_error:
                    details[name] = {"reused_reference": reused, "policy_validation_error": str(error),
                        "solve_invocation_cost": {"available": False, "is_complete_cost_accounting": False,
                            "error": str(cost_error), "missing_cost_is_unavailable_not_zero": True}}
    for path, wanted in sources.items():
        require(sha256(path) == wanted, "Source changed during read-only analysis: " + path)
    capital = sorted((row for row in metrics if row["series"] == "capital"), key=lambda row: row["credit_limit_yuan"])
    price = sorted((row for row in metrics if row["series"] == "price"), key=lambda row: row["p_o"])
    completed = not partial and not errors and all(row.get("complete_training") for row in metrics)
    costs = {"new_experiments": aggregate_costs(details, False), "reused_reference": aggregate_costs(details, True)}
    result = {"schema_version": 1, "status": "completed" if completed else "partial_or_validation_errors", "explicit_partial": bool(partial),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(), "batch_id": plan.get("batch_id"), "results": metrics,
        "errors": errors, "curves": {"capital": capital, "price": price}, "scenario_diagnostics": details,
        "costs": costs, "no_solver_or_pickle_loaded": True, "profit_reporting_version": reference.REPORTING_VERSION,
        "expected_new_scenes": 10, "expected_unique_configurations_with_reference": 11,
        "row_counts": {"scenario_metrics": len(metrics), "quarterly_metrics": len(quarters), "annual_metrics": len(annual),
            "new_training_iterations": sum(not row["reused_reference"] for row in training),
            "reused_reference_training_iterations": sum(row["reused_reference"] for row in training)},
        "interpretation": "Two one-factor WOM-on ADP sensitivity series. Different stopping/training histories are reported; no monotonicity, Bellman convergence or global-optimum claim.",
        "units": {"profit": "12-quarter actual profit sum after rent/zero interest; drawings excluded", "cash": "Includes borrowing",
            "gamma": "0.99 for value-function training", "price": "CNY per 15 minutes", "counts": "64-slot representative day per quarter, not three-year passenger totals"}}
    lines = ["# 无息WOM驱动ADP敏感性结果", "", "资本组固定竞争价10元，含五个新额度及只读复用的3000万元基准；竞争价组统一5000万元，五组全部新跑。",
        "总利润直接累加12季度；利率0，先付租金、不还本、不恢复额度，γ=.99用于价值函数训练。", "",
        "| 场景 | 额度（万元） | 竞争价 | 实际利润（万元） | 完成训练/所选轮 | 来源 | 状态 |", "|---|---:|---:|---:|---|---|---|"]
    for row in capital + price:
        profit = f"{row['actual_total_profit_yuan']/10000:.4f}" if row["valid"] else "未发布"
        training_label = f"{row.get('complete_train_count', '')}/{row.get('selected_iteration', '')}"
        lines.append(f"|{row['scenario']}|{row['credit_limit_yuan']/10000:g}|{row['p_o']:g}|{profit}|{training_label}|{'复用基准' if row['reused_reference'] else '新实验'}|{row['status']}|")
    lines += ["", "| 场景 | 最佳训练/末轮利润（万元） | 最大回撤（万元） | 累计提款（万元） | 最小租金余量（万元） | 末双方WOM |", "|---|---|---:|---:|---:|---|"]
    def wan(value):
        return f"{value / 10000:.4f}" if finite(value) else "不可用"
    for row in capital + price:
        if not row["valid"]:
            continue
        lines.append(f"|{row['scenario']}|{wan(row.get('best_train_profit_yuan'))}/{wan(row.get('last_train_profit_yuan'))}|{wan(row.get('max_train_drawdown_yuan'))}|{wan(row['total_credit_draw_yuan'])}|{wan(row['min_lease_budget_slack_yuan'])}（Q{row['min_slack_quarter']}）|{row['final_own_wom']:.6f}/{row['final_competitor_wom']:.6f}|")
    lines += ["", "## 计算成本", "", "新实验与复用参考分别统计，以下为可得记录之和，不能相加解释为并行批次墙钟。"]
    for key, label in (("new_experiments", "十组新实验"), ("reused_reference", "只读复用基准")):
        item = costs[key]
        lines.append(f"{label}：记录调用入口{item['invocation_entries']}，分类{item['classifications']}；可得入口墙时{item['available_invocation_wall_seconds']}秒、可得Gurobi Runtime {item['available_reported_Gurobi_runtime_seconds']}秒；调用账完整={item['all_scene_ledgers_complete']}。")
    lines += ["", "资本、竞争价曲线允许出现非单调结果。报告同时保留训练最佳、末轮、回撤、停止条件、资金与双方口碑，不把利润平台称为收敛。",
        "旧3000万元成本单列，未计入十组新实验。调用入口、真实MILP/LP、未建模预算快检和未知结果分列；LP未保存Runtime不能补零。阶段代理Gap/ObjBound不是全期利润误差界。",
        "各场景诊断保留原始投影/回放记录与VF文本来源；没有读取策略pickle证明所有活动网格、最新样本和入口条件匹配，不以未报告外推标记宣称无外推。",
        "选中胶囊逐份核验哈希、价格/需求/流数组、基本总量和均价，完整索引见execution_artifacts.csv；本工具不重新逐节点核验网络流守恒。需求含未服务部分，代表日计数不能相加成三年实际人次。"]
    if not completed:
        lines.append("本次为partial/核验错误快照：失败或未完成组不补造正式利润，不影响其它已认证场景保留。")
    fs_path(output).mkdir(parents=True, exist_ok=False)
    reference.write_json(output / "scenario_summary.json", safe(result))
    for filename, rows in (("scenario_metrics", metrics), ("capital_curve", capital), ("price_curve", price),
            ("quarterly_metrics", quarters), ("annual_metrics", annual), ("training_iterations", training),
            ("new_training_iterations", [row for row in training if not row["reused_reference"]]),
            ("reference_training_iterations", [row for row in training if row["reused_reference"]]),
            ("execution_artifacts", artifacts), ("solve_invocations", calls)):
        reference.write_csv(output / (filename + ".csv"), safe(rows))
    for name, evidence in details.items():
        reference.write_json(output / (name + "_diagnostics.json"), safe(evidence))
    fs_path(output / "brief_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    reference.write_json(output / "analysis_manifest.json", {"script_sha256": sha256(__file__), "no_solver_or_pickle_loaded": True,
        "analysis_dependencies_sha256": plan["analysis_dependencies_sha256"], "source_files_sha256": sources,
        "files": [{"relative_path": path.name, "sha256": sha256(path)} for path in sorted(fs_path(output).iterdir()) if path.is_file()]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    result = analyze(args.batch_dir, args.output_dir, partial=args.partial)
    print(result["status"], flush=True)
    return 0 if result["status"] == "completed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
