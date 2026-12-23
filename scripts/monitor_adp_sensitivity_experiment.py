"""Read-only ADP sensitivity snapshot. Never imports research code or controls jobs.

python -B scripts/monitor_adp_sensitivity_experiment.py --batch-dir BATCH
    [--manifest-sha256 HASH] [--output-dir NEW_MONITORING_DIRECTORY]

Each invocation writes one new UTC/UUID JSON. Unknown reads and concurrent writes
require review; they never authorize a restart, cancellation or recovery.
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import uuid

import psutil


BASELINE_MANIFEST_SHA256 = "63e5323ab414b1e4f9cd4008d44f0f69249dc50226ef24a49892cff673f640ce"
PROFILE = {"wom_feedback_enabled": True, "model_variant": "wom_feedback_on_v1"}
BLAS_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
ENV_KEYS = ("ADP_WOM_FEEDBACK_ENABLED", "ADP_CREDIT_LIMIT", "P_O", "ADP_GUROBI_THREADS", "ADP_OPERATOR_LAUNCH_TOKEN") + BLAS_KEYS
TERMINAL_BATCH = {"completed", "completed_with_failures", "cancelled"}
EXPECTED_CASES = [("capital_" + str(n), "capital", n * 10000, 10.) for n in (500, 1000, 1500, 2000, 2500)]
EXPECTED_CASES += [("po_" + str(n), "price", 50000000, float(n)) for n in (10, 6, 8, 12, 14)]


def fs_path(path):
    value = os.path.abspath(os.fspath(path))
    if os.name == "nt" and not value.startswith("\\\\?\\"):
        value = "\\\\?\\" + value
    return Path(value)


def digest(path):
    value = hashlib.sha256()
    with fs_path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            value.update(block)
    return value.hexdigest()


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def safe_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        return "NaN" if math.isnan(value) else "Infinity" if value > 0 else "-Infinity"
    if isinstance(value, dict):
        return {key: safe_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe_json(item) for item in value]
    return value


def same_number(left, right, tolerance=.001):
    try:
        return math.isfinite(float(left)) and math.isfinite(float(right)) and abs(float(left) - float(right)) <= tolerance
    except (ValueError, TypeError):
        return False


def valid_profile(value):
    return (isinstance(value, dict) and type(value.get("wom_feedback_enabled")) is bool
            and value.get("wom_feedback_enabled") is True and value.get("model_variant") == "wom_feedback_on_v1")


def command_option(command, flag):
    if not isinstance(command, list):
        return None
    try:
        return command[command.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def inspect_process(saved):
    """Only query a saved PID. A reused PID never establishes worker identity."""
    result = {"pid": saved.get("pid"), "identity_matches": None}
    if not isinstance(saved.get("pid"), int) or not finite(saved.get("create_time")) or not isinstance(saved.get("command"), list):
        return {**result, "identity_read_error": "saved identity is incomplete"}
    try:
        process = psutil.Process(saved["pid"])
        command, created, parent = process.cmdline(), process.create_time(), process.ppid()
        matches = (abs(created - saved["create_time"]) < .001 and command == saved["command"]
                   and (saved.get("parent_pid") is None or parent == saved["parent_pid"]))
        result.update(exists=True, identity_matches=matches, create_time=created, command=command,
                      parent_pid=parent, status=process.status(), rss_bytes=process.memory_info().rss,
                      cpu_seconds=sum(process.cpu_times()[:2]))
        try:
            environment = process.environ()
            result["environment"] = {key: environment.get(key) for key in ENV_KEYS}
        except (psutil.Error, OSError) as error:
            result["environment_read_error"] = repr(error)
        return result
    except psutil.NoSuchProcess:
        return {**result, "exists": False}
    except (psutil.Error, OSError, ValueError) as error:
        return {**result, "identity_read_error": repr(error)}


def resource_snapshot(batch):
    result = {}
    try:
        memory = psutil.virtual_memory()
        result.update(ram_available_bytes=memory.available, ram_total_bytes=memory.total)
    except (psutil.Error, OSError) as error:
        result["ram_read_error"] = repr(error)
    for name, path in (("workspace", batch), ("system", Path(os.environ.get("SystemDrive", "C:")) / "/")):
        try:
            result[name + "_disk_free_bytes"] = psutil.disk_usage(str(path)).free
        except (psutil.Error, OSError) as error:
            result[name + "_disk_read_error"] = repr(error)
    return result


def training_snapshot(payload, stages=12):
    """Summarize persisted complete forwards only, without loading a checkpoint."""
    trains, invalid, seen = [], [], set()
    for position, forward in enumerate(payload.get("forwards", [])):
        if not isinstance(forward, dict):
            invalid.append({"forward_index0": position, "reason": "forward is not an object"})
            continue
        if forward.get("phase_label") != "train":
            continue
        records = forward.get("stage_records", [])
        records_valid = isinstance(records, list) and all(isinstance(row, dict) for row in records)
        profits = [row.get("objective") for row in records] if records_valid else []
        iteration = forward.get("iteration")
        good = (records_valid and type(iteration) is int and iteration > 0 and iteration not in seen and len(records) == stages
                and [row.get("stage") for row in records] == list(range(stages)) and all(finite(v) for v in profits))
        if not good:
            invalid.append({"forward_index0": position, "iteration": iteration, "reason": "incomplete/unordered/nonfinite/duplicate train"})
            continue
        seen.add(iteration)
        total = sum(profits)
        if "total_profit" in forward and not same_number(forward["total_profit"], total):
            invalid.append({"forward_index0": position, "reason": "saved total differs from actual stage sum"})
        trains.append({"iteration": iteration, "actual_total_profit_yuan": total})
    trains.sort(key=lambda row: row["iteration"])
    best = max(trains, key=lambda row: row["actual_total_profit_yuan"]) if trains else None
    peak, maximum = None, 0.
    for row in trains:
        peak = row["actual_total_profit_yuan"] if peak is None else max(peak, row["actual_total_profit_yuan"])
        maximum = max(maximum, peak - row["actual_total_profit_yuan"])
    selected = payload.get("final_selected") or []
    complete_selected = (isinstance(selected, list) and all(isinstance(row, dict) for row in selected)
                         and len(selected) == stages and [row.get("stage") for row in selected] == list(range(stages))
                         and all(finite(row.get("objective")) for row in selected))
    return {"complete_train_count": len(trains), "complete_training_forwards": trains,
            "best_train": best, "last_train": trains[-1] if trains else None,
            "last_below_best_yuan": best["actual_total_profit_yuan"] - trains[-1]["actual_total_profit_yuan"] if trains else None,
            "max_train_drawdown_yuan": maximum if trains else None, "invalid_train_records": invalid,
            "failed_forward_count": len(payload.get("failed_forwards", [])),
            "has_complete_selected_scalar_trajectory": complete_selected,
            "selected_actual_stage_sum_yuan": sum(row["objective"] for row in selected) if complete_selected else None,
            "selection": payload.get("selection"), "bellman_convergence_claimed": False,
            "reevaluation_and_export_logs_counted_as_train": False}


def classify_case(state, result, receipt, live, has_intent, in_active, is_collected):
    """Classify normal launch/collection transitions without assuming PID survival."""
    exact_live = live.get("exists") is True and live.get("identity_matches") is True
    if exact_live:
        return "active_worker" if in_active else "live_worker_queue_snapshot_review"
    if live.get("exists") is True and live.get("identity_matches") is False:
        if receipt.get("status") == "exited" and type(receipt.get("returncode")) is int:
            return "normal_completed_collected" if result.get("status") == "completed_ADP" and receipt["returncode"] == 0 and is_collected else "exited_pid_reused_review_collection"
        return "identity_mismatch_review_required"
    if live.get("identity_read_error"):
        return "identity_unavailable_review_required"
    if receipt.get("status") == "exited" and type(receipt.get("returncode")) is int:
        if receipt["returncode"] == 0 and result.get("status") == "completed_ADP":
            return "normal_completed_collected" if is_collected else "normal_completed_awaiting_parent_collection"
        return "recorded_terminal_partial_or_failure"
    if not has_intent:
        return "prepared_not_launched" if state.get("status") in (None, "prepared") else "state_without_launch_identity_review"
    return "launch_or_exit_collection_pending_identity_review"


def audit_snapshot(batch_dir, manifest_sha256=None, *, process_inspector=inspect_process, resources_reader=resource_snapshot):
    batch = Path(batch_dir).resolve()
    started = dt.datetime.now(dt.timezone.utc)
    checks, reads, files, read_errors = [], {}, [], []

    def check(name, passed, detail=None):
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    def read(path, optional=False):
        path = Path(path)
        try:
            content = fs_path(path).read_bytes()
            reads[str(path)] = {"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)}
            value = json.loads(content.decode("utf-8-sig"))
            if not isinstance(value, dict):
                raise ValueError("expected a JSON object")
            return value
        except FileNotFoundError as error:
            if not optional:
                read_errors.append({"path": str(path), "error": repr(error)})
        except (OSError, ValueError) as error:
            read_errors.append({"path": str(path), "error": repr(error), "unknown_not_solver_failure": True})
        return {}

    def fingerprint(path, wanted, scope):
        try:
            actual = digest(path)
            row = {"path": str(path), "sha256": actual, "expected_sha256": wanted, "matches": actual == wanted, "scope": scope}
        except (OSError, ValueError) as error:
            row = {"path": str(path), "matches": False, "read_error": repr(error), "scope": scope}
        files.append(row)
        return row["matches"]

    plan = read(batch / "batch_manifest.json")
    current_hash = reads.get(str(batch / "batch_manifest.json"), {}).get("sha256")
    check("manifest_pinned_if_requested", manifest_sha256 is None or manifest_sha256 == current_hash)
    check("manifest_batch_directory", bool(plan) and Path(plan.get("batch_directory", "")).resolve() == batch)
    check("two_workers_six_threads_no_deadline", plan.get("max_parallel") == 2 and plan.get("threads_per_worker") == 6
          and all(plan.get(key) is None for key in ("time_budget", "soft_stop_utc", "hard_stop_utc")))
    code = Path(plan.get("source_dir", batch / "c"))
    for mapping, scope in ((plan.get("source_sha256", {}), "research"), (plan.get("control_source_sha256", {}), "control")):
        for name, wanted in mapping.items():
            path = (code / name).resolve()
            check("frozen_path_inside_code:" + name, path.is_relative_to(code.resolve()))
            if path.is_relative_to(code.resolve()):
                fingerprint(path, wanted, scope)
    check("research_source_hashes_declared", len(plan.get("source_sha256", {})) == 24)
    tool_root = Path(plan.get("worker_script", batch / "t/run_baseline_budgeted.py")).parent
    for mapping_name, scope in (("control_dependencies_sha256", "inherited_control_dependency"),
                                ("analysis_dependencies_sha256", "analysis_dependency")):
        for name, wanted in plan.get(mapping_name, {}).items():
            path = (tool_root / name).resolve()
            check(scope + "_inside_tools:" + name, path.is_relative_to(tool_root.resolve()))
            if path.is_relative_to(tool_root.resolve()):
                fingerprint(path, wanted, scope)
    for key, hashkey in (("data_file", "data_sha256"), ("worker_script", "runner_sha256"),
                         ("analysis_script", "analysis_sha256"), ("monitor_script", "monitor_sha256")):
        check("declared_frozen:" + key, bool(plan.get(key)) and bool(plan.get(hashkey)))
        if plan.get(key) and plan.get(hashkey):
            fingerprint(Path(plan[key]), plan[hashkey], key)
    check("this_monitor_matches_frozen_monitor", plan.get("monitor_sha256") == digest(__file__))
    baseline = plan.get("baseline_reference", {})
    baseline_run = Path(baseline.get("run_directory", batch / "MISSING_BASELINE"))
    baseline_files = [(baseline.get("batch_manifest"), baseline.get("batch_manifest_sha256")),
                      (baseline_run / "run_manifest.json", baseline.get("run_manifest_sha256")),
                      (baseline_run / "scenario_result.json", baseline.get("scenario_result_sha256")),
                      (baseline_run / "run_stage_records.json", baseline.get("stage_records_sha256")),
                      (baseline_run / baseline.get("selected_capsule_index", "selected_capsules/index.json"), baseline.get("selected_capsule_index_sha256")),
                      (baseline_run / baseline.get("selected_checkpoint", "adp_best_policy.pkl"), baseline.get("selected_checkpoint_sha256"))]
    check("static_baseline_declared_identity", baseline.get("batch_manifest_sha256") == BASELINE_MANIFEST_SHA256
          and baseline.get("selected_phase") == "train" and baseline.get("selected_iteration") == 12
          and same_number(baseline.get("actual_total_profit_yuan"), 134759462.17499548)
          and baseline.get("source_sha256") == plan.get("source_sha256") and baseline.get("data_sha256") == plan.get("data_sha256"))
    for path, wanted in baseline_files:
        check("baseline_identity_hash_declared:" + str(path), bool(path) and bool(wanted))
        if path and wanted:
            fingerprint(path, wanted, "static_baseline_identity_only_no_arrays_loaded")
    baseline_manifest = read(baseline_run / "run_manifest.json")
    baseline_plan = read(baseline.get("batch_manifest", batch / "MISSING_BASELINE_MANIFEST"))
    check("static_baseline_original_run_and_source_binding", baseline_run == Path(baseline.get("batch_manifest", "")).parent / "ao"
          and baseline_manifest.get("source_sha256") == baseline.get("source_sha256") == baseline_plan.get("source_sha256")
          and baseline_manifest.get("data_sha256") == baseline.get("data_sha256") == baseline_plan.get("data_sha256")
          and baseline_manifest.get("scenario", {}).get("credit_limit") == 30000000
          and baseline_manifest.get("scenario", {}).get("p_o") == 10 and valid_profile(baseline_manifest.get("model_profile")))
    state = read(batch / "batch_state.json", optional=True)
    parent_saved = read(batch / "parent_identity.json", optional=True)
    parent = process_inspector(parent_saved) if parent_saved else {"exists": False, "not_launched": True}
    authorization = read(batch / "authorization_receipt.json", optional=True)
    operator_intent = read(batch / "operator_launch_intent.json", optional=True)
    operator_receipt = read(batch / "operator_launch_receipt.json", optional=True)
    preflight = read(batch / "preflight_result.json", optional=True)
    terminal = state.get("status") in TERMINAL_BATCH
    prepared = state.get("status") in (None, "prepared")
    if parent.get("exists") and parent.get("identity_matches"):
        parent_class = "active_parent" if not terminal else "terminal_parent_finishing"
    elif terminal:
        parent_class = "normal_terminal_parent_absent_or_PID_reused"
    elif prepared and not parent_saved:
        parent_class = "prepared_parent_not_launched"
    else:
        parent_class = "parent_identity_unknown_review_required"
        check("parent_identity_or_normal_lifecycle", False, parent)
    if parent_saved or operator_intent or operator_receipt:
        check("operator_authorization_bound_to_scope", authorization.get("approved") is True
              and authorization.get("scope") == "ten_fresh_ADP_sensitivities" and authorization.get("executor") == "Codex"
              and authorization.get("max_parallel") == 2 and authorization.get("time_budget") is None)
        nonce = operator_intent.get("launch_token")
        check("operator_one_use_nonce_and_manifest", isinstance(nonce, str) and len(nonce) >= 16
              and operator_receipt.get("launch_token") == nonce
              and operator_intent.get("batch_id") == operator_receipt.get("batch_id") == plan.get("batch_id")
              and operator_intent.get("batch_manifest_sha256") == operator_receipt.get("batch_manifest_sha256") == current_hash)
        check("operator_saved_parent_identity_chain", bool(parent_saved) and bool(operator_receipt)
              and all(operator_receipt.get(key) == parent_saved.get(key) for key in ("pid", "create_time", "command", "parent_pid"))
              and operator_intent.get("command") == operator_receipt.get("requested_command", operator_receipt.get("command")))
        parent_command = parent_saved.get("command") or []
        check("parent_command_exact_frozen_resume_batch", plan.get("launcher_script") in parent_command
              and command_option(parent_command, "--resume-batch") == str(batch))
        if parent.get("exists") and parent.get("identity_matches"):
            check("actual_parent_operator_nonce_environment", parent.get("environment", {}).get("ADP_OPERATOR_LAUNCH_TOKEN") == nonce,
                  parent.get("environment_read_error"))
        check("preflight_passed_before_operator_launch", preflight.get("status") == "passed")
    active = state.get("active", [])
    pending = state.get("pending", [])
    check("batch_queue_shape", isinstance(active, list) and isinstance(pending, list))
    active = active if isinstance(active, list) else []
    pending = pending if isinstance(pending, list) else []
    check("declared_active_at_most_two", len(active) <= 2)
    if terminal:
        check("terminal_queue_empty_when_present", not active and not pending)
    active_names = {row.get("scenario") for row in active if isinstance(row, dict)}
    collected = {row.get("scenario"): row for row in state.get("results", []) if isinstance(row, dict)}
    scenes = plan.get("scenarios", [])
    expected = [(name, series, credit, po) for name, series, credit, po in EXPECTED_CASES]
    actual = [(row.get("name"), row.get("series"), row.get("credit_limit"), row.get("p_o")) for row in scenes]
    check("exact_ten_case_order_and_parameters", actual == expected)
    if state.get("status") == "completed":
        check("completed_batch_has_ten_collected_complete_results", len(collected) == 10
              and all(row.get("status") == "completed_ADP" and row.get("worker_returncode") == 0 for row in collected.values()))
    snapshots, exact_live_count = [], 0
    for scene in scenes:
        name = scene.get("name", "UNKNOWN")
        directory = Path(scene.get("run_directory", batch / name)).resolve()
        check(name + ":directory_isolated", directory.is_relative_to(batch) and directory != batch)
        if not directory.is_relative_to(batch) or directory == batch:
            continue
        manifest = read(directory / "run_manifest.json")
        cfg = manifest.get("configuration", {})
        profile = manifest.get("model_profile", {})
        check(name + ":exact_scene_source_mode_no_seed", manifest.get("scenario") == scene and scene.get("kind") == "adp"
              and valid_profile(profile) and valid_profile(manifest) and valid_profile(scene)
              and manifest.get("source_sha256") == plan.get("source_sha256") and manifest.get("data_sha256") == plan.get("data_sha256")
              and not any(manifest.get(key) for key in ("resume_greedy_seed", "seed", "seed_checkpoint", "checkpoint_seed"))
              and manifest.get("save_selected_capsules") is True)
        wanted_cfg = {"ADP_CREDIT_LIMIT": scene.get("credit_limit"), "P_O": scene.get("p_o"), "N_STAGES": 12,
                      "GAMMA": .99, "LOAN_ANNUAL_INTEREST_RATE": 0., "LOAN_PERIOD_INTEREST_RATE": 0.,
                      "WOM_FEEDBACK_ENABLED": True, "MODEL_VARIANT": "wom_feedback_on_v1", "GUROBI_THREADS": 6,
                      "FUNDING_TIMING_VERSION": "lease_upfront_no_interest_v1", "PROFIT_REPORTING_VERSION": "undiscounted_stage_sum_v1"}
        check(name + ":effective_frozen_configuration", type(cfg.get("WOM_FEEDBACK_ENABLED")) is bool
              and all(cfg.get(key) == value for key, value in wanted_cfg.items()))
        check(name + ":no_per_case_deadline", all(manifest.get(key) is None for key in ("time_budget", "soft_stop_utc", "hard_stop_utc")))
        row_state = read(directory / "run_state.json", optional=True)
        iis = read(directory / "iis_control.json", optional=True)
        if iis:
            native = iis.get("native_physical_directory")
            check(name + ":private_short_native_IIS_metadata", isinstance(native, str)
                  and native.isascii() and len(native) < 180)
        result = read(directory / "scenario_result.json", optional=True)
        intent = read(directory / "launch_intent.json", optional=True)
        receipt = read(directory / "launch_receipt.json", optional=True)
        claim = read(directory / "launch_claim.json", optional=True)
        start = read(directory / "worker_start_identity.json", optional=True)
        live = process_inspector(receipt or claim) if receipt or claim else {"exists": False, "not_launched": True}
        classification = classify_case(row_state, result, receipt, live, bool(intent), name in active_names, name in collected)
        if live.get("exists") and live.get("identity_matches"):
            exact_live_count += 1
            check(name + ":actual_parent_identity", live.get("parent_pid") == parent_saved.get("pid"))
            env = live.get("environment", {})
            check(name + ":actual_worker_environment", env.get("ADP_WOM_FEEDBACK_ENABLED") == "1"
                  and same_number(env.get("ADP_CREDIT_LIMIT"), scene.get("credit_limit"))
                  and same_number(env.get("P_O"), scene.get("p_o")) and env.get("ADP_GUROBI_THREADS") == "6"
                  and all(env.get(key) == "1" for key in BLAS_KEYS), live.get("environment_read_error"))
        if intent and receipt and claim and start:
            token = intent.get("launch_token")
            check(name + ":one_use_launch_nonce_identity", isinstance(token, str) and len(token) >= 16
                  and token == claim.get("launch_token") == start.get("launch_token")
                  and intent.get("launch_count") == 1 and intent.get("scenario") == name
                  and intent.get("batch_id") == plan.get("batch_id")
                  and all(item.get("scenario") == name and item.get("batch_id") == plan.get("batch_id") for item in (claim, start)))
            check(name + ":saved_launch_process_identity", all(receipt.get(key) == claim.get(key) == start.get(key)
                  for key in ("pid", "create_time", "command", "parent_pid"))
                  and intent.get("command") == receipt.get("requested_command", receipt.get("command")))
            command = receipt.get("command") or []
            check(name + ":command_is_this_case_and_token", "--scenario-worker" in command
                  and command_option(command, "--run-dir") == str(directory)
                  and command_option(command, "--launch-token") == token
                  and plan.get("launcher_script") in command)
        elif intent:
            check(name + ":complete_launch_identity_or_starting_transition", False, "May be a concurrent launch snapshot; do not relaunch")
        if "review" in classification:
            check(name + ":lifecycle_identity_classified", False, classification)
        if classification == "normal_completed_collected":
            check(name + ":parent_collected_same_normal_result", result.get("status") == collected[name].get("status")
                  and result.get("worker_returncode") == collected[name].get("worker_returncode") == 0
                  and same_number(result.get("actual_total_profit_yuan"), collected[name].get("actual_total_profit_yuan")))
        payload = read(directory / "run_stage_records.json", optional=True)
        training = training_snapshot(payload)
        check(name + ":saved_train_records_integrity", not training["invalid_train_records"], training["invalid_train_records"])
        if classification.startswith("normal_completed"):
            check(name + ":complete_trained_selected_result", training["complete_train_count"] > 0
                  and training["has_complete_selected_scalar_trajectory"]
                  and same_number(training["selected_actual_stage_sum_yuan"], result.get("actual_total_profit_yuan")))
            index = read(directory / "selected_capsules/index.json")
            check(name + ":complete_selected_capsule_index", len(index.get("stages", [])) == 12
                  and [row.get("stage") for row in index.get("stages", [])] == list(range(12))
                  and valid_profile(index.get("model_profile")) and index.get("data_sha256") == plan.get("data_sha256")
                  and same_number(index.get("selected_total_profit"), training["selected_actual_stage_sum_yuan"])
                  and index.get("experiment_identity", {}).get("scenario") == scene)
        tail, log_flags = [], []
        try:
            log = fs_path(directory / "run_stdout.log")
            if log.exists():
                with log.open("rb") as handle:
                    handle.seek(max(0, log.stat().st_size - 65536))
                    text = handle.read().decode("utf-8", errors="replace")
                tail = text.splitlines()[-30:]
                log_flags = [line for line in text.splitlines() if re.search(r"Traceback|License expired|GurobiError|PermissionError|WinError|MemoryError", line, re.I)]
        except OSError as error:
            read_errors.append({"path": str(directory / "run_stdout.log"), "error": repr(error), "unknown_not_solver_failure": True})
        snapshots.append({"name": name, "series": scene.get("series"), "directory": str(directory), "classification": classification,
                          "state": row_state, "process": live, "saved_launch_receipt": receipt,
                          "IIS_control_metadata": iis,
                          "actual_complete_training": training, "collected_result": result, "log_tail": tail,
                          "log_exception_pattern_lines_review_context": log_flags,
                          "log_patterns_alone_are_not_failure_or_process_activity_proof": True})
    check("actual_exact_live_workers_at_most_two", exact_live_count <= 2)
    check("all_frozen_and_static_identity_hashes", bool(files) and all(row["matches"] for row in files))
    check("all_requested_reads_available", not read_errors, read_errors)
    failed = [item for item in checks if not item["passed"]]
    recorded_failures = [row["name"] for row in snapshots if row["classification"] == "recorded_terminal_partial_or_failure"
                         or row["state"].get("status") in ("error", "error_recovered", "cancelled", "time_budget")]
    log_review = [row["name"] for row in snapshots if row["log_exception_pattern_lines_review_context"]]
    return {"schema_version": 1, "audit_kind": "read_only_ADP_sensitivity_runtime_snapshot", "batch_directory": str(batch),
            "started_at_utc": started.isoformat(), "finished_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "manifest_sha256": current_hash, "passed": not failed, "checks": checks, "failed_checks": failed,
            "requires_attention": bool(failed or recorded_failures or log_review),
            "recorded_partial_or_failed_scenarios": recorded_failures, "log_context_review_scenarios": log_review,
            "read_errors": read_errors, "parent_classification": parent_class, "parent": parent,
            "batch_state": state, "scenes": snapshots, "exact_live_worker_count": exact_live_count,
            "operator_launch_chain": {"authorization": authorization, "intent": operator_intent,
                                      "receipt": operator_receipt, "preflight": preflight},
            "static_baseline_batch_directory": str(Path(baseline.get("batch_manifest", baseline_run.parent / "batch_manifest.json")).parent),
            "frozen_and_static_baseline_fingerprints": files, "read_fingerprints": reads,
            "resources": resources_reader(batch), "read_only_script_sha256": digest(__file__),
            "static_baseline_arrays_or_checkpoints_deserialized": False, "no_process_actions_or_research_solver_imports": True,
            "limits": ["Snapshots of independently written files may advance between reads; review is never permission to restart or kill.",
                       "Complete training counts use persisted ordered 12-quarter forwards only; final reevaluation/export are not extra training rounds.",
                       "Best preservation and profit plateau do not establish value-function convergence.",
                       "This monitor does not solve, recover, acquire locks, deserialize pickle/NPZ arrays or modify research outputs."]}


def write_snapshot(report, output_dir=None):
    batch = Path(report["batch_directory"])
    output = Path(output_dir).resolve() if output_dir else batch / "monitoring"
    forbidden = [batch / "c", batch / "t"] + [Path(row["directory"]) for row in report["scenes"]]
    if report.get("static_baseline_batch_directory"):
        forbidden.append(Path(report["static_baseline_batch_directory"]))
    if any(output == path or output.is_relative_to(path) for path in forbidden):
        raise ValueError("Monitoring output must be separate from frozen files and scenario outputs")
    fs_path(output).mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.fromisoformat(report["started_at_utc"]).strftime("%Y%m%dT%H%M%SZ")
    target = output / ("runtime_" + stamp + "_" + uuid.uuid4().hex[:8] + ".json")
    with fs_path(target).open("x", encoding="utf-8") as handle:
        json.dump(safe_json(report), handle, ensure_ascii=False, indent=2, allow_nan=False)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-dir", required=True, type=Path)
    parser.add_argument("--manifest-sha256")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    report = audit_snapshot(args.batch_dir, args.manifest_sha256)
    path = write_snapshot(report, args.output_dir)
    print(json.dumps({"report": str(path), "sha256": digest(path), "passed": report["passed"],
                      "requires_attention": report["requires_attention"],
                      "failed_checks": report["failed_checks"], "parent_classification": report["parent_classification"],
                      "exact_live_worker_count": report["exact_live_worker_count"],
                      "scenes": [{"name": row["name"], "classification": row["classification"],
                                  "phase": row["state"].get("phase"),
                                  "complete_train_count": row["actual_complete_training"]["complete_train_count"],
                                  "best_train": row["actual_complete_training"]["best_train"]} for row in report["scenes"]]}, ensure_ascii=True))


if __name__ == "__main__":
    main()
