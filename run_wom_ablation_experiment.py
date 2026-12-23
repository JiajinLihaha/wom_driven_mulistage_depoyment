"""Run four fresh WOM ablations with a frozen version and two child handles.

No training is started by --prepare-only or --preflight-only. A recorded launch
intent is never cleared or automatically launched again by --resume-batch.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import traceback
import uuid

from fixed_capital_common import (
    SEARCH_PROTOCOL, ExperimentLock, close, fs_path, read_json, sha256, verify_candidate_summary,
    verify_model_profile, write_csv, write_json,
)

ROOT = Path(__file__).resolve().parent
PROJECT_PYTHON = Path(r"C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe")
OUTPUT_ROOT = ROOT / "ParaTestResult"
THREADS = 6
MAX_PARALLEL = 2
SCENARIOS = (
    ("adp_wom_on", "adp", 30_000_000, True, "ao"),
    ("adp_wom_off", "adp", 30_000_000, False, "ax"),
    ("fixed_wom_on", "fixed", 80_000_000, True, "fo"),
    ("fixed_wom_off", "fixed", 80_000_000, False, "fx"),
)
ANALYSIS_NAME = "analyze_wom_ablation_experiment.py"


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def model_profile(enabled):
    if type(enabled) is not bool:
        raise ValueError("WOM mode must be an explicit boolean")
    return {"wom_feedback_enabled": enabled,
            "model_variant": "wom_feedback_on_v1" if enabled else "wom_feedback_off_v1"}


def optional_status(path, payload):
    """A display/state-file sharing failure must not cancel a healthy solver."""
    try:
        write_json(path, payload)
        return True
    except OSError as error:
        print(f"[control] Optional status write failed: {path}: {error}", flush=True)
        return False


def child_environment(scenario):
    env = os.environ.copy()
    for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR"):
        env.pop(key, None)
    env.update(ADP_WOM_FEEDBACK_ENABLED="1" if scenario["wom_feedback_enabled"] else "0",
               ADP_CREDIT_LIMIT=str(scenario["credit_limit"]), P_O="10",
               ADP_GUROBI_THREADS=str(THREADS), ADP_VERBOSE_INFEASIBLE_SKIP="0",
               PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
               PYTHONDONTWRITEBYTECODE="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        env[key] = "1"
    return env


def child_flags():
    if os.name == "nt":
        return subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    return 0


def process_identity(command=None, pid=None):
    import psutil
    process = psutil.Process(os.getpid() if pid is None else pid)
    return {"pid": process.pid, "create_time": process.create_time(),
            "command": process.cmdline(), "requested_command": command,
            "parent_pid": process.ppid(), "recorded_at_utc": now()}


def captured_configuration(source, enabled, credit):
    overrides = child_environment({"wom_feedback_enabled": enabled, "credit_limit": credit})
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        values = runpy.run_path(str(fs_path(source / "config.py")))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    configuration = {key: value for key, value in values.items()
                     if key.isupper() and isinstance(value, (str, int, float, bool, list, tuple, type(None)))}
    verify_model_profile({"wom_feedback_enabled": configuration.get("WOM_FEEDBACK_ENABLED"),
                          "model_variant": configuration.get("MODEL_VARIANT")}, model_profile(enabled))
    required = {"N_STAGES": 12, "P_O": 10., "GAMMA": .99,
                "LOAN_ANNUAL_INTEREST_RATE": 0., "LOAN_PERIOD_INTEREST_RATE": 0.,
                "FUNDING_TIMING_VERSION": "lease_upfront_no_interest_v1",
                "PROFIT_REPORTING_VERSION": "undiscounted_stage_sum_v1", "GUROBI_THREADS": THREADS,
                "N_ADP_ITER": 30, "ADP_ENABLED": True}
    if any(configuration.get(key) != wanted for key, wanted in required.items()):
        raise ValueError("Current configuration differs from the approved four-case design")
    return configuration


def copy_frozen(source, target):
    before = sha256(source)
    fs_path(target).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fs_path(source), fs_path(target))
    if sha256(source) != before or sha256(target) != before:
        raise RuntimeError(f"Source changed while freezing: {source}")
    return before


def prepare_batch(output_root=OUTPUT_ROOT, python=None):
    python = Path(python or PROJECT_PYTHON).resolve()
    if not fs_path(python).is_file():
        raise FileNotFoundError(python)
    from load_data import verify_current_demand
    current_data_hash = verify_current_demand(ROOT / "data/real_data.npz")
    identifier = "wa" + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:4]
    batch = Path(output_root).resolve() / identifier
    fs_path(batch).mkdir(parents=True, exist_ok=False)
    code, tools = batch / "c", batch / "t"
    fs_path(code).mkdir()
    fs_path(tools).mkdir()
    hashes = {source.name: copy_frozen(source, code / source.name)
              for source in sorted(ROOT.glob("*.py"))}
    data_file = code / "data/real_data.npz"
    data_hash = copy_frozen(ROOT / "data/real_data.npz", data_file)
    if data_hash != current_data_hash:
        raise ValueError("Frozen demand differs from verified Chengdu input")
    worker = tools / "run_baseline_budgeted.py"
    worker_hash = copy_frozen(ROOT / "scripts/run_baseline_budgeted.py", worker)
    analyzer = tools / ANALYSIS_NAME
    analyzer_hash = copy_frozen(ROOT / "scripts" / ANALYSIS_NAME, analyzer)
    configuration = captured_configuration(code, True, 30_000_000)
    finance = {"funding_timing_version": configuration["FUNDING_TIMING_VERSION"],
               "loan_annual_interest_rate": 0., "loan_period_interest_rate": 0.,
               "loan_periods_per_year": 4, "gamma": .99, "value_function_gamma": .99,
               "gamma_usage": "value_function_training_only", "principal_repayment": False,
               "revolving_credit": False, "profit_reporting_version": "undiscounted_stage_sum_v1"}
    scenes = []
    for name, kind, credit, enabled, folder in SCENARIOS:
        scene = {"name": name, "kind": kind, "credit_limit": credit, "p_o": 10.,
                 "run_directory": str(batch / folder), **model_profile(enabled)}
        if kind == "fixed":
            scene["initial_upper_bound"] = math.floor(credit / (configuration["DAYS_PER_STAGE"] * configuration["C_LEASE_BASE"]))
        scenes.append(scene)
    plan = {"schema_version": 1, "batch_id": identifier, "batch_directory": str(batch),
            "status": "prepared", "prepared_at_utc": now(), "python_executable": str(python),
            "source_dir": str(code), "code_directory": str(code), "source_sha256": hashes,
            "data_file": str(data_file), "data_sha256": data_hash,
            "worker_script": str(worker), "runner_sha256": worker_hash,
            "analysis_script": str(analyzer), "analysis_sha256": analyzer_hash,
            "launcher_script": str(code / Path(__file__).name), "configuration": configuration,
            "financing": finance, "financing_profile": finance, "scenarios": scenes,
            "max_parallel": MAX_PARALLEL, "threads_per_worker": THREADS, "blas_threads_per_worker": 1,
            "time_budget": None, "soft_stop_utc": None, "hard_stop_utc": None,
            "profit_reporting_version": "undiscounted_stage_sum_v1", "selection_metric": "stage_profit_sum",
            "same_capital_comparison_ready": False,
            "interpretation": "ADP 30m versus fixed-myopic 80m; deployment, pricing horizon and credit differ",
            "fixed_search_protocol": SEARCH_PROTOCOL, "cross_mode_seed_or_candidate_reuse": False}
    write_json(batch / "batch_manifest.json", plan)
    for scene in scenes:
        directory = Path(scene["run_directory"])
        fs_path(directory).mkdir()
        profile = model_profile(scene["wom_feedback_enabled"])
        cfg = captured_configuration(code, scene["wom_feedback_enabled"], scene["credit_limit"])
        manifest = {**plan, "scenario": scene, **profile, "model_profile": profile,
                    "file_prefix": "adp", "configuration": cfg, "batch_directory": str(batch),
                    "delivery_deadline_utc": None, "coarse_step": 50, "near_fraction": .02,
                    "save_selected_capsules": scene["kind"] == "adp"}
        if scene["kind"] == "fixed":
            manifest["search_protocol"] = SEARCH_PROTOCOL
            manifest["expected"] = {"protocol_version": "fixed_myopic_canonical_renewal_v1",
                "n_stages": 12, "p_o": 10., "credit_limit": scene["credit_limit"],
                "data_file": str(data_file), "data_sha256": data_hash, "source_sha256": hashes,
                "configuration": cfg, "financing_profile": finance,
                "profit_reporting_version": "undiscounted_stage_sum_v1",
                "lease_composition_rule": "first_quarter_all_new_then_all_renewed", **profile}
        write_json(directory / "run_manifest.json", manifest)
        write_json(directory / "run_state.json", {"status": "prepared", "phase": "not_started", **profile})
    write_json(batch / "batch_state.json", {"status": "prepared", "ADP_training_started": False})
    write_json(Path(output_root) / "wom_ablation_latest_batch.json",
               {"batch_id": identifier, "batch_directory": str(batch), "status": "prepared"})
    return batch, plan


def verify_batch(batch, plan=None):
    batch = Path(batch).resolve()
    plan = plan or read_json(batch / "batch_manifest.json")
    if not plan or plan.get("batch_directory") != str(batch) or plan.get("batch_id") != batch.name:
        raise ValueError("Batch identity/path mismatch")
    if plan.get("max_parallel") != MAX_PARALLEL or plan.get("threads_per_worker") != THREADS:
        raise ValueError("Resource limits differ from the approved design")
    if plan.get("time_budget") is not None:
        raise ValueError("This experiment has no overall deadline")
    code = batch / "c"
    if Path(plan["source_dir"]).resolve() != code or Path(plan["code_directory"]).resolve() != code:
        raise ValueError("Frozen code escaped its batch")
    for name, wanted in plan["source_sha256"].items():
        if Path(name).name != name or sha256(code / name) != wanted:
            raise ValueError(f"Frozen source changed: {name}")
    for field, digest_field, target in (
        ("data_file", "data_sha256", code / "data/real_data.npz"),
        ("worker_script", "runner_sha256", batch / "t/run_baseline_budgeted.py"),
        ("analysis_script", "analysis_sha256", batch / "t" / ANALYSIS_NAME),
    ):
        if Path(plan[field]).resolve() != target or sha256(target) != plan[digest_field]:
            raise ValueError(f"Frozen {field} changed or escaped the batch")
    if Path(plan["launcher_script"]).resolve() != code / Path(__file__).name:
        raise ValueError("Frozen launcher escaped its batch")
    canonical_config = captured_configuration(code, True, 30_000_000)
    if plan["configuration"] != canonical_config:
        raise ValueError("Batch configuration differs from its frozen code")
    finance = plan["financing"]
    for key, wanted in (("funding_timing_version", "lease_upfront_no_interest_v1"),
                        ("loan_annual_interest_rate", 0.), ("loan_period_interest_rate", 0.),
                        ("loan_periods_per_year", 4), ("gamma", .99),
                        ("principal_repayment", False), ("revolving_credit", False)):
        if finance.get(key) != wanted:
            raise ValueError("Batch financing differs from the approved convention")
    if plan.get("financing_profile") != finance:
        raise ValueError("Batch financing aliases differ")
    if len(plan["scenarios"]) != len(SCENARIOS):
        raise ValueError("Exactly four approved scenarios are required")
    for scene, (name, kind, credit, enabled, folder) in zip(plan["scenarios"], SCENARIOS):
        verify_model_profile(scene, model_profile(enabled))
        if any(scene.get(key) != value for key, value in
               (("name", name), ("kind", kind), ("credit_limit", credit), ("p_o", 10.))):
            raise ValueError("Scenario differs from the approved design")
        if Path(scene["run_directory"]).resolve() != batch / folder:
            raise ValueError("Scenario escaped its batch")
        manifest = read_json(batch / folder / "run_manifest.json")
        if manifest.get("scenario") != scene or manifest.get("source_sha256") != plan["source_sha256"]:
            raise ValueError("Scene identity/source differs from the batch")
        verify_model_profile(manifest, scene)
        if manifest.get("model_profile") != model_profile(scene["wom_feedback_enabled"]):
            raise ValueError("Nested scene model identity differs")
        if (manifest.get("source_dir") != str(code) or manifest.get("code_directory") != str(code)
            or manifest.get("data_sha256") != plan["data_sha256"] or manifest.get("data_file") != plan["data_file"]
            or manifest.get("worker_script") != plan["worker_script"]
            or manifest.get("runner_sha256") != plan["runner_sha256"]):
            raise ValueError("Scene frozen data/code differs")
        if manifest.get("configuration") != captured_configuration(code, enabled, credit):
            raise ValueError("Scene configuration differs from its mode and frozen code")
        if manifest.get("financing") != plan["financing"] or any(
            manifest.get(key) is not None for key in ("soft_stop_utc", "hard_stop_utc", "delivery_deadline_utc")
        ):
            raise ValueError("Scene finance/deadline differs")
        if scene["kind"] == "fixed":
            if plan.get("fixed_search_protocol") != SEARCH_PROTOCOL or manifest.get("search_protocol") != SEARCH_PROTOCOL:
                raise ValueError("Fixed search protocol differs; old batches use their frozen launcher")
            expected = manifest["expected"]
            verify_model_profile(expected, scene)
            if (expected["configuration"] != manifest["configuration"]
                or expected["source_sha256"] != plan["source_sha256"]
                or expected["data_file"] != plan["data_file"]
                or expected["financing_profile"] != plan["financing"]):
                raise ValueError("Fixed candidate provenance differs")
    return plan


def license_probe(args):
    """Keep two checked environments live simultaneously; no research solve."""
    directory, slot = Path(args.probe_dir), args.probe_slot
    try:
        import gurobipy as gp
        import numpy as np
        import pandas
        import openpyxl
        import psutil
        with np.load(str(fs_path(args.data_file))) as data:
            if data["tau"].shape != (10, 10) or data["M"].shape != (10, 10, 64):
                raise ValueError("Frozen data shape differs")
            if not all(np.isfinite(data[key]).all() for key in ("tau", "M")):
                raise ValueError("Frozen data has nonfinite values")
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.setParam("Threads", THREADS)
            env.start()
            with gp.Model(env=env) as model:
                model.Params.TimeLimit = 5
                variables = model.addVars(5000, vtype=gp.GRB.BINARY)
                model.addConstr(variables.sum() <= 2500)
                model.setObjective(variables.sum(), gp.GRB.MAXIMIZE)
                model.optimize()
                if model.SolCount < 1:
                    raise RuntimeError("License probe has no incumbent")
                write_json(directory / (slot + ".json"), {"status": "ready", **process_identity(),
                    "threads": int(model.Params.Threads), "variables": 5000,
                    "gurobi_version": list(gp.gurobi.version())})
                until = time.monotonic() + 60
                while not fs_path(directory / "release").exists():
                    if time.monotonic() >= until:
                        raise TimeoutError("Two-environment synchronization timed out")
                    time.sleep(.1)
        return 0
    except Exception:
        write_json(directory / (slot + ".json"), {"status": "error", "error": traceback.format_exc()})
        return 1


def run_preflight(batch, plan):
    directory = Path(batch) / ("pf_" + uuid.uuid4().hex[:6])
    fs_path(directory).mkdir()
    jobs, results, error = [], {}, None
    try:
        for scene in plan["scenarios"][:MAX_PARALLEL]:
            log = fs_path(directory / (scene["name"] + ".log")).open("x", encoding="utf-8")
            command = [plan["python_executable"], "-u", "-B", plan["launcher_script"],
                       "--license-probe", "--probe-dir", str(directory), "--probe-slot", scene["name"],
                       "--data-file", plan["data_file"]]
            try:
                process = subprocess.Popen(command, env=child_environment(scene), cwd=str(batch),
                    stdout=log, stderr=subprocess.STDOUT, creationflags=child_flags())
            except BaseException:
                log.close()
                raise
            jobs.append((process, log, scene["name"]))
        until = time.monotonic() + 60
        while len(results) < MAX_PARALLEL:
            for process, _, name in jobs:
                item = read_json(directory / (name + ".json"))
                if item:
                    if item["status"] != "ready":
                        raise RuntimeError(f"License/dependency probe failed: {name}")
                    results[name] = item
                elif process.poll() is not None:
                    raise RuntimeError(f"License probe exited early: {name}")
            if time.monotonic() >= until:
                raise TimeoutError("Concurrent license preflight timed out")
            time.sleep(.1)
        if any(process.poll() is not None for process, _, _ in jobs):
            raise RuntimeError("Two environments were not simultaneously held")
    except BaseException:
        error = traceback.format_exc()
        raise
    finally:
        fs_path(directory / "release").touch()
        for process, log, _ in jobs:
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=15)
            log.close()
        if error is None and any(process.returncode != 0 for process, _, _ in jobs):
            error = "Probe failed while releasing its environment"
        write_json(Path(batch) / "preflight_result.json", {
            "status": "passed" if error is None else "failed", "results": results, "error": error,
            "two_simultaneous_environments": error is None and len(results) == MAX_PARALLEL,
            "research_training_started": False, "probe_directory": str(directory), "at_utc": now()})
    if error:
        raise RuntimeError(error)


def consume_launch_claim(directory, manifest, token, recover=False):
    prefix = "recovery" if recover else "launch"
    intent = read_json(directory / (prefix + "_intent.json"), {})
    if (not isinstance(token, str) or len(token) < 16 or intent.get("launch_token") != token
        or intent.get("scenario") != manifest["scenario"]["name"]
        or intent.get("batch_id") != manifest["batch_id"]):
        raise ValueError("Missing, wrong or stale one-use launch token")
    claim = {"launch_token": token, "batch_id": manifest["batch_id"],
             "scenario": manifest["scenario"]["name"], **process_identity()}
    # Exclusive creation deliberately retains even an interrupted partial claim.
    # Only this lock owner can consume the one-use authorization.
    with fs_path(directory / (prefix + "_claim.json")).open("x", encoding="utf-8") as handle:
        json.dump(claim, handle, ensure_ascii=False, allow_nan=False)
    return claim


def scenario_worker(directory, recover=False, launch_token=None):
    directory = Path(directory).resolve()
    manifest = read_json(directory / "run_manifest.json")
    plan = verify_batch(manifest["batch_directory"])
    scene = manifest["scenario"]
    if (scene not in plan["scenarios"] or Path(scene["run_directory"]).resolve() != directory
        or manifest != read_json(Path(scene["run_directory"]) / "run_manifest.json")):
        raise ValueError("Worker run-dir differs from its exact declared scene")
    with ExperimentLock(directory / "scenario.lock"):
        claim = consume_launch_claim(directory, manifest, launch_token, recover)
        # Set mode before importing any research module. Clear inherited output
        # overrides separately because updating a dictionary cannot remove them.
        for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR"):
            os.environ.pop(key, None)
        os.environ.update(child_environment(scene))
        sys.path.insert(0, str(fs_path(plan["source_dir"])))
        import config
        verify_model_profile(config.wom_model_profile(), scene)
        if captured_configuration(Path(plan["source_dir"]), scene["wom_feedback_enabled"], scene["credit_limit"]) != manifest["configuration"]:
            raise ValueError("Effective scene configuration differs from its frozen manifest")
        write_json(directory / ("recovery_start_identity.json" if recover else "worker_start_identity.json"),
                   {**claim, **model_profile(scene["wom_feedback_enabled"]),
                    "batch_id": plan["batch_id"], "scenario": scene["name"], "recovery": recover})
        helper = runpy.run_path(str(fs_path(plan["worker_script"])), run_name="wom_ablation_worker_helpers")
        from types import SimpleNamespace
        if scene["kind"] == "adp":
            args = SimpleNamespace(run_dir=directory, recovery_reason="worker_error_recovery")
            if recover:
                helper["recover"](args)
                return 0
            return helper["worker"](args)
        if recover:
            raise ValueError("Fixed trajectories are recovered offline from quarter commits")
        # Reuse the established search inside our already-held scene lock. Only
        # this local module alias is replaced; the old file/core stay unchanged.
        import run_fixed_capital_experiment as fixed
        old_lock = fixed.ExperimentLock
        iis = helper["setup_private_iis_control"](directory)
        previous = os.environ.get("IIS_OUTPUT_DIR")
        os.environ["IIS_OUTPUT_DIR"] = iis["native_physical_directory"]
        try:
            fixed.ExperimentLock = lambda path: contextlib.nullcontext()
            if os.name == "nt":
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
            return fixed.scenario_worker(directory)
        finally:
            fixed.ExperimentLock = old_lock
            try:
                search_path = directory / "search_result.json"
                search = read_json(search_path)
                if search:
                    search.update(model_profile(scene["wom_feedback_enabled"]))
                    if search.get("best_candidate_directory"):
                        search["best_directory"] = str(Path(search["best_candidate_directory"]).relative_to(directory))
                    optional_status(search_path, search)
            except OSError as error:
                print(f"[control] Fixed metadata extension failed; original search retained: {error}", flush=True)
            finally:
                try:
                    try:
                        helper["archive_private_iis_control"](directory, iis)
                    except Exception:
                        print("[IIS archive warning] Native diagnostics retained; research outcome unchanged.\n"
                              + traceback.format_exc(), flush=True)
                finally:
                    if previous is None:
                        os.environ.pop("IIS_OUTPUT_DIR", None)
                    else:
                        os.environ["IIS_OUTPUT_DIR"] = previous
                    if os.name == "nt":
                        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


def collect_adp(directory, scene, plan, returncode):
    from run_capital_parallel_experiment import validate_selected_financing
    state = read_json(directory / "run_state.json", {})
    payload = read_json(directory / "run_stage_records.json", {})
    selected = payload.get("final_selected") or []
    selection = payload.get("selection") or state.get("final_policy_selection") or {}
    forwards = [item for item in payload.get("forwards", []) if item.get("phase_label") == "train"
                and len(item.get("stage_records", [])) == 12]
    status = (("completed_ADP" if forwards else "baseline_only")
              if returncode == 0 and state.get("status") == "completed" else state.get("status", "failed"))
    result = {"status": status, "worker_status": state.get("status"), "worker_returncode": returncode,
              "successful_training_forwards": len(forwards), "failed_forward_count": len(payload.get("failed_forwards", [])),
              "selected_phase": selection.get("selected_phase"), "selected_iteration": selection.get("selected_iteration"),
              "selected_source": "run_stage_records.json", "selected_checkpoint": "adp_best_policy.pkl",
              "training_stop": state.get("training_stop_diagnostic"), "solve_count": state.get("solve_count"),
              "elapsed_seconds": state.get("elapsed_seconds"), "actual_total_profit_yuan": None,
              "has_complete_selected_policy": False}
    checkpoint = directory / "adp_best_policy.pkl"
    if fs_path(checkpoint).exists():
        import pickle
        sys.path.insert(0, str(fs_path(plan["source_dir"])))
        helper = runpy.run_path(str(fs_path(plan["worker_script"])), run_name="ablation_checkpoint_audit")
        with fs_path(checkpoint).open("rb") as handle:
            saved = pickle.load(handle)
        helper["verify_model_checkpoint"](saved, read_json(directory / "run_manifest.json"))
    if selected:
        if len(selected) != 12 or [row.get("stage") for row in selected] != list(range(12)):
            raise ValueError("Selected ADP trajectory is incomplete or unordered")
        for row in selected:
            if scene["wom_feedback_enabled"] is False:
                for key in ("wom_pre", "wom_o_pre", "wom_post", "wom_o_post"):
                    close(row[key], 0., "disabled " + key)
        selected_dir = Path(state.get("selected_results_dir", directory)).resolve()
        if not selected_dir.is_relative_to(directory.resolve()):
            raise ValueError("Selected result path escaped the scene")
        funding = read_json(selected_dir / "adp_funding_summary.json", {})
        validate_selected_financing(selected, funding, {"credit_limit": scene["credit_limit"]}, plan)
        total = sum(float(row["objective"]) for row in selected)
        close(total, selection["selected_total_profit"], "selected stage profit sum")
        result.update(actual_total_profit_yuan=total, has_complete_selected_policy=True, funding=funding,
                      selected_results_dir=str(selected_dir))
        write_csv(directory / "final_quarterly_metrics.csv",
                  [{"scenario": scene["name"], "quarter": row["stage"] + 1, **row} for row in selected])
        if not forwards and status == "completed":
            result["status"] = "baseline_only"
    elif status in ("completed_ADP", "baseline_only"):
        raise ValueError("Successful ADP exit has no complete selected policy")
    write_csv(directory / "training_iterations.csv",
              [{"iteration": item["iteration"], "actual_total_profit_yuan": sum(row["objective"] for row in item["stage_records"]),
                "selected_source": item["iteration"] == selection.get("selected_iteration")} for item in forwards],
              ["iteration", "actual_total_profit_yuan", "selected_source"])
    return result


def collect_fixed(directory, scene, plan, returncode):
    from run_fixed_capital_experiment import authenticated_search_rows, select_best
    manifest = read_json(directory / "run_manifest.json")
    search = read_json(directory / "search_result.json", {})
    rows = authenticated_search_rows(directory, manifest, search)
    best = select_best(rows)
    result = {"status": "completed_fixed" if search.get("status") == "completed" and returncode == 0 and best else search.get("status", "failed"),
              "worker_returncode": returncode, "actual_total_profit_yuan": None,
              "has_complete_selected_policy": False, "selected_phase": "fixed_myopic_search",
              "selected_iteration": None, "selected_source": "search_result.json",
              "selected_checkpoint": None, "search_scope": search.get("search_scope"),
              "evaluated_fleet_count": len(rows), "elapsed_seconds": search.get("elapsed_seconds")}
    if best:
        candidate = Path(best["candidate_dir"])
        if not candidate.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Fixed winner escaped its scene")
        summary = read_json(candidate / "fixed_fleet_summary.json")
        verify_candidate_summary(summary, manifest["expected"], fleet=int(best["fixed_fleet"]), credit_limit=scene["credit_limit"])
        close(summary["three_year_profit"], search["best_profit"], "fixed winning profit")
        result.update(best_fleet=best["fixed_fleet"], best_profit=summary["three_year_profit"],
                      best_directory=str(candidate.relative_to(directory)), best_candidate_directory=str(candidate),
                      actual_total_profit_yuan=summary["three_year_profit"], funding=summary["funding"],
                      has_complete_selected_policy=True)
        write_csv(directory / "final_quarterly_metrics.csv",
                  [{"scenario": scene["name"], "quarter": row["stage"], **row} for row in summary["stage_metrics"]])
    write_csv(directory / "training_iterations.csv", [], ["iteration", "actual_total_profit_yuan"])
    return result


def recover_adp(directory, scene, plan):
    state = read_json(directory / "run_state.json", {})
    if scene["kind"] != "adp" or state.get("has_complete_selected_policy") or not fs_path(directory / "adp_best_policy.pkl").is_file():
        return
    # A complete selected export can exist before the final status save.
    if read_json(directory / "run_stage_records.json", {}).get("final_selected"):
        return
    command = [plan["python_executable"], "-u", "-B", plan["launcher_script"],
               "--scenario-recover", "--run-dir", str(directory)]
    if fs_path(directory / "recovery_intent.json").exists():
        raise RuntimeError("Offline recovery already has an intent; inspect it before another attempt")
    token = uuid.uuid4().hex
    command += ["--launch-token", token]
    write_json(directory / "recovery_intent.json", {"launch_token": token, "scenario": scene["name"],
               "batch_id": plan["batch_id"], "command": command, "at_utc": now()})
    with fs_path(directory / ("recovery_" + uuid.uuid4().hex[:6] + ".log")).open("x", encoding="utf-8") as log:
        recovered = subprocess.run(command, cwd=str(directory), env=child_environment(scene),
            stdout=log, stderr=subprocess.STDOUT, creationflags=child_flags(), timeout=180)
    write_json(directory / "recovery_receipt.json", {"returncode": recovered.returncode, "at_utc": now()})
    if recovered.returncode:
        raise RuntimeError("Offline checkpoint recovery failed; saved checkpoint retained")


def collect_result(directory, scene, plan, returncode):
    try:
        recover_adp(directory, scene, plan)
        result = (collect_adp if scene["kind"] == "adp" else collect_fixed)(directory, scene, plan, returncode)
    except Exception:
        result = {"status": "export_failed", "error": traceback.format_exc(),
                  "worker_returncode": returncode, "has_complete_selected_policy": False}
    result.update(scenario=scene["name"], kind=scene["kind"], credit_limit=scene["credit_limit"],
                  credit_limit_yuan=scene["credit_limit"], p_o=10., run_directory=str(directory),
                  **model_profile(scene["wom_feedback_enabled"]),
                  financing=plan["financing"], profit_reporting_version="undiscounted_stage_sum_v1",
                  profit_metric="stage_profit_sum", global_optimum_claimed=False,
                  artifacts=[])
    # glob on an extended Windows path yields extended children; use names for
    # this shallow index, while the full candidate capsule paths stay in rows.
    result["artifacts"] = [path.name for path in fs_path(directory).glob("*.csv")]
    if fs_path(directory / "selected_capsules/index.json").is_file():
        result["artifacts"].append("selected_capsules/index.json")
    if result.get("best_directory"):
        result["artifacts"].append(str(Path(result["best_directory"]) / "fixed_fleet_summary.json"))
    result["completion_status"] = result["status"]
    write_json(directory / "scenario_result.json", result)
    return result


def request_stop(jobs, reason="user_cancelled"):
    for job in jobs:
        if job["process"].poll() is None:
            target = job["directory"] / "stop_requested.json"
            if not fs_path(target).exists():
                optional_status(target, {"reason": reason, "timestamp": now()})


def identity_state(identity):
    """Distinguish unknown access/identity from demonstrated process exit."""
    if not identity or not identity.get("create_time") or not identity.get("command"):
        return "unknown"
    import psutil
    try:
        process = psutil.Process(int(identity["pid"]))
        exact = (abs(process.create_time() - float(identity["create_time"])) < .001
                 and process.cmdline() == identity["command"])
        return "live" if exact else "exited"
    except psutil.NoSuchProcess:
        return "exited"
    except (psutil.AccessDenied, ValueError, TypeError, KeyError):
        return "unknown"


def identity_is_live(identity):
    return identity_state(identity) == "live"


def assert_prior_launch_inactive(directory):
    with ExperimentLock(directory / "scenario.lock"):
        pass
    for prefix in ("launch", "recovery"):
        intent = read_json(directory / (prefix + "_intent.json"))
        if not intent:
            continue
        receipt = read_json(directory / (prefix + "_receipt.json"), {})
        claim = read_json(directory / (prefix + "_claim.json"), {})
        states = [identity_state(value) for value in (receipt, claim) if value]
        if "live" in states:
            raise RuntimeError(f"An exact prior child is still alive: {directory}")
        if type(receipt.get("returncode")) is int or "exited" in states:
            continue
        raise RuntimeError(f"Prior launch outcome is unknown; inspect its intent/identity before starting: {directory}")


def ensure_no_active_workers(output_root):
    for candidate in fs_path(output_root).glob("wa*"):
        if not candidate.is_dir():
            continue
        plan = read_json(candidate / "batch_manifest.json")
        if not plan or "scenarios" not in plan:
            continue
        for scene in plan["scenarios"]:
            directory = Path(scene["run_directory"])
            if not directory.resolve().is_relative_to(Path(plan["batch_directory"]).resolve()):
                raise ValueError("Prior scene path escaped its batch")
            assert_prior_launch_inactive(directory)


def run_scenarios(batch, plan):
    """Queue using only owned process handles; never poll progress JSON."""
    pending, active, results = [], [], []
    for scene in plan["scenarios"]:
        directory = Path(scene["run_directory"])
        assert_prior_launch_inactive(directory)
        intent = read_json(directory / "launch_intent.json")
        if intent:
            receipt = read_json(directory / "launch_receipt.json", {})
            results.append(collect_result(directory, scene, plan, receipt.get("returncode", 1)))
        else:
            pending.append(scene)
    cancelled = False
    started = now()
    while pending or active:
        try:
            if fs_path(Path(batch) / "stop_requested.json").exists():
                cancelled = True
                pending.clear()
            if cancelled:
                request_stop(active)
            while pending and len(active) < MAX_PARALLEL and not cancelled:
                scene = pending.pop(0)
                directory = Path(scene["run_directory"])
                command = [plan["python_executable"], "-u", "-B", plan["launcher_script"],
                           "--scenario-worker", "--run-dir", str(directory)]
                token = uuid.uuid4().hex
                command += ["--launch-token", token]
                # Critical intent precedes spawning; unknown outcome is retained
                # and blocks a second launch even after a parent crash.
                write_json(directory / "launch_intent.json", {"batch_id": plan["batch_id"],
                    "scenario": scene["name"], "command": command, "environment_mode": scene["wom_feedback_enabled"],
                    "at_utc": now(), "launch_count": 1, "launch_token": token})
                log = fs_path(directory / "run_stdout.log").open("x", encoding="utf-8")
                try:
                    process = subprocess.Popen(command, cwd=str(directory), env=child_environment(scene),
                        stdout=log, stderr=subprocess.STDOUT, creationflags=child_flags())
                except Exception:
                    log.close()
                    optional_status(directory / "launch_receipt.json", {"status": "spawn_failed",
                        "returncode": 1, "error": traceback.format_exc()})
                    results.append(collect_result(directory, scene, plan, 1))
                    continue
                job = {"scene": scene, "directory": directory, "process": process, "log": log}
                active.append(job)
                try:
                    identity = process_identity(command, process.pid)
                except Exception:
                    identity = {"pid": process.pid, "command": command, "identity_capture_error": traceback.format_exc()}
                optional_status(directory / "launch_receipt.json", {**identity, "status": "spawned", "returncode": None})
                print(f"Started {scene['name']}: PID {process.pid}; {directory}", flush=True)
            completed = [job for job in active if job["process"].poll() is not None]
            for job in completed:
                code = job["process"].wait()
                job["log"].close()
                directory = job["directory"]
                try:
                    receipt = read_json(directory / "launch_receipt.json", {})
                except OSError:
                    receipt = {}
                optional_status(directory / "launch_receipt.json", {**receipt, "status": "exited", "returncode": code, "finished_at_utc": now()})
                try:
                    results.append(collect_result(directory, job["scene"], plan, code))
                except Exception:
                    results.append({"scenario": job["scene"]["name"], "status": "export_failed", "error": traceback.format_exc()})
                active.remove(job)
            optional_status(Path(batch) / "batch_state.json", {"status": "cancelling" if cancelled else "running",
                "started_at_utc": started, "active": [{"scenario": job["scene"]["name"], "pid": job["process"].pid} for job in active],
                "pending": [scene["name"] for scene in pending], "results": results})
            if active:
                time.sleep(1.)
        except KeyboardInterrupt:
            cancelled = True
            pending.clear()
            request_stop(active)
            print("Stop requested; current solves finish and saved trajectories are preserved.", flush=True)
    ordered = sorted(results, key=lambda row: [scene["name"] for scene in plan["scenarios"]].index(row["scenario"]))
    successful = len(ordered) == 4 and all(row["status"] in ("completed_ADP", "completed_fixed") for row in ordered)
    status = "completed" if successful else "cancelled" if cancelled else "completed_with_failures"
    write_json(Path(batch) / "scenario_summary.json", ordered)
    write_csv(Path(batch) / "scenario_summary.csv", ordered)
    write_json(Path(batch) / "batch_state.json", {"status": status, "results": ordered, "finished_at_utc": now()})
    return 0 if successful else 130 if cancelled else 1


def run_analysis(batch, plan, partial):
    command = [plan["python_executable"], "-u", "-B", plan["analysis_script"],
               "--batch-dir", str(batch), "--output-dir", str(Path(batch) / "analysis")]
    if partial:
        command.append("--partial")
    with fs_path(Path(batch) / ("analysis_" + uuid.uuid4().hex[:6] + ".log")).open("x", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=str(batch), stdout=log, stderr=subprocess.STDOUT,
                                creationflags=child_flags())
    write_json(Path(batch) / "analysis_receipt.json", {"returncode": result.returncode, "command": command, "finished_at_utc": now()})
    return result.returncode


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--resume-batch", type=Path)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--python", type=Path, default=PROJECT_PYTHON)
    parser.add_argument("--scenario-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scenario-recover", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--launch-token", help=argparse.SUPPRESS)
    parser.add_argument("--license-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--probe-slot", help=argparse.SUPPRESS)
    parser.add_argument("--data-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.license_probe:
        return license_probe(args)
    if args.scenario_worker or args.scenario_recover:
        return scenario_worker(args.run_dir, args.scenario_recover, args.launch_token)
    fs_path(args.output_root).mkdir(parents=True, exist_ok=True)
    # Shared OS lock prevents another batch of this experiment starting while
    # one launcher owns children. Scene locks also protect orphaned workers.
    with ExperimentLock(args.output_root / "wom_ablation_experiment.lock"):
        ensure_no_active_workers(args.output_root)
        if args.resume_batch:
            batch = args.resume_batch.resolve()
            plan = verify_batch(batch)
        else:
            batch, plan = prepare_batch(args.output_root, args.python)
        print(f"Batch: {batch}", flush=True)
        if args.prepare_only:
            return 0
        with ExperimentLock(batch / "batch.lock"):
            optional_status(batch / "parent_identity.json", process_identity())
            verify_batch(batch, plan)
            run_preflight(batch, plan)
            if args.preflight_only:
                return 0
            code = run_scenarios(batch, plan)
            analysis_code = run_analysis(batch, plan, partial=code != 0)
            return code if code else (1 if analysis_code else 0)


if __name__ == "__main__":
    raise SystemExit(main())
