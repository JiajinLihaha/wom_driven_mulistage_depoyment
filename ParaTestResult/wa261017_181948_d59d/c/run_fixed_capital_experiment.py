"""Independent fixed-fleet searches at five credit limits, with isolated frozen outputs."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback
import uuid

from fixed_capital_common import ExperimentLock, fs_path, read_json, sha256, verify_candidate_summary, write_csv, write_json
from profit_reporting import report_discounted_profit

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "standard_experiment" / "fixed_capital_experiment"
PYTHON = Path(r"C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe")
CREDITS = [5000000, 10000000, 15000000, 20000000, 30000000]
THREADS = 6
MAX_PARALLEL = 3
COARSE_STEP = 50
NEAR_FRACTION = .02
CORE_FILES = ["config.py", "funding.py", "model.py", "demand.py", "network.py", "load_data.py", "value_function.py", "profit_reporting.py", "run_fixed_fleet.py"]
CONTROL_FILES = ["run_fixed_capital_experiment.py", "fixed_capital_common.py", "fixed_capital_worker.py"]


def now():
    return datetime.now(timezone.utc).isoformat()


def publish_progress(path, value):
    """Optional status publication must not interrupt an active solver."""
    try:
        write_json(path, value)
        return True
    except OSError as error:
        print(f"[control] status publication failed at {path}: {error}; continuing healthy processes", flush=True)
        return False


def verify_frozen_batch(batch, plan):
    if plan["batch_id"] != Path(batch).name:
        raise ValueError("Batch identity differs from its directory")
    for name, wanted in plan["source_sha256"].items():
        if sha256(Path(plan["code_directory"]) / name) != wanted:
            raise ValueError(f"Frozen code changed: {name}")
    if sha256(plan["data_file"]) != plan["data_sha256"]:
        raise ValueError("Frozen data changed")
    if sha256(Path(batch) / "tools/analyze_fixed_capital_experiment.py") != plan["analysis_script_sha256"]:
        raise ValueError("Frozen analysis tool changed")
    for relative, wanted in plan.get("dependencies_sha256", {}).items():
        dependency = (Path(batch) / relative).resolve()
        if not dependency.is_relative_to(Path(batch).resolve()) or sha256(dependency) != wanted:
            raise ValueError("Frozen analysis dependency changed or escaped batch")


def select_best(rows):
    valid = []
    for row in rows:
        try:
            profit = float(row["three_year_profit"])
            if row.get("feasible") is True and row.get("status_tag") == "completed_feasible" and math.isfinite(profit):
                valid.append(row)
        except (KeyError, TypeError, ValueError):
            continue
    return max(valid, key=lambda row: float(row["three_year_profit"])) if valid else None


def initial_grid(max_fleet, step=COARSE_STEP):
    maximum, step = int(max_fleet), int(step)
    if maximum < 1 or step < 1:
        raise ValueError("Positive fleet bound and step required")
    return sorted({1, maximum, *range(step, maximum + 1, step)})


def refinement_grid(rows, max_fleet, near_fraction=NEAR_FRACTION, half_window=COARSE_STEP):
    maximum = int(max_fleet)
    points = sorted({int(row["fixed_fleet"]): row for row in rows}.values(), key=lambda row: int(row["fixed_fleet"]))
    best = select_best(points)
    target = {1, maximum}
    if best is None:
        target.update(range(1, min(maximum, 2 * int(half_window)) + 1))
    cutoff = None if best is None else float(best["three_year_profit"]) - abs(float(best["three_year_profit"])) * near_fraction

    def profit(row):
        return float(row["three_year_profit"]) if select_best([row]) is not None else None

    def add_interval(left, right):
        target.update(range(max(1, int(left)), min(maximum, int(right)) + 1))

    for index, row in enumerate(points):
        fleet = int(row["fixed_fleet"])
        left = int(points[index - 1]["fixed_fleet"]) if index else 1
        right = int(points[index + 1]["fixed_fleet"]) if index + 1 < len(points) else maximum
        value = profit(row)
        adjacent = [profit(points[j]) for j in (index - 1, index + 1) if 0 <= j < len(points)]
        peak = value is not None and all(other is None or value >= other for other in adjacent)
        unknown = row.get("status_tag") in ("unresolved", "error", "unknown", "failed")
        if peak or unknown or (value is not None and value >= cutoff):
            add_interval(min(left, fleet - half_window), max(right, fleet + half_window))
        if index:
            previous = points[index - 1]
            if (profit(previous) is not None) != (value is not None):
                add_interval(int(previous["fixed_fleet"]), fleet)
    return sorted(target)


def environment():
    env = os.environ.copy()
    env.update({"P_O": "10", "ADP_GUROBI_THREADS": str(THREADS), "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    return env


def capture_config():
    os.environ.update({"P_O": "10", "ADP_GUROBI_THREADS": str(THREADS)})
    import config
    return {key: value for key, value in vars(config).items() if key.isupper() and isinstance(value, (str, int, float, bool, list, tuple, type(None)))}


def adp_sources():
    directories = [ROOT / "standard_experiment/capital_parallel_experiment" / name for name in ("capital_500", "capital_1000", "capital_1500")]
    directories += [ROOT / "ParaTestResult/ac20_resume_20261011_0125", ROOT / "ParaTestResult/ac30_20261011_153017"]
    result = []
    for credit, directory, prefix in zip(CREDITS, directories, ["adp", "adp", "adp", "ample_adp", "capital_adp"]):
        filenames = ["run_manifest.json", "run_state.json", "run_stage_records.json", prefix + "_policy_selection.json", prefix + "_funding_summary.json", prefix + "_financing_config.json"]
        hashes = {name: sha256(directory / name) for name in filenames}
        finance = read_json(directory / (prefix + "_financing_config.json"))
        if finance["credit_limit"] != credit or finance["loan_annual_interest_rate"] != .03 or finance["gamma"] != .99 or finance["funding_timing_version"] != "lease_upfront_interest_v1":
            raise ValueError("ADP source finance differs")
        old_manifest = read_json(directory / "run_manifest.json")
        for filename in CORE_FILES[:-1]:
            if sha256(ROOT / filename) != old_manifest["source_sha256"][filename]:
                raise ValueError(f"ADP and fixed shared core differ: {filename}")
        if sha256(ROOT / "data/real_data.npz") != old_manifest["data_sha256"]:
            raise ValueError("ADP and fixed real data differ")
        result.append({"name": f"capital_{credit // 10000}", "credit_limit": credit, "run_directory": str(directory), "prefix": prefix, "source_files_sha256": hashes, "shared_core_matches": True, "data_matches": True})
    return result


def search_function_fingerprints(path):
    names = {"initial_grid", "refinement_grid", "select_best"}
    import hashlib
    tree = ast.parse(fs_path(path).read_text(encoding="utf-8"))
    return {node.name: hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest()
            for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names}


def fixed_reference():
    """Authenticate the preceding fixed protocol without reusing its candidates."""
    directory = ROOT / "standard_experiment/fixed_capital_experiment/batches/run_20261012_152611_199a9e"
    manifest = read_json(directory / "batch_manifest.json")
    if read_json(directory / "batch_state.json")["status"] != "completed":
        raise ValueError("Preceding fixed reference is not completed")
    verify_frozen_batch(directory, manifest)
    for filename in CORE_FILES + ["fixed_capital_common.py", "fixed_capital_worker.py"]:
        if sha256(ROOT / filename) != manifest["source_sha256"][filename]:
            raise ValueError(f"Fixed research/capsule protocol changed: {filename}")
    if sha256(ROOT / "data/real_data.npz") != manifest["data_sha256"]:
        raise ValueError("Fixed reference real data differs")
    functions = search_function_fingerprints(ROOT / "run_fixed_capital_experiment.py")
    if functions != search_function_fingerprints(Path(manifest["code_directory"]) / "run_fixed_capital_experiment.py"):
        raise ValueError("Fixed search/ranking algorithm differs from reference")
    return {"batch_directory": str(directory), "batch_manifest_sha256": sha256(directory / "batch_manifest.json"),
            "same_research_core_data_worker": True, "search_functions_sha256": functions,
            "candidate_cache_reused": False}


def prepare_batch(*, credits=None, output_root=None, max_parallel=None):
    if not PYTHON.is_file():
        raise FileNotFoundError(PYTHON)
    credits = list(CREDITS if credits is None else credits)
    if not credits or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in credits) or len(set(credits)) != len(credits):
        raise ValueError("Distinct positive integer credit limits required")
    default_output = ROOT / "standard_experiment/fixed_capital_7000" if credits == [70000000] else OUTPUT_ROOT
    output_root = Path(output_root or default_output).resolve()
    parallel = min(MAX_PARALLEL, len(credits)) if max_parallel is None else int(max_parallel)
    if not 1 <= parallel <= min(MAX_PARALLEL, len(credits)):
        raise ValueError("Parallel count exceeds configured scenario/resource limit")
    paired = credits == CREDITS
    if not paired and credits != [70000000]:
        raise ValueError("This custom entry is authorized for one 7000-wan fixed scenario")
    configuration = capture_config()
    legacy_reporting = report_discounted_profit(configuration)
    expected_rate = .03 if legacy_reporting else 0.
    if configuration["N_STAGES"] != 12 or configuration["P_O"] != 10 or configuration["GAMMA"] != .99 or configuration["LOAN_ANNUAL_INTEREST_RATE"] != expected_rate:
        raise ValueError("Research parameters differ from the saved experiment profit/financing convention")
    # The saved ADP and preceding fixed searches use interest-bearing finance.
    # New no-interest experiments have independent sources and no controlled
    # comparison to those trajectories; their old source guards stay intact.
    sources = adp_sources() if paired and legacy_reporting else []
    reference = fixed_reference() if not paired and legacy_reporting else None
    template = "scripts/analyze_fixed_capital_experiment.py" if paired else "scripts/analyze_fixed_capital_single.py"
    if not fs_path(ROOT / template).is_file():
        raise FileNotFoundError(ROOT / template)
    identifier = f"run_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
    batch = output_root / "batches" / identifier
    fs_path(batch).mkdir(parents=True, exist_ok=False)
    code = batch / "code"
    fs_path(code).mkdir()
    files = CORE_FILES + CONTROL_FILES
    for name in files:
        if not (ROOT / name).is_file():
            raise FileNotFoundError(ROOT / name)
        shutil.copy2(fs_path(ROOT / name), fs_path(code / name))
    fs_path(code / "data").mkdir()
    shutil.copy2(fs_path(ROOT / "data/real_data.npz"), fs_path(code / "data/real_data.npz"))
    fs_path(batch / "tools").mkdir()
    shutil.copy2(fs_path(ROOT / template), fs_path(batch / "tools/analyze_fixed_capital_experiment.py"))
    dependencies = {}
    if not paired:
        name = "tools/fixed_analysis_reference.py"
        shutil.copy2(fs_path(ROOT / "scripts/analyze_fixed_capital_experiment.py"), fs_path(batch / name))
        dependencies[name] = sha256(batch / name)
    hashes = {name: sha256(code / name) for name in files}
    finance = {"funding_timing_version": configuration["FUNDING_TIMING_VERSION"], "loan_annual_interest_rate": configuration["LOAN_ANNUAL_INTEREST_RATE"], "loan_period_interest_rate": configuration["LOAN_PERIOD_INTEREST_RATE"], "loan_periods_per_year": configuration["LOAN_PERIODS_PER_YEAR"], "gamma": configuration["GAMMA"], "principal_repayment": False, "revolving_credit": False}
    expected = {"protocol_version": "fixed_myopic_canonical_renewal_v1", "n_stages": configuration["N_STAGES"], "p_o": 10., "data_file": str(code / "data/real_data.npz"), "data_sha256": sha256(code / "data/real_data.npz"), "source_sha256": hashes, "configuration": configuration, "financing_profile": finance, "lease_composition_rule": "first_quarter_all_new_then_all_renewed"}
    if not legacy_reporting:
        finance.update(value_function_gamma=configuration["GAMMA"], gamma_usage="value_function_training_only",
                       profit_reporting_version=configuration["PROFIT_REPORTING_VERSION"], selection_metric="stage_profit_sum")
        expected["profit_reporting_version"] = configuration["PROFIT_REPORTING_VERSION"]
    cases = []
    for credit in credits:
        name = f"capital_{credit // 10000}"
        directory = batch / name
        fs_path(directory).mkdir()
        upper = math.floor(credit / (configuration["DAYS_PER_STAGE"] * configuration["C_LEASE_BASE"]))
        case = {"name": name, "credit_limit": credit, "run_directory": str(directory), "initial_upper_bound": upper}
        manifest = {"batch_id": identifier, "scenario": case, "code_directory": str(code), "python_executable": str(PYTHON), "expected": {**expected, "credit_limit": credit}, "coarse_step": COARSE_STEP, "near_fraction": NEAR_FRACTION, "time_budget": None}
        write_json(directory / "run_manifest.json", manifest)
        cases.append(case)
    plan = {"schema_version": 1, "batch_id": identifier, "batch_directory": str(batch), "output_root": str(output_root), "status": "prepared", "prepared_at_utc": now(), "code_directory": str(code), "data_file": str(code / "data/real_data.npz"), "data_sha256": expected["data_sha256"], "source_sha256": hashes, "analysis_script_sha256": sha256(batch / "tools/analyze_fixed_capital_experiment.py"), "dependencies_sha256": dependencies, "configuration": configuration, "financing_profile": finance, "scenarios": cases, "adp_sources": sources, "reference_fixed_batch": reference, "max_parallel": parallel, "threads_per_worker": THREADS, "blas_threads_per_worker": 1, "search_protocol": "all_coarse_local_peaks_near_best_and_feasibility_boundaries_then_integer_refinement", "coarse_step": COARSE_STEP, "near_fraction": NEAR_FRACTION, "exhaustive_integer_search_claimed": False, "policy": "quarterly_myopic_fixed_fleet_with_canonical_renewal", "no_cross_credit_solver_cache": True}
    if not legacy_reporting:
        plan.update(profit_reporting_version=configuration["PROFIT_REPORTING_VERSION"],
                    selection_metric="stage_profit_sum", same_capital_comparison_ready=False)
    write_json(batch / "batch_manifest.json", plan)
    write_json(output_root / "latest_batch.json", {"batch_id": identifier, "batch_directory": str(batch), "status": "prepared"})
    return batch, plan


def publish_search(directory, manifest, rows, phases, status, started):
    best = select_best(rows)
    evaluated = sorted({int(row["fixed_fleet"]) for row in rows})
    upper = manifest["scenario"]["initial_upper_bound"]
    result = {
        "scenario": manifest["scenario"]["name"], "credit_limit": manifest["scenario"]["credit_limit"],
        "status": status, "updated_at_utc": now(), "elapsed_seconds": time.monotonic() - started,
        "selection_metric": "stage_profit_sum" if not report_discounted_profit(manifest["expected"]) else "undiscounted_actual_profit_after_lease_and_interest",
        "best_candidate_directory": best["candidate_dir"] if best else None,
        "best_fleet": best["fixed_fleet"] if best else None,
        "best_profit": best["three_year_profit"] if best else None,
        "evaluated_candidates": rows,
        "search_scope": {"initial_upper_bound": upper, "coarse_step": manifest["coarse_step"], "coarse_grid": phases.get("coarse", []), "refinement_grid": phases.get("refine", []), "edge_extension_grid": phases.get("edge", []), "evaluated_fleets": evaluated, "unsearched_fleets": sorted(set(range(1, upper + 1)) - set(evaluated)), "exhaustive_integer_coverage": len(evaluated) == upper, "unresolved_fleets": [row["fixed_fleet"] for row in rows if row["status_tag"] in ("unresolved", "error")], "near_fraction": manifest["near_fraction"], "refinement_rule": "all_local_peaks_near_best_and_feasibility_boundaries"},
        "global_optimum_claimed": False, "full_horizon_price_optimization_claimed": False,
    }
    fields = ["fixed_fleet", "status_tag", "feasible", "three_year_profit", "n_stages", "candidate_dir", "phase", "elapsed_seconds", "error"]
    if report_discounted_profit(manifest["expected"]):
        result["best_discounted_profit"] = best.get("discounted_profit") if best else None
        fields.insert(4, "discounted_profit")
    else:
        result["profit_reporting_version"] = "undiscounted_stage_sum_v1"
    write_json(directory / "search_result.json", result)
    write_csv(directory / "search_scan.csv", rows, fields)
    return result


def authenticated_search_rows(directory, manifest, saved_search):
    """Rebuild cache rankings from verified quarter commits, never flat scan profits."""
    from fixed_capital_worker import load_committed_prefix
    rows = []
    seen = set()
    for old in saved_search.get("evaluated_candidates", []):
        fleet = int(old["fixed_fleet"])
        if fleet in seen or not 1 <= fleet <= manifest["scenario"]["initial_upper_bound"]:
            raise ValueError("Invalid or duplicate saved fleet candidate")
        seen.add(fleet)
        candidate = Path(directory) / "candidates" / f"F{fleet:04d}"
        if Path(old["candidate_dir"]).resolve() != candidate.resolve():
            raise ValueError("Saved candidate directory differs from this scenario")
        summary = read_json(candidate / "fixed_fleet_summary.json")
        row = {**old, "three_year_profit": None, "feasible": False}
        row.pop("discounted_profit", None)
        if report_discounted_profit(manifest["expected"]):
            row["discounted_profit"] = None
        if summary is None:
            if old["status_tag"] == "completed_feasible":
                raise ValueError("A previously complete candidate summary is missing")
            row.update(status_tag="error", error="Missing candidate summary; preserved attempt requires inspection")
        else:
            if summary.get("provenance") != manifest["expected"]:
                raise ValueError("Saved candidate provenance differs")
            prefix = load_committed_prefix(candidate, manifest["expected"], fleet, manifest["scenario"]["credit_limit"])
            if prefix != summary.get("stage_metrics"):
                raise ValueError("Saved summary differs from authenticated quarter commits")
            if summary["status_tag"] == "completed_feasible":
                verify_candidate_summary(summary, manifest["expected"], fleet=fleet, credit_limit=manifest["scenario"]["credit_limit"])
                row.update(feasible=True, three_year_profit=summary["three_year_profit"])
                if report_discounted_profit(manifest["expected"]):
                    row["discounted_profit"] = summary["discounted_profit"]
            elif old["status_tag"] == "completed_feasible":
                raise ValueError("A previously complete candidate is now partial")
            row.update(status_tag=summary["status_tag"], n_stages=len(prefix), error=summary.get("failure"))
            if summary["status_tag"] not in ("completed_feasible", "budget_precheck_infeasible", "unresolved", "error"):
                row.update(status_tag="error", error="Previously interrupted partial candidate retained; inspect before explicit continuation")
        rows.append(row)
    return rows


def scenario_worker(directory):
    from fixed_capital_worker import run_candidate
    directory = Path(directory)
    manifest = read_json(directory / "run_manifest.json")
    expected = manifest["expected"]
    for name, digest in expected["source_sha256"].items():
        if sha256(Path(manifest["code_directory"]) / name) != digest:
            raise ValueError("Frozen source hash changed")
    if sha256(expected["data_file"]) != expected["data_sha256"]:
        raise ValueError("Frozen data hash changed")
    import psutil
    process = psutil.Process()
    with ExperimentLock(directory / "scenario.lock"):
        write_json(directory / "process_identity.json", {"pid": os.getpid(), "create_time": process.create_time(), "command": process.cmdline(), "parent_pid": os.getppid(), "batch_id": manifest["batch_id"]})
        started = time.monotonic()
        old = read_json(directory / "search_result.json", {})
        rows = authenticated_search_rows(directory, manifest, old)
        by_fleet = {int(row["fixed_fleet"]): row for row in rows}
        phases = {"coarse": initial_grid(manifest["scenario"]["initial_upper_bound"], manifest["coarse_step"]), "refine": [], "edge": []}
        calls = 0

        def evaluate(grid, phase):
            nonlocal calls
            for fleet in grid:
                if fs_path(directory / "stop_requested.json").exists():
                    raise KeyboardInterrupt
                candidate = directory / "candidates" / f"F{fleet:04d}"
                if fleet in by_fleet:
                    continue
                publish_progress(directory / "search_state.json", {"status": "running", "phase": phase, "current_fleet": fleet, "evaluated_count": len(rows), "pid": os.getpid(), "updated_at_utc": now(), "best": select_best(rows)})
                def progress(summary):
                    publish_progress(directory / "search_state.json", {"status": "running", "phase": phase, "current_fleet": fleet, "completed_stage_count": summary["completed_stage_count"], "candidate_status": summary["status_tag"], "evaluated_count": len(rows), "pid": os.getpid(), "updated_at_utc": now(), "best": select_best(rows)})
                    if fs_path(directory / "stop_requested.json").exists():
                        raise KeyboardInterrupt
                begin = time.monotonic()
                try:
                    summary = run_candidate(fleet, manifest["scenario"]["credit_limit"], candidate, expected, resume=fs_path(candidate).exists(), onprogress=progress)
                    if summary.get("status_tag") == "completed_feasible":
                        verify_candidate_summary(summary, expected, fleet=fleet, credit_limit=manifest["scenario"]["credit_limit"])
                    row = {"fixed_fleet": fleet, "feasible": summary.get("feasible", False), "three_year_profit": summary.get("three_year_profit"), "status_tag": summary["status_tag"], "n_stages": len(summary.get("stage_metrics", [])), "candidate_dir": str(candidate), "phase": phase, "elapsed_seconds": time.monotonic() - begin, "error": summary.get("failure")}
                    if report_discounted_profit(expected):
                        row["discounted_profit"] = summary.get("discounted_profit")
                except KeyboardInterrupt:
                    raise
                except Exception as error:
                    # Preserve the attempt, do not mark solver/control errors as infeasibility.
                    write_json(candidate / "candidate_error.json", {"error": str(error), "traceback": traceback.format_exc(), "updated_at_utc": now()})
                    row = {"fixed_fleet": fleet, "feasible": False, "three_year_profit": None, "status_tag": "error", "n_stages": 0, "candidate_dir": str(candidate), "phase": phase, "elapsed_seconds": time.monotonic() - begin, "error": str(error)}
                    if report_discounted_profit(expected):
                        row["discounted_profit"] = None
                rows.append(row)
                by_fleet[fleet] = row
                calls += 1
                publish_search(directory, manifest, rows, phases, "running", started)
                print(f"[{manifest['scenario']['name']}] {phase} F={fleet} {row['status_tag']} profit={row['three_year_profit']} evaluated={len(rows)}", flush=True)
                # Repeated operational failure is a blocking fault, not thousands of invalid cases.
                if len(rows) >= 3 and all(row["status_tag"] == "error" for row in rows[-3:]):
                    raise RuntimeError("Three consecutive candidate errors; inspect preserved logs")

        try:
            evaluate(phases["coarse"], "coarse")
            coarse_rows = [by_fleet[fleet] for fleet in phases["coarse"]]
            phases["refine"] = refinement_grid(coarse_rows, manifest["scenario"]["initial_upper_bound"], manifest["near_fraction"])
            evaluate(phases["refine"], "refine")
            # If a newly discovered winner sits against an untested integer, extend locally.
            while select_best(rows):
                winner = int(select_best(rows)["fixed_fleet"])
                missing_neighbors = [value for value in (winner - 1, winner + 1) if 1 <= value <= manifest["scenario"]["initial_upper_bound"] and value not in by_fleet]
                if not missing_neighbors:
                    break
                extension = list(range(max(1, winner - COARSE_STEP), min(manifest["scenario"]["initial_upper_bound"], winner + COARSE_STEP) + 1))
                phases["edge"] = sorted(set(phases["edge"] + extension))
                evaluate(extension, "edge")
            unknown = any(row["status_tag"] in ("unresolved", "error") for row in rows)
            status = "completed_with_unresolved" if unknown else "completed"
            result = publish_search(directory, manifest, rows, phases, status, started)
            write_json(directory / "search_state.json", {"status": status, "phase": "finished", "pid": os.getpid(), "updated_at_utc": now(), "evaluated_count": len(rows), "best": select_best(rows)})
            return 0 if not unknown else 2
        except BaseException as error:
            status = "cancelled" if isinstance(error, KeyboardInterrupt) else "error"
            publish_search(directory, manifest, rows, phases, status, started)
            write_json(directory / "search_state.json", {"status": status, "pid": os.getpid(), "updated_at_utc": now(), "error": str(error), "traceback": traceback.format_exc(), "best": select_best(rows)})
            raise


def license_probe():
    import gurobipy as gp
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        env.start()
        with gp.Model(env=env) as model:
            model.Params.Threads = THREADS
            variables = model.addVars(5000, vtype=gp.GRB.BINARY)
            model.addConstr(variables.sum() <= 2500)
            model.setObjective(variables.sum(), gp.GRB.MAXIMIZE)
            model.optimize()
            if model.Status != gp.GRB.OPTIMAL:
                raise RuntimeError("Gurobi preflight failed")
    return 0


def supervise(batch, plan):
    import psutil
    verify_frozen_batch(batch, plan)
    max_parallel = int(plan.get("max_parallel", MAX_PARALLEL))
    if not 1 <= max_parallel <= MAX_PARALLEL:
        raise ValueError("Invalid frozen parallel resource count")
    with ExperimentLock(batch / "batch.lock"):
        if os.name == "nt":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        proc = psutil.Process()
        write_json(batch / "process_identity.json", {"pid": proc.pid, "create_time": proc.create_time(), "command": proc.cmdline(), "batch_id": plan["batch_id"]})
        pending, active, finished = list(plan["scenarios"]), [], []
        state_path = batch / "batch_state.json"
        write_json(state_path, {"status": "preflight", "updated_at_utc": now(), "finished": []})
        probes = []
        for index in range(max_parallel):
            handle = fs_path(batch / f"preflight_{index}.log").open("a", encoding="utf-8")
            job = subprocess.Popen([str(PYTHON), "-u", "-B", str(fs_path(Path(plan["code_directory"]) / "run_fixed_capital_experiment.py")), "--license-probe"], env=environment(), stdout=handle, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            probes.append((job, handle))
        preflight_codes = []
        for job, handle in probes:
            code = job.wait()
            preflight_codes.append(code)
            handle.close()
        write_json(batch / "preflight_result.json", {"returncodes": preflight_codes, "passed": not any(preflight_codes), "models": f"{max_parallel} concurrent 5000-binary license probes", "updated_at_utc": now()})
        if any(preflight_codes):
            write_json(state_path, {"status": "preflight_failed", "updated_at_utc": now(), "finished": [], "candidate_search_started": False})
            raise RuntimeError("Parallel license preflight failed; no candidate search started")
        try:
            while pending or active:
                while pending and len(active) < max_parallel:
                    case = pending.pop(0)
                    directory = Path(case["run_directory"])
                    saved = read_json(directory / "search_result.json", {})
                    if saved.get("status") in ("completed", "completed_with_unresolved"):
                        case_manifest = read_json(directory / "run_manifest.json")
                        verified_rows = authenticated_search_rows(directory, case_manifest, saved)
                        best = select_best(verified_rows)
                        if best is not None and (best["fixed_fleet"] != saved["best_fleet"] or best["three_year_profit"] != saved["best_profit"]):
                            raise ValueError("Saved completed search ranking differs from authenticated candidates")
                        if best is None and (saved.get("best_fleet") is not None or saved.get("best_profit") is not None):
                            raise ValueError("Saved search claims a best fleet without a complete candidate")
                        finished.append({"name": case["name"], "returncode": 0 if saved["status"] == "completed" else 2, "run_directory": str(directory), "status": "already_finished_same_batch"})
                        continue
                    handle = fs_path(directory / "run_stdout.log").open("a", encoding="utf-8")
                    command = [str(PYTHON), "-u", "-B", str(fs_path(Path(plan["code_directory"]) / "run_fixed_capital_experiment.py")), "--scenario-worker", "--case-dir", str(directory)]
                    try:
                        child = subprocess.Popen(command, cwd=str(fs_path(directory)), env=environment(), stdout=handle, stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
                    except OSError as error:
                        handle.close()
                        finished.append({"name": case["name"], "returncode": -1, "run_directory": str(directory), "status": "launch_failed", "error": str(error)})
                        print(f"[control] could not start {case['name']}: {error}; preserving other scenarios", flush=True)
                        continue
                    info = {"pid": child.pid, "create_time": None, "command": command}
                    active.append({"case": case, "process": child, "handle": handle, "identity": info})
                    try:
                        identity = psutil.Process(child.pid)
                        info.update(create_time=identity.create_time(), command=identity.cmdline(), identity_verified=True)
                    except psutil.Error as error:
                        info.update(identity_verified=False, identity_read_error=str(error))
                        print(f"[control] child identity temporarily unavailable for {case['name']}; retaining process handle", flush=True)
                for job in list(active):
                    code = job["process"].poll()
                    if code is not None:
                        job["handle"].close()
                        finished.append({"name": job["case"]["name"], "returncode": code, "run_directory": job["case"]["run_directory"]})
                        active.remove(job)
                # Monitor process handles; a progress JSON reader cannot cancel a healthy worker.
                publish_progress(state_path, {"status": "running", "updated_at_utc": now(), "active": [{**job["case"], **job["identity"]} for job in active], "pending": pending, "finished": finished})
                if pending or active:
                    time.sleep(20)
        except KeyboardInterrupt:
            for job in active:
                write_json(Path(job["case"]["run_directory"]) / "stop_requested.json", {"requested_at_utc": now(), "reason": "human_cancelled"})
            for job in active:
                job["process"].wait()
                job["handle"].close()
            write_json(state_path, {"status": "cancelled", "updated_at_utc": now(), "finished": finished})
            raise
        publish_progress(state_path, {"status": "analyzing", "updated_at_utc": now(), "finished": finished})
        with fs_path(batch / "analysis.log").open("a", encoding="utf-8") as handle:
            analysis = subprocess.run([str(PYTHON), "-u", "-B", str(fs_path(batch / "tools/analyze_fixed_capital_experiment.py")), "--batch-dir", str(batch)], env=environment(), stdout=handle, stderr=subprocess.STDOUT)
        status = "completed" if all(item["returncode"] == 0 for item in finished) and analysis.returncode == 0 else "attention_required"
        write_json(state_path, {"status": status, "updated_at_utc": now(), "finished": finished, "analysis_returncode": analysis.returncode})
        write_json(Path(plan["output_root"]) / "latest_batch.json", {"batch_id": plan["batch_id"], "batch_directory": str(batch), "status": status, "analysis_returncode": analysis.returncode})
        return 0 if status == "completed" and analysis.returncode == 0 else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume-batch", type=Path)
    parser.add_argument("--scenario-worker", action="store_true")
    parser.add_argument("--case-dir", type=Path)
    parser.add_argument("--license-probe", action="store_true")
    parser.add_argument("--credit-limit", action="append", type=int)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--max-parallel", type=int)
    args = parser.parse_args()
    if args.license_probe:
        return license_probe()
    if args.scenario_worker:
        return scenario_worker(args.case_dir)
    if args.resume_batch:
        if args.credit_limit or args.output_root or args.max_parallel is not None:
            raise ValueError("Continuation must use the frozen batch parameters")
        batch = args.resume_batch.resolve()
        plan = read_json(batch / "batch_manifest.json")
        output_root = Path(plan["output_root"])
        if not batch.is_relative_to(output_root.resolve()):
            raise ValueError("Batch is outside its declared experiment output root")
    else:
        default_output = ROOT / "standard_experiment/fixed_capital_7000" if args.credit_limit == [70000000] else OUTPUT_ROOT
        output_root = (args.output_root or default_output).resolve()
    # The single output lock protects both new batch creation and manual continuation.
    with ExperimentLock(output_root / "experiment.lock"):
        if args.resume_batch:
            verify_frozen_batch(batch, plan)
        else:
            batch, plan = prepare_batch(credits=args.credit_limit, output_root=output_root, max_parallel=args.max_parallel)
        if args.prepare_only:
            print(str(batch), flush=True)
            return 0
        return supervise(batch, plan)


if __name__ == "__main__":
    raise SystemExit(main())
