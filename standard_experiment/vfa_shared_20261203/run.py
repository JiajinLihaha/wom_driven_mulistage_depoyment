"""Run the main strategy and fleet-curve ablation, with greedy taken from the main run."""

import argparse
import ast
import contextlib
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import uuid


HERE = Path(__file__).resolve().parent
FROZEN = HERE.name == "t"
ROOT = HERE.parents[2] if FROZEN else HERE.parents[1]
BATCH_ID = "vfs261204_w85_q1_gap_stop0p5"
BATCH = ROOT / "ParaTestResult" / BATCH_ID
ARCHIVE = ROOT / "ParaTestResult" / "wa261017_181948_d59d"
OLD_BATCH_HASH = "63e5323ab414b1e4f9cd4008d44f0f69249dc50226ef24a49892cff673f640ce"
OLD_AO_HASH = "7767f9c796f115899775a40158b12351fcd7a7b62d5812780bcf5b9febe26dff"
GROUPS = {5: "single_demand", 2: "single_no_linear"}
GREEDY = dict(group=1, source_group=5, phase_label="greedy_init", iteration=0)
VERSION = "shared_rollout_v5_stop_0p5pct_20261204"
DAILY_FLEET_BALANCE_VERSION = "regional_start_end_equal_v1"
OVERLAYS = {"adp_trainer.py", "model.py", "config.py", "value_function.py"}
CHANGES = {
    "VF_LAZY_BIN_INIT": False, "LAMBDA_1": 3, "LAMBDA_2": 17, "VFA_VERSION": VERSION,
    "ADP_CONVERGENCE_TOL": 0.005,
    "GUROBI_TIME_LIMIT": None, "MIP_GAP": 0.005, "ROLLOUT_TIME_LIMIT": None, "ROLLOUT_MIP_GAP": 0.01,
}
WORKBOOK_HASH = "7cd7eacbae169c25bd48c4402fe0dc8f624361e8db5dfa5888eff751ecf437c1"
THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def observe(path):
    try:
        return read(path)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        return {"read_warning": str(exc)}


def record(path, value, exclusive=False):
    data = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    if exclusive:
        with path.open("x", encoding="utf-8") as f:
            f.write(data)
        return
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex[:8] + ".tmp")
    temporary.write_text(data, encoding="utf-8")
    for attempt in range(8):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.1 * (attempt + 1))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def insist(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, expected):
    insist(sha(path) == expected, "File fingerprint mismatch: " + str(path))
    return path


def check_daily_fleet_model(path):
    # Preflight must not import the solver, open a license, or load a policy.
    tree = ast.parse(path.read_bytes(), filename=str(path))
    values = [node.value.value for node in tree.body
              if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant)
              and any(isinstance(target, ast.Name) and target.id == "DAILY_FLEET_BALANCE_VERSION"
                      for target in node.targets)]
    insist(values == [DAILY_FLEET_BALANCE_VERSION],
           "Model lacks the required regional daily fleet balance version: " + str(path))


def group_env(variant):
    env = os.environ.copy()
    for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR", "PYTHONPATH"):
        env.pop(key, None)
    env.update(AEV_VFA_VARIANT=variant, ADP_WOM_FEEDBACK_ENABLED="1",
               ADP_CREDIT_LIMIT="30000000", P_O="10", ADP_GUROBI_THREADS="6",
               ADP_VERBOSE_INFEASIBLE_SKIP="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    env.update(dict.fromkeys(THREAD_KEYS, "1"))
    return env


def effective_configuration(code, variant, reference):
    overrides = group_env(variant)
    prior = os.environ.copy()
    try:
        os.environ.clear()
        os.environ.update(overrides)
        spec = runpy.run_path(str(code / "config.py"))
        assert_profile(spec, variant)
        cfg = {k: v for k, v in spec.items()
               if k.isupper() and isinstance(v, (str, int, float, bool, list, tuple, type(None)))}
        cfg = json.loads(json.dumps(cfg))
        for key, expected in {**reference, **CHANGES}.items():
            insist(key in cfg and cfg[key] == expected, f"Reference configuration drift at {key}")
        return cfg
    finally:
        os.environ.clear()
        os.environ.update(prior)


def assert_profile(spec, variant):
    insist(spec["wom_model_profile"]() == {"wom_feedback_enabled": True, "model_variant": "wom_feedback_on_v1"},
           "WOM market profile differs from reference")
    profile = spec["vfa_model_profile"]()
    insist(profile["vfa_variant"] == spec["VFA_VARIANT"] == variant
           and profile["vfa_version"] == spec["VFA_VERSION"] == VERSION
           and variant in GROUPS.values() and spec["VFA_INDEXED"] is False
           and spec["VFA_LINEAR"] is (variant == "single_demand"), "VFA profile mismatch")


def demand_inputs(old):
    import numpy as np
    folder = HERE / "input"
    meta = read(folder / "demand_manifest.json")
    insist(meta["source_sha256"] == WORKBOOK_HASH, "Unexpected demand workbook")
    checked(Path(meta["source_xlsx"]), WORKBOOK_HASH)
    checked(folder / "source.xlsx", WORKBOOK_HASH)
    data = checked(folder / "real_data.npz", meta["data_sha256"])
    previous = checked(ARCHIVE / "c/data/real_data.npz", old["data_sha256"])
    insist(meta["tau_archive_sha256"] == old["data_sha256"], "Wrong travel-time reference")
    with np.load(previous, allow_pickle=False) as ref, np.load(data, allow_pickle=False) as new:
        m = new["M"]
        insist(np.array_equal(ref["tau"], new["tau"]), "Travel times changed")
        insist(m.shape == (10, 10, 64) and meta["matched_cells"] == m.size
               and np.isfinite(m).all() and (m >= 0).all() and np.equal(m, np.floor(m)).all()
               and np.trace(m).sum() == 0 and m.sum() == meta["demand_total"] == 280001
               and m.sum(axis=(0, 1)).tolist() == meta["by_slot"]
               and np.count_nonzero(m != ref["M"]) == meta["changed_cells"] > 0,
               "Demand integrity check failed")
    return meta, {"c/data/" + name: folder / name for name in
                  ("source.xlsx", "real_data.npz", "demand_manifest.json")}


def source_inputs():
    old = read(checked(ARCHIVE / "batch_manifest.json", OLD_BATCH_HASH))
    ao = read(checked(ARCHIVE / "ao/run_manifest.json", OLD_AO_HASH))
    src = {name: checked(ARCHIVE / "c" / name, h) for name, h in old["source_sha256"].items()}
    overlays = {p.name: p for p in (HERE / "engine").glob("*.py")}
    insist(set(overlays) == OVERLAYS, "Expected the four shared initialization source overlays")
    src.update(overlays)
    demand, files = demand_inputs(old)
    runner = checked(ARCHIVE / "t/run_baseline_budgeted.py", old["runner_sha256"])
    python = Path(old["python_executable"])
    insist(python.is_file(), "Archived interpreter missing: " + str(python))
    return old, ao, src, overlays, demand, files, runner, python


def prepare(save):
    insist(not FROZEN, "Prepare using the project entry point")
    old, ao, src, overlays, demand, files, runner, python = source_inputs()
    check_daily_fleet_model(src["model.py"])
    codes = {name: sha(path) for name, path in src.items()}
    targets = {"c/" + name: path for name, path in src.items()}
    targets.update({**files, "t/run_baseline_budgeted.py": runner,
                    "t/run.py": Path(__file__).resolve(), "t/prepare_demand.py": HERE / "prepare_demand.py"})
    expected = {name: sha(path) for name, path in targets.items()}
    free_bytes = shutil.disk_usage(BATCH.parent).free
    with tempfile.TemporaryDirectory(prefix=".vfa_", dir=BATCH.parent) as tmp:
        stage = Path(tmp) / BATCH.name
        for name, source in targets.items():
            dest = stage / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            checked(dest, expected[name])
            if name.endswith(".py"):
                compile(dest.read_bytes(), str(dest), "exec")
        plan = dict(batch_id=BATCH.name, batch_directory=str(BATCH), python_executable=str(python),
                    reference_batch=str(ARCHIVE), reference_batch_sha256=OLD_BATCH_HASH,
                    reference_ao_manifest_sha256=OLD_AO_HASH, prepared_at_utc=utc(),
                    reference_configuration=ao["configuration"], source_sha256=codes,
                    frozen_sha256=expected, data_file=str(BATCH / "c/data/real_data.npz"),
                    data_sha256=demand["data_sha256"], runner_sha256=old["runner_sha256"],
                    demand_manifest_sha256=expected["c/data/demand_manifest.json"],
                    source_xlsx=demand["source_xlsx"], source_xlsx_sha256=demand["source_sha256"],
                    demand_total=demand["demand_total"], greedy_reference=GREEDY,
                    vfa_version=VERSION, daily_fleet_balance_version=DAILY_FLEET_BALANCE_VERSION,
                    configuration_changes=CHANGES,
                    source_dir=str(BATCH / "c"), worker_script=str(BATCH / "t/run_baseline_budgeted.py"),
                    financing=ao["financing"], max_parallel=2, threads_per_worker=6,
                    blas_threads_per_worker=1, soft_stop_utc=None, hard_stop_utc=None,
                    overlays={k: {"reference_sha256": old["source_sha256"].get(k),
                                  "variant_sha256": codes[k]} for k in sorted(overlays)},
                    preflight_free_bytes=free_bytes, scenarios=[], run_manifest_sha256={})
        for group, variant in GROUPS.items():
            folder = f"g{group}"
            scene = {**ao["scenario"], "name": variant, "group": group, "vfa_variant": variant,
                     "run_directory": str(BATCH / folder)}
            cfg = effective_configuration(stage / "c", variant, ao["configuration"])
            manifest = {k: plan[k] for k in ("batch_id", "batch_directory", "source_dir", "source_sha256",
                                              "worker_script", "data_file", "data_sha256", "runner_sha256",
                                              "financing", "soft_stop_utc", "hard_stop_utc",
                                              "source_xlsx_sha256", "demand_manifest_sha256", "vfa_version",
                                              "daily_fleet_balance_version")}
            for k in ("model_profile", "model_variant", "wom_feedback_enabled", "financing_profile",
                      "profit_reporting_version", "selection_metric", "file_prefix", "save_selected_capsules"):
                manifest[k] = ao[k]
            manifest.update(scenario=scene, configuration=cfg, vfa_variant=variant,
                            delivery_deadline_utc=None, python_executable=str(python))
            group_dir = stage / folder
            group_dir.mkdir()
            record(group_dir / "run_manifest.json", manifest)
            plan["run_manifest_sha256"][folder] = sha(group_dir / "run_manifest.json")
            plan["scenarios"].append(scene)
        record(stage / "batch_manifest.json", plan)
        _verify_files(stage)
        if save:
            if BATCH.exists():
                raise FileExistsError("Batch already exists: " + str(BATCH))
            stage.rename(BATCH)
    return {"action": "prepared" if save else "offline_preflight", "batch": str(BATCH),
            "frozen_files": len(expected), "overlays": sorted(overlays),
            "daily_fleet_balance_version": DAILY_FLEET_BALANCE_VERSION,
            "adp_groups": list(GROUPS), "greedy_reference": GREEDY, "demand_total": demand["demand_total"],
            "data_sha256": demand["data_sha256"], "configuration_changes": CHANGES, "free_bytes": free_bytes}


def verify():
    return _verify_files(BATCH)


def _verify_files(files_root):
    """Validate a staged or published freeze against the intended execution paths."""
    plan = read(files_root / "batch_manifest.json")
    insist(plan["batch_id"] == BATCH.name == BATCH_ID and plan["batch_directory"] == str(BATCH), "Wrong batch")
    insist(plan.get("daily_fleet_balance_version") == DAILY_FLEET_BALANCE_VERSION,
           "Daily fleet balance mismatch")
    insist(plan["source_dir"] == str(BATCH / "c")
           and plan["worker_script"] == str(BATCH / "t/run_baseline_budgeted.py")
           and plan["frozen_sha256"]["t/run.py"] == sha(Path(__file__))
           and plan["source_sha256"]["model.py"] == plan["frozen_sha256"]["c/model.py"]
           and plan["overlays"]["model.py"]["variant_sha256"] == plan["source_sha256"]["model.py"],
           "Frozen model or worker path mismatch")
    insist(plan["vfa_version"] == VERSION and plan["greedy_reference"] == GREEDY and plan["max_parallel"] == 2
           and plan["threads_per_worker"] == 6 and plan["configuration_changes"] == CHANGES
           and plan["reference_ao_manifest_sha256"] == OLD_AO_HASH, "Experiment setup mismatch")
    insist([(s["group"], s["vfa_variant"]) for s in plan["scenarios"]] == list(GROUPS.items())
           and set(plan["run_manifest_sha256"]) == {f"g{g}" for g in GROUPS},
           "Unexpected batch scenario roster")
    for name, h in plan["frozen_sha256"].items():
        checked(files_root / name, h)
    check_daily_fleet_model(files_root / "c/model.py")
    demand = read(checked(files_root / "c/data/demand_manifest.json", plan["demand_manifest_sha256"]))
    insist(plan["source_xlsx_sha256"] == demand["source_sha256"] == WORKBOOK_HASH
           == plan["frozen_sha256"]["c/data/source.xlsx"]
           and plan["data_sha256"] == demand["data_sha256"] == plan["frozen_sha256"]["c/data/real_data.npz"]
           and plan["data_file"] == str(BATCH / "c/data/real_data.npz"), "Demand provenance mismatch")
    for group, variant in GROUPS.items():
        folder = f"g{group}"
        directory = BATCH / folder
        item = read(checked(files_root / folder / "run_manifest.json", plan["run_manifest_sha256"][folder]))
        insist(all(k in item["configuration"] and item["configuration"][k] == v for k, v in CHANGES.items()),
               "Effective group configuration differs from the baseline changes")
        insist(item["scenario"]["vfa_variant"] == variant and item["vfa_variant"] == variant
               and item["scenario"]["group"] == group and item["vfa_version"] == VERSION
               and all(item.get(k) == plan[k] for k in ("batch_id", "batch_directory", "daily_fleet_balance_version",
                        "data_file", "data_sha256", "source_dir", "source_sha256", "worker_script",
                        "demand_manifest_sha256", "source_xlsx_sha256", "runner_sha256", "financing"))
               and item["scenario"]["run_directory"] == str(directory), "Wrong group manifest")
    return plan


def identity():
    import psutil
    p = psutil.Process()
    return {"pid": p.pid, "parent_pid": p.ppid(), "created": p.create_time(), "cmd": p.cmdline(), "utc": utc()}


def alive(identity_record):
    import psutil
    if not identity_record.get("pid"):
        return False
    try:
        p = psutil.Process(identity_record["pid"])
        return p.create_time() == identity_record["created"] and p.is_running()
    except (psutil.Error, KeyError):
        return False


def worker(group):
    variant = GROUPS[group]
    plan = verify()
    directory = BATCH / f"g{group}"
    entry = {**identity(), "vfa_variant": variant, "vfa_version": VERSION,
             "run_manifest_sha256": plan["run_manifest_sha256"][f"g{group}"]}
    record(directory / "worker_identity.json", entry, exclusive=True)
    code = 1
    try:
        insist(os.environ.get("AEV_VFA_VARIANT") == variant
               and os.environ.get("ADP_GUROBI_THREADS") == "6"
               and all(os.environ.get(k) == "1" for k in THREAD_KEYS), "Worker environment/manifest mismatch")
        cfg = effective_configuration(BATCH / "c", variant, plan["reference_configuration"])
        insist(cfg == read(directory / "run_manifest.json")["configuration"], "Runtime configuration mismatch")
        # The archived worker binds data/files/configuration/scene to each checkpoint.
        # It also records every solve and saves the best complete trajectory.
        from types import SimpleNamespace
        archived_worker = runpy.run_path(str(BATCH / "t/run_baseline_budgeted.py"))["worker"]
        code = archived_worker(SimpleNamespace(run_dir=directory))
        state = read(directory / "run_state.json")
        insist(state["status"] == "completed" and state["successful_train_forward_count"] > 0
               and state["has_complete_selected_policy"], "Worker did not produce a completed ADP policy")
    except Exception:
        code = 1
        traceback.print_exc()
    record(directory / "worker_exit.json", {**entry, "returncode": code, "ended_at_utc": utc()})
    return code


@contextlib.contextmanager
def process_lock(lock_path):
    # The operating system releases this lock even after an abrupt process exit.
    with lock_path.open("a+b") as f:
        if f.tell() == 0:
            f.write(b"x")
            f.flush()
        f.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def locked(path):
    # Windows byte-range locks also reject reads, even across process namespaces.
    try:
        with path.open("rb") as f:
            if os.name == "nt":
                f.read(1)
            else:
                import fcntl
                fcntl.flock(f.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    return False


def child(plan, args, log, env=None):
    cmd = [plan["python_executable"], "-B", "-u", str(BATCH / "t/run.py"), *args]
    flags = subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
    with log.open("ab") as stream:
        return subprocess.Popen(cmd, cwd=BATCH / "c", env=env, stdin=subprocess.DEVNULL,
                                stdout=stream, stderr=subprocess.STDOUT, creationflags=flags,
                                start_new_session=os.name != "nt")


def supervise():
    plan = verify()
    with process_lock(BATCH / "supervisor.lock"):
        if (BATCH / "batch_exit.json").exists():
            return int(not read(BATCH / "batch_exit.json")["all_completed"])
        record(BATCH / "supervisor_identity.json", identity())
        active, outcomes = {}, {}
        for group in GROUPS:
            d = BATCH / f"g{group}"
            receipt = observe(d / "worker_exit.json")
            if "returncode" in receipt:
                outcomes[group] = receipt["returncode"]
            elif receipt or (d / "launch.json").exists():
                # A live orphan can finish normally when its supervisor is resumed.
                # A lost launch is flagged; a full scenario is never silently restarted.
                active[group] = None
        pending = [g for g in GROUPS if g not in active and g not in outcomes]
        while pending or active:
            for group, proc in list(active.items()):
                d = BATCH / f"g{group}"
                if proc is not None and proc.poll() is None:
                    continue
                if proc is None and not (d / "worker_exit.json").exists():
                    if locked(d / "worker.lock"):
                        continue
                    entry = observe(d / "worker_identity.json")
                    if not entry:
                        receipt = observe(d / "launch.json")
                        if not receipt.get("utc"):
                            continue
                        # Allow recovery during the gap between Popen and child self-identification.
                        if (dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(receipt["utc"])).total_seconds() < 120:
                            continue
                    if entry.get("read_warning") or alive(entry):
                        continue
                exit_info = observe(d / "worker_exit.json")
                if exit_info.get("read_warning"):
                    continue
                if not exit_info:
                    record(d / "supervisor_error.json", {"utc": utc(), "reason": "worker exited without receipt",
                                                         "process_exit": None if proc is None else proc.returncode})
                outcomes[group] = exit_info.get("returncode", 1)
                del active[group]
            while pending and len(active) < plan["max_parallel"]:
                group = pending.pop(0)
                d = BATCH / f"g{group}"
                try:
                    record(d / "launch.json", {"utc": utc(), "variant": GROUPS[group], "parent": os.getpid()},
                           exclusive=True)
                    active[group] = child(plan, ["worker", "--group", str(group)], d / "run_stdout.log",
                                          group_env(GROUPS[group]))
                except OSError as exc:
                    record(d / "supervisor_error.json", {"utc": utc(), "error": repr(exc)})
                    outcomes[group] = 1
            if pending or active:
                time.sleep(3)
        record(BATCH / "batch_exit.json", {"utc": utc(), "group_returncodes": outcomes,
                                           "all_completed": all(value == 0 for value in outcomes.values())})
        return int(any(outcomes.values()))


def status():
    result = {"batch": str(BATCH), "utc": utc(), "supervisor": observe(BATCH / "supervisor_identity.json"),
              "result": observe(BATCH / "batch_exit.json"), "groups": {}}
    result["supervisor_alive"] = locked(BATCH / "supervisor.lock") or alive(result["supervisor"])
    for g, variant in GROUPS.items():
        d = BATCH / f"g{g}"
        state, raw = observe(d / "run_state.json"), observe(d / "run_stage_records.json")
        forwards = [x for x in raw.get("forwards", []) if x["phase_label"] == "train" and len(x["stage_records"]) == 12]
        identity_record = observe(d / "worker_identity.json")
        summary = {key: state[key] for key in ("phase", "status", "iteration", "solve_count", "best",
                       "elapsed_seconds", "current_model", "updated_at_utc", "read_warning") if key in state}
        summary.update(variant=variant, launched=(d / "launch.json").exists(), completed_train=len(forwards),
                       worker_pid=identity_record.get("pid"), worker_alive=locked(d / "worker.lock") or alive(identity_record),
                       exit=observe(d / "worker_exit.json").get("returncode"), error=observe(d / "supervisor_error.json"))
        if raw.get("read_warning"):
            summary.update(raw_warning=raw["read_warning"], completed_train=None)
        result["groups"][g] = summary
        if g == GREEDY["source_group"]:
            rows = next((x["stage_records"] for x in raw.get("forwards", [])
                         if x["phase_label"] == GREEDY["phase_label"] and x["iteration"] == GREEDY["iteration"]), [])
            result["groups"][1] = {**GREEDY, "quarters": len(rows), "complete": len(rows) == 12}
            if raw.get("read_warning"):
                result["groups"][1].update(quarters=None, complete=None, read_warning=raw["read_warning"])
    return result


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    insist(not FROZEN or HERE.parent == BATCH, "Frozen entry point is in the wrong batch directory")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight", "prepare", "verify", "start", "supervise", "worker", "status"])
    parser.add_argument("--group", type=int, choices=GROUPS)
    args = parser.parse_args()
    if args.action in ("preflight", "prepare"):
        result = prepare(args.action == "prepare")
    elif args.action == "status":
        result = status()
    elif args.action == "worker":
        insist(FROZEN and args.group in GROUPS, "Use the frozen supervisor to start groups")
        with process_lock(BATCH / f"g{args.group}" / "worker.lock"):
            return worker(args.group)
    elif args.action == "supervise":
        insist(FROZEN, "Use the frozen supervisor")
        return supervise()
    elif args.action == "verify":
        plan = verify()
        result = {"fingerprints_verified": len(plan["frozen_sha256"]), "groups": list(GROUPS),
                  "daily_fleet_balance_version": plan["daily_fleet_balance_version"]}
    else:
        plan = verify()
        if ((BATCH / "batch_exit.json").exists() or locked(BATCH / "supervisor.lock")
                or alive(observe(BATCH / "supervisor_identity.json"))):
            return print("Batch already running or finished.")
        proc = child(plan, ["supervise"], BATCH / "supervisor.log")
        result = {"submitted_supervisor_pid": proc.pid, "batch": str(BATCH)}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
