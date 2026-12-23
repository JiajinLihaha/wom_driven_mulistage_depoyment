"""Evaluate the selected G5 policy. A new run never reuses another run's results.

python -B run_demand_robustness.py --workers 4
python -B run_demand_robustness.py --resume ParaTestResult/<batch>
"""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager
import csv
from datetime import datetime
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
import traceback
import uuid


ROOT = Path(__file__).resolve().parent
SOURCE = "vfs261204_w85_q1_gap_stop0p5"
SEED = 20261213
THREADS = 6
SCRIPTS = ("run_demand_robustness.py", "demand_robustness_engine.py",
           "demand_robustness_report.py", "demand_robustness_check.py")


def make_plan(replications=100):
    rng = random.Random(SEED)
    paths = []

    def add(key, factors, rep=0):
        paths.append(dict(path_id=f"{key}_{rep:02d}" if rep else key, scenario=key,
                          replicate=rep, factors=factors))

    add("base", [1.] * 12)
    for quarter in (2, 6, 10):
        for sign, shock in (("p", 1.3), ("m", 0.7)):
            factors = [1.] * 12
            factors[quarter - 1] = shock
            add(f"S{quarter:02d}{sign}", factors)
    for rep in range(1, replications + 1):
        common = [rng.uniform(-1, 1) for _ in range(12)]
        for level in (5, 10, 20, 30):
            add(f"R{level:02d}", [1 + level / 100 * z for z in common], rep)
    return paths


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def read(file):
    return json.loads(file.read_text(encoding="utf-8"))


def publish(temp, file):
    for i in range(10):
        try:
            os.replace(temp, file)
            return
        except PermissionError:
            if i == 9:
                raise
            time.sleep(0.1 * (i + 1))


def save(file, obj):
    temp = file.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    publish(temp, file)


def csv_file(file, rows):
    with file.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(batch, workers, extend_from=None):
    batch.mkdir(parents=True, exist_ok=False)
    source = ROOT / "ParaTestResult" / SOURCE
    files = {ROOT / name: "code/" + name for name in SCRIPTS}
    for name in ("c/data/real_data.npz", "g5/adp_best_policy.pkl",
                 "g5/adp_policy_selection.json", "g5/run_stage_records.json"):
        files[source / name] = "source/" + name
    for path in (source / "c").glob("*.py"):
        files[path] = "source/c/" + path.name
    for file, rel in files.items():
        dest = batch / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(file, dest)
    plan = make_plan()
    save(batch / "plan.json", plan)
    csv_file(batch / "factors.csv", [
        dict(path_id=p["path_id"], **{f"Q{q}": v for q, v in enumerate(p["factors"], 1)})
        for p in plan])
    (batch / "paths").mkdir()
    manifest = {
        "protocol": "demand_robustness_g5_commit_leases_v1", "created": now(),
        "source": SOURCE, "iteration": 6, "workers": workers, "gurobi_threads": THREADS,
        "python": sys.version, "executable": sys.executable, "seed": SEED,
        "path_count": len(plan), "replications": 100,
        "random_draws": "random.Random uniform(-1,1), replicate then quarter",
        "gap": 0.005, "time_limit": None, "credit": 30_000_000, "competitor_price": 10,
        "shock_prefix": "reuse the identical zero-shock quarters before the event",
        "sha256": {rel: sha(batch / rel) for rel in [*files.values(), "plan.json", "factors.csv"]},
    }
    if extend_from:
        prefix = extend_from.resolve()
        old = verify_batch(prefix)
        if old["path_count"] != 207 or read(prefix / "plan.json") != plan[:207]:
            raise ValueError("Expected the common 50-replicate prefix")
        for name in ("protocol", "source", "seed", "iteration", "gurobi_threads", "gap",
                     "time_limit", "credit", "competitor_price"):
            if old[name] != manifest[name]:
                raise ValueError(f"Cannot extend another protocol: {name}")
        for name, value in manifest["sha256"].items():
            if name.startswith("source/") or name == "code/demand_robustness_engine.py":
                if old["sha256"][name] != value:
                    raise ValueError(f"Changed dependency in extension: {name}")
        manifest["extend_from"] = str(prefix)
        manifest["prefix_manifest_sha256"] = sha(prefix / "manifest.json")
    save(batch / "manifest.json", manifest)


def verify_batch(batch):
    manifest = read(batch / "manifest.json")
    for rel, digest in manifest["sha256"].items():
        if sha(batch / rel) != digest:
            raise ValueError(f"Snapshot mismatch: {rel}")
    n = {207: 50, 407: 100}[manifest["path_count"]]
    if read(batch / "plan.json") != make_plan(n):
        raise ValueError("Scenario plan mismatch")
    return manifest


@contextmanager
def running(batch):
    # OS lock is released automatically when the controller exits, even on interruption.
    with (batch / "controller.lock").open("a+b") as lock:
        lock.seek(0)
        sleep_blocked = False
        if os.name == "nt":
            import msvcrt
            import ctypes
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            power = ctypes.windll.kernel32.SetThreadExecutionState
            sleep_blocked = bool(power(0x80000001))
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield sleep_blocked
        finally:
            if sleep_blocked:
                power(0x80000000)


_engine = None


def run_path(batch, path):
    """One process owns all checkpoints of a path. Only actual states cross quarters."""
    global _engine
    import numpy as np
    from demand_robustness_check import check_path
    from demand_robustness_engine import Engine

    directory = batch / "paths" / path["path_id"]
    directory.mkdir(exist_ok=True)
    os.environ["IIS_OUTPUT_DIR"] = str(directory)
    if _engine is None:
        _engine = Engine(threads=THREADS, source_root=batch / "source")
    state = _engine.initial_state()
    meta = {k: path[k] for k in ("path_id", "scenario", "replicate")}
    scenario = path["scenario"]
    shock_q = int(scenario[1:3]) if scenario.startswith("S") else 1
    rows = []
    for q, factor in enumerate(path["factors"], 1):
        checkpoint = directory / f"q{q:02d}.json"
        matrices = directory / f"q{q:02d}.npz"
        if checkpoint.is_file():
            data = read(checkpoint)
            if data["matrix_sha256"] != sha(matrices) or data["before"] != state:
                raise ValueError(f"Invalid checkpoint {checkpoint}")
            row, state = data["row"], data["after"]
            if any(row[k] != v for k, v in meta.items()) or row["quarter"] != q or row["factor"] != factor:
                raise ValueError(f"Mixed scenario at {checkpoint}")
        else:
            start = time.monotonic()
            if q < shock_q:
                # Exact common history eliminates pre-shock differences caused by MILP ties.
                base = directory.parent / "base"
                data = read(base / checkpoint.name)
                if data["before"] != state or factor != 1.:
                    raise ValueError("Non-identical shock prefix")
                shutil.copyfile(base / matrices.name, matrices)
                if sha(matrices) != data["matrix_sha256"]:
                    raise ValueError("Incomplete baseline copy")
                row = {**data["row"], **meta, "reused_baseline": True}
                after = data["after"]
            else:
                row, arrays, after = _engine.step(q, state, factor)
                row = {**meta, **row, "reused_baseline": False}
                temp = matrices.with_suffix(".npz.tmp")
                with temp.open("wb") as f:
                    np.savez_compressed(f, **arrays)
                publish(temp, matrices)
            save(checkpoint, dict(before=state, after=after, row=row, completed=now(),
                                  pid=os.getpid(), wall_sec=time.monotonic() - start,
                                  matrix_sha256=sha(matrices)))
            state = after
        rows.append(row)
    check_path(rows)
    done = directory / "path.json"
    if done.exists():
        if rows != read(done)["rows"]:
            raise ValueError(f"Archived path differs from checkpoints: {directory}")
    else:
        save(done, dict(rows=rows, completed=now()))
    return math.fsum(r["current_profit"] for r in rows)


def compare_base(batch):
    from demand_robustness_check import check_batch
    check_batch(batch, partial=True, matrices=True)
    reference = read(batch / "source/g5/run_stage_records.json")["final_selected"]
    base = read(batch / "paths/base/path.json")["rows"]
    diffs = [dict(quarter=i, original_fleet=b["fleet_size"], fleet=r["fleet_size"],
                  original_profit=b["objective"], profit=r["current_profit"],
                  delta=r["current_profit"] - b["objective"],
                  delta_wom=r["wom_post"] - b["wom_post"])
             for i, (b, r) in enumerate(zip(reference, base, strict=True), 1)]
    save(batch / "baseline_check.json", {"quarters": diffs, "delta_yuan": sum(d["delta"] for d in diffs)})
    if (base[0]["forecast_fleet_size"] != 88
            or abs(base[0]["forecast_current_profit"] - reference[0]["objective"]) > 0.01):
        raise ValueError("Q1 did not reproduce the selected G5 deployment")


def import_prefix(batch, manifest, *, only_base=False):
    """Copy verified results, never checkpoints in progress, from the 50-draw batch."""
    prefix = Path(manifest["extend_from"])
    if sha(prefix / "manifest.json") != manifest["prefix_manifest_sha256"]:
        raise ValueError("Source manifest changed")
    verify_batch(prefix)
    if not only_base and read(prefix / "state.json")["status"] != "completed":
        raise RuntimeError("First 50 paths per level not yet complete. Resume after their audit.")
    records = {}
    for item in make_plan(50)[:1 if only_base else 207]:
        key = item["path_id"]
        src, dst = (parent / "paths" / key for parent in (prefix, batch))
        if not (src / "path.json").is_file():
            raise ValueError(f"Incomplete prefix: {key}")
        dst.mkdir(exist_ok=True)
        for name in [f"q{q:02d}.{ext}" for q in range(1, 13) for ext in ("json", "npz")] + ["path.json"]:
            source, output = src / name, dst / name
            digest = sha(source)
            if not output.exists():
                temp = output.with_suffix(".copying")
                shutil.copyfile(source, temp)
                publish(temp, output)
            if sha(output) != digest:
                raise ValueError(f"Copied file differs from source: {output}")
            records[f"{key}/{name}"] = digest
    if not only_base:
        save(batch / "imported_sha256.json", records)


def capacity(manifest, workers):
    """Bound contention during overlap. A progress read error never cancels work."""
    if manifest.get("extend_from"):
        try:
            state = read(Path(manifest["extend_from"]) / "state.json")
            if state["status"] != "completed":
                return min(2, workers)
        except (OSError, ValueError, KeyError):
            return min(2, workers)
    return workers


def summarize(batch):
    from demand_robustness_check import check_batch
    from demand_robustness_report import generate_report
    audit = check_batch(batch, matrices=True)
    rows = [r for p in make_plan() for r in read(batch / "paths" / p["path_id"] / "path.json")["rows"]]
    solved = [r for r in rows if not r["reused_baseline"]]
    audit.update(quarters=len(rows), milp_calls=2 * len(solved), reused_quarters=len(rows)-len(solved),
                 solver_runtime_sec=sum(r["solve_time_sec"] + r["forecast_solve_time_sec"] for r in solved),
                 max_mip_gap=max(max(r["mip_gap"], r["forecast_mip_gap"]) for r in solved))
    staging = batch / ("summary_" + uuid.uuid4().hex[:8])
    generate_report(staging, rows)
    csv_file(staging / "06_stages.csv", rows)
    save(staging / "audit.json", audit)
    result = batch / "summary"
    if not result.exists():
        staging.rename(result)
    else:
        result = staging
    return dict(summary=result.name, **audit)


def execute(batch, workers, baseline_only):
    manifest = verify_batch(batch)
    workers = workers or manifest["workers"]
    with running(batch) as awake:
        state_file = batch / "state.json"
        if state_file.exists() and read(state_file)["status"] == "completed":
            print("Already completed", batch)
            return
        info = dict(start=now(), pid=os.getpid(), workers=workers, sleep_inhibited=awake,
                    original_start=manifest["created"])

        def log(event, **extra):
            msg = json.dumps(dict(time=now(), event=event, **extra), ensure_ascii=False)
            print(msg, flush=True)
            with (batch / "events.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(msg + "\n")

        try:
            save(state_file, dict(status="baseline", **info))
            log("start", **info)
            plan = read(batch / "plan.json")
            extending = "extend_from" in manifest
            if extending:
                import_prefix(batch, manifest, only_base=True)
            with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                profit = pool.submit(run_path, batch, plan[0]).result()
                compare_base(batch)
                log("baseline_checked", profit_yuan=profit)
                if baseline_only:
                    save(state_file, dict(status="baseline_checked", **info))
                    return
                save(state_file, dict(status="running", **info))
                tasks = iter(plan[207:] if extending else plan[1:])
                futures = {}
                failed = []
                while True:
                    limit = capacity(manifest, workers)
                    while len(futures) < limit:
                        item = next(tasks, None)
                        if item is None:
                            break
                        futures[pool.submit(run_path, batch, item)] = item["path_id"]
                    if not futures:
                        break
                    ready, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in ready:
                        key = futures.pop(future)
                        try:
                            profit = future.result()
                        except Exception:
                            failed.append(key)
                            log("path_error", path_id=key, error=traceback.format_exc())
                        else:
                            log("path_checked", path_id=key, profit_yuan=profit)
            if failed:
                raise RuntimeError(f"Incomplete paths: {failed}")
            save(state_file, dict(status="auditing", **info))
            verify_batch(batch)
            if extending:
                import_prefix(batch, manifest)
                log("prefix_verified", imported_paths=207)
            result = summarize(batch)
            log("completed", **result)
            save(state_file, dict(status="completed", **info, end=now(), **result))
        except BaseException:
            failure = traceback.format_exc()
            log("failed", error=failure)
            save(state_file, dict(status="failed", **info, end=now(), error=failure))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="Brand-new batch directory")
    group.add_argument("--resume", type=Path, help="Continue the exact frozen batch")
    group.add_argument("--execute", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--extend-from", type=Path, help="Keep the 50 original draws and solve 51 through 100")
    parser.add_argument("--workers", type=int, choices=range(1, 9))
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if args.extend_from and (args.resume or args.execute):
        parser.error("Set --extend-from only on creation of the 100-draw batch")
    if args.execute:
        if ROOT != args.execute.resolve() / "code":
            parser.error("Use --resume to run the frozen snapshot")
        execute(args.execute.resolve(), args.workers, args.baseline_only)
        return
    if args.resume:
        batch = args.resume.resolve()
    else:
        default = ROOT / "ParaTestResult" / datetime.now().strftime("dr%y%m%d_%H%M%S")
        batch = (args.output or default).resolve()
        prepare(batch, args.workers or 4, args.extend_from)
    verify_batch(batch)
    print(batch, flush=True)
    command = [sys.executable, "-B", "-u", str(batch / "code" / SCRIPTS[0]), "--execute", str(batch)]
    if args.workers:
        command.extend(("--workers", str(args.workers)))
    if args.baseline_only:
        command.append("--baseline-only")
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    raise SystemExit(subprocess.call(command, env=env))


if __name__ == "__main__":
    main()
