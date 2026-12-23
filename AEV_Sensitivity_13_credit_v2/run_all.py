"""Two-process, resumable launcher for the independent sensitivity scenarios."""
from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

from launcher_support.locks import exclusive
from launcher_support import reuse

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CTRL = RESULTS / "_launcher"
PLAN_IDS = ("BASE", "C300", "C500", "C1000", "C1200", "P6", "P8", "P12", "P14", "T75", "T80", "T90", "T95")
DEPENDENCIES = ("gurobipy", "numpy", "pandas", "openpyxl")
WORKERS, THREADS = 2, 6


def stamp():
    return datetime.now(timezone.utc).isoformat()


def tag():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    # Atomic replacement only for the launcher receipt. Historical attempts
    # are moved aside before a new attempt starts.
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def check_files(root, hashes):
    for name, expected in hashes.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or digest(path) != expected:
            raise ValueError(f"文件缺失或内容不一致，请核对完整解压包或运行结果。文件为 {name}")


def package():
    source = ROOT / "PACKAGE_SHA256.json"
    if not source.is_file():
        raise ValueError("缺少 PACKAGE_SHA256.json，请重新完整解压便携包。")
    hashes = read(source)["sha256"]
    required = {"plan.json", "scenario_worker.py", "run_all.py", "summarize.py", "launcher_support/locks.py", "launcher_support/reuse.py"}
    if not required.issubset(hashes):
        raise ValueError("校验清单不完整，请使用完整发布包。")
    check_files(ROOT, hashes)
    plan = read(ROOT / "plan.json")
    ids = [s["id"] for s in plan["scenarios"]]
    if ids != list(PLAN_IDS) or plan["release"] != reuse.NEW:
        raise ValueError("计划应包含 13 个不重复的指定场景。")
    return ids, dict(release=plan["release"], package_sha256=digest(source), verified_files=len(hashes))


def runtime():
    if sys.version_info < (3, 10) or sys.maxsize < 2**32:
        raise ValueError("需要 64 位 Python 3.10 或更新版本，推荐 Python 3.11。")
    try:
        versions = {name: metadata.version(name) for name in DEPENDENCIES}
        # Import each binary extension before reserving licenses or creating work.
        import gurobipy, numpy, pandas, openpyxl
    except Exception as exc:
        raise RuntimeError(f"Python 环境不完整，请参考 requirements.txt，或用 AEV_PYTHON 指定解释器。{exc}") from exc
    return dict(host=platform.node(), system=platform.platform(), python_executable=sys.executable,
                python_version=platform.python_version(), packages=versions,
                gurobi_version=list(gurobipy.gurobi.version()), max_workers=WORKERS,
                threads_per_worker=THREADS, blas_threads_per_worker=1)


def check_license(count):
    import gurobipy as gp
    print(f"正式排队前检查 {count} 个 Gurobi 许可环境，每个求解一次 2505 变量的测试模型。", flush=True)
    try:
        with ExitStack() as stack:
            envs = []
            for _ in range(count):
                env = stack.enter_context(gp.Env(empty=True))
                env.setParam("OutputFlag", 0)
                env.start()
                envs.append(env)
            for env in envs:
                with gp.Model(env=env) as model:
                    model.Params.Threads = 1
                    x = model.addVars(2505, vtype=gp.GRB.BINARY)
                    model.addConstr(x.sum() <= 1)
                    model.setObjective(x.sum(), gp.GRB.MAXIMIZE)
                    model.optimize()
                    if model.Status != gp.GRB.OPTIMAL or abs(model.ObjVal - 1) > 1e-6:
                        raise ValueError("测试模型未得到预期最优解")
    except Exception as exc:
        raise RuntimeError(f"Gurobi 许可预检未通过，请核对大模型权限和 {count} 个并发席位。尚未启动实验。{exc}") from exc
    print(f"许可预检通过，已释放 {count} 个测试环境。", flush=True)


def configure():
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ.update(ADP_GUROBI_THREADS=str(THREADS), PYTHONDONTWRITEBYTECODE="1",
                      PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    os.environ.pop("PYTHONPATH", None)


def command(script, *args):
    return [sys.executable, "-B", "-u", str(ROOT / script), *map(str, args)]


def receipt(sid):
    return CTRL / (sid + ".exit.json")


def complete(sid):
    folder = RESULTS / sid
    path = folder / "completion.json"
    if not path.is_file():
        return False
    try:
        import summarize
        plan = read(ROOT / "plan.json")
        row = next(r for r in plan["scenarios"] if r["id"] == sid)
        return (summarize.current_result(RESULTS, row, plan["model"])[0] == "completed"
                and bool(reuse.validate_saved(folder, row, ROOT)))
    except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as exc:
        print(f"{sid} 的完成记录未通过核对。{exc}", flush=True)
        return False


def pending_jobs(ids):
    jobs = []
    # The previous launcher may have closed before its workers. Refuse a
    # second queue while any worker still holds its OS lock.
    with ExitStack() as stack:
        for sid in ids:
            stack.enter_context(exclusive(CTRL / (sid + ".lock")))
        for sid in ids:
            if complete(sid):
                if not receipt(sid).exists():
                    write(receipt(sid), dict(scenario_id=sid, status="completed", returncode=None,
                                             recovered=True, observed_utc=stamp()))
                print(f"已核验并跳过 {sid}", flush=True)
            else:
                jobs.append(sid)
    return jobs


def archive_existing(sid):
    out = RESULTS / sid
    with exclusive(CTRL / (sid + ".lock")):
        if out.exists() or receipt(sid).exists():
            history = RESULTS / "_history" / (sid + "_" + tag())
            history.parent.mkdir(exist_ok=True)
            if out.exists():
                if out.resolve().parent != RESULTS or out.resolve() != out:
                    raise ValueError("场景目录指向其他位置，不能安全归档。")
                out.rename(history)
            else:
                history.mkdir()
            if receipt(sid).exists():
                receipt(sid).rename(history / "_launcher_exit.json")
            print(f"{sid} 的上次未完成记录已保留在 {history}", flush=True)


def launch(sid, run_id):
    out = RESULTS / sid
    archive_existing(sid)
    logfile = CTRL / f"{run_id}_{sid}.log"
    print(f"启动 {sid}，日志在 {logfile}", flush=True)
    with logfile.open("xb") as log:
        return subprocess.Popen(command("scenario_worker.py", "--scenario", sid, "--out", out),
                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


def dispatch(jobs, run_id):
    failed = []
    remaining = iter(jobs)
    active = {}
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        while True:
            while len(active) < WORKERS:
                sid = next(remaining, None)
                if sid is None:
                    break
                proc = launch(sid, run_id)
                active[pool.submit(proc.wait)] = sid
            if not active:
                break
            # Wait for real process exits. No polling of worker status files.
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for f in done:
                sid = active.pop(f)
                code = f.result()
                ok = code == 0 and complete(sid)
                write(receipt(sid), dict(scenario_id=sid, status="completed" if ok else "failed",
                                         returncode=code, run_id=run_id, ended_utc=stamp()))
                if not ok:
                    failed.append(sid)
                print(f"{sid} {'完成' if ok else '未完成，请查看对应场景日志'}，退出码 {code}", flush=True)
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只做离线预检，不打开许可环境或求解")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--previous", type=Path, help="旧包根目录，可指向双层解压的外层或内层")
    group.add_argument("--fresh", action="store_true", help="确认这台电脑没有正在运行或可复用的旧包，从新版本开始")
    args = parser.parse_args()
    configure()
    ids, fingerprints = package()
    plan = read(ROOT / "plan.json")
    previous, guard_roots = reuse.discover(ROOT, args.previous, args.fresh)
    if previous is None and not args.fresh and (CTRL / "previous.json").is_file():
        binding = read(CTRL / "previous.json")
        if binding.get("previous"):
            previous, guard_roots = reuse.discover(ROOT, binding["previous"])
        elif binding.get("fresh"):
            args.fresh = True
    for old in guard_roots:
        reuse.package_match(old, ROOT, plan)
    print(f"已核对旧包 {previous}" if previous else "没有找到旧包。原机升级时请用 --previous 指定旧包。", flush=True)
    env = runtime()
    print(f"包版本 {fingerprints['release']}，已校验 {fingerprints['verified_files']} 个文件。", flush=True)
    print(f"Python {env['python_version']}，{sys.executable}，依赖 {env['packages']}", flush=True)
    subprocess.run(command("scenario_worker.py", "--check"), cwd=ROOT, check=True)
    if args.check:
        if previous:
            marked = [s for s in reuse.COMMON if (previous / "results" / s / "completion.json").is_file()]
            print(f"两版共有 11 个场景，发现 {len(marked)} 个旧版完成标记。正式启动会逐项核验文件；旧 C100、C2000 不采用。")
        print("离线检查通过。未申请求解许可，也未启动正式实验。")
        return 0
    if RESULTS.resolve() != RESULTS:
        raise ValueError("results 指向包外或其他目录，请使用包内常规目录。")
    if previous is None:
        print("未发现可以复用的旧包，将使用本包已有结果，并训练缺少的场景。旧包若在其他位置，请先用 --previous 指定。", flush=True)
    run_id = tag()
    lease = CTRL / (run_id + ".owner.lock")
    with exclusive(CTRL / "queue.lock"), reuse.guard(guard_roots), exclusive(lease):
        os.environ["AEV_LEGACY_GUARD_ROOTS"] = json.dumps([str(p) for p in guard_roots])
        os.environ["AEV_PORTABLE_OWNER_LOCK"] = str(lease)
        write(CTRL / "previous.json", dict(previous=str(previous) if previous else None, fresh=args.fresh,
                                          verified_old_package_sha256=reuse.OLD_SHA if previous else None))
        jobs = pending_jobs(ids)
        reused, rejected = [], {}
        if previous:
            by_id = {r["id"]: r for r in plan["scenarios"]}
            for sid in jobs.copy():
                if sid not in reuse.COMMON:
                    continue
                reason = reuse.import_one(previous, RESULTS, by_id[sid], plan["model"], archive_existing, ROOT)
                if reason is None:
                    write(receipt(sid), dict(scenario_id=sid, status="completed", returncode=None,
                                             recovered=True, imported=True, observed_utc=stamp()))
                    jobs.remove(sid)
                    reused.append(sid)
                    print(f"{sid} 已从旧版核验并复制，不重复运行。", flush=True)
                else:
                    rejected[sid] = reason
                    print(f"{sid}，{reason}", flush=True)
        write(CTRL / (run_id + ".json"), dict(**env, **fingerprints, queued=jobs, started_utc=stamp(),
              previous=str(previous) if previous else None, imported=reused, unavailable_previous=rejected,
              excluded_previous_ids=["C100","C2000"]))
        if jobs:
            check_license(min(len(jobs), WORKERS))
        print(f"待运行 {len(jobs)} 项，最多同时 {WORKERS} 项，每项 {THREADS} 个求解线程。请保持窗口开启。", flush=True)
        failed = dispatch(jobs, run_id)
        summary = subprocess.run(command("summarize.py", "--results", RESULTS), cwd=ROOT)
        if failed:
            print("以下任务未完成，解决问题后重新启动即可重跑这些任务。", ", ".join(failed))
        if summary.returncode not in (0, 3):
            print("汇总未写完，请查看上方提示。已通过核验的任务会保留。")
            return 1
        report = read(RESULTS / "_summary" / "summary.json")
        if (failed or summary.returncode or report.get("completed_count") != len(ids)
                or report.get("pending") != {} or report.get("status") != "completed"):
            print("汇总已写入，但有场景未通过核验，请查看 results/_summary/summary.json。")
            return 1
        print(f"13 个场景已完成，结果在 {RESULTS}")
        return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("队列已中断。待工作进程退出后，重新启动可保留已完成的场景。", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f"启动或运行出错。{exc}", file=sys.stderr)
        raise SystemExit(1)
