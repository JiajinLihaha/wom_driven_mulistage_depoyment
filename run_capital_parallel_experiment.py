"""Click Run to train three isolated ADP credit scenarios using one frozen version.

This launcher uses only the Python standard library. Solver/dependency checks and
training run in the explicitly selected project interpreter. --preflight-only
checks three simultaneous licenses without starting any ADP training.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import datetime as dt
import hashlib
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
from profit_reporting import report_discounted_profit


# Usually no edits are needed: click the IDE Run button or the supplied .bat.
SCENARIOS = [("capital_500", 5_000_000), ("capital_1000", 10_000_000), ("capital_1500", 15_000_000)]
P_O = 10.0
THREADS_PER_SCENARIO = 6
PROJECT_PYTHON = Path(r"C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe")
ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "standard_experiment" / "capital_parallel_experiment"
POLL_SECONDS = 1.0
CHINA_TZ = dt.timezone(dt.timedelta(hours=8))


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path, payload):
    path = Path(path)
    if os.name == "nt" and not str(path).startswith("\\\\?\\"):
        absolute = str(path.resolve())
        path = Path("\\\\?\\UNC\\" + absolute[2:] if absolute.startswith("\\\\") else "\\\\?\\" + absolute)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    deadline, delay = time.monotonic() + 5.0, .05
    while True:
        try:
            os.replace(temporary, path)
            return
        except OSError as error:
            # Readers or antivirus may briefly deny atomic replacement on Windows.
            # Keep the old target intact and retain the staged JSON on failure.
            remaining = deadline - time.monotonic()
            if getattr(error, "winerror", None) not in (5, 32, 33) or remaining <= 0:
                error.add_note(f"Atomic JSON replacement failed; staged JSON retained at: {temporary}")
                raise
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, .5)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows, columns=None):
    columns = columns or list(rows[0])
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in rows)


class ExperimentLock:
    """OS-held lock; crash releases it, stale PID files do not authorize a kill."""
    def __init__(self, path):
        self.path, self.stream = Path(path), None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise RuntimeError(f"已有实验进程持有锁，请勿重复启动：{self.path}") from exc
        self.stream = stream
        return self

    def __exit__(self, *_):
        if self.stream is not None:
            self.stream.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()
            self.stream = None


def check_previous_workers(output_root):
    # Scenario locks remain held even if an earlier launcher window was closed.
    for name, _ in SCENARIOS:
        for lock_file in (output_root / name).rglob("scenario.lock"):
            with ExperimentLock(lock_file):
                pass


def child_environment(credit, run_dir=None):
    env = os.environ.copy()
    env.update(ADP_CREDIT_LIMIT=str(credit), P_O=str(P_O),
               ADP_GUROBI_THREADS=str(THREADS_PER_SCENARIO),
               ADP_VERBOSE_INFEASIBLE_SKIP="0", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", BLIS_NUM_THREADS="1")
    if run_dir is not None:
        env.update(ADP_OUTPUT_DIR=str(run_dir), ADP_FILE_PREFIX="adp",
                   IIS_OUTPUT_DIR=str(run_dir / "iis"))
    return env


def child_flags():
    if os.name == "nt":
        return subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP
    return 0


def hardware_info():
    info = {"logical_cpu_count": os.cpu_count(), "gurobi_threads_per_scenario": THREADS_PER_SCENARIO,
            "simultaneous_scenarios": len(SCENARIOS), "blas_threads_per_scenario": 1}
    if os.name == "nt":
        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (key, ctypes.c_ulonglong) for key in
                ("total_physical", "available_physical", "total_page", "available_page", "total_virtual", "available_virtual", "extended")]
        value = MemoryStatus()
        value.length = ctypes.sizeof(value)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(value)):
            info.update(total_RAM_GiB=value.total_physical / 2 ** 30,
                        available_RAM_GiB=value.available_physical / 2 ** 30)
    return info


def resolve_python(override=None):
    python = Path(override) if override else PROJECT_PYTHON if PROJECT_PYTHON.exists() else Path(sys.executable)
    if not python.is_file():
        raise FileNotFoundError(f"项目Python不存在：{python}")
    return python.resolve()


def frozen_config(source_dir):
    keys = ("ADP_CREDIT_LIMIT", "P_O", "ADP_GUROBI_THREADS")
    previous = {key: os.environ.get(key) for key in keys}
    env = child_environment(SCENARIOS[0][1])
    try:
        os.environ.update({key: env[key] for key in keys})
        values = runpy.run_path(str(source_dir / "config.py"))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if not values["ADP_ENABLED"]:
        raise ValueError("当前配置关闭了ADP，不能将贪心模式当成三个ADP实验")
    if values["N_STAGES"] != 12:
        raise ValueError("本实验设计为12季度，请先核对当前N_STAGES")
    if values.get("GUROBI_THREADS") != THREADS_PER_SCENARIO:
        raise ValueError("模型配置未支持本次独立线程预算")
    if (values.get("LOAN_ANNUAL_INTEREST_RATE") != 0.
            or values.get("LOAN_PERIOD_INTEREST_RATE") != 0.
            or values.get("FUNDING_TIMING_VERSION") != "lease_upfront_no_interest_v1"
            or values.get("PROFIT_REPORTING_VERSION") != "undiscounted_stage_sum_v1"):
        raise ValueError("当前实验只允许无息融资与季度实际利润直接累加")
    return {key: value for key, value in values.items()
            if key.isupper() and isinstance(value, (str, int, float, bool, list, tuple, type(None)))}


def prepare_batch(output_root, python):
    batch_id = dt.datetime.now(CHINA_TZ).strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    batch = output_root / "batches" / batch_id
    code, data, tools = batch / "code_snapshot", batch / "data_snapshot", batch / "tool_snapshot"
    for folder in (code, data, tools):
        folder.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for source in sorted(ROOT.glob("*.py")):
        before = digest(source)
        shutil.copy2(source, code / source.name)
        if digest(source) != before or digest(code / source.name) != before:
            raise RuntimeError(f"冻结期间源文件发生变化：{source}")
        hashes[source.name] = before
    source_data = ROOT / "data" / "real_data.npz"
    if not source_data.is_file():
        raise FileNotFoundError("现有real_data.npz缺失；禁止在三场景中各自静默生成数据")
    data_hash = digest(source_data)
    shutil.copy2(source_data, data / source_data.name)
    if digest(source_data) != data_hash or digest(data / source_data.name) != data_hash:
        raise RuntimeError("数据在冻结期间发生变化")
    source_worker = ROOT / "scripts" / "run_baseline_budgeted.py"
    worker_hash = digest(source_worker)
    shutil.copy2(source_worker, tools / source_worker.name)
    if digest(source_worker) != worker_hash or digest(tools / source_worker.name) != worker_hash:
        raise RuntimeError("worker在冻结期间发生变化")
    configuration = frozen_config(code)
    financing = {"funding_timing_version": configuration["FUNDING_TIMING_VERSION"],
                 "loan_annual_interest_rate": configuration["LOAN_ANNUAL_INTEREST_RATE"],
                 "loan_periods_per_year": configuration["LOAN_PERIODS_PER_YEAR"],
                 "loan_period_interest_rate": configuration["LOAN_PERIOD_INTEREST_RATE"],
                 "gamma": configuration["GAMMA"]}
    plan = {"schema_version": 1, "batch_id": batch_id, "prepared_at_utc": now(),
            "status": "prepared", "python_executable": str(python), "source_dir": str(code),
            "source_sha256": hashes, "data_file": str(data / source_data.name), "data_sha256": data_hash,
            "worker_script": str(tools / source_worker.name), "runner_sha256": worker_hash,
            "launcher_script": str(code / Path(__file__).name), "configuration": configuration,
            "financing": financing, "resources": hardware_info(), "scenarios": [
                {"name": name, "credit_limit": credit, "p_o": P_O} for name, credit in SCENARIOS],
            "time_budget": None, "selection_objective": "stage_profit_sum",
            "profit_reporting_version": configuration.get("PROFIT_REPORTING_VERSION"),
            "algorithm_note": "沿用当前训练、投影、Gap、单期时限和停止准则；仅新增隔离、线程预算与过程保护。"}
    write_json(batch / "batch_manifest.json", plan)
    write_json(output_root / "latest_batch.json", {"batch_id": batch_id, "batch_directory": str(batch), "status": "prepared"})
    return batch, plan


def license_probe(args):
    """Hold each checked Env until all three probes have simultaneously succeeded."""
    result_file, release = args.probe_dir / (args.probe_slot + ".json"), args.probe_dir / "release"
    try:
        import gurobipy as gp
        import numpy as np
        import pandas  # Required by the trainer's existing result export.
        import openpyxl
        data = np.load(args.data_file)
        if data["tau"].shape != (10, 10) or data["M"].shape != (10, 10, 64):
            raise ValueError("冻结数据形状与10区域/64时段设计不符")
        if not np.isfinite(data["tau"]).all() or not np.isfinite(data["M"]).all():
            raise ValueError("数据含非有限数值")
        data.close()
        with gp.Env(empty=True) as env:
            env.setParam("OutputFlag", 0)
            env.setParam("Threads", THREADS_PER_SCENARIO)
            env.start()
            with gp.Model(env=env) as model:
                model.Params.TimeLimit = 5
                variables = model.addVars(5000, vtype=gp.GRB.BINARY)
                model.addConstr(gp.quicksum(variables.values()) <= 2500)
                model.setObjective(gp.quicksum(variables.values()), gp.GRB.MAXIMIZE)
                model.optimize()
                if model.SolCount < 1:
                    raise RuntimeError("许可证探测模型没有可行解")
                write_json(result_file, {"status": "ready", "pid": os.getpid(), "timestamp": now(),
                                         "gurobi_version": list(gp.gurobi.version()), "threads": int(model.Params.Threads),
                                         "model_status": model.Status, "probe_variable_count": 5000})
                deadline = time.monotonic() + 60
                while not release.exists():
                    if time.monotonic() >= deadline:
                        raise TimeoutError("三环境同步许可证检查等待超时")
                    time.sleep(.1)
        return 0
    except Exception:
        write_json(result_file, {"status": "error", "timestamp": now(), "error": traceback.format_exc()})
        return 1


def run_preflight(batch, plan):
    probes = batch / "preflight"
    probes.mkdir()
    jobs, results, reason = [], {}, None
    try:
        for scenario in plan["scenarios"]:
            log = (probes / (scenario["name"] + ".log")).open("x", encoding="utf-8")
            try:
                process = subprocess.Popen([plan["python_executable"], "-u", "-B", plan["launcher_script"],
                    "--license-probe", "--probe-dir", str(probes), "--probe-slot", scenario["name"],
                    "--data-file", plan["data_file"]], cwd=str(batch),
                    env=child_environment(scenario["credit_limit"]), stdout=log, stderr=subprocess.STDOUT,
                    creationflags=child_flags())
            except Exception:
                log.close()
                raise
            jobs.append((process, log, scenario["name"]))
        deadline = time.monotonic() + 60
        while len(results) < len(jobs):
            for process, _, name in jobs:
                result = read_json(probes / (name + ".json"))
                if result:
                    results[name] = result
                    if result["status"] != "ready":
                        raise RuntimeError(f"场景{name}许可证/依赖检查失败，查看{probes}")
                elif process.poll() is not None:
                    raise RuntimeError(f"场景{name}检查进程异常退出，查看{probes}")
            if time.monotonic() >= deadline:
                raise TimeoutError("并行许可证检查超时，未开始ADP训练")
            time.sleep(.1)
        if not all(process.poll() is None for process, _, _ in jobs):
            raise RuntimeError("三个求解环境未能同时保持有效")
    except BaseException as exc:
        reason = str(exc)
        raise
    finally:
        (probes / "release").touch()
        for process, log, _ in jobs:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
            log.close()
        if reason is None and any(process.returncode != 0 for process, _, _ in jobs):
            reason = "许可证检查进程在环境释放时异常退出"
        write_json(batch / "preflight_result.json", {"status": "passed" if reason is None else "failed",
                    "timestamp": now(), "error": reason, "three_simultaneous_environments": len(results) == 3 and reason is None,
                    "results": results, "ADP_training_started": False})
    if reason is not None:
        raise RuntimeError(reason)


def prepare_scenario(output_root, batch, plan, scenario):
    container = output_root / scenario["name"]
    container.mkdir(exist_ok=True)
    # First run writes directly into the requested folder. Later runs use new children.
    meaningful = [path for path in container.iterdir() if path.name not in ("README.md", "latest_run.json")]
    run_dir = container / plan["batch_id"] if meaningful else container
    if run_dir != container:
        run_dir.mkdir(exist_ok=False)
    manifest = {"schema_version": 1, "run_id": plan["batch_id"] + "_" + scenario["name"],
                "batch_id": plan["batch_id"], "prepared_at_utc": now(), "scenario": scenario,
                "source_dir": plan["source_dir"], "source_sha256": plan["source_sha256"],
                "data_file": plan["data_file"], "data_sha256": plan["data_sha256"],
                "financing": plan["financing"], "resources": plan["resources"],
                "soft_stop_utc": None, "hard_stop_utc": None, "delivery_deadline_utc": None,
                "file_prefix": "adp", "python_executable": plan["python_executable"],
                "runner_sha256": plan["runner_sha256"], "worker_script": plan["worker_script"]}
    write_json(run_dir / "run_manifest.json", manifest)
    write_json(run_dir / "run_state.json", {"status": "prepared", "phase": "not_started", "updated_at_utc": now()})
    write_json(container / "latest_run.json", {"batch_id": plan["batch_id"], "run_directory": str(run_dir)})
    return run_dir


def scenario_worker(run_dir, recover=False):
    manifest = read_json(run_dir / "run_manifest.json")
    worker_file = Path(manifest["worker_script"])
    if digest(worker_file) != manifest["runner_sha256"]:
        raise RuntimeError("冻结worker指纹不匹配")
    with ExperimentLock(run_dir / "scenario.lock"):
        helper = runpy.run_path(str(worker_file), run_name="capital_worker_helpers")
        from types import SimpleNamespace
        args = SimpleNamespace(run_dir=run_dir, recovery_reason="worker_error_recovery")
        if recover:
            helper["recover"](args)
            return 0
        return helper["worker"](args)


def request_stop(jobs):
    for job in jobs:
        if job["process"].poll() is None:
            write_json(job["run_dir"] / "stop_requested.json", {"reason": "user_cancelled", "timestamp": now()})


def try_recover(job, plan):
    run_dir = job["run_dir"]
    state = read_json(run_dir / "run_state.json", {})
    if state.get("has_complete_selected_policy") or not (run_dir / "adp_best_policy.pkl").exists():
        return
    with (run_dir / "recovery_stdout.log").open("x", encoding="utf-8") as log:
        recovered = subprocess.run([plan["python_executable"], "-u", "-B", plan["launcher_script"],
            "--scenario-recover", "--run-dir", str(run_dir)], cwd=str(run_dir),
            env=child_environment(job["credit_limit"], run_dir), stdout=log, stderr=subprocess.STDOUT,
            creationflags=child_flags(), timeout=120)
    if recovered.returncode:
        raise RuntimeError(f"检查点导出失败，查看{run_dir / 'recovery_stdout.log'}")


def validate_selected_financing(selected, funding, job, plan):
    """Independent reconciliation of the saved scalar results, never re-solves."""
    def equal(actual, expected, label):
        if actual is None or not math.isfinite(float(actual)) or abs(actual - expected) > .001:
            raise ValueError(f"{label}对账失败：{actual!r} / {expected!r}")
    if not funding:
        raise ValueError("完整策略缺少融资摘要")
    credit = job["credit_limit"]
    equal(funding["credit_limit_total"], credit, "信用额度")
    equal(funding["annual_interest_rate"], plan["financing"]["loan_annual_interest_rate"], "年贷款利率")
    equal(funding["loan_period_interest_rate"], plan["financing"]["loan_period_interest_rate"], "季度贷款利率")
    cash, remaining, principal, total_interest = 0.0, float(credit), 0.0, 0.0
    own_wom, rival_wom = 0.0, 0.0
    for record in selected:
        if record["financing_version"] != plan["financing"]["funding_timing_version"]:
            raise ValueError("季度融资版本不匹配")
        equal(record["loan_annual_interest_rate"], plan["financing"]["loan_annual_interest_rate"], "季度记录年利率")
        equal(record["cash_before"], cash, "期初现金")
        equal(record["remaining_credit_before"], remaining, "期初未提额度")
        equal(record["outstanding_principal_before"], principal, "期初未偿本金")
        equal(record["budget"], cash + remaining, "期初总预算")
        if record["total_lease_cost"] > record["budget"] + .001:
            raise ValueError("季度期初租金预算不可行")
        equal(record["lease_draw"], max(0.0, record["total_lease_cost"] - cash), "期初先租后运营借款")
        equal(record["credit_draw"], record["lease_draw"] + record["operating_draw"], "季度提款组成")
        equal(record["profit_before_interest"], record["operating_profit_before_lease"] - record["total_lease_cost"], "扣租利润")
        equal(record["interest_paid"], (principal + record["lease_draw"]) * plan["financing"]["loan_period_interest_rate"], "未偿本金现金付息")
        equal(record["objective"], record["profit_before_interest"] - record["interest_paid"], "实际扣息利润")
        equal(record["total_demand"], record["total_served"] + record["total_unmet"], "代表日需求")
        equal(record["wom_pre"], own_wom, "本方口碑")
        equal(record["wom_o_pre"], rival_wom, "竞争方口碑")
        cash += record["objective"] + record["credit_draw"]
        remaining -= record["credit_draw"]
        principal += record["credit_draw"]
        total_interest += record["interest_paid"]
        if cash < -.001 or remaining < -.001 or record["credit_draw"] < -.001:
            raise ValueError("现金、剩余额度或提款出现负值")
        equal(record["cash_after"], cash, "期末现金")
        equal(record["remaining_credit_after"], remaining, "期末未提额度")
        equal(record["outstanding_principal_after"], principal, "期末未偿本金")
        equal(record["cumulative_credit_draw"], principal, "累计提款")
        equal(record["cumulative_interest_paid"], total_interest, "累计利息")
        own_wom, rival_wom = record["wom_post"], record["wom_o_post"]
    equal(funding["total_draw"], principal, "融资摘要累计提款")
    equal(funding["outstanding_principal"], principal, "融资摘要本金")
    equal(funding["total_interest"], total_interest, "融资摘要累计利息")
    equal(funding["final_cash"], cash, "融资摘要现金")
    equal(funding["final_remaining_credit"], remaining, "融资摘要未提额度")


def collect_result(job, plan):
    run_dir = job["run_dir"]
    state = read_json(run_dir / "run_state.json", {})
    payload = read_json(run_dir / "run_stage_records.json", {})
    selected = payload.get("final_selected") or []
    n_stages, gamma = plan["configuration"]["N_STAGES"], plan["financing"]["gamma"]
    legacy_discount = report_discounted_profit(plan)
    def complete_forward(entry):
        records = entry.get("stage_records", [])
        try:
            return (len(records) == n_stages and [x["stage"] for x in records] == list(range(n_stages))
                    and all(math.isfinite(float(x["objective"])) for x in records))
        except (KeyError, TypeError, ValueError):
            return False
    completed_train = [entry for entry in payload.get("forwards", [])
                       if entry.get("phase_label") == "train" and complete_forward(entry)]
    selection = payload.get("selection") or state.get("final_policy_selection") or {}
    status = "failed"
    if state.get("status") == "cancelled" or job.get("cancelled"):
        status = "cancelled"
    elif state.get("status") == "error_recovered":
        status = "failed_recovered"
    elif job["returncode"] == 0 and state.get("status") == "completed":
        status = "completed_ADP" if completed_train else "baseline_only"
    total, discounted, funding = None, None, {}
    integrity_error = None
    if selected:
        try:
            if len(selected) != n_stages or [x["stage"] for x in selected] != list(range(n_stages)):
                raise ValueError("选中策略不是完整且顺序正确的12季度记录")
            total = sum(record["objective"] for record in selected)
            if legacy_discount:
                discounted = sum(record["objective"] * gamma ** record["stage"] for record in selected)
            if not math.isfinite(total) or abs(total - selection["selected_total_profit"]) > .001:
                raise ValueError("策略总利润与原始逐期纯利润不一致")
            selected_dir = Path(state.get("selected_results_dir", run_dir))
            if not selected_dir.resolve().is_relative_to(run_dir.resolve()):
                raise ValueError("selected_results_dir越出本场景目录")
            funding = read_json(selected_dir / "adp_funding_summary.json", {})
            validate_selected_financing(selected, funding, job, plan)
        except Exception as exc:
            integrity_error = str(exc)
            status = "invalid_result"
            total, discounted, funding = None, None, {}
    elif status in ("completed_ADP", "baseline_only"):
        status = "invalid_result"
        integrity_error = "正常退出但没有完整最终策略"
    if status == "baseline_only" and selection.get("selected_phase") != "greedy_init":
        status = "invalid_result"
        integrity_error = "未记录成功训练前向，最终来源也不是完整贪心兜底"
    demand = sum(x["total_demand"] for x in selected) if selected and integrity_error is None else None
    served = sum(x["total_served"] for x in selected) if selected and integrity_error is None else None
    result = {"scenario": job["name"], "credit_limit_yuan": job["credit_limit"], "p_o": P_O,
              "status": status, "worker_returncode": job["returncode"], "worker_status": state.get("status"),
              "successful_training_forwards": len(completed_train),
              "failed_forward_count": len(payload.get("failed_forwards", [])),
              "selected_iteration": selection.get("selected_iteration"), "selected_phase": selection.get("selected_phase"),
              "reevaluation_status": selection.get("reevaluation_status"),
              "has_complete_selected_policy": len(selected) == n_stages and integrity_error is None,
              "actual_total_profit_yuan": total,
              **({"discounted_total_profit_yuan": discounted} if legacy_discount else
                 {"profit_reporting_version": "undiscounted_stage_sum_v1", "profit_metric": "stage_profit_sum"}),
              "total_credit_draw_yuan": funding.get("total_draw"), "total_interest_yuan": funding.get("total_interest"),
              "final_cash_yuan": funding.get("final_cash"), "final_remaining_credit_yuan": funding.get("final_remaining_credit"),
              "outstanding_principal_yuan": funding.get("outstanding_principal"),
              "first_quarter_fleet": selected[0].get("fleet_size") if selected and isinstance(selected[0], dict) else None,
              "final_quarter_fleet": selected[-1].get("fleet_size") if selected and isinstance(selected[-1], dict) else None,
              "weighted_service_rate": served / demand if demand else None,
              "loan_annual_interest_rate": plan["financing"]["loan_annual_interest_rate"], "value_function_gamma": gamma,
              "gurobi_threads": THREADS_PER_SCENARIO, "elapsed_seconds": state.get("elapsed_seconds"),
              "solve_count": state.get("solve_count"), "integrity_error": integrity_error,
              "run_directory": str(run_dir)}
    write_json(run_dir / "scenario_result.json", {**result, "training_stop": state.get("training_stop_diagnostic"),
               "failed_forwards": payload.get("failed_forwards", []), "financing": plan["financing"],
               "representative_day_counts_not_three_year_totals": True,
               "proxy_objective_not_actual_profit": True, "global_optimum_or_Bellman_convergence_claimed": False})
    if len(selected) == n_stages and integrity_error is None:
        quarter_rows = [{"scenario": job["name"], "credit_limit_yuan": job["credit_limit"],
                         "quarter": record["stage"] + 1,
                         **({"discounted_profit_yuan": record["objective"] * gamma ** record["stage"]} if legacy_discount else {}),
                         **record} for record in selected]
        columns = list(dict.fromkeys(key for row in quarter_rows for key in row))
        write_csv(run_dir / "final_quarterly_metrics.csv", quarter_rows, columns)
    training_rows = [{"iteration": entry["iteration"],
                      "actual_total_profit_yuan": sum(x["objective"] for x in entry["stage_records"]),
                      **({"discounted_total_profit_yuan": sum(x["objective"] * gamma ** x["stage"] for x in entry["stage_records"])} if legacy_discount else {}),
                      "selected_source": entry["iteration"] == selection.get("selected_iteration") and selection.get("selected_phase") == "train"}
                     for entry in completed_train]
    write_csv(run_dir / "training_iterations.csv", training_rows,
              ["iteration", "actual_total_profit_yuan"] + (["discounted_total_profit_yuan"] if legacy_discount else []) + ["selected_source"])
    return result


def run_scenarios(output_root, batch, plan):
    jobs, results, cancelled = [], [], False
    try:
        for scenario in plan["scenarios"]:
            run_dir = prepare_scenario(output_root, batch, plan, scenario)
            log = (run_dir / "run_stdout.log").open("x", encoding="utf-8")
            command = [plan["python_executable"], "-u", "-B", plan["launcher_script"], "--scenario-worker", "--run-dir", str(run_dir)]
            try:
                process = subprocess.Popen(command, cwd=str(run_dir), env=child_environment(scenario["credit_limit"], run_dir),
                                           stdout=log, stderr=subprocess.STDOUT, creationflags=child_flags())
            except Exception:
                log.close()
                raise
            jobs.append({**scenario, "run_dir": run_dir, "process": process, "log": log})
            write_json(run_dir / "process_identity.json", {"pid": process.pid, "parent_pid": os.getpid(),
                        "command": command, "started_at_utc": now(), "batch_id": plan["batch_id"]})
            print(f"已启动 {scenario['name']}（{scenario['credit_limit']/10000:.0f}万元），PID={process.pid}\n  {run_dir}", flush=True)
        write_json(batch / "batch_state.json", {"status": "running", "started_at_utc": now(),
                    "jobs": [{"name": job["name"], "pid": job["process"].pid, "run_directory": str(job["run_dir"])} for job in jobs]})
        # Waiting requires only our own child handles. Optional progress-file
        # reads must never turn a display failure into cancellation of workers.
        while any(job["process"].poll() is None for job in jobs):
            time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        cancelled = True
        print("收到停止请求；当前求解结束后保存已有完整最佳策略。", flush=True)
        request_stop(jobs)
    except BaseException:
        request_stop(jobs)
        raise
    finally:
        if any(job["process"].poll() is None for job in jobs):
            request_stop(jobs)
            deadline = time.monotonic() + max(60, plan["configuration"]["GUROBI_TIME_LIMIT"] + 30)
            while any(job["process"].poll() is None for job in jobs) and time.monotonic() < deadline:
                try:
                    time.sleep(.5)
                except KeyboardInterrupt:
                    break
            for job in jobs:
                if job["process"].poll() is None:
                    job["process"].terminate()  # Only the exact child handle created by this launcher.
                    job["process"].wait(timeout=30)
        for job in jobs:
            job["returncode"] = job["process"].wait()
            job["cancelled"] = cancelled
            job["log"].close()
            try:
                try_recover(job, plan)
                result = collect_result(job, plan)
            except Exception:
                result = {"scenario": job["name"], "credit_limit_yuan": job["credit_limit"],
                          "status": "export_failed", "run_directory": str(job["run_dir"]), "error": traceback.format_exc()}
                write_json(job["run_dir"] / "scenario_result_error.json", result)
            results.append(result)
        if results:
            columns = list(dict.fromkeys(key for row in results for key in row))
            write_csv(batch / "capital_parallel_summary.csv", results, columns)
            write_json(batch / "capital_parallel_summary.json", results)
            write_json(output_root / "latest_summary.json", {"batch_id": plan["batch_id"],
                       "summary_csv": str(batch / "capital_parallel_summary.csv"), "summary_json": str(batch / "capital_parallel_summary.json")})
    success = len(results) == len(SCENARIOS) and all(row["status"] == "completed_ADP" for row in results)
    status = "completed" if success else "cancelled" if cancelled else "completed_with_failures"
    write_json(batch / "batch_state.json", {"status": status, "finished_at_utc": now(), "results": results})
    return 0 if success else 130 if cancelled else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Check dependencies/data/three concurrent licenses, no ADP training")
    parser.add_argument("--python", type=Path, help="Override the project worker interpreter")
    parser.add_argument("--license-probe", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--probe-dir", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--probe-slot", help=argparse.SUPPRESS)
    parser.add_argument("--data-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--scenario-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--scenario-recover", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if args.license_probe:
        return license_probe(args)
    if args.scenario_worker or args.scenario_recover:
        return scenario_worker(args.run_dir.resolve(), recover=args.scenario_recover)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    batch, plan = None, None
    try:
        with ExperimentLock(OUTPUT_ROOT / "experiment.lock"):
            check_previous_workers(OUTPUT_ROOT)
            if THREADS_PER_SCENARIO < 1 or len(SCENARIOS) != 3:
                raise ValueError("本入口要求3个场景且每场景至少1个线程")
            python = resolve_python(args.python)
            batch, plan = prepare_batch(OUTPUT_ROOT, python)
            print(f"本批次：{plan['batch_id']}\nPython：{python}", flush=True)
            print(f"3场景同时运行，各{THREADS_PER_SCENARIO}个Gurobi线程；资源：{plan['resources']}", flush=True)
            print(f"融资版本/利率/折扣：{plan['financing']}", flush=True)
            print("正在检查依赖、冻结数据及三个同时持有的许可证环境……", flush=True)
            run_preflight(batch, plan)
            if args.preflight_only:
                status, code = "preflight_passed_no_training", 0
            else:
                code = run_scenarios(OUTPUT_ROOT, batch, plan)
                status = read_json(batch / "batch_state.json", {}).get("status", "failed")
            plan.update(status=status, finished_at_utc=now())
            write_json(batch / "batch_manifest.json", plan)
            write_json(OUTPUT_ROOT / "latest_batch.json", {"batch_id": plan["batch_id"], "batch_directory": str(batch), "status": status})
            print(f"结束状态：{status}\n批次记录及汇总：{batch}", flush=True)
            return code
    except Exception:
        error = traceback.format_exc()
        print(error, file=sys.stderr, flush=True)
        if batch is not None:
            write_json(batch / "launcher_error.json", {"timestamp": now(), "error": error})
            plan.update(status="launcher_failed", finished_at_utc=now())
            write_json(batch / "batch_manifest.json", plan)
            write_json(OUTPUT_ROOT / "latest_batch.json", {"batch_id": plan["batch_id"], "batch_directory": str(batch), "status": "launcher_failed"})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
