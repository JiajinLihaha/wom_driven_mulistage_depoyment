"""One fresh interpreter per G5 sensitivity scenario. No model import at module scope."""
import hashlib
import json
import math
import os
import pickle
from pathlib import Path
import runpy
import sys


ROOT = Path(__file__).resolve().parent
ENGINE = ROOT / "engine"
PLAN = ROOT / "plan.json"
REFERENCE = ENGINE / "g5_reference.json"
RUNNER = ENGINE / "run_baseline_budgeted.py"
THREAD_KEYS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def source_check():
    reference = read(REFERENCE)
    expected = {ENGINE / name: digest for name, digest in reference["source_sha256"].items()}
    expected[RUNNER] = reference["runner_sha256"]
    expected[ENGINE / "data/real_data.npz"] = reference["data_sha256"]
    expected[ENGINE / "data/demand_manifest.json"] = reference["demand_manifest_sha256"]
    for path, digest in expected.items():
        require(sha(path) == digest, f"文件与发布版本不符 {path.name}")
    return runpy.run_path(str(RUNNER))


def set_environment(row):
    for key in ("ADP_OUTPUT_DIR", "ADP_FILE_PREFIX", "IIS_OUTPUT_DIR", "PYTHONPATH"):
        os.environ.pop(key, None)
    os.environ.update(dict.fromkeys(THREAD_KEYS, "1"))
    os.environ.update(AEV_VFA_VARIANT="single_demand", ADP_WOM_FEEDBACK_ENABLED="1",
                      ADP_CREDIT_LIMIT=str(row["credit_yuan"]), P_O=str(row["price"]),
                      AEV_LAMBDA_1=str(row["lambda_1"]), AEV_LAMBDA_2=str(row["lambda_2"]),
                      ADP_GUROBI_THREADS="6", ADP_VERBOSE_INFEASIBLE_SKIP="0",
                      ADP_VERBOSE_MODEL_SIZE="0", PYTHONDONTWRITEBYTECODE="1")


def verify_configuration(spec, expected):
    effective = {k: v for k, v in spec.items() if k.isupper() and
                 isinstance(v, (str, int, float, bool, list, tuple, type(None)))}
    effective = json.loads(json.dumps(effective, allow_nan=False))
    diff = [k for k in sorted(effective.keys() | expected.keys())
            if k not in effective or k not in expected or effective[k] != expected[k]]
    require(not diff, f"运行参数与 G5 场景清单不符 {diff}")


def build_manifest(plan, row, out):
    """Rebind local paths and allow only credit, price and the two WOM coefficients to vary."""
    sid = row["id"]
    credit, price = row["credit_yuan"], row["price"]
    threshold, a, b = row["threshold_pct"], row["lambda_1"], row["lambda_2"]
    require(all(type(x) is int for x in (credit, price, threshold, a, b)) and
            min(credit, price, a, b) > 0 and a+b == 20 and 5*b == threshold,
            f"场景参数或口碑阈值与系数不一致 {sid}")
    require((credit != 30000000) + (price != 10) + (threshold != 85) == int(sid != "BASE"),
            f"每个敏感性场景只能改变一个因素 {sid}")
    set_environment(row)
    m = read(REFERENCE)
    m["configuration"].update(ADP_CREDIT_LIMIT=float(credit), P_O=float(price), LAMBDA_1=a, LAMBDA_2=b)
    verify_configuration(runpy.run_path(str(ENGINE / "config.py")), m["configuration"])
    m["scenario"].update(id=sid, run_directory=str(out), credit_limit=credit,
                         p_o=float(price), threshold_pct=threshold, lambda_1=a, lambda_2=b)
    m.update(batch_id=plan["release"], batch_directory=str(out.parent), source_dir=str(ENGINE),
             worker_script=str(RUNNER), python_executable=sys.executable, data_file=str(ENGINE / "data/real_data.npz"),
             portable_sha256={p.name: sha(p) for p in (PLAN, REFERENCE, ROOT / "scenario_worker.py", Path(__file__))})
    return m


def write_manifest(out, manifest):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"场景目录已有文件，拒绝覆盖 {out}")
    with (out / "run_manifest.json").open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False, allow_nan=False)


def bind_engine(worker, out, manifest):
    """Use the actual archived loader. Imports bind config values on first use."""
    loaded, trainer = worker["load_engine"](out)
    require(loaded == manifest, "运行清单写入后被修改")
    import config
    import demand
    import model
    import load_data
    import numpy as np
    import openpyxl  # pandas Excel export dependency
    for name in manifest["source_sha256"]:
        module = sys.modules[Path(name).stem]
        require(os.path.samefile(module.__file__, ENGINE / name), f"加载了包外模块 {name}")
    verify_configuration(vars(config), manifest["configuration"])
    require(trainer.ADP_CREDIT_LIMIT == config.ADP_CREDIT_LIMIT and trainer.P_O == model.P_O == config.P_O
            and model.LAMBDA_1 == demand.LAMBDA_1 == config.LAMBDA_1
            and model.LAMBDA_2 == demand.LAMBDA_2 == config.LAMBDA_2, "实际模型绑定了其他场景的参数")
    data = load_data.load_data(manifest["data_file"])
    require(data["M"].shape == (10, 10, 64) and data["tau"].shape == (10, 10)
            and np.isfinite(data["M"]).all() and data["M"].sum() == 280001, "需求输入与本机 G5 不符")


def verify_complete(worker, out, manifest, row):
    """Only certify a normal training return with the complete, selected 12-quarter policy."""
    state = read(out / "run_state.json")
    raw = read(out / "run_stage_records.json")
    index = read(out / "selected_capsules/index.json")
    require(state["status"] == "completed" and state["phase"] == "finished"
            and state["has_complete_selected_policy"], "场景没有正常完成")
    count = worker["forward_counts"](raw, 12)["successful_train_forward_count"]
    require(count > 0 and state["successful_train_forward_count"] == count, "未核实完整的训练轮次")
    require(read(out / "run_manifest.json") == manifest, "运行中场景清单被改变")
    required = ["run_manifest.json", "run_state.json", "run_stage_records.json", "adp_best_policy.pkl",
                "adp_greedy_policy.pkl", "selected_capsules/index.json"]
    for name in ("adp_greedy_policy.pkl", "adp_best_policy.pkl"):
        with (out / name).open("rb") as stream:
            checkpoint = pickle.load(stream)
        worker["verify_model_checkpoint"](checkpoint, manifest)
        if name == "adp_greedy_policy.pkl":
            require((checkpoint["phase_label"], checkpoint["iteration"]) == ("greedy_init", 0),
                    "贪心对照来源不符")
    selected = raw["final_selected"]
    choice = raw["selection"]
    require(selected == worker["scalar_records"](checkpoint["stage_records"]) and
            choice == state["final_policy_selection"], "最终选用轨迹与完整检查点不一致")
    total = sum(r["objective"] for r in selected)
    require(all(math.isclose(total, x, rel_tol=0, abs_tol=.001) for x in (
        checkpoint["total_profit"], choice["selected_total_profit"], index["selected_total_profit"],
        selected[-1]["cash_after"] - selected[-1]["outstanding_principal_after"])),
        "12 季实际利润、资金账户或选中策略不一致")
    require(choice["selected_phase"] == checkpoint["phase_label"] == index["selected_phase"] and
            choice["selected_iteration"] == checkpoint["iteration"] == index["selected_iteration"] and
            index["experiment_identity"] == checkpoint["experiment_identity"], "选中策略的来源不一致")
    require(len(index["stages"]) == 12, "季度价格和车辆流文件不全")
    for i, item in enumerate(index["stages"]):
        name = f"selected_capsules/q{i+1:02d}.npz"
        require(item["stage"] == i and item["capsule_file"] == name and
                item["sha256"] == sha(out / name), f"季度文件校验失败 {name}")
        required.append(name)
    hashes = {name: sha(out / name) for name in required}
    return {**row, "scenario_id": row["id"], "status": "completed", "complete_train_count": count,
            "actual_total_profit_yuan": total, "selected_iteration": choice["selected_iteration"],
            "selected_phase": choice["selected_phase"], "run_manifest_sha256": hashes["run_manifest.json"],
            "checkpoint_sha256": hashes["adp_best_policy.pkl"], "files_sha256": hashes,
            "finished_at_utc": state["finished_at_utc"], "training_stop_diagnostic": state["training_stop_diagnostic"]}
