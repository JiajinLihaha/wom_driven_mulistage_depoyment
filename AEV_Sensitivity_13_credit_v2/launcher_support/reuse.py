"""Verify origin, coordination and byte-preserving migration; never load solver or pickle."""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import uuid

from .locks import exclusive

ROOT = Path(__file__).resolve().parents[1]
OLD = "sensitivity13_20261204"
NEW = "sensitivity13_credit_v2_20261206"
OLD_SHA = "99d7115ff43c370925399ae7cba68b0e889ccabc6745c92261fd92523a62275d"
COMMON = ("BASE", "C500", "C1000", "P6", "P8", "P12", "P14", "T75", "T80", "T90", "T95")
OLD_IDS = (*COMMON, "C100", "C2000")
PORTABLE = ("plan.json", "engine/g5_reference.json", "scenario_worker.py", "worker_support.py")
OLD_PORTABLE = dict(zip((Path(n).name for n in PORTABLE), (
    "e62a6c212bed50c40e34f8d9492e0135e4d84d5e3531841c20fba5033041d657",
    "794b3cf13f7b4a77b0c096b8801dccf4bcb4b839ebf5b9406179c0cab0c429e8",
    "0704ecd582f6be554a84f096bd6813a3579f37d324320673bf53390ed68466d9",
    "d50473098821efe90081c6506d5aba5963fa81c76c93b188551f7c56a9e662d9")))
REQUIRED = {"run_manifest.json", "run_state.json", "run_stage_records.json", "adp_best_policy.pkl",
            "adp_greedy_policy.pkl", "selected_capsules/index.json",
            *(f"selected_capsules/q{i:02d}.npz" for i in range(1, 13))}


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def save(p, value):
    tmp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(p)


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def require(ok, why):
    if not ok:
        raise ValueError(why)


def discover(root, explicit=None, fresh=False):
    """Official sibling folder and Windows 'Extract All' outer/inner nesting."""
    name = "AEV_Sensitivity_13"
    parents = [root.parent]
    if root.parent.name.lower().startswith(root.name.lower()):
        parents.append(root.parent.parent)
    found = set()
    for parent in parents:
        # Avoid browsing unrelated directories. Renamed folders can be passed explicitly.
        for outer in parent.glob(name + "*"):
            if outer.is_dir() and not outer.name.lower().startswith(name.lower() + "_credit_v2"):
                for candidate in (outer, outer / name):
                    if (candidate / "plan.json").is_file() or (candidate / "PACKAGE_SHA256.json").is_file():
                        found.add(candidate.resolve())
    explicit = explicit or os.environ.get("AEV_PREVIOUS_PACKAGE")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not (p / "plan.json").is_file() and (p / name / "plan.json").is_file():
            p = p / name
        require(p != root and (p / "plan.json").is_file(), "指定旧包无效，请选择包含旧 plan.json 和 results 的旧包目录。")
        found.add(p)
    else:
        require(len(found) <= 1, "附近有多个旧包。请用 --previous 指定要复用哪个；其他已发现旧队列也会检查互斥。")
        p = next(iter(found), None)
    require(not fresh or not found, "已发现旧包，不能跳过旧队列检查。请直接运行或明确指定 --previous。")
    return p, sorted(found)


def package_match(old, new, plan):
    hfile = old / "PACKAGE_SHA256.json"
    require(hfile.is_file() and sha(hfile) == OLD_SHA, f"旧包没有通过原发布清单指纹核对：{old}")
    hashes = read(hfile)["sha256"]
    for n, digest in hashes.items():
        p = old / n
        require(p.resolve().is_relative_to(old) and sha(p) == digest, f"旧包文件缺失或内容变化：{p}")
        if n.startswith("engine/") or n == "worker_support.py":
            require(sha(new / n) == digest, f"两个版本模型或输入不一致：{n}")
    prev = read(old / "plan.json")
    a, b = ({r["id"]: r for r in x["scenarios"]} for x in (prev, plan))
    require(prev["release"] == OLD and plan["release"] == NEW and prev["model"] == plan["model"] and
            a.keys() & b.keys() == set(COMMON) and all(a[s] == b[s] for s in COMMON), "新旧场景或模型配置不吻合")


def old_sid(sid):
    return {"C300": "C100", "C1200": "C2000"}.get(sid, sid)


@contextmanager
def guard(roots):
    with ExitStack() as queue:
        try:
            for r in roots:
                queue.enter_context(exclusive(r / "results/_launcher/queue.lock"))
            with ExitStack() as workers:
                for r in roots:
                    for sid in OLD_IDS:
                        workers.enter_context(exclusive(r / "results/_launcher" / (sid + ".lock")))
        except BlockingIOError as exc:
            raise BlockingIOError("旧队列或其工作进程仍在运行。本次没有启动任何新实验，请等旧任务退出后重新双击。") from exc
        yield


def portable(root):
    return {Path(n).name: sha(root / n) for n in PORTABLE}


def file_identity(folder, row, release, root=ROOT):
    sid = row["id"]
    require(folder.resolve() == folder, f"场景目录不是常规路径：{folder}")
    d = read(folder / "completion.json")
    require(d["status"] == "completed" and d["scenario_id"] == sid and
            all(d[k] == v for k, v in row.items()), "完成标记或参数不符")
    h = d["files_sha256"]
    require(set(h) == REQUIRED, "完成标记缺少标准文件或多出不明文件")
    for name in sorted(REQUIRED):
        p = folder / name
        require(p.resolve() == p and sha(p) == h[name], f"结果文件损坏或指纹不符：{name}")
    require((h["run_manifest.json"], h["adp_best_policy.pkl"]) ==
            (d["run_manifest_sha256"], d["checkpoint_sha256"]), "策略或清单指纹互相矛盾")
    m = read(folder / "run_manifest.json")
    ref = read(root / "engine/g5_reference.json")
    cfg = deepcopy(ref["configuration"])
    cfg.update(ADP_CREDIT_LIMIT=row["credit_yuan"], P_O=row["price"], LAMBDA_1=row["lambda_1"], LAMBDA_2=row["lambda_2"])
    scene = dict(ref["scenario"], id=sid, credit_limit=row["credit_yuan"], p_o=row["price"],
                 threshold_pct=row["threshold_pct"], lambda_1=row["lambda_1"], lambda_2=row["lambda_2"])
    stored = dict(m["scenario"])
    require(bool(stored.pop("run_directory", None)) and stored == scene, "清单中的场景配置不符")
    require(m["batch_id"] == release and m["configuration"] == cfg and
            all(m[k] == v for k, v in ref.items() if k not in ("configuration", "scenario")) and
            m["portable_sha256"] == (OLD_PORTABLE if release == OLD else portable(root)), "训练来源、融资或模型参数不符")
    idx = read(folder / "selected_capsules/index.json")
    ident = {k: m[k] for k in ("batch_id", "scenario", "configuration", "source_sha256", "data_sha256", "model_profile")}
    require(idx["experiment_identity"] == ident and len(idx["stages"]) == 12 and
            all(idx[k] == d[k] for k in ("selected_phase", "selected_iteration")) and
            abs(idx["selected_total_profit"] - d["actual_total_profit_yuan"]) < .001, "选中轨迹的身份或总额不符")
    for i, item in enumerate(idx["stages"]):
        n = f"selected_capsules/q{i+1:02d}.npz"
        require((item["stage"], item["capsule_file"], item["sha256"]) == (i, n, h[n]), f"季度轨迹索引不符：{n}")
    return sha(folder / "completion.json")


def validate_saved(folder, row, root=ROOT):
    cert = folder / "reuse_source.json"
    if cert.exists():
        p = read(cert)
        require(row["id"] in COMMON and p["scenario"] == row and p["original_release"] == OLD and
                p["previous_package_sha256"] == OLD_SHA and p["target_release"] == NEW and
                p["completion_sha256"] == file_identity(folder, row, OLD, root), "复用凭证或原始文件不符")
        return dict(origin="verified_previous_package", batch_id=OLD, receipt=f"{row['id']}/reuse_source.json",
                    receipt_sha256=sha(cert))
    file_identity(folder, row, NEW, root)
    return dict(origin="trained_in_current_package", batch_id=NEW)


def no_links(folder):
    def regular(p):
        st = p.lstat()
        require(not p.is_symlink() and not (getattr(st, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)
                and (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)), f"不支持链接或特殊文件：{p}")
    regular(folder)
    for loc, dirs, files in os.walk(folder):
        for n in [*dirs, *files]:
            regular(Path(loc) / n)


def import_one(old, results, row, model, archive, root=ROOT):
    """Source and staged copy must each pass, then rename. Interrupted staging stays outside official paths."""
    import summarize
    sid = row["id"]
    require(sid in COMMON, "旧额度档不可复用")
    src = old / "results" / sid
    if not (src / "completion.json").is_file():
        return "没有可核实的旧版完成记录"
    try:
        fingerprint = file_identity(src, row, OLD, root)
        status, detail = summarize.current_result(src.parent, row, model)
        require(status == "completed", f"旧版结果 {status}，{detail if isinstance(detail, str) else ''}")
        no_links(src)
        require(not (src / "reuse_source.json").exists(), "旧原件包含非原版来源标记")
    except (ValueError, KeyError, TypeError, IndexError, OSError, OverflowError) as e:
        return f"旧场景未通过核验，待重新运行。{e}"
    stage = results / "_imports" / uuid.uuid4().hex
    stage.mkdir(parents=True)
    dest = stage / sid
    shutil.copytree(src, dest)
    require(file_identity(dest, row, OLD, root) == fingerprint and
            summarize.current_result(stage, row, model)[0] == "completed", "复制校验失败，新目录未发布")
    exitfile = src.parent / "_launcher" / (sid + ".exit.json")
    old_exit = read(exitfile) if exitfile.is_file() else None
    cert = dict(original_release=OLD, target_release=NEW, previous_package_sha256=OLD_SHA, scenario=row,
                completion_sha256=fingerprint, source_path=str(src), original_run_directory=read(src/"run_manifest.json")["scenario"]["run_directory"],
                source_launcher_exit=old_exit, source_launcher_exit_sha256=sha(exitfile) if old_exit else None,
                imported_utc=datetime.now(timezone.utc).isoformat(), verified_result_file_count=len(REQUIRED))
    if old_exit and old_exit.get("run_id") and Path(str(old_exit["run_id"])).name == old_exit["run_id"]:
        host_file = exitfile.parent / (old_exit["run_id"] + ".json")
        if host_file.is_file():
            try:
                host = read(host_file)
                cert["source_execution"] = {k: host.get(k) for k in ("host", "python_version", "gurobi_version", "threads_per_worker")}
                cert["source_execution_record_sha256"] = sha(host_file)
            except (OSError, ValueError, TypeError, AttributeError):
                cert["source_execution_metadata_unavailable"] = True
    save(dest / "reuse_source.json", cert)
    archive(sid)
    dest.rename(results / sid)
    stage.rmdir()
    return None
