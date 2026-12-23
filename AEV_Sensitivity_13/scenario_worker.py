"""Portable, isolated G5 worker. --check never creates a model or a result directory."""
import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

sys.dont_write_bytecode = True
from worker_support import (PLAN, bind_engine, build_manifest, read, require, source_check,
                            verify_complete, write_manifest)


def check(plan, cases, worker):
    # Execute config.py in isolated namespaces. Import the model only once, for
    # the specified scenario or BASE, just as a fresh worker process would.
    with tempfile.TemporaryDirectory(prefix="aev_check_") as tmp:
        out = Path(tmp).resolve()
        for row in cases:
            build_manifest(plan, row, out)
        target = cases[0] if len(cases) == 1 else next(row for row in cases if row["id"] == "BASE")
        manifest = build_manifest(plan, target, out)
        write_manifest(out, manifest)
        bind_engine(worker, out, manifest)
        print(json.dumps({"status": "checked", "scenarios": [c["id"] for c in cases],
                          "engine_loaded_for": target["id"], "solver_started": False,
                          "demand_total": 280001, "data_sha256": manifest["data_sha256"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check and (not args.scenario or not args.out or not args.out.is_absolute()):
        parser.error("正式场景必须指定 --scenario 和 --out 绝对目录")
    plan = read(PLAN)
    cases = plan["scenarios"]
    require(len(cases) == len({c["id"] for c in cases}) and
            all(re.fullmatch("[A-Za-z0-9_-]+", c["id"]) for c in cases), "场景编号重复或无效")
    if args.scenario:
        cases = [c for c in cases if c["id"] == args.scenario]
        if len(cases) != 1:
            parser.error(f"场景不存在 {args.scenario}")
    if args.check:
        check(plan, cases, source_check())
        return 0

    from launcher_support.locks import exclusive
    out, row = args.out.resolve(), cases[0]
    with exclusive(out.parent / "_launcher" / (row["id"] + ".lock")):
        worker = source_check()
        manifest = build_manifest(plan, row, out)
        write_manifest(out, manifest)
        bind_engine(worker, out, manifest)
        code = worker["worker"](SimpleNamespace(run_dir=out))
        if code:
            return code
        receipt = verify_complete(worker, out, manifest, row)
        worker["write_json"](out / "completion.json", receipt)
        print(f"{row['id']} 完成，12 季实际总利润 {receipt['actual_total_profit_yuan']:.2f} 元", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
