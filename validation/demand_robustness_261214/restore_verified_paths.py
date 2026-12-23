"""One-off transfer after the G5 R20_99 forecast rent diagnostic. No solving."""
import difflib
import sys
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import run_demand_robustness as run


def restore():
    first = ROOT / "ParaTestResult/dr261213_2344"
    second = ROOT / "ParaTestResult/dr100_261214_0028"
    output = ROOT / "ParaTestResult/dr100_final_261214"
    a = run.verify_batch(first)
    b = run.verify_batch(second)
    assert a["path_count"] == 207 and b["path_count"] == 407
    assert run.read(first / "state.json")["status"] == "completed"
    assert run.read(second / "state.json")["status"] == "failed"
    assert run.sha(first / "manifest.json") == b["prefix_manifest_sha256"]
    assert run.read(first / "plan.json") == run.make_plan()[:207]
    assert run.read(second / "plan.json") == run.make_plan()
    run.prepare(output, 4)
    m = run.verify_batch(output)
    for name, value in m["sha256"].items():
        if name.startswith("source/"):
            assert a["sha256"][name] == b["sha256"][name] == value
    assert a["sha256"]["code/demand_robustness_engine.py"] == b["sha256"]["code/demand_robustness_engine.py"]
    for name in ("run_demand_robustness.py", "demand_robustness_report.py"):
        assert b["sha256"]["code/" + name] == m["sha256"]["code/" + name]
    delta = []
    for name in ("demand_robustness_engine.py", "demand_robustness_check.py"):
        before, after = (folder / "code" / name for folder in (second, output))
        delta.extend(difflib.unified_diff(before.read_text(encoding="utf-8").splitlines(True),
                                         after.read_text(encoding="utf-8").splitlines(True),
                                         "original/" + name, "recovery/" + name))
    (output / "validation.diff").write_text("".join(delta), encoding="utf-8")
    shutil.copyfile(second / "lease_diagnostic_R20_99_Q10.json", output / "lease_diagnostic_R20_99_Q10.json")
    records = {}
    for n, p in enumerate(run.make_plan()):
        source = first if n < 207 else second
        key = p["path_id"]
        directory = source / "paths" / key
        dest = output / "paths" / key
        dest.mkdir()
        limit = 9 if key == "R20_99" else 12
        files = [directory / f"q{i:02d}.{ext}" for i in range(1, limit + 1) for ext in ("json", "npz")]
        if limit == 12:
            files.append(directory / "path.json")
        for file in files:
            sha = run.sha(file)
            shutil.copyfile(file, dest / file.name)
            assert sha == run.sha(dest / file.name)
            records[f"{key}/{file.name}"] = sha
    run.save(output / "imported_sha256.json", records)
    m.update(prior_batches={f.name: run.sha(f / "manifest.json") for f in (first, second)},
             prior_started=a["created"], imported_complete_paths=406, continuation="R20_99 Q10-Q12",
             reason="Only validation of raw forecast rent vs integer leases changed. No new policy or model.",
             excluded_attempts="R20_99 Q10 initial pair and diagnostic pair are outside accepted call counts.")
    for name in ("imported_sha256.json", "validation.diff", "lease_diagnostic_R20_99_Q10.json"):
        m["sha256"][name] = run.sha(output / name)
    run.save(output / "manifest.json", m)
    run.verify_batch(output)
    print(f"Copied {len(records)} files and verified. Resume only the three missing quarters.")


if __name__ == "__main__":
    restore()
