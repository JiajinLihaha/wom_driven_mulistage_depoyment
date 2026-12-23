"""Exercise the two authorized workers with short dummy subprocesses in a scratch directory."""

import json
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import run


STUB = """
import json, os, sys, time
from pathlib import Path
group = int(sys.argv[-1])
folder = Path.cwd().parent / f'g{group}'
with (folder / 'calls.txt').open('a') as calls:
    calls.write('called\\n')
begin = time.monotonic()
time.sleep(0.30)
code = int(group == 5)
receipt = dict(begin=begin, end=time.monotonic(), returncode=code,
               variant=os.environ['AEV_VFA_VARIANT'], threads=os.environ['ADP_GUROBI_THREADS'],
               blas=os.environ['OPENBLAS_NUM_THREADS'])
(folder / 'worker_exit.json').write_text(json.dumps(receipt), encoding='utf-8')
sys.exit(code)
"""


def main():
    if not __debug__:
        raise RuntimeError("Do not use -O when testing")
    with tempfile.TemporaryDirectory(prefix="runner_", dir=HERE) as tmp:
        batch = Path(tmp)
        (batch / "c").mkdir()
        (batch / "t").mkdir()
        (batch / "t/run.py").write_text(STUB, encoding="utf-8")
        for group in run.GROUPS:
            (batch / f"g{group}").mkdir()
        assert run.GROUPS == {5: "single_demand", 2: "single_no_linear"}
        assert run.GREEDY == dict(group=1, source_group=5, phase_label="greedy_init", iteration=0)
        (batch / "g5/run_state.json").write_text("{", encoding="utf-8")
        (batch / "g5/run_stage_records.json").write_text("{", encoding="utf-8")
        plan = dict(python_executable=sys.executable, max_parallel=2)
        sleep = time.sleep
        with patch.object(run, "BATCH", batch), patch.object(run, "verify", return_value=plan), \
                patch.object(run.time, "sleep", lambda _: sleep(0.05)):
            with run.process_lock(batch / "supervisor.lock"):
                assert run.locked(batch / "supervisor.lock")
                try:
                    run.supervise()
                except OSError:
                    pass
                else:
                    raise AssertionError("Concurrent supervisor accepted")
            assert not run.locked(batch / "supervisor.lock")
            with run.process_lock(batch / "g5/worker.lock"):
                report = run.status()
                assert report["groups"][5]["worker_alive"]
                assert report["groups"][5]["completed_train"] is None
                assert report["groups"][1]["complete"] is None
            # The baseline supplies the greedy comparator once, even when
            # another run has greedy data or BASE has non-greedy iterations.
            def forward(phase, iteration, count):
                return dict(phase_label=phase, iteration=iteration, stage_records=[{}] * count)
            run.record(batch / "g5/run_stage_records.json", {"forwards": [
                forward("train", 1, 12), forward("greedy_init", 0, 12)]})
            run.record(batch / "g2/run_stage_records.json", {"forwards": [forward("greedy_init", 0, 2)]})
            report = run.status()["groups"]
            assert set(report) == {1, 2, 5}
            assert report[1]["source_group"] == 5 and report[1]["quarters"] == 12 and report[1]["complete"]
            assert run.supervise() == 1  # Only the injected g5 failure.
            assert run.supervise() == 1  # No group should be resubmitted.
            result = run.read(batch / "batch_exit.json")
            assert result["group_returncodes"] == {"5": 1, "2": 0}
            assert not result["all_completed"]
            events = []
            for group, variant in run.GROUPS.items():
                folder = batch / f"g{group}"
                assert (folder / "calls.txt").read_text().splitlines() == ["called"]
                child = run.read(folder / "worker_exit.json")
                assert child["variant"] == variant and child["threads"] == "6" and child["blas"] == "1"
                events += [(child["begin"], 1, group), (child["end"], -1, group)]
            current = peak = 0
            for _, change, _ in sorted(events):
                current += change
                peak = max(peak, current)
            assert {g for _, c, g in events if c == 1} == {5, 2}
            assert peak == 2 and current == 0
            print(json.dumps({"test": "dummy_workers", "result": "passed", "peak_parallel": peak,
                              "injected_failure": 5, "observed": result["group_returncodes"],
                              "runner_sha256": run.sha(Path(run.__file__)), "utc": run.utc()}))


if __name__ == "__main__":
    main()
