"""Offline regression for waiting without reading a worker's progress files."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import run_capital_parallel_experiment as launcher


class ChildStub:
    """A controllable child handle; never creates a process or solver."""
    def __init__(self, pid):
        self.pid = pid
        self.poll_count = 0
        self.terminate = mock.Mock()
        self.wait = mock.Mock(return_value=0)

    def poll(self):
        self.poll_count += 1
        return None if self.poll_count <= 3 else 0


class CapitalParallelControlTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows extended-path acceptance")
    def test_real_atomic_json_temporary_exceeds_windows_legacy_limit(self):
        workspace = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="_parallel_control_", dir=workspace) as folder:
            root = Path(folder)
            filename = "batch_manifest.json"
            component_length = 245 - len(str(root)) - len(filename) - 2
            self.assertGreater(component_length, 0)
            directory = root / ("d" * component_length)
            directory.mkdir()
            target = directory / filename
            self.assertLess(len(str(target)), 260)
            # The actual writer adds PID + UUID before os.replace. This would
            # fail on this machine without its internal extended-path prefix.
            self.assertGreater(len(str(target)) + len(f".{os.getpid()}.{'0' * 32}.tmp"), 260)
            payload = {"status": "运行中", "public_path": str(target)}
            launcher.write_json(target, payload)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), payload)
            self.assertFalse(payload["public_path"].startswith("\\\\?\\"))
            self.assertEqual(list(directory.glob("*.tmp")), [])

    def test_unreadable_progress_never_cancels_running_children(self):
        workspace = Path(__file__).resolve().parent
        with tempfile.TemporaryDirectory(prefix="_parallel_control_", dir=workspace) as folder:
            root = Path(folder)
            batch = root / "batch"
            batch.mkdir()
            output = root / "output"
            output.mkdir()
            run_dirs = []
            for name, _ in launcher.SCENARIOS:
                run_dir = output / name
                run_dir.mkdir()
                run_dirs.append(run_dir)
            children = [ChildStub(100 + i) for i in range(3)]
            plan = {"batch_id": "offline", "python_executable": "never-executed",
                    "launcher_script": "never-executed", "configuration": {"GUROBI_TIME_LIMIT": 1},
                    "scenarios": [{"name": name, "credit_limit": credit}
                                  for name, credit in launcher.SCENARIOS]}

            def collect(job, _plan):
                return {"scenario": job["name"], "status": "completed_ADP"}

            # Any progress read would raise the same exception that used to
            # escape the parent loop and stop all otherwise healthy children.
            with mock.patch.object(launcher, "prepare_scenario", side_effect=run_dirs), \
                    mock.patch.object(launcher.subprocess, "Popen", side_effect=children) as popen, \
                    mock.patch.object(launcher, "read_json", side_effect=PermissionError("progress locked")) as read, \
                    mock.patch.object(launcher, "request_stop") as stop, \
                    mock.patch.object(launcher, "try_recover"), \
                    mock.patch.object(launcher, "collect_result", side_effect=collect), \
                    mock.patch.object(launcher.time, "sleep") as sleep, \
                    contextlib.redirect_stdout(io.StringIO()):
                code = launcher.run_scenarios(output, batch, plan)
            self.assertEqual(code, 0)
            self.assertEqual(popen.call_count, 3)
            self.assertGreater(sleep.call_count, 0)
            read.assert_not_called()
            stop.assert_not_called()
            for child in children:
                child.terminate.assert_not_called()
                child.wait.assert_called_once()


if __name__ == "__main__":
    unittest.main()
