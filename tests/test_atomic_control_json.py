"""Offline tests for atomic JSON control writes; no solver or worker runs."""
import errno
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from scripts import run_baseline_budgeted
import run_capital_parallel_experiment


ROOT = Path(__file__).resolve().parents[1]
CONTROLS = (run_baseline_budgeted, run_capital_parallel_experiment)


class FakeClock:
    def __init__(self):
        self.elapsed = 0.0
        self.sleeps = []

    def monotonic(self):
        return self.elapsed

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.elapsed += seconds


def windows_denied(code):
    error = PermissionError(errno.EACCES, "Temporary Windows file lock")
    error.winerror = code
    return error


class AtomicControlJsonTests(unittest.TestCase):
    def old_target(self, directory):
        target = Path(directory) / "run_state.json"
        target.write_text('{"status": "old"}', encoding="utf-8")
        return target

    def test_success_keeps_valid_unicode_json_and_no_temporary(self):
        for control in CONTROLS:
            with self.subTest(control=control.__name__), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                target = self.old_target(directory)
                control.write_json(target, {"status": "运行中", "count": 239})
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")),
                                 {"status": "运行中", "count": 239})
                self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_transient_windows_errors_retry_then_replace_atomically(self):
        for control in CONTROLS:
            for code in (5, 32, 33):
                with self.subTest(control=control.__name__, winerror=code), \
                        tempfile.TemporaryDirectory(dir=ROOT) as directory:
                    target = self.old_target(directory)
                    real_replace = os.replace
                    attempts = []
                    clock = FakeClock()

                    def replace(source, destination):
                        attempts.append(Path(source))
                        self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"status": "old"})
                        self.assertEqual(json.loads(Path(source).read_text(encoding="utf-8")), {"status": "new"})
                        if len(attempts) < 3:
                            raise windows_denied(code)
                        return real_replace(source, destination)

                    with mock.patch.object(control.os, "replace", side_effect=replace), \
                            mock.patch.object(control.time, "monotonic", side_effect=clock.monotonic), \
                            mock.patch.object(control.time, "sleep", side_effect=clock.sleep):
                        control.write_json(target, {"status": "new"})
                    self.assertEqual(len(attempts), 3)
                    self.assertEqual(len(set(attempts)), 1)
                    self.assertEqual(len(clock.sleeps), 2)
                    self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"status": "new"})
                    self.assertEqual(list(Path(directory).glob("*.tmp")), [])

    def test_permanent_windows_denial_is_bounded_and_retains_both_files(self):
        for control in CONTROLS:
            with self.subTest(control=control.__name__), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                target = self.old_target(directory)
                clock = FakeClock()
                error = windows_denied(5)
                with mock.patch.object(control.os, "replace", side_effect=error) as replace, \
                        mock.patch.object(control.time, "monotonic", side_effect=clock.monotonic), \
                        mock.patch.object(control.time, "sleep", side_effect=clock.sleep):
                    with self.assertRaises(PermissionError) as raised:
                        control.write_json(target, {"status": "new"})
                self.assertIs(raised.exception, error)
                self.assertGreater(replace.call_count, 1)
                self.assertLessEqual(clock.elapsed, 5.0)
                self.assertAlmostEqual(clock.elapsed, 5.0)
                staged = list(Path(directory).glob("*.tmp"))
                self.assertEqual(len(staged), 1)
                self.assertEqual(json.loads(staged[0].read_text(encoding="utf-8")), {"status": "new"})
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"status": "old"})
                self.assertIn(str(staged[0]), "\n".join(error.__notes__))

    def test_other_errors_are_not_retried_or_silenced(self):
        for control in CONTROLS:
            for error in (OSError(errno.EIO, "Disk failure"),
                          PermissionError(errno.EACCES, "Access denied without Windows code"),
                          windows_denied(87)):
                with self.subTest(control=control.__name__, error=str(error)), \
                        tempfile.TemporaryDirectory(dir=ROOT) as directory:
                    target = self.old_target(directory)
                    with mock.patch.object(control.os, "replace", side_effect=error) as replace, \
                            mock.patch.object(control.time, "sleep") as sleep:
                        with self.assertRaises(OSError) as raised:
                            control.write_json(target, {"status": "new"})
                    self.assertIs(raised.exception, error)
                    replace.assert_called_once()
                    sleep.assert_not_called()
                    self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"status": "old"})
                    self.assertEqual(len(list(Path(directory).glob("*.tmp"))), 1)

    def test_each_failed_write_uses_its_own_pid_uuid_temporary(self):
        for control in CONTROLS:
            with self.subTest(control=control.__name__), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                target = self.old_target(directory)
                with mock.patch.object(control.os, "replace", side_effect=OSError(errno.EIO, "Disk failure")):
                    for count in (1, 2):
                        with self.assertRaises(OSError):
                            control.write_json(target, {"count": count})
                staged = sorted(Path(directory).glob("*.tmp"))
                self.assertEqual(len(staged), 2)
                self.assertNotEqual(staged[0].name, staged[1].name)
                for path in staged:
                    self.assertRegex(path.name, rf"^run_state\.json\.{os.getpid()}\.[0-9a-f]{{32}}\.tmp$")
                self.assertEqual(sorted(json.loads(path.read_text(encoding="utf-8"))["count"] for path in staged),
                                 [1, 2])

    def test_invalid_json_leaves_original_and_creates_no_temporary(self):
        for control in CONTROLS:
            with self.subTest(control=control.__name__), tempfile.TemporaryDirectory(dir=ROOT) as directory:
                target = self.old_target(directory)
                with self.assertRaises(ValueError):
                    control.write_json(target, {"count": float("nan")})
                self.assertEqual(json.loads(target.read_text(encoding="utf-8")), {"status": "old"})
                self.assertEqual(list(Path(directory).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
