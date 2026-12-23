"""Runtime preparation and hard watchdog checks with fake processes, no solver."""
import contextlib
import datetime as dt
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from scripts import run_baseline_budgeted as runner


ROOT = Path(__file__).resolve().parents[1]
ANCHOR = dt.datetime(2026, 10, 11, 4, 0, 0, tzinfo=dt.timezone.utc)


class BudgetedRuntimeTests(unittest.TestCase):
    def prepared_manifest(self, runtime_hours=None, grace_minutes=10.0):
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            directory = Path(temporary)
            project = directory / 'project'
            (project / 'data').mkdir(parents=True)
            (project / 'data/real_data.npz').write_bytes(b'fingerprinted offline fixture')
            (project / 'config.py').write_text(
                'GAMMA=.99\nLOAN_ANNUAL_INTEREST_RATE=.03\nLOAN_PERIODS_PER_YEAR=4\n'
                'LOAN_PERIOD_INTEREST_RATE=.0075\nFUNDING_TIMING_VERSION="lease_upfront_interest_v1"\n',
                encoding='utf-8')
            (project / 'model.py').write_text('# offline fixture, not executed\n', encoding='utf-8')
            args = SimpleNamespace(run_dir=directory / 'run', baseline_dir=directory / 'baseline',
                                   deadline='2026-10-11T20:00:00+00:00' if runtime_hours is None else None,
                                   credit_limit=30000000, p_o=10.0, prefix='adp30',
                                   runtime_hours=runtime_hours, shutdown_grace_minutes=grace_minutes)
            with mock.patch.object(runner, 'ROOT', project), mock.patch.object(runner, 'utcnow', return_value=ANCHOR), \
                    contextlib.redirect_stdout(io.StringIO()):
                runner.prepare(args)
            manifest = runner.read_json(args.run_dir / 'run_manifest.json')
            for name, expected in manifest['source_sha256'].items():
                self.assertEqual(runner.digest(Path(manifest['source_dir']) / name), expected)
            self.assertEqual(runner.digest(manifest['data_file']), manifest['data_sha256'])
            self.assertEqual(runner.read_json(args.run_dir / 'run_state.json')['status'], 'prepared')
            return manifest

    def test_nine_hour_runtime_ignores_stale_delivery_reserve(self):
        manifest = self.prepared_manifest(runtime_hours=9.0)
        self.assertEqual(manifest['runtime_started_at_utc'], manifest['prepared_at_utc'])
        self.assertEqual(manifest['runtime_started_at_utc'], ANCHOR.isoformat())
        self.assertEqual(manifest['max_runtime_seconds'], 32400)
        self.assertEqual(manifest['shutdown_grace_minutes'], 10)
        self.assertEqual(manifest['runtime_clock_origin'], 'preparation_before_worker_launch')
        self.assertEqual(dt.datetime.fromisoformat(manifest['hard_stop_utc']), ANCHOR + dt.timedelta(hours=9))
        self.assertEqual(dt.datetime.fromisoformat(manifest['soft_stop_utc']),
                         ANCHOR + dt.timedelta(hours=9, minutes=-10))
        self.assertEqual(dt.datetime.fromisoformat(manifest['delivery_deadline_utc']), ANCHOR + dt.timedelta(hours=10))
        self.assertFalse(manifest['time_guard_changes_algorithm'])
        self.assertEqual(manifest['scenario']['credit_limit'], 30000000)
        self.assertIn('worker实际可用时间略短', manifest['time_guard_note'])

    def test_default_deadline_keeps_existing_two_hour_analysis_reserve(self):
        manifest = self.prepared_manifest()
        delivery = dt.datetime(2026, 10, 11, 20, 0, tzinfo=dt.timezone.utc)
        self.assertEqual(dt.datetime.fromisoformat(manifest['delivery_deadline_utc']), delivery)
        self.assertEqual(dt.datetime.fromisoformat(manifest['hard_stop_utc']), delivery - dt.timedelta(hours=2))
        self.assertEqual(dt.datetime.fromisoformat(manifest['soft_stop_utc']), delivery - dt.timedelta(hours=2.5))
        self.assertNotIn('max_runtime_seconds', manifest)
        self.assertNotIn('runtime_started_at_utc', manifest)

    def test_custom_shutdown_grace_is_independent_of_delivery_reserve(self):
        manifest = self.prepared_manifest(runtime_hours=2.0, grace_minutes=5.0)
        hard = dt.datetime.fromisoformat(manifest['hard_stop_utc'])
        soft = dt.datetime.fromisoformat(manifest['soft_stop_utc'])
        self.assertEqual((hard - soft).total_seconds(), 300)
        self.assertEqual((hard - ANCHOR).total_seconds(), 7200)

    def test_invalid_runtime_and_grace_are_rejected_before_creating_run(self):
        cases = ((0, 10), (-1, 10), (float('nan'), 10), (float('inf'), 10),
                 (9, -1), (9, float('nan')), (9, float('inf')), (9, 540), (9, 541))
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            for runtime, grace in cases:
                with self.subTest(runtime=runtime, grace=grace):
                    target = Path(temporary) / 'invalid'
                    with self.assertRaises(ValueError):
                        runner.prepare(SimpleNamespace(run_dir=target, runtime_hours=runtime,
                                                       shutdown_grace_minutes=grace))
                    self.assertFalse(target.exists())

    def test_runtime_cli_is_optional_with_ten_minute_default_grace(self):
        with mock.patch.object(sys, 'argv', ['runner', '--prepare', '--run-dir', str(ROOT / 'unused'),
                                            '--runtime-hours', '9']):
            args = runner.parse_args()
        self.assertEqual(args.runtime_hours, 9)
        self.assertEqual(args.shutdown_grace_minutes, 10)
        with mock.patch.object(sys, 'argv', ['runner', '--prepare', '--run-dir', str(ROOT / 'unused')]):
            self.assertIsNone(runner.parse_args().runtime_hours)

    def run_supervisor(self, seconds):
        clock = SimpleNamespace(elapsed=0.0, sleeps=[])

        def now():
            return ANCHOR + dt.timedelta(seconds=clock.elapsed)

        def sleep(duration):
            clock.sleeps.append(duration)
            clock.elapsed += duration

        child = mock.Mock(pid=99999, returncode=None)
        child.poll.side_effect = lambda: child.returncode

        def terminate():
            child.returncode = -15

        child.terminate.side_effect = terminate
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            directory = Path(temporary)
            runner.write_json(directory / 'run_manifest.json', {
                'file_prefix': 'micro', 'hard_stop_utc': (ANCHOR + dt.timedelta(seconds=seconds)).isoformat(),
            })
            args = SimpleNamespace(run_dir=directory, baseline_dir=directory / 'unused')
            with mock.patch.object(runner.subprocess, 'Popen', return_value=child), \
                    mock.patch.object(runner, 'utcnow', side_effect=now), \
                    mock.patch.object(runner.time, 'sleep', side_effect=sleep), \
                    mock.patch.object(runner, 'analyze', return_value={'status': 'completed'}) as analyze, \
                    contextlib.redirect_stdout(io.StringIO()):
                runner.supervise(args)
            analyze.assert_called_once_with(args)
            self.assertIn('analysis', runner.read_json(directory / 'run_state.json'))
        return clock, child

    def test_supervisor_sleep_stops_exactly_at_remaining_hard_budget(self):
        clock, child = self.run_supervisor(42)
        self.assertEqual(clock.sleeps, [20, 20, 2])
        self.assertEqual(clock.elapsed, 42)
        child.terminate.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=60)

    def test_expired_hard_deadline_never_waits_twenty_extra_seconds(self):
        clock, child = self.run_supervisor(-1)
        self.assertEqual(clock.sleeps, [])
        child.terminate.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
