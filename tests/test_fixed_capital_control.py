"""Offline process lifecycle checks: health is independent of progress writes."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import run_fixed_capital_experiment as runner
from fixed_capital_common import fs_path, read_json


class ControlTests(unittest.TestCase):
    def test_progress_io_failure_is_nonfatal(self):
        with mock.patch.object(runner, 'write_json', side_effect=PermissionError('locked')):
            self.assertFalse(runner.publish_progress('unused', {'status': 'running'}))

    def lifecycle(self, failing_child=False, analysis_error=False, probe_error=False):
        temporary = tempfile.TemporaryDirectory(dir=runner.ROOT)
        self.addCleanup(temporary.cleanup)
        batch = Path(temporary.name) / 'run_offline'
        fs_path(batch).mkdir()
        cases = []
        for i in range(5):
            directory = batch / f'capital_{i}'
            fs_path(directory).mkdir()
            cases.append({'name': directory.name, 'run_directory': str(directory)})
        plan = {'batch_id': batch.name, 'scenarios': cases, 'code_directory': str(batch / 'code'), 'output_root': str(batch.parent)}
        jobs = []
        def spawn(command, **kwargs):
            probe = '--license-probe' in command
            scenario_index = len([job for job in jobs if not job.probe])
            job = SimpleNamespace(pid=10000 + len(jobs), probe=probe, command=command)
            job.wait = mock.Mock(return_value=1 if probe and probe_error and not jobs else 0)
            job.poll = mock.Mock(return_value=2 if not probe and failing_child and scenario_index == 0 else 0)
            jobs.append(job)
            return job
        identity = SimpleNamespace(pid=9999, create_time=lambda: 123., cmdline=lambda: ['offline-control'])
        with mock.patch.object(runner, 'verify_frozen_batch'), \
             mock.patch('psutil.Process', return_value=identity), \
             mock.patch.object(runner.subprocess, 'Popen', side_effect=spawn), \
             mock.patch.object(runner.subprocess, 'run', return_value=SimpleNamespace(returncode=1 if analysis_error else 0)), \
             mock.patch.object(runner, 'publish_progress', return_value=False), \
             mock.patch.object(runner.time, 'sleep'):
            if probe_error:
                with self.assertRaisesRegex(RuntimeError, 'preflight failed'):
                    runner.supervise(batch, plan)
                value = None
            else:
                value = runner.supervise(batch, plan)
        return value, read_json(batch / 'batch_state.json'), jobs

    def test_all_five_cases_finish_even_when_progress_publication_fails(self):
        value, state, jobs = self.lifecycle()
        self.assertEqual(value, 0)
        self.assertEqual(state['status'], 'completed')
        self.assertEqual(len([j for j in jobs if not j.probe]), 5)
        self.assertEqual(len(state['finished']), 5)

    def test_one_failed_scenario_does_not_cancel_or_repeat_the_other_four(self):
        value, state, jobs = self.lifecycle(failing_child=True)
        self.assertEqual(value, 2)
        self.assertEqual(state['status'], 'attention_required')
        self.assertEqual([r['returncode'] for r in state['finished']], [2, 0, 0, 0, 0])
        self.assertEqual(len([j for j in jobs if not j.probe]), 5)

    def test_analysis_failure_cannot_be_called_completed(self):
        value, state, _ = self.lifecycle(analysis_error=True)
        self.assertEqual(value, 2)
        self.assertEqual(state['status'], 'attention_required')
        self.assertEqual(state['analysis_returncode'], 1)

    def test_failed_license_probe_waits_for_all_probes_without_search(self):
        _, state, jobs = self.lifecycle(probe_error=True)
        self.assertEqual(state['status'], 'preflight_failed')
        self.assertEqual(len(jobs), 3)
        self.assertTrue(all(job.wait.call_count == 1 for job in jobs))


if __name__ == '__main__':
    unittest.main()
