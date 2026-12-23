"""Native diagnostic I/O and worker lifecycle; exactly one real 1-binary model.

All lifecycle optimizer callbacks are synthetic. The real probe only validates
the unchanged model helper's filename and the archived IIS bytes.
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock
import zlib

import numpy as np
import config as production_config
from scripts import run_baseline_budgeted as runner
from tests.test_budgeted_worker_long_paths import io_engine


# Standard LP-format bytes, copied as a standalone fixture from the six prior
# file-I/O probes. Tests do not depend on any historical experiment directory.
IIS_BYTES = (b'\\ Model iis_path_probe_copy\n'
             b'\\ LP format - for model browsing. Use MPS format to capture full model detail.\n'
             b'Minimize\n \nSubject To\n must_zero: x = 0\n must_one: x = 1\n'
             b'Bounds\nBinaries\n x\nEnd\n')


class IISControlTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix='iis_control_test_')
        self.addCleanup(temporary.cleanup)
        self.temp_root = Path(temporary.name)
        # The output path itself may be long and Unicode; only the native
        # Gurobi destination must be short ASCII.
        self.run_dir = self.temp_root / ('unicode_output_' + '\u8bca\u65ad' * 35) / ('r' * 160)
        runner.fs_path(self.run_dir).mkdir(parents=True)
        temporary.name = str(runner.fs_path(self.temp_root))

    def control(self):
        control = runner.setup_private_iis_control(self.run_dir)
        source = Path(control['native_physical_directory'])
        self.addCleanup(lambda: shutil.rmtree(runner.fs_path(source), ignore_errors=True))
        return control

    def put_source(self, control, value=IIS_BYTES, stage=1):
        source = Path(control['native_physical_directory']) / f'stage_{stage}_infeasible.ilp'
        runner.fs_path(source).write_bytes(value)
        return source

    def test_private_destination_ascii_short_unique_and_startup_record(self):
        first, second = self.control(), self.control()
        self.assertNotEqual(first['native_physical_directory'], second['native_physical_directory'])
        self.assertTrue(first['native_physical_directory'].isascii())
        self.assertLessEqual(first['native_max_checked_path_characters'], 200)
        saved = runner.read_json(self.run_dir / 'iis_control.json')
        self.assertEqual(saved['logical_run_directory'], str(self.run_dir))
        self.assertEqual(saved['native_physical_directory'], second['native_physical_directory'])
        self.assertEqual(saved['status'], 'ready')

    def test_startup_rejects_unicode_or_long_temp_without_activating_environment(self):
        original = os.environ.get('IIS_OUTPUT_DIR')
        for base in (str(self.temp_root / '\u4e2d\u6587'), str(self.temp_root / ('x' * 210))):
            with self.subTest(base=base), mock.patch.object(runner.tempfile, 'gettempdir', return_value=base):
                with self.assertRaisesRegex(ValueError, 'short ASCII'):
                    runner.setup_private_iis_control(self.run_dir)
            self.assertEqual(os.environ.get('IIS_OUTPUT_DIR'), original)

    def test_archive_long_unicode_crc_hash_and_native_source_retained(self):
        control = self.control()
        source = self.put_source(control)
        result = runner.archive_private_iis_control(self.run_dir, control)
        self.assertEqual(result['status'], 'archived')
        self.assertEqual(len(result['archives']), 1)
        item = result['archives'][0]
        archive = self.run_dir / item['archive_relative_file']
        self.assertTrue(source.is_file())
        self.assertEqual(runner.fs_path(archive).read_bytes(), IIS_BYTES)
        self.assertEqual(item['sha256'], hashlib.sha256(IIS_BYTES).hexdigest())
        self.assertEqual(item['crc32'], f'{zlib.crc32(IIS_BYTES):08x}')
        self.assertIn(item['sha256'], archive.name)
        self.assertGreater(len(str(archive)), 260)
        runner.archive_private_iis_control(self.run_dir, control)
        self.assertEqual(len(control['archives']), 1)

    def test_archive_changed_content_has_unique_target_without_replacing_old(self):
        control = self.control()
        source = self.put_source(control)
        runner.archive_private_iis_control(self.run_dir, control)
        first = self.run_dir / control['archives'][0]['archive_relative_file']
        runner.fs_path(source).write_bytes(IIS_BYTES + b'\\ changed fixture\n')
        runner.archive_private_iis_control(self.run_dir, control)
        self.assertEqual(len(control['archives']), 2)
        self.assertEqual(runner.fs_path(first).read_bytes(), IIS_BYTES)

    def test_existing_corrupt_archive_is_retained_and_warned_not_overwritten(self):
        control = self.control()
        source = self.put_source(control)
        archive_dir = self.run_dir / 'iis'
        runner.fs_path(archive_dir).mkdir()
        target = archive_dir / f'{source.stem}_{hashlib.sha256(IIS_BYTES).hexdigest()}.ilp'
        runner.fs_path(target).write_bytes(b'existing bytes must survive')
        with contextlib.redirect_stdout(io.StringIO()):
            runner.archive_private_iis_control(self.run_dir, control)
        self.assertEqual(control['status'], 'archived_with_warnings')
        self.assertEqual(runner.fs_path(target).read_bytes(), b'existing bytes must survive')
        self.assertEqual(source.read_bytes(), IIS_BYTES)
        self.assertEqual(control['warnings'][0]['operation'], 'archive_file')

    def run_worker(self, *, fail_lp=False, archive_failure=False, bad_startup=False,
                   no_inherited_env=False, index_failure=False, double_final_failure=False):
        events = []
        engine = io_engine(events, fail_lp=fail_lp)
        solve = engine.StageOptimizer.solve
        def synthetic_solve(optimizer):
            native = os.environ['IIS_OUTPUT_DIR']
            events.append(('iis_native_directory', native))
            Path(native, 'stage_1_infeasible.ilp').write_bytes(IIS_BYTES)
            return solve(optimizer)
        engine.StageOptimizer.solve = synthetic_solve
        data_module, demand, network = [ModuleType(name) for name in ('load_data', 'demand', 'network')]
        def synthetic_data(path):
            events.append(('data_loaded', path))
            return {'tau': np.zeros((1, 1))}
        data_module.load_data = synthetic_data
        demand.DemandModel, network.TSEN = lambda data: data, lambda tau: tau
        modules = {'adp_trainer': engine, 'config': production_config, 'load_data': data_module,
                   'demand': demand, 'network': network}
        manifest = {'soft_stop_utc': None, 'file_prefix': 'adp', 'scenario': {'credit_limit': 50_000_000},
                    'data_file': 'synthetic_no_solver'}
        stdout = io.StringIO()
        original_writer = runner.write_json
        original_copy = runner.shutil.copyfileobj
        def copy(reader, writer, length=0):
            # shutil is shared with zipfile/XLSX writers. Inject only the IIS
            # archive operation, never unrelated production result writes.
            if archive_failure and str(getattr(reader, 'name', '')).endswith('_infeasible.ilp'):
                raise OSError('injected archive copy failure')
            return original_copy(reader, writer, length)
        def write(path, payload):
            if index_failure and Path(path).name == 'iis_control.json' and payload.get('status', '').startswith('archived'):
                raise OSError('injected IIS index persistence failure')
            frame = sys._getframe(1)
            if (double_final_failure and frame.f_code.co_name == 'worker' and frame.f_locals.get('outcome') == 'error'
                    and Path(path).name == 'run_stage_records.json' and payload.get('final_selected')):
                raise OSError('injected final records failure')
            if double_final_failure and Path(path).name == 'run_state.json' and payload.get('phase') == 'finished':
                raise OSError('injected final state failure')
            return original_writer(path, payload)
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.dict(os.environ, {'IIS_OUTPUT_DIR': '\u539f\u59cb_IIS_setting'}))
            if no_inherited_env:
                os.environ.pop('IIS_OUTPUT_DIR', None)
            expected_env = os.environ.get('IIS_OUTPUT_DIR')
            stack.enter_context(mock.patch.object(runner, 'load_engine', return_value=(manifest, engine)))
            stack.enter_context(mock.patch.dict(sys.modules, modules))
            stack.enter_context(mock.patch.object(runner, 'write_json', new=write))
            if archive_failure:
                stack.enter_context(mock.patch.object(runner.shutil, 'copyfileobj', new=copy))
            if bad_startup:
                stack.enter_context(mock.patch.object(runner.tempfile, 'gettempdir', return_value=str(self.temp_root / '\u4e2d\u6587')))
            awake = stack.enter_context(mock.patch('ctypes.windll.kernel32.SetThreadExecutionState', return_value=1))
            stack.enter_context(contextlib.redirect_stdout(stdout))
            code = runner.worker(SimpleNamespace(run_dir=self.run_dir))
            self.assertEqual(os.environ.get('IIS_OUTPUT_DIR'), expected_env)
            self.assertIn(mock.call(0x80000000), awake.call_args_list)
        state = runner.read_json(self.run_dir / 'run_state.json')
        control = runner.read_json(self.run_dir / 'iis_control.json')
        if control:
            self.addCleanup(lambda: shutil.rmtree(runner.fs_path(control['native_physical_directory']), ignore_errors=True))
        return code, state, control, events, stdout.getvalue()

    def test_actual_worker_mock_lifecycle_archives_restores_environment_and_preserves_results(self):
        code, state, control, events, _ = self.run_worker()
        self.assertEqual((code, state['status'], state['solve_count']), (0, 'completed', 25))
        self.assertEqual(state['successful_train_forward_count'], 1)
        self.assertEqual(state['final_policy_selection']['selected_phase'], 'train')
        native = [event[1] for event in events if event[0] == 'iis_native_directory']
        self.assertTrue(native)
        self.assertTrue(all(value.isascii() for value in native))
        self.assertEqual(control['inherited_iis_output_dir'], '\u539f\u59cb_IIS_setting')
        self.assertEqual(control['status'], 'archived')
        self.assertEqual(control['archives'][0]['crc32'], f'{zlib.crc32(IIS_BYTES):08x}')

    def test_archive_copy_failure_does_not_change_completed_worker_or_delete_source(self):
        code, state, control, events, stdout = self.run_worker(archive_failure=True, no_inherited_env=True)
        self.assertEqual((code, state['status'], state['solve_count']), (0, 'completed', 25))
        self.assertEqual(state['iis_control']['status'], 'archived_with_warnings')
        self.assertNotIn('error', state)
        self.assertEqual(control['warnings'][0]['operation'], 'archive_file')
        self.assertEqual(Path(control['native_physical_directory'], 'stage_1_infeasible.ilp').read_bytes(), IIS_BYTES)
        self.assertIn('injected archive copy failure', stdout)

    def test_archive_warning_does_not_replace_original_lp_error_or_greedy_fallback(self):
        code, state, control, events, stdout = self.run_worker(fail_lp=True, archive_failure=True)
        self.assertEqual((code, state['status'], state['solve_count']), (1, 'error', 12))
        self.assertIn('injected LP failure', state['error'])
        self.assertNotIn('archive copy failure', state['error'])
        self.assertEqual(state['final_policy_selection']['selected_phase'], 'greedy_init')
        self.assertEqual(state['successful_train_forward_count'], 0)
        self.assertIn('injected archive copy failure', stdout)

    def test_bad_ascii_startup_fails_before_data_loading_or_any_optimizer_call(self):
        code, state, control, events, _ = self.run_worker(bad_startup=True)
        self.assertEqual((code, state['status'], state['solve_count']), (1, 'error', 0))
        self.assertEqual(events, [])
        self.assertIsNone(control)
        self.assertIn('short ASCII', state['error'])

    def test_archive_index_failure_is_only_warning_in_final_state(self):
        code, state, control, events, stdout = self.run_worker(index_failure=True)
        self.assertEqual((code, state['status']), (0, 'completed'))
        self.assertEqual(control['status'], 'ready')  # old durable index remains intact
        self.assertEqual(state['iis_control']['warnings'][0]['operation'], 'save_archive_index')
        self.assertTrue(Path(control['native_physical_directory'], 'stage_1_infeasible.ilp').is_file())
        self.assertIn('injected IIS index persistence failure', stdout)

    def test_double_terminal_failure_restores_iis_environment_and_releases_awake(self):
        code, state, control, events, stdout = self.run_worker(fail_lp=True, archive_failure=True, double_final_failure=True)
        self.assertEqual(code, 1)
        self.assertIn('injected LP failure', stdout)
        self.assertIn('injected final records failure', stdout)
        self.assertIn('injected final state failure', stdout)
        self.assertTrue(runner.fs_path(self.run_dir / 'adp_best_policy.pkl').is_file())

    def test_recover_has_no_diagnostic_setup_or_environment_change(self):
        code, _, _, _, _ = self.run_worker()
        self.assertEqual(code, 0)
        events = []
        engine = io_engine(events)
        with mock.patch.object(runner, 'load_engine', return_value=({'file_prefix': 'adp'}, engine)), \
             mock.patch.dict(sys.modules, {'adp_trainer': engine}), \
             mock.patch.object(runner, 'setup_private_iis_control', side_effect=AssertionError('recover must not setup diagnostics')), \
             mock.patch.dict(os.environ, {'IIS_OUTPUT_DIR': 'unchanged_recover'}), contextlib.redirect_stdout(io.StringIO()):
            runner.recover(SimpleNamespace(run_dir=self.run_dir, recovery_reason='offline_iis_acceptance'))
            self.assertEqual(os.environ['IIS_OUTPUT_DIR'], 'unchanged_recover')
        self.assertEqual(events, [])

    @unittest.skipUnless(os.name == 'nt', 'Real Windows native Gurobi diagnostic I/O')
    def test_one_tiny_contradictory_model_unchanged_native_helper_and_archive(self):
        import gurobipy as gp
        from model import _write_infeasible_iis
        output = os.environ.get('IIS_CONTROL_VALIDATION_DIR')
        if output:
            directory = Path(output) / 'real_tiny_probe'
            runner.fs_path(directory).mkdir(exist_ok=False)
        else:
            directory = self.run_dir
        control = runner.setup_private_iis_control(directory)
        if not output:
            self.addCleanup(lambda: shutil.rmtree(runner.fs_path(control['native_physical_directory']), ignore_errors=True))
        with mock.patch.dict(os.environ, {'IIS_OUTPUT_DIR': control['native_physical_directory']}), \
             gp.Env(empty=True) as env:
            env.setParam('OutputFlag', 0)
            env.setParam('Threads', 1)
            env.start()
            with gp.Model('iis_control_tiny', env=env) as model:
                x = model.addVar(vtype=gp.GRB.BINARY, name='x')
                model.addConstr(x == 0, name='must_zero')
                model.addConstr(x == 1, name='must_one')
                model.optimize()
                self.assertEqual(model.Status, gp.GRB.INFEASIBLE)
                model.computeIIS()
                _write_infeasible_iis(model, 1)
        runner.archive_private_iis_control(directory, control)
        self.assertEqual(control['status'], 'archived')
        self.assertEqual(len(control['archives']), 1)
        item = control['archives'][0]
        source = Path(item['native_source_file'])
        archive = directory / item['archive_relative_file']
        self.assertEqual(runner.iis_file_fingerprint(source), runner.iis_file_fingerprint(archive))
        self.assertIn(b'must_zero: x = 0', source.read_bytes())
        self.assertIn(b'must_one: x = 1', source.read_bytes())
        if output:
            runner.write_json(directory / 'tiny_model_acceptance.json', {
                'gurobi_version': list(gp.gurobi.version()), 'binary_variables': 1,
                'contradictory_constraints': 2, 'threads': 1, 'status': 'INFEASIBLE',
                'unchanged_native_model_helper': True, 'env_and_model_disposed': True,
                'native_source_retained': source.is_file(), 'archive_fingerprint_match': True,
                'native_source_file': str(source), 'archive_logical_file': str(archive),
                **runner.iis_file_fingerprint(source),
                'no_research_profit_or_financing_claim': True,
            })


if __name__ == '__main__':
    unittest.main()
