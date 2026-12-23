"""Offline matrix/freeze/reference/queue/token tests; never import a solver."""
from __future__ import annotations
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import fixed_capital_common as common
import run_adp_sensitivity_experiment as launcher


def build_fixture(root):
    """A hash-bound miniature archive; capsules/pickle are never executed."""
    project = root / 'project'
    (project / 'scripts').mkdir(parents=True)
    for name in [launcher.ANALYSIS_NAME, launcher.MONITOR_NAME]:
        (project / 'scripts' / name).write_text('# offline helper\n', encoding='utf-8')
    (project / Path(launcher.__file__).name).write_bytes(Path(launcher.__file__).read_bytes())
    baseline = root / 'wa_fixture'
    code, tools, run = baseline / 'c', baseline / 't', baseline / 'ao'
    code.mkdir(parents=True)
    tools.mkdir()
    (run / 'selected_capsules').mkdir(parents=True)
    original = launcher.ROOT
    source_names = (
        'adp_trainer.py config.py demand.py fixed_capital_common.py fixed_capital_worker.py funding.py '
        'load_data.py main.py model.py network.py profit_reporting.py run_adp_credit_scan.py '
        'run_adp_credit_scan_parallel.py run_capital_parallel_experiment.py run_fixed_capital_experiment.py '
        'run_fixed_fleet.py run_greedy_stages.py run_parallel.py run_po_parallel_experiment.py '
        'run_search_all_scenarios.py run_stage0_small_comparison.py run_wom_ablation_experiment.py '
        'search_optimal_fixed_fleet.py value_function.py').split()
    for name in source_names:
        if name in ['config.py', 'run_wom_ablation_experiment.py']:
            (code / name).write_bytes((launcher.BASELINE_BATCH / 'c' / name).read_bytes())
        else:
            (code / name).write_text('# offline immutable source\n', encoding='utf-8')
    hashes = {name: common.sha256(code / name) for name in source_names}
    (code / 'data').mkdir()
    data = code / 'data/real_data.npz'
    data.write_bytes(b'offline immutable data')
    worker = tools / 'run_baseline_budgeted.py'
    worker.write_text('# offline worker\n', encoding='utf-8')
    analyzer = tools / 'analyze_wom_ablation_experiment.py'
    analyzer.write_bytes((original / 'scripts/analyze_wom_ablation_experiment.py').read_bytes())
    cfg = launcher.captured_configuration(code, True, 30_000_000, 10.)
    finance = {'funding_timing_version': 'lease_upfront_no_interest_v1', 'loan_annual_interest_rate': 0.,
        'loan_period_interest_rate': 0., 'loan_periods_per_year': 4, 'gamma': .99, 'value_function_gamma': .99,
        'gamma_usage': 'value_function_training_only', 'principal_repayment': False, 'revolving_credit': False,
        'profit_reporting_version': 'undiscounted_stage_sum_v1'}
    scene = {'name': 'adp_wom_on', 'kind': 'adp', 'credit_limit': 30_000_000, 'p_o': 10.,
             'run_directory': str(run), **launcher.model_profile(True)}
    plan = {'batch_id': baseline.name, 'source_dir': str(code), 'source_sha256': hashes,
        'data_file': str(data), 'data_sha256': common.sha256(data), 'worker_script': str(worker),
        'runner_sha256': common.sha256(worker), 'analysis_script': str(analyzer),
        'analysis_sha256': common.sha256(analyzer), 'scenarios': [scene]}
    common.write_json(baseline / 'batch_manifest.json', plan)
    common.write_json(run / 'run_manifest.json', {**plan, 'scenario': scene, 'configuration': cfg,
        'financing': finance, **launcher.model_profile(True)})
    identity = {'batch_id': baseline.name, 'scenario': scene, 'configuration': cfg,
        'source_sha256': hashes, 'data_sha256': plan['data_sha256'], 'model_profile': launcher.model_profile(True)}
    stages = []
    for stage in range(12):
        path = run / f'selected_capsules/q{stage + 1:02d}.npz'
        path.write_bytes(b'offline capsule ' + str(stage).encode())
        stages.append({'stage': stage, 'capsule_file': f'selected_capsules/q{stage + 1:02d}.npz', 'sha256': common.sha256(path)})
    common.write_json(run / 'selected_capsules/index.json', {**launcher.model_profile(True), 'experiment_identity': identity,
        'stages': stages, 'selected_iteration': 12, 'selected_phase': 'train', 'selected_total_profit': 12.})
    common.write_json(run / 'run_stage_records.json', {'final_selected': [{'stage': i, 'objective': 1.} for i in range(12)],
        'selection': {'selected_iteration': 12}})
    for name in ['adp_policy_selection.json', 'adp_funding_summary.json']:
        common.write_json(run / name, {})
    (run / 'adp_best_policy.pkl').write_bytes(b'never unpickle offline fixture')
    common.write_json(run / 'scenario_result.json', {'status': 'completed_ADP', 'worker_returncode': 0,
        'successful_training_forwards': 13, 'has_complete_selected_policy': True, 'selected_iteration': 12,
        'actual_total_profit_yuan': 12.})
    audit = {'status': 'completed_ADP', 'manifest_sha256': common.sha256(baseline / 'batch_manifest.json'),
        'selected_phase': 'train', 'complete_train_count': 13, 'selected_iteration': 12, 'actual_total_profit_yuan': 12.,
        'source_snapshots': [{'path': str(p), 'sha256_at_read': common.sha256(p)} for p in run.rglob('*') if p.is_file()]}
    audit_path = baseline / 'monitoring' / launcher.BASELINE_AUDIT_NAME
    common.write_json(audit_path, audit)
    return project, baseline, common.sha256(baseline / 'batch_manifest.json'), common.sha256(audit_path)


class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        project, baseline, manifest_sha, audit_sha = build_fixture(self.root)
        self.baseline = baseline
        self.patches = [mock.patch.object(launcher, 'ROOT', project), mock.patch.object(launcher, 'BASELINE_BATCH', baseline),
            mock.patch.object(launcher, 'BASELINE_MANIFEST_SHA', manifest_sha), mock.patch.object(launcher, 'BASELINE_AUDIT_SHA', audit_sha)]
        for patch in self.patches:
            patch.start()
        self.batch, self.plan = launcher.prepare_batch(self.root / 'out', sys.executable)

    def tearDown(self):
        for patch in reversed(self.patches):
            patch.stop()
        self.temp.cleanup()

    def test_ten_cases_order_parameters_mode_and_same_research(self):
        plan = launcher.verify_batch(self.batch)
        self.assertEqual([s['name'] for s in plan['scenarios']], [x[0] for x in launcher.SCENARIOS])
        self.assertEqual(len(plan['scenarios']), 10)
        self.assertEqual(plan['source_sha256'], plan['baseline_reference']['source_sha256'])
        self.assertEqual(len(plan['source_sha256']), 24)
        for scene, spec in zip(plan['scenarios'], launcher.SCENARIOS):
            manifest = common.read_json(Path(scene['run_directory']) / 'run_manifest.json')
            self.assertEqual((manifest['configuration']['ADP_CREDIT_LIMIT'], manifest['configuration']['P_O']), spec[2:])
            self.assertEqual(manifest['financing']['loan_annual_interest_rate'], 0.)
            self.assertTrue(manifest['save_selected_capsules'])
            self.assertTrue(scene['wom_feedback_enabled'])
            self.assertFalse(any('seed' in key for key in manifest if key != 'cross_mode_seed_or_candidate_reuse'))
            comparison = {k: v for k, v in manifest['configuration'].items() if k not in ['ADP_CREDIT_LIMIT', 'P_O']}
            baseline = {k: v for k, v in plan['baseline_reference']['configuration'].items() if k not in ['ADP_CREDIT_LIMIT', 'P_O']}
            self.assertEqual(comparison, baseline)

    def test_reference_has_complete_hash_contract_and_no_training_reuse(self):
        reference = launcher.verify_baseline(self.plan['baseline_reference'])
        self.assertEqual(len(reference['selected_capsules_sha256']), 12)
        self.assertTrue(reference['read_only_reference'])
        self.assertFalse(reference['training_seed'])
        self.assertNotIn('capital_3000', [s['name'] for s in self.plan['scenarios']])
        self.assertEqual(self.plan['scenarios'][5]['name'], 'po_10')
        self.assertEqual(self.plan['scenarios'][5]['credit_limit'], 50_000_000)

    def test_no_preflight_or_spawn_during_prepare(self):
        with mock.patch.object(launcher._control.subprocess, 'Popen', side_effect=AssertionError('no child')):
            launcher.verify_batch(self.batch)
        self.assertFalse((self.batch / 'preflight_result.json').exists())
        self.assertTrue((self.root / 'out/adp_sensitivity_latest_batch.json').exists())
        self.assertFalse((self.root / 'out/wom_ablation_latest_batch.json').exists())

    def test_validation_only_superseded_batch_rejects_verify_and_worker(self):
        common.write_json(self.batch / 'validation_only_superseded.json', {'disposition': 'never_start'})
        with self.assertRaisesRegex(ValueError, 'Validation-only superseded'):
            launcher.verify_batch(self.batch, self.plan)
        directory = Path(self.plan['scenarios'][0]['run_directory'])
        with self.assertRaisesRegex(ValueError, 'Validation-only superseded'):
            launcher.scenario_worker(directory, launch_token='a' * 32)
        self.assertFalse((directory / 'launch_claim.json').exists())
        self.assertFalse((directory / 'worker_start_identity.json').exists())

    def test_validation_only_superseded_batch_rejects_resume_before_preflight(self):
        common.write_json(self.batch / 'validation_only_superseded.json', {'disposition': 'never_start'})
        with mock.patch.object(launcher, 'run_preflight', side_effect=AssertionError('no preflight')), \
             mock.patch.object(launcher, 'run_scenarios', side_effect=AssertionError('no training')):
            with self.assertRaisesRegex(ValueError, 'Validation-only superseded'):
                launcher.main(['--resume-batch', str(self.batch), '--output-root', str(self.root / 'out')])

    def test_no_budget_and_two_six_one_resource_contract(self):
        self.assertEqual((self.plan['max_parallel'], self.plan['threads_per_worker'], self.plan['blas_threads_per_worker']), (2, 6, 1))
        self.assertTrue(all(self.plan[k] is None for k in ['time_budget', 'soft_stop_utc', 'hard_stop_utc']))
        for key, value in [('max_parallel', 3), ('soft_stop_utc', 'tomorrow'), ('baseline_training_reuse', True)]:
            bad = copy.deepcopy(self.plan)
            bad[key] = value
            with self.assertRaises(ValueError):
                launcher.verify_batch(self.batch, bad)

    def test_mutated_new_controller_and_research_are_rejected(self):
        for filename in ['run_adp_sensitivity_experiment.py', 'demand.py']:
            path = self.batch / 'c' / filename
            old = path.read_bytes()
            path.write_bytes(old + b'\n# mutation')
            with self.assertRaisesRegex(ValueError, 'changed'):
                launcher.verify_batch(self.batch)
            path.write_bytes(old)

    def test_wrong_case_po_credit_mode_and_hidden_seed_rejected(self):
        path = self.batch / 'po_6/run_manifest.json'
        original = common.read_json(path)
        for mutate in [lambda x: x['configuration'].update(P_O=10.), lambda x: x.update(wom_feedback_enabled=False),
                       lambda x: x.update(resume_greedy_seed={'anything': 'forbidden'})]:
            item = copy.deepcopy(original)
            mutate(item)
            common.write_json(path, item)
            with self.assertRaises(ValueError):
                launcher.verify_batch(self.batch)
        common.write_json(path, original)

    def test_baseline_changed_checkpoint_index_raw_or_capsule_rejected(self):
        for name in ['adp_best_policy.pkl', 'selected_capsules/index.json', 'run_stage_records.json', 'selected_capsules/q12.npz']:
            path = self.baseline / 'ao' / name
            old = path.read_bytes()
            path.write_bytes(old + b'\n')
            with self.assertRaisesRegex(ValueError, 'Baseline'):
                launcher.verify_baseline(self.plan['baseline_reference'])
            path.write_bytes(old)

    def test_mutated_baseline_manifest_rejected(self):
        path = self.baseline / 'batch_manifest.json'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'manifest hash'):
            launcher.verify_batch(self.batch)

    def test_new_batch_repeated_preparation_preserves_history(self):
        second, _ = launcher.prepare_batch(self.root / 'out', sys.executable)
        self.assertNotEqual(second, self.batch)
        self.assertTrue((self.batch / 'batch_manifest.json').exists())

    def test_unknown_launch_intent_blocks_before_any_child(self):
        directory = Path(self.plan['scenarios'][0]['run_directory'])
        common.write_json(directory / 'launch_intent.json', {'launch_token': 'a' * 32})
        with mock.patch.object(launcher._control.subprocess, 'Popen', side_effect=AssertionError('no spawn')):
            with self.assertRaisesRegex(RuntimeError, 'unknown'):
                launcher.run_scenarios(self.batch, self.plan)

    def test_wrong_worker_path_is_rejected_before_identity(self):
        outside = self.root / 'outside'
        outside.mkdir()
        common.write_json(outside / 'run_manifest.json', common.read_json(self.batch / 'capital_500/run_manifest.json'))
        with self.assertRaisesRegex(ValueError, 'run-dir'):
            launcher.scenario_worker(outside, launch_token='a' * 32)
        self.assertFalse((outside / 'worker_start_identity.json').exists())

    def test_worker_price_environment_and_one_use_claim(self):
        scene = self.plan['scenarios'][6]
        directory = Path(scene['run_directory'])
        token = 'a' * 32
        common.write_json(directory / 'launch_intent.json', {'batch_id': self.plan['batch_id'], 'scenario': scene['name'], 'launch_token': token})
        actual = launcher._control.runpy.run_path
        callback = mock.Mock(side_effect=lambda args: self.assertEqual(os.environ['P_O'], '6.0') or 0)
        def run_path(path, *args, **kwargs):
            if Path(path).name == 'run_baseline_budgeted.py':
                return {'worker': callback}
            return actual(path, *args, **kwargs)
        with mock.patch.object(launcher._control.runpy, 'run_path', side_effect=run_path), \
             mock.patch.dict(sys.modules, {'config': SimpleNamespace(wom_model_profile=lambda: launcher.model_profile(True))}), \
             mock.patch.object(sys, 'path', list(sys.path)), mock.patch.dict(os.environ, dict(os.environ), clear=True):
            self.assertEqual(launcher.scenario_worker(directory, launch_token=token), 0)
            before = common.sha256(directory / 'worker_start_identity.json')
            with self.assertRaises(FileExistsError):
                launcher.scenario_worker(directory, launch_token=token)
            self.assertEqual(common.sha256(directory / 'worker_start_identity.json'), before)
        callback.assert_called_once()

    def test_collect_uses_scene_price_and_recovery_not_training(self):
        scene = self.plan['scenarios'][6]
        directory = Path(scene['run_directory'])
        with mock.patch.object(launcher._control, 'recover_adp') as recovery, \
             mock.patch.object(launcher._control, 'collect_adp', return_value={'status': 'failed', 'has_complete_selected_policy': False}) as collect:
            result = launcher.collect_result(directory, scene, self.plan, 1)
        recovery.assert_called_once_with(directory, scene, self.plan)
        collect.assert_called_once_with(directory, scene, self.plan, 1)
        self.assertEqual(result['p_o'], 6.)
        self.assertEqual(result['series'], 'price')

    def test_success_cannot_omit_checkpoint_or_capsule_index(self):
        scene = self.plan['scenarios'][0]
        directory = Path(scene['run_directory'])
        fake = {'status': 'completed_ADP', 'has_complete_selected_policy': True, 'selected_phase': 'train',
                'selected_iteration': 1, 'actual_total_profit_yuan': 1.}
        with mock.patch.object(launcher._control, 'recover_adp'), mock.patch.object(launcher._control, 'collect_adp', return_value=fake):
            result = launcher.collect_result(directory, scene, self.plan, 0)
        self.assertEqual(result['status'], 'export_failed')
        self.assertIn('checkpoint', result['error'])


class EnvironmentAndAdapterTests(unittest.TestCase):
    def test_each_price_propagates_and_inherited_output_is_cleared(self):
        with mock.patch.dict(os.environ, {'ADP_OUTPUT_DIR': 'old', 'IIS_OUTPUT_DIR': 'old'}):
            for name, series, credit, price in launcher.SCENARIOS:
                env = launcher.child_environment({'credit_limit': credit, 'p_o': price, 'wom_feedback_enabled': True})
                self.assertEqual(float(env['P_O']), price)
                self.assertEqual(float(env['ADP_CREDIT_LIMIT']), credit)
                self.assertEqual((env['ADP_WOM_FEEDBACK_ENABLED'], env['ADP_GUROBI_THREADS'], env['OMP_NUM_THREADS']), ('1', '6', '1'))
                self.assertFalse({'ADP_OUTPUT_DIR', 'IIS_OUTPUT_DIR'} & env.keys())

    def test_configuration_capture_restores_price_and_credit(self):
        with mock.patch.dict(os.environ, {'P_O': '99', 'ADP_CREDIT_LIMIT': '123'}):
            cfg = launcher.captured_configuration(launcher.ROOT, True, 50_000_000, 14.)
            self.assertEqual(cfg['P_O'], 14.)
            self.assertEqual((os.environ['P_O'], os.environ['ADP_CREDIT_LIMIT']), ('99', '123'))

    def test_adapter_rejects_absent_duplicate_or_changed_structure(self):
        for source in ['def x():\n return len(ordered)==3\n', 'def x():\n return len(ordered)==4 and len(ordered)==4\n',
                       'def x():\n return len(other)==4\n']:
            with self.assertRaisesRegex(ValueError, 'exactly one'):
                launcher.adapt_queue_source(source)

    def test_adapter_uses_dynamic_scene_count(self):
        namespace = {}
        tree = launcher.adapt_queue_source('def x(ordered, plan):\n return len(ordered)==4 and all(x for x in ordered)\n')
        exec(compile(tree, '<offline>', 'exec'), namespace)
        self.assertTrue(namespace['x']([True] * 10, {'scenarios': list(range(10))}))
        self.assertFalse(namespace['x']([True] * 9, {'scenarios': list(range(10))}))
        self.assertFalse(namespace['x']([False] + [True] * 9, {'scenarios': list(range(10))}))


class QueueTests(unittest.TestCase):
    def queue(self, fail=None, prelaunched=False):
        with tempfile.TemporaryDirectory() as tmp:
            batch = Path(tmp)
            scenes = [{'name': name, 'kind': 'adp', 'series': series, 'credit_limit': credit, 'p_o': price,
                       'run_directory': str(batch / name), **launcher.model_profile(True)} for name, series, credit, price in launcher.SCENARIOS]
            for scene in scenes:
                Path(scene['run_directory']).mkdir()
            if prelaunched:
                common.write_json(batch / scenes[0]['name'] / 'launch_intent.json', {'never': 'launch again'})
                common.write_json(batch / scenes[0]['name'] / 'launch_receipt.json', {'returncode': 1})
            plan = {'scenarios': scenes, 'python_executable': sys.executable, 'launcher_script': 'offline.py', 'batch_id': 'offline'}
            live, peak, spawned = [], [], []
            class Child:
                def __init__(self, scene):
                    self.scene, self.pid, self.polls = scene, 100 + len(spawned), 0
                    spawned.append(scene)
                    live.append(self)
                    peak.append(len(live))
                def poll(self):
                    self.polls += 1
                    if self.polls < 3:
                        return None
                    if self in live:
                        live.remove(self)
                    return 1 if self.scene == fail else 0
                def wait(self):
                    return self.poll()
            def popen(command, **kwargs):
                return Child(Path(command[command.index('--run-dir') + 1]).name)
            def collect(directory, scene, plan, code):
                return {'scenario': scene['name'], 'status': 'completed_ADP' if code == 0 else 'failed'}
            with mock.patch.object(launcher._control, 'assert_prior_launch_inactive'), \
                 mock.patch.object(launcher._control.subprocess, 'Popen', side_effect=popen), \
                 mock.patch.object(launcher._control, 'process_identity', return_value={}), \
                 mock.patch.object(launcher._control, 'collect_result', side_effect=collect), \
                 mock.patch.object(launcher._control.time, 'sleep'):
                code = launcher.run_scenarios(batch, plan)
            return code, common.read_json(batch / 'batch_state.json'), spawned, max(peak, default=0)

    def test_all_ten_complete_with_two_handles(self):
        code, state, spawned, peak = self.queue()
        self.assertEqual((code, state['status'], len(spawned), peak), (0, 'completed', 10, 2))
        self.assertEqual(spawned, [x[0] for x in launcher.SCENARIOS])

    def test_failed_case_does_not_stop_others(self):
        code, state, spawned, peak = self.queue(fail='capital_1000')
        self.assertEqual((code, state['status'], len(spawned), peak), (1, 'completed_with_failures', 10, 2))
        self.assertEqual(sum(r['status'] == 'completed_ADP' for r in state['results']), 9)

    def test_existing_launch_is_collected_never_restarted(self):
        code, state, spawned, peak = self.queue(prelaunched=True)
        self.assertEqual(code, 1)
        self.assertNotIn('capital_500', spawned)
        self.assertEqual(len(spawned), 9)


if __name__ == '__main__':
    unittest.main()
