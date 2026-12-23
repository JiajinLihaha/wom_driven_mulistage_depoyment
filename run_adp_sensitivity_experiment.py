"""Ten fresh no-interest WOM-ON ADP sensitivities, at most two owned children.

The completed 30m/price10 AO is a read-only capital reference, never a seed.
Research source/data/worker are copied byte-for-byte from its authenticated batch.
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import importlib.util
import inspect
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
import uuid

from fixed_capital_common import ExperimentLock, close, fs_path, read_json, sha256, verify_model_profile, write_json

ROOT = Path(__file__).resolve().parent
PROJECT_PYTHON = Path(r'C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe')
OUTPUT_ROOT = ROOT / 'ParaTestResult'
BASELINE_BATCH = OUTPUT_ROOT / 'wa261017_181948_d59d'
BASELINE_MANIFEST_SHA = '63e5323ab414b1e4f9cd4008d44f0f69249dc50226ef24a49892cff673f640ce'
BASELINE_AUDIT_NAME = 'ao_final_selected_audit_20261018_075514_797c5b.json'
BASELINE_AUDIT_SHA = '1a171e902bdc327488ada6c7dbc19ca51fdcf6632e411ae221b3dcbaf7a54954'
INHERITED_CONTROL_SHA = '5fedbac1e7666c2242bfe24cb5114c95af38fc646ea4e257d7e2644654b269cf'
ANALYSIS_NAME = 'analyze_adp_sensitivity_experiment.py'
MONITOR_NAME = 'monitor_adp_sensitivity_experiment.py'
ANALYSIS_DEPENDENCY = 'wom_analysis_reference.py'
ANALYSIS_REFERENCE_SHA = '9f9a299130cba734213bb0d1e6a87a5e1ba4d0153746265924e81b79fcac30ba'
THREADS, MAX_PARALLEL = 6, 2
QUEUE_ADAPTATION = 'only len(ordered)==4 -> len(ordered)==len(plan["scenarios"])'
SCENARIOS = tuple((f'capital_{amount}', 'capital', amount * 10000, 10.)
                  for amount in (500, 1000, 1500, 2000, 2500)) + tuple(
    (f'po_{price}', 'price', 50_000_000, float(price)) for price in (10, 6, 8, 12, 14))


def adapt_queue_source(source):
    """Only generalize the authenticated queue's unique four-result predicate."""
    tree = ast.parse(source)
    found = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Compare) and len(node.ops) == len(node.comparators) == 1
            and isinstance(node.ops[0], ast.Eq) and isinstance(node.left, ast.Call)
            and isinstance(node.left.func, ast.Name) and node.left.func.id == 'len'
            and len(node.left.args) == 1 and isinstance(node.left.args[0], ast.Name)
            and node.left.args[0].id == 'ordered' and isinstance(node.comparators[0], ast.Constant)
            and type(node.comparators[0].value) is int and node.comparators[0].value == 4):
            found.append(node)
    if len(found) != 1:
        raise ValueError('Inherited queue must have exactly one approved four-result predicate')
    found[0].comparators[0] = ast.parse('len(plan["scenarios"])', mode='eval').body
    return ast.fix_missing_locations(tree)


def load_inherited_control():
    # A frozen worker owns its own tool. The project entry reuses the archived
    # ablation controller; the live fixed-fleet search follows a newer protocol.
    name = 'run_wom_ablation_experiment.py'
    path = ROOT.parent / 't' / name if ROOT.name == 'c' else BASELINE_BATCH / 'c' / name
    if sha256(path) != INHERITED_CONTROL_SHA:
        raise ValueError('Inherited WOM control hash differs from the approved version')
    spec = importlib.util.spec_from_file_location('_adp_sensitivity_private_control', str(fs_path(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    tree = adapt_queue_source(inspect.getsource(module.run_scenarios))
    exec(compile(tree, str(path) + ':approved_queue_adaptation', 'exec'), module.__dict__)
    return module


_control = load_inherited_control()
model_profile = _control.model_profile
optional_status = _control.optional_status
copy_frozen = _control.copy_frozen
now = _control.now
process_identity = _control.process_identity
assert_prior_launch_inactive = _control.assert_prior_launch_inactive
identity_state = _control.identity_state


def child_environment(scene):
    env = _original_child_environment(scene)
    env['P_O'] = str(scene.get('p_o', 10.))
    return env


_original_child_environment = _control.child_environment


def captured_configuration(source, enabled, credit, p_o=10.):
    overrides = child_environment({'wom_feedback_enabled': enabled, 'credit_limit': credit, 'p_o': p_o})
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        values = runpy.run_path(str(fs_path(Path(source) / 'config.py')))
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    cfg = {key: value for key, value in values.items() if key.isupper()
           and isinstance(value, (str, int, float, bool, list, tuple, type(None)))}
    verify_model_profile({'wom_feedback_enabled': cfg.get('WOM_FEEDBACK_ENABLED'),
                          'model_variant': cfg.get('MODEL_VARIANT')}, model_profile(True))
    required = {'N_STAGES': 12, 'P_O': float(p_o), 'ADP_CREDIT_LIMIT': float(credit),
                'GAMMA': .99, 'LOAN_ANNUAL_INTEREST_RATE': 0., 'LOAN_PERIOD_INTEREST_RATE': 0.,
                'FUNDING_TIMING_VERSION': 'lease_upfront_no_interest_v1',
                'PROFIT_REPORTING_VERSION': 'undiscounted_stage_sum_v1', 'GUROBI_THREADS': THREADS,
                'ADP_ENABLED': True, 'N_ADP_ITER': 30}
    if enabled is not True or any(cfg.get(key) != value for key, value in required.items()):
        raise ValueError('Effective configuration differs from the approved sensitivity design')
    return json.loads(json.dumps(cfg))


def verify_baseline(reference=None, baseline_batch=None):
    """Authenticate prior final evidence without importing/unpickling research code."""
    baseline = Path(baseline_batch or (Path(reference['batch_manifest']).parent if reference else BASELINE_BATCH)).resolve()
    run = baseline / 'ao'
    manifest_path = baseline / 'batch_manifest.json'
    if sha256(manifest_path) != BASELINE_MANIFEST_SHA:
        raise ValueError('Baseline manifest hash differs from the authorized 30m reference')
    plan = read_json(manifest_path)
    if Path(plan['source_dir']).resolve() != baseline / 'c' or Path(plan['data_file']).resolve() != baseline / 'c/data/real_data.npz':
        raise ValueError('Baseline source/data escaped the baseline batch')
    for name, wanted in plan['source_sha256'].items():
        if Path(name).name != name or sha256(baseline / 'c' / name) != wanted:
            raise ValueError('Baseline frozen source changed: ' + name)
    if len(plan['source_sha256']) != 24 or sha256(plan['data_file']) != plan['data_sha256']:
        raise ValueError('Baseline research/data fingerprint contract changed')
    if sha256(plan['worker_script']) != plan['runner_sha256']:
        raise ValueError('Baseline worker changed')
    audit_path = baseline / 'monitoring' / BASELINE_AUDIT_NAME
    if sha256(audit_path) != BASELINE_AUDIT_SHA:
        raise ValueError('Baseline final independent certificate changed')
    audit = read_json(audit_path)
    if (audit.get('status') != 'completed_ADP' or audit.get('manifest_sha256') != BASELINE_MANIFEST_SHA
        or audit.get('selected_phase') != 'train' or audit.get('complete_train_count', 0) < 1):
        raise ValueError('Baseline is not a normally completed trained ADP reference')
    anchors = {str(Path(item['path']).resolve()): item['sha256_at_read'] for item in audit['source_snapshots']}
    files = {'run_manifest': 'run_manifest.json', 'stage_records': 'run_stage_records.json',
             'selected_checkpoint': 'adp_best_policy.pkl', 'selected_capsule_index': 'selected_capsules/index.json',
             'policy_selection': 'adp_policy_selection.json', 'funding_summary': 'adp_funding_summary.json'}
    hashes = {}
    for field, name in files.items():
        path = run / name
        if anchors.get(str(path.resolve())) != sha256(path):
            raise ValueError('Baseline final artifact differs from its certificate: ' + name)
        hashes[field + '_sha256'] = sha256(path)
    case = read_json(run / 'run_manifest.json')
    scene = case['scenario']
    verify_model_profile(case, model_profile(True))
    if (scene not in plan['scenarios'] or Path(scene['run_directory']).resolve() != run
        or scene['credit_limit'] != 30_000_000 or scene['p_o'] != 10.
        or case['source_sha256'] != plan['source_sha256'] or case['data_sha256'] != plan['data_sha256']):
        raise ValueError('Baseline scene/source/credit/price identity differs')
    cfg = captured_configuration(baseline / 'c', True, 30_000_000, 10.)
    if case['configuration'] != cfg:
        raise ValueError('Baseline configuration differs from its authenticated code')
    payload = read_json(run / files['stage_records'])
    selected = payload.get('final_selected') or []
    selection = payload.get('selection') or {}
    index = read_json(run / files['selected_capsule_index'])
    identity = {'batch_id': plan['batch_id'], 'scenario': scene, 'configuration': cfg,
                'source_sha256': plan['source_sha256'], 'data_sha256': plan['data_sha256'],
                'model_profile': model_profile(True)}
    verify_model_profile(index, model_profile(True))
    if (len(selected) != 12 or [row['stage'] for row in selected] != list(range(12))
        or index.get('experiment_identity') != identity or len(index.get('stages', [])) != 12
        or index['selected_iteration'] != audit['selected_iteration'] or index['selected_phase'] != 'train'
        or selection.get('selected_iteration') != audit['selected_iteration']):
        raise ValueError('Baseline complete policy/index/source identity differs')
    total = sum(row['objective'] for row in selected)
    close(total, audit['actual_total_profit_yuan'], 'baseline actual stage sum')
    close(total, index['selected_total_profit'], 'baseline capsule selection total')
    capsules = {}
    for stage, item in enumerate(index['stages']):
        name = f'selected_capsules/q{stage + 1:02d}.npz'
        path = run / name
        if (item.get('stage') != stage or item.get('capsule_file') != name
            or item.get('sha256') != sha256(path) or anchors.get(str(path.resolve())) != sha256(path)):
            raise ValueError('Baseline selected capsule differs: ' + name)
        capsules[name] = item['sha256']
    result_path = run / 'scenario_result.json'
    result = read_json(result_path)
    if (result.get('status') != 'completed_ADP' or result.get('worker_returncode') != 0
        or result.get('successful_training_forwards', 0) < 1 or not result.get('has_complete_selected_policy')
        or result.get('selected_iteration') != audit['selected_iteration']):
        raise ValueError('Baseline final collection is incomplete')
    close(result['actual_total_profit_yuan'], total, 'baseline collected total')
    current = {'run_directory': str(run), 'batch_manifest': str(manifest_path),
        'batch_manifest_sha256': BASELINE_MANIFEST_SHA, 'run_manifest_sha256': hashes['run_manifest_sha256'],
        'scenario_result_sha256': sha256(result_path), 'selected_checkpoint': files['selected_checkpoint'],
        'selected_checkpoint_sha256': hashes['selected_checkpoint_sha256'],
        'stage_records_sha256': hashes['stage_records_sha256'], 'selected_capsule_index': files['selected_capsule_index'],
        'selected_capsule_index_sha256': hashes['selected_capsule_index_sha256'],
        'policy_selection_sha256': hashes['policy_selection_sha256'], 'funding_summary_sha256': hashes['funding_summary_sha256'],
        'selected_capsules_sha256': capsules, 'source_sha256': plan['source_sha256'], 'data_sha256': plan['data_sha256'],
        'runner_sha256': plan['runner_sha256'], 'configuration': cfg, 'financing': case['financing'],
        'selected_phase': 'train', 'selected_iteration': audit['selected_iteration'], 'actual_total_profit_yuan': total,
        'series': 'capital', 'reference_name': 'capital_3000', 'credit_limit': 30_000_000, 'p_o': 10.,
        'final_audit': str(audit_path), 'final_audit_sha256': BASELINE_AUDIT_SHA,
        'read_only_reference': True, 'training_seed': False}
    if reference is not None and reference != current:
        raise ValueError('Read-only baseline reference changed')
    return current


def prepare_batch(output_root=OUTPUT_ROOT, python=None):
    python = Path(python or PROJECT_PYTHON).resolve()
    if not fs_path(python).is_file():
        raise FileNotFoundError(python)
    reference = verify_baseline()
    baseline = Path(reference['batch_manifest']).parent
    old_plan = read_json(reference['batch_manifest'])
    # Dependencies must exist before allocating a batch or latest pointer.
    for name in [ANALYSIS_NAME, MONITOR_NAME]:
        if not fs_path(ROOT / 'scripts' / name).is_file():
            raise FileNotFoundError(ROOT / 'scripts' / name)
    identifier = 'as' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:4]
    batch = Path(output_root).resolve() / identifier
    code, tools = batch / 'c', batch / 't'
    fs_path(code).mkdir(parents=True, exist_ok=False)
    fs_path(tools).mkdir()
    hashes = {name: copy_frozen(baseline / 'c' / name, code / name) for name in old_plan['source_sha256']}
    control_hash = copy_frozen(ROOT / Path(__file__).name, code / Path(__file__).name)
    inherited_hash = copy_frozen(baseline / 'c/run_wom_ablation_experiment.py', tools / 'run_wom_ablation_experiment.py')
    data_file = code / 'data/real_data.npz'
    data_hash = copy_frozen(Path(old_plan['data_file']), data_file)
    worker = tools / 'run_baseline_budgeted.py'
    worker_hash = copy_frozen(Path(old_plan['worker_script']), worker)
    analyzer, monitor = tools / ANALYSIS_NAME, tools / MONITOR_NAME
    analyzer_hash = copy_frozen(ROOT / 'scripts' / ANALYSIS_NAME, analyzer)
    monitor_hash = copy_frozen(ROOT / 'scripts' / MONITOR_NAME, monitor)
    if (old_plan['analysis_sha256'] != ANALYSIS_REFERENCE_SHA
        or sha256(old_plan['analysis_script']) != ANALYSIS_REFERENCE_SHA):
        raise ValueError('Authenticated baseline analysis dependency changed')
    dep_hash = copy_frozen(Path(old_plan['analysis_script']), tools / ANALYSIS_DEPENDENCY)
    configuration = captured_configuration(code, True, 30_000_000, 10.)
    finance = reference['financing']
    scenes = [{'name': name, 'kind': 'adp', 'series': series, 'credit_limit': credit, 'p_o': price,
               'run_directory': str(batch / name), **model_profile(True)} for name, series, credit, price in SCENARIOS]
    plan = {'schema_version': 1, 'experiment_type': 'adp_sensitivity', 'batch_id': identifier,
        'batch_directory': str(batch), 'status': 'prepared', 'prepared_at_utc': now(),
        'python_executable': str(python), 'source_dir': str(code), 'code_directory': str(code),
        'source_sha256': hashes, 'control_source_sha256': {Path(__file__).name: control_hash},
        'control_dependencies_sha256': {'run_wom_ablation_experiment.py': inherited_hash},
        'inherited_control': {'source_sha256': inherited_hash, 'queue_adaptation': QUEUE_ADAPTATION, 'adapted_node_count': 1},
        'data_file': str(data_file), 'data_sha256': data_hash, 'worker_script': str(worker), 'runner_sha256': worker_hash,
        'analysis_script': str(analyzer), 'analysis_sha256': analyzer_hash,
        'analysis_dependencies_sha256': {ANALYSIS_DEPENDENCY: dep_hash},
        'monitor_script': str(monitor), 'monitor_sha256': monitor_hash,
        'launcher_script': str(code / Path(__file__).name), 'configuration': configuration,
        'financing': finance, 'financing_profile': finance, 'scenarios': scenes,
        'baseline_reference': reference, 'max_parallel': 2, 'threads_per_worker': 6, 'blas_threads_per_worker': 1,
        'time_budget': None, 'soft_stop_utc': None, 'hard_stop_utc': None,
        'profit_reporting_version': 'undiscounted_stage_sum_v1', 'selection_metric': 'stage_profit_sum',
        'interpretation': 'Separate one-factor capital (price10) and rival-price (credit50m) series; capital30m reference is reused read-only, price10 at50m is a fresh run.',
        'baseline_training_reuse': False, 'cross_mode_seed_or_candidate_reuse': False}
    write_json(batch / 'batch_manifest.json', plan)
    for scene in scenes:
        directory = Path(scene['run_directory'])
        fs_path(directory).mkdir()
        cfg = captured_configuration(code, True, scene['credit_limit'], scene['p_o'])
        manifest = {**plan, 'scenario': scene, **model_profile(True), 'model_profile': model_profile(True),
            'configuration': cfg, 'file_prefix': 'adp', 'save_selected_capsules': True,
            'delivery_deadline_utc': None}
        write_json(directory / 'run_manifest.json', manifest)
        write_json(directory / 'run_state.json', {'status': 'prepared', 'phase': 'not_started', **model_profile(True)})
    write_json(batch / 'batch_state.json', {'status': 'prepared', 'ADP_training_started': False})
    verify_batch(batch, plan)
    write_json(Path(output_root) / 'adp_sensitivity_latest_batch.json',
               {'batch_id': identifier, 'batch_directory': str(batch), 'status': 'prepared'})
    return batch, plan


def verify_batch(batch, plan=None):
    batch = Path(batch).resolve()
    if fs_path(batch / 'validation_only_superseded.json').exists():
        raise ValueError('Validation-only superseded batch is retired; never start, resume, or recover it')
    plan = plan or read_json(batch / 'batch_manifest.json')
    if not plan or plan.get('batch_id') != batch.name or plan.get('batch_directory') != str(batch) or plan.get('experiment_type') != 'adp_sensitivity':
        raise ValueError('Sensitivity batch identity/path mismatch')
    if (plan.get('max_parallel') != 2 or plan.get('threads_per_worker') != 6 or plan.get('blas_threads_per_worker') != 1
        or any(plan.get(key) is not None for key in ['time_budget', 'soft_stop_utc', 'hard_stop_utc'])
        or plan.get('baseline_training_reuse') is not False or plan.get('cross_mode_seed_or_candidate_reuse') is not False):
        raise ValueError('Sensitivity resource/deadline/reference-only contract changed')
    reference = verify_baseline(plan['baseline_reference'])
    code, tools = batch / 'c', batch / 't'
    if Path(plan['source_dir']).resolve() != code or Path(plan['code_directory']).resolve() != code:
        raise ValueError('Frozen source escaped its batch')
    if plan['source_sha256'] != reference['source_sha256'] or plan['data_sha256'] != reference['data_sha256'] or plan['runner_sha256'] != reference['runner_sha256']:
        raise ValueError('Research source/data/worker differs from baseline')
    for mapping, directory in [('source_sha256', code), ('control_source_sha256', code),
                               ('control_dependencies_sha256', tools), ('analysis_dependencies_sha256', tools)]:
        for name, wanted in plan[mapping].items():
            if Path(name).name != name or sha256(directory / name) != wanted:
                raise ValueError('Frozen source/control/dependency changed: ' + name)
    if (set(plan['control_source_sha256']) != {Path(__file__).name}
        or plan['control_dependencies_sha256'] != {'run_wom_ablation_experiment.py': INHERITED_CONTROL_SHA}
        or plan['analysis_dependencies_sha256'] != {ANALYSIS_DEPENDENCY: ANALYSIS_REFERENCE_SHA}
        or plan['inherited_control'] != {'source_sha256': INHERITED_CONTROL_SHA, 'queue_adaptation': QUEUE_ADAPTATION, 'adapted_node_count': 1}):
        raise ValueError('Inherited control/AST adaptation identity differs')
    for pathkey, hashkey, target in [('data_file', 'data_sha256', code / 'data/real_data.npz'),
        ('worker_script', 'runner_sha256', tools / 'run_baseline_budgeted.py'),
        ('analysis_script', 'analysis_sha256', tools / ANALYSIS_NAME), ('monitor_script', 'monitor_sha256', tools / MONITOR_NAME)]:
        if Path(plan[pathkey]).resolve() != target or sha256(target) != plan[hashkey]:
            raise ValueError('Frozen ' + pathkey + ' changed or escaped')
    if Path(plan['launcher_script']).resolve() != code / Path(__file__).name:
        raise ValueError('Launcher escaped its batch')
    if (plan['configuration'] != captured_configuration(code, True, 30_000_000, 10.)
        or plan['configuration'] != reference['configuration'] or plan['financing'] != reference['financing']
        or plan['financing_profile'] != plan['financing']):
        raise ValueError('Reference configuration/financing differs')
    if len(plan['scenarios']) != len(SCENARIOS):
        raise ValueError('Exactly ten approved new ADP cases are required')
    for scene, (name, series, credit, price) in zip(plan['scenarios'], SCENARIOS):
        wanted = {'name': name, 'kind': 'adp', 'series': series, 'credit_limit': credit, 'p_o': price,
                  'run_directory': str(batch / name), **model_profile(True)}
        if scene != wanted:
            raise ValueError('Scenario differs from the approved matrix/order/path')
        item = read_json(batch / name / 'run_manifest.json')
        cfg = captured_configuration(code, True, credit, price)
        expected_manifest = {**plan, 'scenario': scene, **model_profile(True), 'model_profile': model_profile(True),
            'configuration': cfg, 'file_prefix': 'adp', 'save_selected_capsules': True, 'delivery_deadline_utc': None}
        if item != expected_manifest or any('seed' in key.lower() for key in item if key != 'cross_mode_seed_or_candidate_reuse'):
            raise ValueError('Scene manifest/configuration/source or seed contract differs')
    return plan


def verify_selected_artifacts(directory, scene, plan, result):
    """A complete export must retain its same-case checkpoint and 12 capsules."""
    if not result.get('has_complete_selected_policy'):
        return
    manifest = read_json(directory / 'run_manifest.json')
    if not fs_path(directory / 'adp_best_policy.pkl').is_file():
        raise ValueError('Complete ADP selection is missing its strict checkpoint')
    selected_dir = Path(result.get('selected_results_dir', directory)).resolve()
    if not selected_dir.is_relative_to(directory.resolve()):
        raise ValueError('Selected export escaped the case')
    index = read_json(selected_dir / 'selected_capsules/index.json')
    verify_model_profile(index, model_profile(True))
    identity = {'batch_id': plan['batch_id'], 'scenario': scene, 'configuration': manifest['configuration'],
                'source_sha256': plan['source_sha256'], 'data_sha256': plan['data_sha256'], 'model_profile': model_profile(True)}
    if (index.get('experiment_identity') != identity or index.get('selected_phase') != result['selected_phase']
        or index.get('selected_iteration') != result['selected_iteration'] or len(index.get('stages', [])) != 12):
        raise ValueError('Selected capsule index identity/selection differs')
    close(index['selected_total_profit'], result['actual_total_profit_yuan'], 'selected index actual sum')
    for stage, item in enumerate(index['stages']):
        name = f'selected_capsules/q{stage + 1:02d}.npz'
        path = selected_dir / name
        if item.get('stage') != stage or item.get('capsule_file') != name or sha256(path) != item.get('sha256'):
            raise ValueError('Selected full capsule missing/changed: ' + name)


def collect_result(directory, scene, plan, returncode):
    directory = Path(directory)
    try:
        _control.recover_adp(directory, scene, plan)
        result = _control.collect_adp(directory, scene, plan, returncode)
        verify_selected_artifacts(directory, scene, plan, result)
    except Exception:
        result = {'status': 'export_failed', 'error': traceback.format_exc(),
                  'worker_returncode': returncode, 'has_complete_selected_policy': False}
    result.update(scenario=scene['name'], kind='adp', series=scene['series'], credit_limit=scene['credit_limit'],
        credit_limit_yuan=scene['credit_limit'], p_o=scene['p_o'], run_directory=str(directory),
        **model_profile(True), financing=plan['financing'], profit_reporting_version='undiscounted_stage_sum_v1',
        profit_metric='stage_profit_sum', global_optimum_claimed=False)
    result['artifacts'] = [path.name for path in fs_path(directory).glob('*.csv')]
    selected_dir = Path(result.get('selected_results_dir', directory))
    if fs_path(selected_dir / 'selected_capsules/index.json').is_file():
        result['artifacts'].append(str((selected_dir / 'selected_capsules/index.json').relative_to(directory)))
    result['completion_status'] = result['status']
    write_json(directory / 'scenario_result.json', result)
    return result


def ensure_no_active_workers(output_root):
    # The approved total of two also excludes an orphaned original WOM worker.
    _control.ensure_no_active_workers(output_root)
    for batch in fs_path(output_root).glob('as*'):
        if not batch.is_dir():
            continue
        plan = read_json(batch / 'batch_manifest.json')
        if not plan or plan.get('experiment_type') != 'adp_sensitivity':
            continue
        for scene in plan.get('scenarios', []):
            directory = Path(scene['run_directory']).resolve()
            if not directory.is_relative_to(Path(plan['batch_directory']).resolve()):
                raise ValueError('Prior sensitivity scene escaped its batch')
            assert_prior_launch_inactive(directory)


# Private globals keep reuse isolated from the old public launchers and tests.
_control.child_environment = child_environment
_control.captured_configuration = lambda source, enabled, credit: captured_configuration(
    source, enabled, credit, float(os.environ.get('P_O', '10')))
_control.verify_batch = verify_batch
_control.collect_result = collect_result
run_scenarios = _control.run_scenarios
scenario_worker = _control.scenario_worker
run_analysis = _control.run_analysis
run_preflight = _control.run_preflight


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--preflight-only', action='store_true')
    parser.add_argument('--resume-batch', type=Path)
    parser.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    parser.add_argument('--python', type=Path, default=PROJECT_PYTHON)
    for flag in ['scenario-worker', 'scenario-recover', 'license-probe']:
        parser.add_argument('--' + flag, action='store_true', help=argparse.SUPPRESS)
    for flag in ['run-dir', 'probe-dir', 'data-file']:
        parser.add_argument('--' + flag, type=Path, help=argparse.SUPPRESS)
    for flag in ['launch-token', 'probe-slot']:
        parser.add_argument('--' + flag, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if args.license_probe:
        return _control.license_probe(args)
    if args.scenario_worker or args.scenario_recover:
        return scenario_worker(args.run_dir, args.scenario_recover, args.launch_token)
    fs_path(args.output_root).mkdir(parents=True, exist_ok=True)
    with ExperimentLock(args.output_root / 'adp_sensitivity_experiment.lock'), \
         ExperimentLock(args.output_root / 'wom_ablation_experiment.lock'):
        ensure_no_active_workers(args.output_root)
        batch, plan = ((args.resume_batch.resolve(), verify_batch(args.resume_batch)) if args.resume_batch
                       else prepare_batch(args.output_root, args.python))
        print(f'Batch: {batch}', flush=True)
        if args.prepare_only:
            return 0
        with ExperimentLock(batch / 'batch.lock'):
            optional_status(batch / 'parent_identity.json', process_identity())
            verify_batch(batch, plan)
            run_preflight(batch, plan)
            if args.preflight_only:
                return 0
            code = run_scenarios(batch, plan)
            analysis_code = run_analysis(batch, plan, partial=code != 0)
            return code if code else (1 if analysis_code else 0)


if __name__ == '__main__':
    raise SystemExit(main())
