"""Four fresh WOM-threshold ADP runs; threshold75 is an authenticated reference.

Research changes are confined to two environment-backed configuration values.
The queue, worker, training algorithm, precision and financing are inherited.
"""
from __future__ import annotations

import argparse
import ast
import copy
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import runpy
import sys
import traceback
import uuid

from fixed_capital_common import ExperimentLock, fs_path, read_json, sha256, write_json

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[2] if ROOT.name == 'c' and ROOT.parent.parent.name == 'ParaTestResult' else ROOT
OUTPUT_ROOT = PROJECT / 'ParaTestResult'
PROJECT_PYTHON = Path(r'C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe')
BASE_NAME = 'run_adp_sensitivity_experiment.py'
BASE_SHA = 'd34d7aa3d3c3368ef1c9d0faa9e663ba471eb2e7d06f467b062b4d03f381fcbd'
ANALYSIS_NAME = 'analyze_wom_threshold_experiment.py'
MONITOR_NAME = 'monitor_wom_threshold_experiment.py'
SCENARIOS = (80, 85, 90, 95)
THREADS, MAX_PARALLEL = 6, 2


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, str(fs_path(path)))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


VERIFIER_SOURCE = (ROOT / BASE_NAME if ROOT.name == 'c' else
                   PROJECT / 'ParaTestResult/wt261101_172718_940e/c' / BASE_NAME)
if sha256(VERIFIER_SOURCE) != BASE_SHA:
    raise ValueError('Authenticated baseline verifier dependency changed')
_base = load_file(VERIFIER_SOURCE, '_threshold_baseline_verifier')
_control = _base.load_inherited_control()
_base.ROOT = PROJECT
_base.BASELINE_BATCH = PROJECT / 'ParaTestResult/wa261017_181948_d59d'
# Keep this verifier independent from the new worker environment hooks.
model_profile = _base.model_profile
now = _base.now
process_identity = _base.process_identity
_original_environment = _control.child_environment


def coefficients(percent):
    if type(percent) is not int or percent not in (75,) + SCENARIOS:
        raise ValueError('Only the five authorized integer thresholds are permitted')
    return (100 - percent) // 5, percent // 5


def adapted_config(source):
    """Preserve all bytes except the two approved assignment expressions."""
    text = source.decode('utf-8-sig')
    original = ast.parse(text)
    tree = copy.deepcopy(original)
    edits = []
    lines = text.splitlines(keepends=True)
    for key, default in [('LAMBDA_1', 5), ('LAMBDA_2', 15)]:
        nodes = [n for n in tree.body if isinstance(n, ast.Assign)
                 and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id == key]
        if len(nodes) != 1 or ast.literal_eval(nodes[0].value) != default:
            raise ValueError('Original coefficient assignment differs: ' + key)
        value = nodes[0].value
        if value.lineno != value.end_lineno:
            raise ValueError('Coefficient assignment must occupy one line')
        replacement = f'int(os.environ.get("ADP_WOM_{key}", "{default}"))'
        edits.append((value.lineno - 1, value.col_offset, value.end_col_offset, replacement))
        nodes[0].value = ast.parse(replacement, mode='eval').body
    for line, start, end, replacement in sorted(edits, reverse=True):
        raw = lines[line].encode('utf-8')
        lines[line] = (raw[:start] + replacement.encode() + raw[end:]).decode('utf-8')
    result = ''.join(lines).encode('utf-8')
    if ast.dump(ast.parse(result), include_attributes=False) != ast.dump(tree, include_attributes=False):
        raise ValueError('Unexpected source change beyond the two coefficient expressions')
    return result


def child_environment(scene):
    env = _original_environment(scene)
    percent = scene['threshold_percent']
    a, b = coefficients(percent)
    env.update(ADP_WOM_THRESHOLD_PERCENT=str(percent), ADP_WOM_LAMBDA_1=str(a),
               ADP_WOM_LAMBDA_2=str(b), P_O='10.0')
    return env


def captured_configuration(source, percent=75):
    scene = {'wom_feedback_enabled': True, 'credit_limit': 30_000_000, 'threshold_percent': percent}
    overrides = child_environment(scene)
    previous = dict(os.environ)
    try:
        os.environ.clear()
        os.environ.update(overrides)
        values = runpy.run_path(str(fs_path(Path(source) / 'config.py')))
    finally:
        os.environ.clear()
        os.environ.update(previous)
    cfg = {k: v for k, v in values.items() if k.isupper()
           and isinstance(v, (str, int, float, bool, list, tuple, type(None)))}
    a, b = coefficients(percent)
    if cfg.get('LAMBDA_1') != a or cfg.get('LAMBDA_2') != b:
        raise ValueError('Effective WOM coefficients differ from the scene')
    return json.loads(json.dumps(cfg))


def expected_scene(batch, percent):
    a, b = coefficients(percent)
    return {'name': f'threshold_{percent}', 'kind': 'adp', 'series': 'wom_threshold',
            'threshold_percent': percent, 'lambda_1': a, 'lambda_2': b,
            'credit_limit': 30_000_000, 'p_o': 10.,
            'run_directory': str(Path(batch) / f'threshold_{percent}'), **model_profile(True)}


def scene_manifest(plan, scene):
    return {**plan, 'scenario': scene, **model_profile(True), 'model_profile': model_profile(True),
            'configuration': captured_configuration(plan['source_dir'], scene['threshold_percent']),
            'file_prefix': 'adp', 'save_selected_capsules': True, 'delivery_deadline_utc': None}


def prepare_batch(output_root=OUTPUT_ROOT, python=PROJECT_PYTHON):
    reference = _base.verify_baseline()
    baseline = Path(reference['batch_manifest']).parent
    old = read_json(reference['batch_manifest'])
    python = Path(python).resolve()
    if not fs_path(python).is_file():
        raise FileNotFoundError(python)
    batch = Path(output_root).resolve() / ('wt' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:4])
    code, tools = batch / 'c', batch / 't'
    fs_path(code).mkdir(parents=True, exist_ok=False)
    fs_path(tools).mkdir()
    hashes = {}
    for name in old['source_sha256']:
        if name == 'config.py':
            fs_path(code / name).write_bytes(adapted_config(fs_path(baseline / 'c' / name).read_bytes()))
            hashes[name] = sha256(code / name)
        else:
            hashes[name] = _base.copy_frozen(baseline / 'c' / name, code / name)
    controls = {path.name: _base.copy_frozen(path, code / path.name)
                for path in (Path(__file__).resolve(), VERIFIER_SOURCE)}
    inherited = _base.copy_frozen(baseline / 'c/run_wom_ablation_experiment.py', tools / 'run_wom_ablation_experiment.py')
    worker = tools / 'run_baseline_budgeted.py'
    worker_hash = _base.copy_frozen(Path(old['worker_script']), worker)
    data = code / 'data/real_data.npz'
    data_hash = _base.copy_frozen(Path(old['data_file']), data)
    helper_hashes = {}
    for name in (ANALYSIS_NAME, MONITOR_NAME):
        helper_hashes[name] = _base.copy_frozen(PROJECT / 'scripts' / name, tools / name)
    for source, target in [('scripts/analyze_adp_sensitivity_experiment.py', 'sensitivity_analysis_core.py'),
                           ('scripts/monitor_adp_sensitivity_experiment.py', 'sensitivity_monitor_core.py')]:
        helper_hashes[target] = _base.copy_frozen(PROJECT / source, tools / target)
    helper_hashes['wom_analysis_reference.py'] = _base.copy_frozen(Path(old['analysis_script']), tools / 'wom_analysis_reference.py')
    tables = {}
    for name in ('01_scenario_totals.csv', '02_quarterly_metrics.csv', '05_adp_training_iterations.csv'):
        path = PROJECT / 'New_Result/experiment_2/tables' / name
        tables[name] = {'path': str(path), 'sha256': sha256(path)}
    plan = {'schema_version': 1, 'experiment_type': 'wom_threshold_sensitivity', 'batch_id': batch.name,
            'batch_directory': str(batch), 'prepared_at_utc': now(), 'python_executable': str(python),
            'source_dir': str(code), 'code_directory': str(code), 'source_sha256': hashes,
            'control_source_sha256': controls, 'control_dependencies_sha256': {'run_wom_ablation_experiment.py': inherited},
            'helper_sha256': helper_hashes, 'worker_script': str(worker), 'runner_sha256': worker_hash,
            'data_file': str(data), 'data_sha256': data_hash, 'launcher_script': str(code / Path(__file__).name),
            'analysis_script': str(tools / ANALYSIS_NAME), 'monitor_script': str(tools / MONITOR_NAME),
            'analysis_dependencies_sha256': {'wom_analysis_reference.py': helper_hashes['wom_analysis_reference.py']},
            'baseline_reference': reference, 'reference_tables': tables,
            'configuration': captured_configuration(code, 75), 'financing': reference['financing'],
            'financing_profile': reference['financing'], 'scenarios': [expected_scene(batch, p) for p in SCENARIOS],
            'max_parallel': 2, 'threads_per_worker': 6, 'blas_threads_per_worker': 1,
            'time_budget': None, 'soft_stop_utc': None, 'hard_stop_utc': None,
            'baseline_training_reuse': False, 'cross_mode_seed_or_candidate_reuse': False,
            'selection_metric': 'stage_profit_sum', 'profit_reporting_version': 'undiscounted_stage_sum_v1',
            'design': {'thresholds_percent': [75, 80, 85, 90, 95], 'coefficient_sum': 20,
                       'rival_lambda_unchanged': 1, 'WOM_decay_unchanged': .1,
                       'threshold_is_hard_constraint': False, 'threshold75_read_only': True},
            'research_change': 'Only config.py LAMBDA_1/LAMBDA_2 RHS become integer environment reads; other 23 scientific source files, data and worker unchanged.'}
    write_json(batch / 'batch_manifest.json', plan)
    for scene in plan['scenarios']:
        directory = Path(scene['run_directory'])
        fs_path(directory).mkdir()
        write_json(directory / 'run_manifest.json', scene_manifest(plan, scene))
        write_json(directory / 'run_state.json', {'status': 'prepared', 'phase': 'not_started', **model_profile(True)})
    write_json(batch / 'batch_state.json', {'status': 'prepared', 'ADP_training_started': False})
    verify_batch(batch, plan)
    write_json(batch / 'preparation_receipt.json', {'passed': True, 'manifest_sha256': sha256(batch / 'batch_manifest.json'),
               'prepared_at_utc': now(), 'scientific_training_started': False})
    return batch, plan


def verify_batch(batch, plan=None):
    batch = Path(batch).resolve()
    plan = plan or read_json(batch / 'batch_manifest.json')
    if not plan or plan.get('batch_id') != batch.name or plan.get('batch_directory') != str(batch) or plan.get('experiment_type') != 'wom_threshold_sensitivity':
        raise ValueError('Threshold batch identity/path mismatch')
    reference = _base.verify_baseline(plan['baseline_reference'])
    if (plan.get('max_parallel'), plan.get('threads_per_worker'), plan.get('blas_threads_per_worker')) != (2, 6, 1):
        raise ValueError('Resource contract differs')
    if any(plan.get(k) is not None for k in ('time_budget', 'soft_stop_utc', 'hard_stop_utc')):
        raise ValueError('An overall deadline was not authorized')
    if plan.get('baseline_training_reuse') is not False or plan.get('cross_mode_seed_or_candidate_reuse') is not False:
        raise ValueError('Cross-case training reuse is forbidden')
    if plan.get('design') != {'thresholds_percent': [75,80,85,90,95], 'coefficient_sum': 20,
                              'rival_lambda_unchanged': 1, 'WOM_decay_unchanged': .1,
                              'threshold_is_hard_constraint': False, 'threshold75_read_only': True}:
        raise ValueError('Frozen experiment design differs')
    code, tools = batch / 'c', batch / 't'
    if Path(plan['source_dir']).resolve() != code or Path(plan['code_directory']).resolve() != code:
        raise ValueError('Frozen source escaped the batch')
    baseline = Path(reference['batch_manifest']).parent
    expected_hashes = dict(reference['source_sha256'])
    import hashlib
    expected_hashes['config.py'] = hashlib.sha256(adapted_config(fs_path(baseline / 'c/config.py').read_bytes())).hexdigest()
    if plan['source_sha256'] != expected_hashes or plan['data_sha256'] != reference['data_sha256'] or plan['runner_sha256'] != reference['runner_sha256']:
        raise ValueError('Scientific source/data/worker adaptation differs')
    if set(plan['control_source_sha256']) != {Path(__file__).name, BASE_NAME} or plan['control_source_sha256'][BASE_NAME] != BASE_SHA:
        raise ValueError('Controller dependency differs')
    if plan['control_dependencies_sha256'] != {'run_wom_ablation_experiment.py': _base.INHERITED_CONTROL_SHA}:
        raise ValueError('Inherited queue dependency differs')
    for mapping, directory in [('source_sha256', code), ('control_source_sha256', code),
                               ('control_dependencies_sha256', tools), ('helper_sha256', tools)]:
        for name, digest in plan[mapping].items():
            if Path(name).name != name or sha256(directory / name) != digest:
                raise ValueError('Frozen source/control/helper changed: ' + name)
    for key, target, digest in [('worker_script', tools / 'run_baseline_budgeted.py', plan['runner_sha256']),
                               ('data_file', code / 'data/real_data.npz', plan['data_sha256'])]:
        if Path(plan[key]).resolve() != target or sha256(target) != digest:
            raise ValueError('Frozen artifact escaped or changed: ' + key)
    for key, target in [('launcher_script', code / Path(__file__).name), ('analysis_script', tools / ANALYSIS_NAME), ('monitor_script', tools / MONITOR_NAME)]:
        if Path(plan[key]).resolve() != target:
            raise ValueError('Control path escaped the batch')
    if plan['configuration'] != reference['configuration'] or captured_configuration(code, 75) != reference['configuration'] or plan['financing'] != reference['financing'] or plan['financing_profile'] != reference['financing']:
        raise ValueError('Baseline configuration/finance changed')
    for item in plan['reference_tables'].values():
        if sha256(item['path']) != item['sha256']:
            raise ValueError('Archived baseline comparison table changed')
    if plan['scenarios'] != [expected_scene(batch, p) for p in SCENARIOS]:
        raise ValueError('Exactly the four authorized new scenes are required')
    for scene in plan['scenarios']:
        manifest = read_json(Path(scene['run_directory']) / 'run_manifest.json')
        if manifest != scene_manifest(plan, scene):
            raise ValueError('Scene manifest/configuration identity differs')
        cfg = manifest['configuration']
        expected = dict(reference['configuration'])
        expected.update(LAMBDA_1=scene['lambda_1'], LAMBDA_2=scene['lambda_2'])
        if cfg != expected:
            raise ValueError('A non-WOM-coefficient scientific parameter changed')
    return plan


def collect_result(directory, scene, plan, returncode):
    try:
        _control.recover_adp(Path(directory), scene, plan)
        result = _control.collect_adp(Path(directory), scene, plan, returncode)
        _base.verify_selected_artifacts(Path(directory), scene, plan, result)
    except Exception:
        result = {'status': 'export_failed', 'error': traceback.format_exc(),
                  'worker_returncode': returncode, 'has_complete_selected_policy': False}
    result.update(scenario=scene['name'], kind='adp', series='wom_threshold',
                  threshold_percent=scene['threshold_percent'], lambda_1=scene['lambda_1'], lambda_2=scene['lambda_2'],
                  credit_limit_yuan=scene['credit_limit'], p_o=scene['p_o'], run_directory=str(directory),
                  **model_profile(True), global_optimum_claimed=False)
    write_json(Path(directory) / 'scenario_result.json', result)
    return result


_control.child_environment = child_environment
_control.captured_configuration = lambda source, enabled, credit: captured_configuration(source, int(os.environ['ADP_WOM_THRESHOLD_PERCENT']))
_control.verify_batch = verify_batch
_control.collect_result = collect_result
run_scenarios = _control.run_scenarios
scenario_worker = _control.scenario_worker
run_preflight = _control.run_preflight


def ensure_inactive(output_root):
    _base.ensure_no_active_workers(output_root)
    for directory in fs_path(output_root).glob('wt*/threshold_*'):
        if directory.is_dir():
            _control.assert_prior_launch_inactive(directory)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--batch-dir', type=Path)
    p.add_argument('--manifest-sha256')
    p.add_argument('--operator-token')
    p.add_argument('--output-root', type=Path, default=OUTPUT_ROOT)
    for flag in ('scenario-worker', 'scenario-recover', 'license-probe'):
        p.add_argument('--' + flag, action='store_true', help=argparse.SUPPRESS)
    for flag in ('run-dir', 'probe-dir', 'data-file'):
        p.add_argument('--' + flag, type=Path, help=argparse.SUPPRESS)
    for flag in ('launch-token', 'probe-slot'):
        p.add_argument('--' + flag, help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if a.license_probe:
        return _control.license_probe(a)
    if a.scenario_worker or a.scenario_recover:
        return scenario_worker(a.run_dir, a.scenario_recover, a.launch_token)
    fs_path(a.output_root).mkdir(parents=True, exist_ok=True)
    with ExperimentLock(a.output_root / 'wom_threshold_experiment.lock'), ExperimentLock(a.output_root / 'adp_sensitivity_experiment.lock'), ExperimentLock(a.output_root / 'wom_ablation_experiment.lock'):
        ensure_inactive(a.output_root)
        batch, plan = (a.batch_dir.resolve(), verify_batch(a.batch_dir)) if a.batch_dir else prepare_batch(a.output_root)
        print('Batch: ' + str(batch), flush=True)
        if a.prepare_only:
            return 0
        if not a.batch_dir or not a.manifest_sha256 or sha256(batch / 'batch_manifest.json') != a.manifest_sha256:
            raise ValueError('Explicit prepared batch and manifest hash are required before preflight/launch')
        with ExperimentLock(batch / 'batch.lock'):
            if not a.preflight_only:
                intent = read_json(batch / 'operator_launch_intent.json', {})
                if (not a.operator_token or intent.get('launch_token') != a.operator_token
                    or intent.get('manifest_sha256') != a.manifest_sha256
                    or os.environ.get('ADP_OPERATOR_LAUNCH_TOKEN') != a.operator_token):
                    raise ValueError('Operator launch authorization/token differs')
                with fs_path(batch / 'operator_launch_claim.json').open('x', encoding='utf-8') as f:
                    json.dump({**process_identity(), 'manifest_sha256': a.manifest_sha256, 'launch_token': a.operator_token, 'at_utc': now()}, f)
                optional = {'manifest_sha256': a.manifest_sha256, 'launch_token': a.operator_token}
                write_json(batch / 'parent_identity.json', {**process_identity(), **optional})
            run_preflight(batch, plan)
            if a.preflight_only:
                return 0
            code = run_scenarios(batch, plan)
            analysis_code = _control.run_analysis(batch, plan, partial=code != 0)
            return code if code else int(bool(analysis_code))


if __name__ == '__main__':
    raise SystemExit(main())
