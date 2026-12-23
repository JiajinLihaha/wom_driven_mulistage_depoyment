"""One-use operator launch after scoped acceptance; parent owns worker handles."""
import ast
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
BATCH = Path(json.loads((HERE / 'prepared_batch.json').read_text('utf-8'))['batch_directory'])
sys.path.insert(0, str(BATCH / 'c'))
import run_adp_sensitivity_experiment as launcher
import fixed_capital_common as common
import psutil

def create(path, value):
    with common.fs_path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())

def normalized_scientific_control(path):
    tree = ast.parse(path.read_text('utf-8'))
    # Only top-level queue declaration and non-executing prose are different.
    tree.body = [node for node in tree.body if not (isinstance(node, ast.Assign) and
        any(isinstance(t, ast.Name) and t.id == 'SCENARIOS' for t in node.targets))]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            node.value = node.value.replace('Four newly authorized no-interest WOM-ON rival-price ADP sensitivities', 'Ten fresh no-interest WOM-ON ADP sensitivities').replace('Exactly four newly authorized rival-price ADP cases are required', 'Exactly ten approved new ADP cases are required')
    return ast.dump(tree, include_attributes=False)

def main():
    pointer = json.loads((HERE / 'prepared_batch.json').read_text('utf-8'))
    assert common.sha256(BATCH / 'batch_manifest.json') == pointer['batch_manifest_sha256']
    plan = launcher.verify_batch(BATCH)
    old = Path(plan['continuation_provenance']['original_batch'])
    assert normalized_scientific_control(old / 'c/run_adp_sensitivity_experiment.py') == normalized_scientific_control(BATCH / 'c/run_adp_sensitivity_experiment.py')
    auth = common.read_json(BATCH / 'authorization_receipt.json')
    assert auth['approved'] and auth['rival_prices'] == [6,8,12,14]
    checks = common.read_json(BATCH / 'monitoring/four_scope_control_acceptance.json')
    assert checks['passed'] and checks['tests_run'] == 6 and checks['skipped'] == 0
    micro = (BATCH / 'monitoring/frozen_micro_acceptance.log').read_text('utf-8')
    assert '\nOK\n' in micro and 'FAILED' not in micro
    smoke = common.read_json(BATCH / 'analysis_prepared_smoke/scenario_summary.json')
    assert len(smoke['results']) == 5 and len(smoke['errors']) == 4
    ref = next(r for r in smoke['results'] if r['reused_reference'])
    assert ref['scenario'] == 'po_10' and ref['valid'] and ref['actual_total_profit_yuan'] == 133977003.29999565
    for path, wanted in plan['price_comparison_reference']['files_sha256'].items():
        assert common.sha256(path) == wanted, path
    with common.ExperimentLock(PROJECT / 'ParaTestResult/adp_sensitivity_experiment.lock'), common.ExperimentLock(PROJECT / 'ParaTestResult/wom_ablation_experiment.lock'), common.ExperimentLock(BATCH / 'batch.lock'):
        launcher.ensure_no_active_workers(PROJECT / 'ParaTestResult')
        for scene in plan['scenarios']:
            run = Path(scene['run_directory'])
            assert common.read_json(run / 'run_state.json')['phase'] == 'not_started'
            assert not any((run / name).exists() for name in ('launch_intent.json', 'launch_claim.json', 'worker_start_identity.json', 'solve_calls.jsonl', 'stop_requested.json'))
        validation = {'status': 'passed', 'at_utc': launcher.now(), 'batch_id': plan['batch_id'],
            'batch_manifest_sha256': pointer['batch_manifest_sha256'], 'new_offline_control_tests': 6,
            'new_micro_test_methods': 1, 'micro_credit_price_subcases': [[5000000,10],[50000000,6],[50000000,14]], 'skipped': 0,
            'actual_frozen_24_sources_data_worker_identical': True, 'controller_AST_only_queue_and_prose_changed': True,
            'scientific_full_regression_inherited': {'tests': 548, 'skipped': 0, 'receipt': str(old / 'validation_receipt.json'), 'sha256': common.sha256(old / 'validation_receipt.json')},
            'analysis_prepared_smoke': {'fresh_four_have_no_fabricated_results': True, 'completed_PO10_read_only': True, 'new_and_reference_costs_separate': True},
            'acceptance_files': {str(p.relative_to(BATCH)): common.sha256(p) for p in [BATCH / 'monitoring/four_scope_control_acceptance.json', BATCH / 'monitoring/four_scope_control_acceptance.log', BATCH / 'monitoring/frozen_micro_acceptance.log', BATCH / 'analysis_prepared_smoke/analysis_manifest.json']},
            'preflight_before_first_research_worker_required': True, 'no_overall_deadline': True,
            'four_new_independent_initializations': True, 'old_batch_stop_history_preserved': True}
        create(BATCH / 'validation_receipt.json', validation)
    command = [plan['python_executable'], '-u', '-B', plan['launcher_script'], '--resume-batch', str(BATCH), '--output-root', str(PROJECT / 'ParaTestResult')]
    token = uuid.uuid4().hex
    intent = {'batch_id': plan['batch_id'], 'batch_manifest_sha256': pointer['batch_manifest_sha256'],
        'command': command, 'launch_token': token, 'at_utc': launcher.now(), 'launch_count': 1,
        'preflight_by_parent_before_first_research_worker': True, 'validation_receipt_sha256': common.sha256(BATCH / 'validation_receipt.json')}
    create(BATCH / 'operator_launch_intent.json', intent)
    stdout = common.fs_path(BATCH / 'parent_stdout.log').open('x', encoding='utf-8')
    stderr = common.fs_path(BATCH / 'parent_stderr.log').open('x', encoding='utf-8')
    env = os.environ.copy()
    env.update(ADP_OPERATOR_LAUNCH_TOKEN=token, PYTHONUTF8='1', PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1')
    try:
        process = subprocess.Popen(command, cwd=str(BATCH), env=env, stdout=stdout, stderr=stderr,
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP)
    except Exception:
        import traceback
        create(BATCH / 'operator_launch_failure.json', {'error': traceback.format_exc(), 'no_automatic_retry': True})
        raise
    finally:
        stdout.close(); stderr.close()
    identity = launcher.process_identity(command, process.pid)
    actual = psutil.Process(process.pid)
    assert actual.cmdline() == command and actual.environ()['ADP_OPERATOR_LAUNCH_TOKEN'] == token
    receipt = {**intent, **identity, 'status': 'spawned', 'actual_environment_nonce_verified': True}
    create(BATCH / 'operator_launch_receipt.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))

if __name__ == '__main__':
    main()
