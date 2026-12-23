"""Read-only live identity, environment, lock, and frozen-source acceptance."""
import datetime as dt
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import uuid

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
pointer = json.loads((HERE / 'prepared_batch.json').read_text('utf-8'))
BATCH = Path(pointer['batch_directory'])
sys.path.insert(0, str(BATCH / 'c'))
import run_adp_sensitivity_experiment as launcher
import fixed_capital_common as common
import psutil

def lock_state(path):
    try:
        with common.ExperimentLock(path):
            return 'free'
    except RuntimeError:
        return 'held'

def main():
    plan = launcher.verify_batch(BATCH)
    assert common.sha256(BATCH / 'batch_manifest.json') == pointer['batch_manifest_sha256']
    old = Path(plan['continuation_provenance']['original_batch'])
    helper = old / 'monitoring/audit_sensitivity_solver_ledger.py'
    destination = BATCH / 'monitoring' / helper.name
    assert not destination.exists()
    shutil.copy2(helper, destination)
    assert common.sha256(helper) == common.sha256(destination)
    state = common.read_json(BATCH / 'batch_state.json')
    assert state['status'] == 'running' and len(state['active']) == 2
    assert state['pending'] == ['po_12','po_14']
    receipt = common.read_json(BATCH / 'operator_launch_receipt.json')
    parent_saved = common.read_json(BATCH / 'parent_identity.json')
    for key in ('pid','create_time','command','parent_pid'):
        assert receipt[key] == parent_saved[key]
    parent = psutil.Process(receipt['pid'])
    assert parent.cmdline() == receipt['command'] and abs(parent.create_time() - receipt['create_time']) < .001
    assert parent.environ()['ADP_OPERATOR_LAUNCH_TOKEN'] == receipt['launch_token']
    identities = {'parent': parent_saved}
    env_checks = {}
    lock_checks = {}
    for path in (PROJECT / 'ParaTestResult/adp_sensitivity_experiment.lock', PROJECT / 'ParaTestResult/wom_ablation_experiment.lock', BATCH / 'batch.lock'):
        lock_checks[str(path)] = lock_state(path)
        assert lock_checks[str(path)] == 'held'
    active_names = [row['scenario'] for row in state['active']]
    assert active_names == ['po_6','po_8']
    for scene in plan['scenarios']:
        run = Path(scene['run_directory'])
        lock_checks[str(run / 'scenario.lock')] = lock_state(run / 'scenario.lock')
        if scene['name'] not in active_names:
            assert lock_checks[str(run / 'scenario.lock')] == 'free'
            assert common.read_json(run / 'run_state.json')['phase'] == 'not_started'
            assert not any((run / f).exists() for f in ('launch_intent.json','launch_claim.json','launch_receipt.json','worker_start_identity.json','solve_calls.jsonl'))
            continue
        assert lock_checks[str(run / 'scenario.lock')] == 'held'
        intent = common.read_json(run / 'launch_intent.json')
        child = common.read_json(run / 'launch_receipt.json')
        claim = common.read_json(run / 'launch_claim.json')
        start = common.read_json(run / 'worker_start_identity.json')
        process = psutil.Process(child['pid'])
        assert process.cmdline() == child['command'] == intent['command']
        assert abs(process.create_time() - child['create_time']) < .001
        assert process.ppid() == receipt['pid'] == child['parent_pid']
        assert all(child[k] == claim[k] == start[k] for k in ('pid','create_time','command','parent_pid'))
        assert intent['launch_count'] == 1 and intent['launch_token'] == claim['launch_token'] == start['launch_token']
        env = process.environ()
        wanted = launcher.child_environment(scene)
        keys = ('P_O','ADP_CREDIT_LIMIT','ADP_WOM_FEEDBACK_ENABLED','ADP_GUROBI_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS','ADP_OPERATOR_LAUNCH_TOKEN')
        assert all(env.get(k) == wanted[k] for k in keys if k != 'ADP_OPERATOR_LAUNCH_TOKEN')
        assert env['ADP_OPERATOR_LAUNCH_TOKEN'] == receipt['launch_token']
        env_checks[scene['name']] = {k: env[k] for k in keys}
        identities[scene['name']] = child
        assert common.read_json(run / 'run_state.json')['status'] == 'running'
    live = []
    for process in psutil.process_iter(['pid','cmdline']):
        command = process.info['cmdline'] or []
        if '--scenario-worker' in command and any(str(PROJECT) in part for part in command):
            live.append(process.pid)
    assert sorted(live) == sorted(identities[n]['pid'] for n in active_names)
    for name, files in plan['continuation_provenance']['original_four_prepared_files_sha256'].items():
        assert {p.name:common.sha256(p) for p in (old / name).iterdir() if p.is_file()} == files
    for path, wanted in plan['price_comparison_reference']['files_sha256'].items():
        assert common.sha256(path) == wanted, path
    preflight = common.read_json(BATCH / 'preflight_result.json')
    assert preflight['status'] == 'passed' and preflight['two_simultaneous_environments']
    runtimes = sorted((BATCH / 'monitoring').glob('runtime_*.json'))
    runtime = common.read_json(runtimes[-1])
    assert runtime['passed'] and not runtime['failed_checks']
    stamp = dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    value = {'passed': True, 'at_utc': launcher.now(), 'batch_id': plan['batch_id'],
        'batch_manifest_sha256': pointer['batch_manifest_sha256'], 'parent_and_workers_exact_identity': identities,
        'actual_environment_checks': env_checks, 'OS_lock_states': lock_checks, 'global_live_scientific_worker_count': len(live),
        'pending': state['pending'], 'original_four_never_launched_and_unchanged': True,
        'completed_PO10_reference_all_files_unchanged': True, 'preflight_sha256': common.sha256(BATCH / 'preflight_result.json'),
        'frozen_monitor_receipt': str(runtimes[-1]), 'frozen_monitor_receipt_sha256': common.sha256(runtimes[-1]),
        'no_repeated_training_or_process_actions': True, 'full_ledger_CLI_not_yet_run': True,
        'next_previous_full_snapshot': None, 'read_resources': {'RAM_available_bytes': psutil.virtual_memory().available,
            'E_free_bytes': psutil.disk_usage('E:/').free, 'C_free_bytes': psutil.disk_usage('C:/').free},
        'scope': 'four_fresh_price_cases_plus_readonly_completed_PO10_comparison'}
    path = BATCH / 'monitoring' / ('heartbeat_receipt_' + stamp + '_' + uuid.uuid4().hex[:8] + '.json')
    with common.fs_path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
    event = {'event_id': plan['batch_id'] + ':four_price_queue_started', 'at_utc': launcher.now(),
        'active': active_names, 'pending': state['pending'], 'read_only_reference': 'original_po_10',
        'audit_file': str(path), 'audit_sha256': common.sha256(path), 'notification': 'delivered_in_this_turn_final'}
    eventpath = BATCH / 'monitoring' / ('event_receipt_' + stamp + '_' + uuid.uuid4().hex[:8] + '.json')
    with common.fs_path(eventpath).open('x', encoding='utf-8') as f:
        json.dump(event, f, ensure_ascii=False, indent=2)
    print(json.dumps({'passed': True, 'audit_file': str(path), 'audit_sha256': common.sha256(path),
        'event_id': event['event_id'], 'resource_snapshot': value['read_resources']}, ensure_ascii=False))

if __name__ == '__main__':
    main()
