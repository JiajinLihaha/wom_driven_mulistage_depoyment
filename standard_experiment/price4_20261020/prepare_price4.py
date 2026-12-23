"""Allocate an isolated, four-price continuation; never start research here."""
import copy
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

PROJECT = Path(__file__).resolve().parents[2]
OLD = PROJECT / 'ParaTestResult/as261018_230205_a9d4'
sys.path.insert(0, str(OLD / 'c'))
import fixed_capital_common as common
import psutil

def digest(path):
    return common.sha256(path)

def load(path):
    return common.read_json(path)

def save(path, data):
    assert not path.exists(), path
    common.write_json(path, data)

def replace_once(text, before, after):
    assert text.count(before) == 1, before
    return text.replace(before, after)

def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value

def main():
    assert digest(OLD / 'batch_manifest.json') == 'a67860b7d208ba4b8e02e7d2fb982513c9b2949b4402e53e06e32210cd165b86'
    pins = {'authorization_receipt.json': '90d20002355fcb1270ac01b436700e9dc1eb933c02bfb5099d879bdc6968f7ad',
        'validation_receipt.json': '5e5ba640af5862dd82ce7bf8ec9bd57288d9b1418a2a41966dc1bcb3d2ad35e5',
        'c/run_adp_sensitivity_experiment.py': 'd34d7aa3d3c3368ef1c9d0faa9e663ba471eb2e7d06f467b062b4d03f381fcbd',
        't/analyze_adp_sensitivity_experiment.py': 'b8a2c203236f4564d09f597214f6f39d11ec161fcab9f1c7acbea83ef18213cd',
        't/monitor_adp_sensitivity_experiment.py': 'e76cac2d981e6bd9d094712560af3f6b95536866b54e683ad02d1ddbf6c56643',
        'monitoring/heartbeat_receipt_20261019T220307Z_8b663653.json': '950f7143baf0b37f3d0382903588b2003778bb4a0739864c9d8b1b8c0844e5d0'}
    for name, expected in pins.items():
        assert digest(OLD / name) == expected, name
        if name.endswith('.json'):
            load(OLD / name)
    for name in ('operator_launch_intent.json', 'operator_launch_receipt.json', 'parent_identity.json',
                 'preflight_result.json', 'batch_state.json'):
        load(OLD / name)
    plan0 = load(OLD / 'batch_manifest.json')
    oldcontrol = module(OLD / 'c/run_adp_sensitivity_experiment.py', '_old_sensitivity_verified')
    oldcontrol.verify_batch(OLD)
    checks = {}
    with common.ExperimentLock(PROJECT / 'ParaTestResult/adp_sensitivity_experiment.lock'), common.ExperimentLock(PROJECT / 'ParaTestResult/wom_ablation_experiment.lock'), common.ExperimentLock(OLD / 'batch.lock'):
        oldcontrol.ensure_no_active_workers(PROJECT / 'ParaTestResult')
        for identity_path in (OLD / 'parent_identity.json', OLD / 'monitoring/dw261019_1530/supervisor_launch_receipt.json'):
            identity = load(identity_path)
            identity = identity.get('supervisor', identity)
            status = oldcontrol.identity_state(identity)
            assert status == 'exited', (identity_path, status)
            checks[str(identity_path)] = status
        # Original stop and one-use resume history remain in place.
        assert (OLD / 'stop_requested.json').exists()
        assert (OLD / 'monitoring/dw261019_1530/resume_issued.json').exists()
        for path in (OLD / 'monitoring/user_defer_20261019/supervisor.lock',):
            with common.ExperimentLock(path):
                checks[str(path)] = 'OS_lock_free'
        old_inventory = {}
        for name in ('po_6', 'po_8', 'po_12', 'po_14'):
            directory = OLD / name
            assert {p.name for p in directory.iterdir()} == {'run_manifest.json', 'run_state.json', 'scenario.lock'}
            assert load(directory / 'run_state.json')['status'] == 'prepared'
            assert load(directory / 'run_state.json')['phase'] == 'not_started'
            with common.ExperimentLock(directory / 'scenario.lock'):
                checks[name] = 'prepared_never_launched_OS_lock_free'
            old_inventory[name] = {p.name: digest(p) for p in directory.iterdir() if p.is_file()}
        for process in psutil.process_iter(['pid', 'cmdline', 'create_time']):
            cmd = process.info['cmdline'] or []
            assert not ('--scenario-worker' in cmd and any(str(PROJECT) in arg for arg in cmd)), process.info
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        identifier = 'as' + dt.datetime.now().strftime('%y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:4]
        batch = PROJECT / 'ParaTestResult' / identifier
        batch.mkdir()
        (batch / 'c').mkdir()
        (batch / 't').mkdir()
        (batch / 'monitoring').mkdir()
        for name in plan0['source_sha256']:
            shutil.copy2(OLD / 'c' / name, batch / 'c' / name)
        (batch / 'c/data').mkdir()
        shutil.copy2(OLD / 'c/data/real_data.npz', batch / 'c/data/real_data.npz')
        for path in (OLD / 't').iterdir():
            if path.is_file():
                shutil.copy2(path, batch / 't' / path.name)
        controller = (OLD / 'c/run_adp_sensitivity_experiment.py').read_text('utf-8')
        start = controller.index('SCENARIOS = ')
        end = controller.index('\n\n\ndef adapt_queue_source', start)
        controller = controller[:start] + "SCENARIOS = tuple((f'po_{price}', 'price', 50_000_000, float(price)) for price in (6, 8, 12, 14))" + controller[end:]
        controller = controller.replace('Exactly ten approved new ADP cases are required', 'Exactly four newly authorized rival-price ADP cases are required')
        controller = controller.replace('Ten fresh no-interest WOM-ON ADP sensitivities', 'Four newly authorized no-interest WOM-ON rival-price ADP sensitivities')
        (batch / 'c/run_adp_sensitivity_experiment.py').write_text(controller, 'utf-8')

        # The new analyzer's existing numerical readers stay unchanged. Replace
        # its scope and baseline authentication, using completed PO10 read-only.
        analyzer = (OLD / 't/analyze_adp_sensitivity_experiment.py').read_text('utf-8')
        start = analyzer.index('CASES = ')
        end = analyzer.index('\nCONFIGURATION_EXCEPTIONS', start)
        analyzer = analyzer[:start] + 'CASES = {f"po_{i}": ("price", 50000000, float(i)) for i in (6, 8, 12, 14)}' + analyzer[end:]
        analyzer = replace_once(analyzer, 'len(scenes) == 10', 'len(scenes) == 4')
        analyzer = analyzer.replace('Exactly ten ordered authorized new scenes are required', 'Exactly four ordered newly authorized price scenes are required')
        start = analyzer.index('def validate_baseline(')
        end = analyzer.index('\n\ndef inspect_quality', start)
        analyzer = analyzer[:start] + '''def validate_baseline(plan, reference, sources):
    saved = plan['price_comparison_reference']
    run = logical(saved['run_directory'])
    require(saved['read_only_reference'] is True and saved['training_seed'] is False, 'Reference is read-only, never a seed')
    for path, wanted in saved['files_sha256'].items():
        require(reference.capture(logical(path), sources) == wanted, 'Completed PO10 reference changed: ' + path)
    manifest = read_json(run / 'run_manifest.json')
    scene = manifest['scenario']
    require(scene['name'] == 'po_10' and scene['credit_limit'] == 50000000 and scene['p_o'] == 10., 'Reference price/credit identity differs')
    require(manifest['source_sha256'] == plan['source_sha256'] and manifest['data_sha256'] == plan['data_sha256'] and manifest['runner_sha256'] == plan['runner_sha256'], 'Reference research/data/runner differs')
    strict_profile(reference, manifest['financing'])
    validate_configuration(reference, manifest['configuration'], plan['configuration'], scene)
    result = read_json(run / 'scenario_result.json')
    require(result['status'] == 'completed_ADP' and result['worker_returncode'] == 0 and result['selected_iteration'] == 13, 'Reference completion differs')
    reference.equal(result['actual_total_profit_yuan'], 133977003.29999565, 'Reference original actual profit')
    return run, manifest, scene
''' + analyzer[end:]
        analyzer = replace_once(analyzer, '"name": "capital_3000", "series": "capital",\n        "kind": "adp", "credit_limit": 30000000', '"name": "po_10", "series": "price",\n        "kind": "adp", "credit_limit": 50000000')
        analyzer = analyzer.replace('"expected_new_scenes": 10, "expected_unique_configurations_with_reference": 11', '"expected_new_scenes": 4, "expected_unique_configurations_with_reference": 5')
        analyzer = analyzer.replace('资本组固定竞争价10元，含五个新额度及只读复用的3000万元基准；竞争价组统一5000万元，五组全部新跑。', '额度统一5000万元：竞争价6、8、12、14元为四个新实验；10元为原已完成基准，只读复用。')
        analyzer = analyzer.replace('十组新实验', '四组新实验').replace('旧3000万元成本', '旧5000万元/竞争价10元基准成本')
        analyzer = analyzer.replace('Two one-factor WOM-on ADP sensitivity series.', 'One rival-price sensitivity series at credit50m: four fresh cases plus completed read-only PO10.')
        (batch / 't/analyze_adp_sensitivity_experiment.py').write_text(analyzer, 'utf-8')
        monitor = (OLD / 't/monitor_adp_sensitivity_experiment.py').read_text('utf-8')
        start = monitor.index('EXPECTED_CASES = ')
        end = monitor.index('\n', monitor.index('EXPECTED_CASES +=', start))
        monitor = monitor[:start] + 'EXPECTED_CASES = [("po_" + str(n), "price", 50000000, float(n)) for n in (6, 8, 12, 14)]' + monitor[end:]
        monitor = monitor.replace('ten_fresh_ADP_sensitivities', 'four_fresh_rival_price_ADP_sensitivities').replace('len(collected) == 10', 'len(collected) == 4').replace('exact_ten_case', 'exact_four_case').replace('has_ten_collected', 'has_four_collected')
        (batch / 't/monitor_adp_sensitivity_experiment.py').write_text(monitor, 'utf-8')
        def relocate(value):
            if isinstance(value, str):
                return value.replace(str(OLD), str(batch))
            if isinstance(value, dict):
                return {key: relocate(item) for key, item in value.items()}
            if isinstance(value, list):
                return [relocate(item) for item in value]
            return value
        plan = relocate(copy.deepcopy(plan0))
        plan.update(batch_id=identifier, prepared_at_utc=now,
            scenarios=[relocate(s) for s in plan0['scenarios'] if s['name'] in ('po_6','po_8','po_12','po_14')],
            interpretation='Four fresh independent credit50m rival-price6/8/12/14 runs; completed credit50m price10 is read-only comparison, never initialization.')
        plan['control_source_sha256']['run_adp_sensitivity_experiment.py'] = digest(batch / 'c/run_adp_sensitivity_experiment.py')
        plan['analysis_sha256'] = digest(batch / 't/analyze_adp_sensitivity_experiment.py')
        plan['monitor_sha256'] = digest(batch / 't/monitor_adp_sensitivity_experiment.py')
        original_certificate = OLD / 'monitoring/training_checkpoint_po_10_20261019T215421Z_9148cc.json'
        assert digest(original_certificate) == '52970a3e7ae883a029315ba861e00090978d9470f6463650501609502b46f3f2'
        assert digest(OLD / 'po_10/adp_best_policy.pkl') == '32132d1fe13a4dc3b4498882fb285b0ffb186363f066d6b242c11e5cbcdbcfcc'
        ref_files = {str(p.resolve()): digest(p) for p in (OLD / 'po_10').rglob('*') if p.is_file() and p.name != 'scenario.lock'}
        ref_files[str(OLD / 'batch_manifest.json')] = digest(OLD / 'batch_manifest.json')
        ref_files[str(original_certificate)] = digest(original_certificate)
        plan['price_comparison_reference'] = {'run_directory': str(OLD / 'po_10'), 'read_only_reference': True,
            'training_seed': False, 'files_sha256': ref_files, 'actual_total_profit_yuan': 133977003.29999565}
        plan['continuation_provenance'] = {'original_batch': str(OLD), 'original_manifest_sha256': digest(OLD / 'batch_manifest.json'),
            'latest_human_instruction': '5000万元额度下，竞争价格6、8、12、14元/15分钟四组实验现在可以开始跑了，到时候与10元/15分钟进行对比',
            'original_four_prepared_files_sha256': old_inventory, 'original_stop_and_launch_history_preserved': True}
        save(batch / 'batch_manifest.json', plan)
        newcontrol = module(batch / 'c/run_adp_sensitivity_experiment.py', '_new_price4')
        for scene in plan['scenarios']:
            run = Path(scene['run_directory'])
            run.mkdir()
            cfg = newcontrol.captured_configuration(batch / 'c', True, scene['credit_limit'], scene['p_o'])
            save(run / 'run_manifest.json', {**plan, 'scenario': scene, **newcontrol.model_profile(True), 'model_profile': newcontrol.model_profile(True),
                'configuration': cfg, 'file_prefix': 'adp', 'save_selected_capsules': True, 'delivery_deadline_utc': None})
            save(run / 'run_state.json', {'status': 'prepared', 'phase': 'not_started', **newcontrol.model_profile(True)})
        save(batch / 'batch_state.json', {'status': 'prepared', 'ADP_training_started': False})
        newcontrol.verify_batch(batch)
        for name, wanted in plan0['source_sha256'].items():
            assert digest(batch / 'c' / name) == wanted
        assert digest(batch / 't/run_baseline_budgeted.py') == plan0['runner_sha256']
        save(batch / 'authorization_receipt.json', {'approved': True, 'scope': 'four_fresh_rival_price_ADP_sensitivities', 'executor': 'Codex',
            'max_parallel': 2, 'time_budget': None, 'rival_prices': [6,8,12,14], 'credit_limit_yuan': 50000000,
            'batch_id': identifier, 'batch_manifest_sha256': digest(batch / 'batch_manifest.json'),
            'user_instruction': plan['continuation_provenance']['latest_human_instruction'], 'at_utc': now,
            'inherits_original_scientific_acceptance': str(OLD / 'validation_receipt.json'), 'read_only_PO10_not_rerun': True,
            'independent_initialization': True, 'preflight_required_before_workers': True})
        save(batch / 'monitoring/preparation_receipt.json', {'at_utc': now, 'checks': checks, 'old_pins': pins,
            'AGENTS_sha256': digest(PROJECT / 'AGENTS.md'), 'scientific_sources': 24, 'scientific_source_data_worker_unchanged': True,
            'resources': {'available_RAM_bytes': psutil.virtual_memory().available,
                'E_free_bytes': psutil.disk_usage('E:/').free, 'C_free_bytes': psutil.disk_usage('C:/').free},
            'new_batch': str(batch), 'passed': True, 'research_started': False})
        for name, inventory in old_inventory.items():
            assert {p.name: digest(p) for p in (OLD / name).iterdir() if p.is_file()} == inventory
        save(Path(__file__).parent / 'prepared_batch.json', {'batch_directory': str(batch), 'batch_manifest_sha256': digest(batch / 'batch_manifest.json')})
        print(json.dumps({'batch_directory': str(batch), 'batch_manifest_sha256': digest(batch / 'batch_manifest.json'), 'passed': True}, ensure_ascii=False))

if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        save(Path(__file__).parent / ('preparation_failure_' + uuid.uuid4().hex[:8] + '.json'),
             {'error': traceback.format_exc(), 'research_started_by_preparation': False})
        raise
