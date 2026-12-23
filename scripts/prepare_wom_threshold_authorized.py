"""Freeze the user-confirmed design and finite validation; never start training."""
import datetime as dt
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_wom_threshold_experiment as launcher


def main():
    acceptance=ROOT/'standard_experiment/wom_threshold_experiment/validation_20261101T092456Z_c416/validation_corrected_receipt.json'
    validation=json.loads(acceptance.read_text('utf-8'))
    if not validation['passed'] or validation['test_count']!=555 or validation['skip_mentions']:
        raise ValueError('Complete no-skip finite acceptance is required')
    for name,digest in validation['source_sha256'].items():
        if launcher.sha256(ROOT/name)!=digest:raise ValueError('Accepted source changed: '+name)
    batch,plan=launcher.prepare_batch()
    digest=launcher.sha256(batch/'batch_manifest.json')
    launcher.write_json(batch/'authorization_receipt.json',{
        'authorized_at_client_date':'2026-11-01','recorded_at_utc':launcher.now(),
        'source':'Current chat explicit structured user answers',
        'user_answers':{'coefficients':'Fixed sum20: 5/15,4/16,3/17,2/18,1/19',
                        'capital_and_rival_price':'30 million yuan and 10 yuan/15min',
                        'execution':'Codex starts after acceptance and continuously monitors'},
        'new_thresholds_percent':[80,85,90,95],'threshold75':'reuse authenticated completed AO read-only',
        'max_parallel':2,'overall_deadline':None,'unchanged_precision_and_natural_stop':True,
        'do_not_cancel_healthy_siblings':True,'manifest_sha256':digest})
    launcher.write_json(batch/'validation_receipt.json',{**validation,'inherited_log':str(acceptance.parent/'full_regression.log'),
                        'inherited_log_sha256':launcher.sha256(acceptance.parent/'full_regression.log'),
                        'acceptance_receipt_sha256':launcher.sha256(acceptance),'manifest_sha256':digest})
    commands=[
        [str(launcher.PROJECT_PYTHON),'-B',str(batch/'t/analyze_wom_threshold_experiment.py'),'--batch-dir',str(batch),
         '--output-dir',str(batch/'analysis_prepared_smoke'),'--partial'],
        [str(launcher.PROJECT_PYTHON),'-B',str(batch/'t/monitor_wom_threshold_experiment.py'),'--batch-dir',str(batch),
         '--manifest-sha256',digest]]
    results=[]
    for i,command in enumerate(commands):
        with (batch/f'prepared_smoke_{i}.log').open('x',encoding='utf-8') as log:
            result=subprocess.run(command,cwd=batch,stdout=log,stderr=subprocess.STDOUT,timeout=90)
        results.append({'command':command,'returncode':result.returncode})
        if result.returncode:raise RuntimeError('Prepared-only smoke failed; no training started: '+str(batch))
    launcher.write_json(batch/'prepared_smoke_receipt.json',{'passed':True,'checks':results,
                         'not_new_scientific_results':True,'training_started':False})
    monitoring=batch/'monitoring';monitoring.mkdir(exist_ok=True)
    source=ROOT/'ParaTestResult/as261020_224015_eede/monitoring/audit_sensitivity_solver_ledger.py'
    shutil.copyfile(source,monitoring/source.name)
    launcher.write_json(batch/'monitoring/helper_receipt.json',{'ledger_helper_sha256':launcher.sha256(source),
                         'ledger_helper':str(monitoring/source.name),'unchanged_copy':True})
    launcher.write_json(ROOT/'standard_experiment/wom_threshold_experiment/active_batch.json',
                         {'batch_directory':str(batch),'manifest_sha256':digest,'status':'prepared_not_launched'})
    print(json.dumps({'batch':str(batch),'manifest_sha256':digest,'prepared_smoke_passed':True},ensure_ascii=False))


if __name__=='__main__':main()
