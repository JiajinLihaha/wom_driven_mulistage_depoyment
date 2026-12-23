"""Immutable read-only runtime/identity/OS-lock snapshot; never controls a job."""
from __future__ import annotations
import argparse
import datetime as dt
import importlib.util
import json
import os
from pathlib import Path
import sys
import uuid
import psutil


def load(path, name):
    spec=importlib.util.spec_from_file_location(name,str(path))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def lock_state(path):
    """Try-lock existing byte in read-only mode; no creation or content changes."""
    if not path.is_file():
        return 'absent'
    try:
        with path.open('rb') as f:
            if os.name == 'nt':
                import msvcrt
                try:
                    msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
                except OSError:
                    return 'locked_or_unreadable'
                msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                try:
                    fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except OSError:
                    return 'locked_or_unreadable'
                fcntl.flock(f,fcntl.LOCK_UN)
        return 'released'
    except OSError as error:
        return {'read_error':repr(error)}


def audit(batch, manifest_sha):
    batch=Path(batch).resolve()
    sys.path.insert(0,str(batch/'c'))
    launcher=load(batch/'c/run_wom_threshold_experiment.py','_threshold_readonly_verifier')
    if launcher.sha256(batch/'batch_manifest.json') != manifest_sha:
        raise ValueError('Manifest hash differs')
    plan=launcher.verify_batch(batch)
    core=load(batch/'t/sensitivity_monitor_core.py','_threshold_monitor_core')
    core.ENV_KEYS += ('ADP_WOM_THRESHOLD_PERCENT','ADP_WOM_LAMBDA_1','ADP_WOM_LAMBDA_2')
    errors=[]
    def read(path, default=None):
        if not path.is_file():return default
        try:return json.loads(path.read_text('utf-8-sig'))
        except (OSError,ValueError) as error:
            errors.append({'path':str(path),'read_error':repr(error)})
            return default
    parent=read(batch/'parent_identity.json',{})
    parent_live=core.inspect_process(parent) if parent else None
    intent=read(batch/'operator_launch_intent.json',{})
    if parent_live and parent_live.get('identity_matches'):
        parent_live['operator_token_matches']=(parent_live.get('environment',{}).get('ADP_OPERATOR_LAUNCH_TOKEN')==intent.get('launch_token'))
    scenes=[]
    for scene in plan['scenarios']:
        run=Path(scene['run_directory'])
        start=read(run/'worker_start_identity.json',{})
        live=core.inspect_process(start) if start else None
        launches={name:read(run/(name+'.json'),{}) for name in ('launch_intent','launch_receipt','launch_claim','worker_start_identity')}
        if live and live.get('identity_matches'):
            env=live.get('environment',{})
            live['expected_environment_matches']=all(env.get(k)==v for k,v in {
                'ADP_WOM_THRESHOLD_PERCENT':str(scene['threshold_percent']),
                'ADP_WOM_LAMBDA_1':str(scene['lambda_1']), 'ADP_WOM_LAMBDA_2':str(scene['lambda_2']),
                'ADP_OPERATOR_LAUNCH_TOKEN':intent.get('launch_token'), 'ADP_GUROBI_THREADS':'6'}.items())
        state=read(run/'run_state.json',{})
        payload=read(run/'run_stage_records.json',{})
        row={'scenario':scene['name'],'phase':state.get('phase'),'status':state.get('status'),
             'training':core.training_snapshot(payload),'process':live,'launch_records':launches,
             'os_lock':lock_state(run/'scenario.lock'),'collected_result':read(run/'scenario_result.json',None)}
        for name in ('adp_best_policy.pkl','run_stage_records.json'):
            path=run/name
            if path.is_file():row[name+'_sha256']=launcher.sha256(path)
        log=run/'run_stdout.log'
        if log.is_file():
            try:
                with log.open('rb') as f:
                    f.seek(max(0,log.stat().st_size-16000));row['stdout_tail']=f.read().decode('utf-8',errors='replace')
            except OSError as error:errors.append({'path':str(log),'read_error':repr(error)})
        scenes.append(row)
    report={'at_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'manifest_sha256':manifest_sha,
            'batch_directory':str(batch),'parent':parent_live,'parent_saved_identity':parent,
            'parent_os_lock':lock_state(batch/'batch.lock'),'batch_state':read(batch/'batch_state.json',{}),
            'analysis_receipt':read(batch/'analysis_receipt.json',None),'scenes':scenes,
            'resources':core.resource_snapshot(batch),'read_errors':errors,
            'no_process_control':True,'no_solver_or_policy_deserialization':True}
    monitoring=batch/'monitoring';monitoring.mkdir(exist_ok=True)
    path=monitoring/('runtime_'+dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:6]+'.json')
    with path.open('x',encoding='utf-8') as f:json.dump(core.safe_json(report),f,ensure_ascii=False,indent=2)
    return path,report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-dir',type=Path,required=True);p.add_argument('--manifest-sha256',required=True)
    a=p.parse_args();path,report=audit(a.batch_dir,a.manifest_sha256)
    print(json.dumps({'path':str(path),'parent_identity':report['parent'],
                      'scenes':[{'scenario':x['scenario'],'phase':x['phase'],'complete_train_count':x['training']['complete_train_count']} for x in report['scenes']],
                      'resources':report['resources'],'read_errors':report['read_errors']},ensure_ascii=False))
