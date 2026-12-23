"""One-use operator launch for the accepted threshold batch; never resumes a run."""
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_wom_threshold_experiment as launcher


def main():
    pointer=ROOT/'standard_experiment/wom_threshold_experiment/active_batch.json'
    info=launcher.read_json(pointer);batch=Path(info['batch_directory']).resolve()
    if not batch.is_relative_to(ROOT/'ParaTestResult'):
        raise ValueError('Batch escaped project result root')
    digest=info['manifest_sha256']
    if launcher.sha256(batch/'batch_manifest.json')!=digest:raise ValueError('Manifest changed')
    plan=launcher.verify_batch(batch)
    validation=launcher.read_json(batch/'validation_receipt.json')
    if not validation.get('passed') or validation.get('skip_mentions') or validation.get('test_count')!=555:
        raise ValueError('Acceptance incomplete')
    if not launcher.read_json(batch/'prepared_smoke_receipt.json').get('passed'):
        raise ValueError('Prepared smoke incomplete')
    preflight=launcher.read_json(batch/'preflight_result.json')
    if preflight.get('status')!='passed' or not preflight.get('two_simultaneous_environments'):
        raise ValueError('Dual environment preflight incomplete')
    if launcher.read_json(batch/'authorization_receipt.json').get('manifest_sha256')!=digest:
        raise ValueError('User authorization does not identify this batch')
    for scene in plan['scenarios']:
        run=Path(scene['run_directory'])
        if any((run/(name+'.json')).exists() for name in ['launch_intent','launch_claim','worker_start_identity']):
            raise ValueError('A scene has already been launched; no resume/restart authorized here')
    token=uuid.uuid4().hex
    command=[plan['python_executable'],'-u','-B',plan['launcher_script'],'--batch-dir',str(batch),
             '--manifest-sha256',digest,'--output-root',str(ROOT/'ParaTestResult'),'--operator-token',token]
    intent={'manifest_sha256':digest,'launch_token':token,'command':command,'at_utc':launcher.now(),
            'preflight_sha256':launcher.sha256(batch/'preflight_result.json'),
            'validation_sha256':launcher.sha256(batch/'validation_receipt.json'),'launch_count':1}
    with (batch/'operator_launch_intent.json').open('x',encoding='utf-8') as f:
        json.dump(intent,f,ensure_ascii=False,indent=2)
    env=os.environ.copy();env.update(ADP_OPERATOR_LAUNCH_TOKEN=token,PYTHONIOENCODING='utf-8',PYTHONUTF8='1')
    with (batch/'orchestrator_stdout.log').open('x',encoding='utf-8') as out, (batch/'orchestrator_stderr.log').open('x',encoding='utf-8') as err:
        child=subprocess.Popen(command,cwd=batch,env=env,stdout=out,stderr=err,
                               creationflags=launcher._control.child_flags())
    identity=launcher.process_identity(command,child.pid)
    receipt={**identity,'manifest_sha256':digest,'status':'spawned','launch_token':token,'at_utc':launcher.now()}
    launcher.write_json(batch/'operator_launch_receipt.json',receipt)
    launcher.write_json(pointer,{**info,'status':'launched','parent_pid_at_launch':child.pid})
    print(json.dumps({'batch':str(batch),'manifest_sha256':digest,'parent':identity},ensure_ascii=False))


if __name__=='__main__':main()
