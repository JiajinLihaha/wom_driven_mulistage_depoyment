"""Threshold identity, frozen-source isolation and real finite queue acceptance."""
from __future__ import annotations
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from unittest import mock

import fixed_capital_common as common
import run_wom_threshold_experiment as launcher


class ThresholdFreezeTests(unittest.TestCase):
    def test_only_two_configuration_expressions_change(self):
        import ast
        source=Path(launcher._base.BASELINE_BATCH,'c/config.py').read_bytes()
        changed=launcher.adapted_config(source)
        a,b=ast.parse(source),ast.parse(changed)
        count=0
        for left,right in zip(a.body,b.body):
            if ast.dump(left)!=ast.dump(right):
                self.assertIsInstance(left,ast.Assign)
                self.assertIn(left.targets[0].id,('LAMBDA_1','LAMBDA_2'))
                right.value=copy.deepcopy(left.value);count+=1
        self.assertEqual(count,2)
        self.assertEqual(ast.dump(a),ast.dump(b))

    def test_preparation_never_spawns_and_all_four_effective_configs_are_isolated(self):
        with tempfile.TemporaryDirectory(dir=launcher.PROJECT/'tmp',prefix='threshold_freeze_') as temp:
            with mock.patch.object(launcher._control.subprocess,'Popen',side_effect=AssertionError('no process in prepare')):
                batch,plan=launcher.prepare_batch(Path(temp)/'out',sys.executable)
                launcher.verify_batch(batch)
            self.assertEqual(len(plan['source_sha256']),24)
            self.assertFalse((batch/'preflight_result.json').exists())
            original=plan['baseline_reference']['source_sha256']
            self.assertEqual([k for k in original if original[k]!=plan['source_sha256'][k]],['config.py'])
            self.assertFalse(plan['baseline_training_reuse'])
            self.assertEqual(plan['configuration'],plan['baseline_reference']['configuration'])
            self.assertEqual([s['threshold_percent'] for s in plan['scenarios']],[80,85,90,95])
            for scene in plan['scenarios']:
                cfg=common.read_json(Path(scene['run_directory'])/'run_manifest.json')['configuration']
                self.assertEqual(cfg['LAMBDA_1']+cfg['LAMBDA_2'],20)
                self.assertEqual(100*cfg['LAMBDA_2']/20,scene['threshold_percent'])
                self.assertEqual(cfg['LAMBDA_O'],1)
                other=dict(cfg);other.update(LAMBDA_1=5,LAMBDA_2=15)
                self.assertEqual(other,plan['configuration'])
                self.assertFalse((Path(scene['run_directory'])/'launch_intent.json').exists())
            for mutate in (lambda p:p.update(max_parallel=3),lambda p:p.update(time_budget=3600),
                           lambda p:p.update(baseline_training_reuse=True),lambda p:p['scenarios'][0].update(lambda_1=5)):
                bad=copy.deepcopy(plan);mutate(bad)
                with self.assertRaises(ValueError):launcher.verify_batch(batch,bad)
            path=batch/'threshold_90/run_manifest.json'
            original_bytes=path.read_bytes();bad=common.read_json(path);bad['configuration']['LAMBDA_1']=4
            common.write_json(path,bad)
            with self.assertRaises(ValueError):launcher.verify_batch(batch)
            path.write_bytes(original_bytes)
            path=batch/'c/model.py';original_bytes=path.read_bytes();path.write_bytes(original_bytes+b'\n# unauthorized\n')
            with self.assertRaises(ValueError):launcher.verify_batch(batch)
            path.write_bytes(original_bytes)

    def test_environment_restored_and_ambient_coefficients_cannot_leak(self):
        with tempfile.TemporaryDirectory(dir=launcher.PROJECT/'tmp',prefix='threshold_config_') as temp:
            path=Path(temp)/'config.py'
            path.write_bytes(launcher.adapted_config(Path(launcher._base.BASELINE_BATCH,'c/config.py').read_bytes()))
            with mock.patch.dict(os.environ,{'ADP_WOM_LAMBDA_1':'999','ADP_WOM_LAMBDA_2':'999','P_O':'90'}):
                before=dict(os.environ)
                for percent in (75,80,85,90,95):
                    cfg=launcher.captured_configuration(path.parent,percent)
                    self.assertEqual((cfg['LAMBDA_1'],cfg['LAMBDA_2']),launcher.coefficients(percent))
                    self.assertEqual(cfg['P_O'],10.)
                    self.assertEqual(dict(os.environ),before)
        for invalid in (70,100,80.,True,'80'):
            with self.assertRaises(ValueError):launcher.coefficients(invalid)


STUB = r'''
import argparse,json,os,sys,time
from pathlib import Path
sys.path.insert(0,PROJECT_ROOT)
import run_wom_threshold_experiment as launcher
import fixed_capital_common as common
p=argparse.ArgumentParser();p.add_argument('--scenario-worker',action='store_true')
p.add_argument('--run-dir',type=Path);p.add_argument('--launch-token');a=p.parse_args()
manifest=common.read_json(a.run_dir/'run_manifest.json')
with common.ExperimentLock(a.run_dir/'scenario.lock'):
 claim=launcher._control.consume_launch_claim(a.run_dir,manifest,a.launch_token)
 common.write_json(a.run_dir/'worker_start_identity.json',claim)
 start=time.monotonic_ns()
 time.sleep(.20)
 proof={'start':start,'end':time.monotonic_ns(),'pid':os.getpid(),'ppid':os.getppid(),
        'environment':{k:os.environ.get(k) for k in ['ADP_WOM_THRESHOLD_PERCENT','ADP_WOM_LAMBDA_1','ADP_WOM_LAMBDA_2',
                       'P_O','ADP_CREDIT_LIMIT','ADP_GUROBI_THREADS','OMP_NUM_THREADS','ADP_OUTPUT_DIR']},
        'token':a.launch_token,'solver_loaded':'gurobipy' in sys.modules}
 with (a.run_dir/'observation.json').open('x') as f:json.dump(proof,f)
raise SystemExit(manifest['stub_exit'])
'''


class ThresholdRealQueueTests(unittest.TestCase):
    def queue(self,fail=False,display_error=False):
        with tempfile.TemporaryDirectory(dir=launcher.PROJECT/'tmp',prefix='threshold_queue_') as temp:
            batch=Path(temp).resolve();worker=batch/'stub.py'
            worker.write_text(textwrap.dedent(STUB).replace('PROJECT_ROOT',repr(str(launcher.PROJECT))),encoding='utf-8')
            scenes=[launcher.expected_scene(batch,p) for p in launcher.SCENARIOS]
            plan={'batch_id':batch.name,'scenarios':scenes,'python_executable':sys.executable,'launcher_script':str(worker)}
            for scene in scenes:
                directory=Path(scene['run_directory']);directory.mkdir()
                common.write_json(directory/'run_manifest.json',{'batch_id':batch.name,'scenario':scene,
                                  'stub_exit':int(fail and scene['threshold_percent']==85)})
            def collect(directory,scene,plan,code):
                return {'scenario':scene['name'],'status':'completed_ADP' if code==0 else 'failed','returncode':code}
            real_write=launcher._control.write_json;injected=[]
            def write(path,payload):
                if display_error and not injected and Path(path).name=='batch_state.json':
                    injected.append(True);raise PermissionError('injected optional display sharing failure')
                return real_write(path,payload)
            real_popen=launcher._control.subprocess.Popen;children=[]
            def popen(*args,**kwargs):
                child=real_popen(*args,**kwargs)
                child.terminate=mock.Mock(side_effect=AssertionError('must not terminate a sibling'))
                child.kill=mock.Mock(side_effect=AssertionError('must not kill a sibling'))
                children.append(child);return child
            with mock.patch.object(launcher._control,'collect_result',side_effect=collect), \
                 mock.patch.object(launcher._control,'write_json',side_effect=write), \
                 mock.patch.object(launcher._control.subprocess,'Popen',side_effect=popen), \
                 mock.patch.dict(os.environ,{'ADP_OUTPUT_DIR':'inherited'}),contextlib.redirect_stdout(io.StringIO()):
                try:
                    code=launcher.run_scenarios(batch,plan)
                    before={s['name']:(Path(s['run_directory'])/'observation.json').read_bytes() for s in scenes}
                    self.assertEqual(launcher.run_scenarios(batch,plan),code)
                    self.assertEqual(len(children),4)
                    for s in scenes:self.assertEqual(before[s['name']],(Path(s['run_directory'])/'observation.json').read_bytes())
                finally:
                    for child in children:child.wait(timeout=20)
            events=[];tokens=set()
            for scene in scenes:
                d=Path(scene['run_directory']);proof=common.read_json(d/'observation.json')
                intent=common.read_json(d/'launch_intent.json');receipt=common.read_json(d/'launch_receipt.json')
                claim=common.read_json(d/'launch_claim.json')
                self.assertEqual(intent['launch_count'],1);self.assertEqual(proof['token'],claim['launch_token'])
                self.assertEqual(receipt['pid'],proof['pid']);self.assertEqual(receipt['parent_pid'],os.getpid())
                self.assertEqual(claim['command'],receipt['command'])
                self.assertFalse(proof['solver_loaded']);self.assertEqual(proof['ppid'],os.getpid())
                env=proof['environment'];a,b=launcher.coefficients(scene['threshold_percent'])
                self.assertEqual((env['ADP_WOM_LAMBDA_1'],env['ADP_WOM_LAMBDA_2']),(str(a),str(b)))
                self.assertEqual(env['ADP_WOM_THRESHOLD_PERCENT'],str(scene['threshold_percent']))
                self.assertEqual((env['ADP_GUROBI_THREADS'],env['OMP_NUM_THREADS']),('6','1'))
                self.assertEqual(float(env['ADP_CREDIT_LIMIT']),30_000_000);self.assertEqual(float(env['P_O']),10.)
                self.assertIsNone(env['ADP_OUTPUT_DIR']);tokens.add(proof['token'])
                events.extend([(proof['start'],1),(proof['end'],-1)])
                with common.ExperimentLock(d/'scenario.lock'):pass
                with self.assertRaises(FileExistsError):launcher._control.consume_launch_claim(d,common.read_json(d/'run_manifest.json'),proof['token'])
            count=peak=0
            for _,delta in sorted(events):count+=delta;peak=max(peak,count);self.assertLessEqual(count,2)
            self.assertEqual((count,peak,len(tokens)),(0,2,4))
            for child in children:child.terminate.assert_not_called();child.kill.assert_not_called()
            if display_error:self.assertEqual(injected,[True])
            state=common.read_json(batch/'batch_state.json')
            self.assertEqual(code,int(fail));self.assertEqual(sum(r['status']=='completed_ADP' for r in state['results']),3 if fail else 4)

    def test_four_real_children_once_peak_two(self):self.queue()
    def test_one_failure_does_not_cancel_three_healthy(self):self.queue(fail=True)
    def test_optional_display_permissionerror_does_not_cancel_solver(self):self.queue(display_error=True)


if __name__=='__main__':unittest.main()
