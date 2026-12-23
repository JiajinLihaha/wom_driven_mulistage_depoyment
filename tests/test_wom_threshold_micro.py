"""Five isolated nonzero-demand micro cases, including real MILP, LP and rollout."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

import run_wom_threshold_experiment as launcher


MICRO = r'''
import copy,json,os,pickle,runpy,sys
from pathlib import Path
import numpy as np
directory=Path(sys.argv[1]);sys.path.insert(0,str(directory/'c'))
import config,model,network,adp_trainer as trainer_module
from adp_trainer import ADPTrainer
from demand import DemandModel
from value_function import FamilyPWLValueFunction,PiecewiseLinearVF
assert config.LAMBDA_1==int(os.environ['ADP_WOM_LAMBDA_1'])
assert config.LAMBDA_2==int(os.environ['ADP_WOM_LAMBDA_2'])
assert (model.LAMBDA_1,model.LAMBDA_2)==(config.LAMBDA_1,config.LAMBDA_2)
tau=np.array([[0,1],[1,0]]);market=np.zeros((2,2,5))
market[0,1,0]=market[1,0,0]=500
demand=DemandModel({'tau':tau,'M':market})
threshold=int(os.environ['ADP_WOM_THRESHOLD_PERCENT'])
for shift in [-1,0,1]:
 demand.wom=2.;demand.update_wom(threshold+shift,100-threshold-shift,137)
 feedback=demand.wom-1.8
 assert (feedback < -1e-12 if shift<0 else feedback>1e-12 if shift>0 else abs(feedback)<1e-12)
trainer=ADPTrainer(network.TSEN(tau),DemandModel({'tau':tau,'M':market}),output_dir=str(directory),credit_limit=100000,file_prefix='micro')
trainer.family_vfs=[FamilyPWLValueFunction([],[PiecewiseLinearVF([0,2],[6000.])]),
                    FamilyPWLValueFunction([],[PiecewiseLinearVF([0,2],[6000.])]),None]
trainer.vf_bin_initialized=[[True],[True],None];trainer.rollout_targets=[{},{},{}]
records=trainer._forward_pass({'time_limit':5,'mip_gap':0},True,'micro_threshold')
assert len(records)==3 and records[0].fleet_size>=1
assert sum(r.total_demand for r in records)>0
for index,row in enumerate(records):
 delta=(config.LAMBDA_1*row.total_served-config.LAMBDA_2*row.total_unmet)/row.kappa
 assert abs(row.wom_post-(.9*row.wom_pre+delta))<1e-8
 assert abs(row.wom_o_post-(.9*row.wom_o_pre+config.LAMBDA_O*(row.comp_demand_total+row.total_unmet)/row.kappa))<1e-8
 if index:
  assert abs(row.budget-records[index-1].budget-records[index-1].objective)<1e-7
  assert abs(row.wom_pre-records[index-1].wom_post)<1e-8
op=model.StageOptimizer(trainer.tsen,stage=1,initial_budget=100000,time_limit=5,mip_gap_override=0)
potential=trainer._get_potential_demand(1) if hasattr(trainer,'_get_potential_demand') else None
# Exercise the LP with the same nonzero potential matrix directly.
potential=np.zeros((2,2,5));potential[0,1,0]=potential[1,0,0]=11
lp=op.solve_lp_relaxation(potential,wom=-2.5,wom_o=1.25,fixed_fleet=1,return_details=True)
assert lp is not None
assert abs(lp['wom_post']-(.9*(-2.5)+(config.LAMBDA_1*lp['served']-config.LAMBDA_2*lp['unmet'])/22))<1e-7
frozen=trainer._frozen_rollout_sampler('micro_frozen')
diagnostic=trainer._backward_update(records,frozen_sampler=frozen,iteration=1,stage_indices=[0,1])
assert diagnostic['applied_stages']==[0,1]
for stage in [0,1]:
 for target in trainer.rollout_targets[stage].values():
  for sample in target['samples'].values():
   assert abs(sample['current_profit']+config.GAMMA*sample['vf_continuation_value']+sample['current_wom_reward']-sample['full_rollout_value'])<1e-6
runner=Path(sys.argv[2]);helper=runpy.run_path(str(runner),run_name='micro_checkpoint_helpers')
cfg={k:v for k,v in vars(config).items() if k.isupper() and isinstance(v,(str,int,float,bool,list,tuple,type(None)))}
manifest={'batch_id':'micro_threshold','scenario':{'name':'micro','credit_limit':100000,'p_o':10.},
          'source_sha256':{'config.py':__import__('hashlib').sha256((directory/'c/config.py').read_bytes()).hexdigest()},
          'data_sha256':'isolated_micro','configuration':cfg,'model_profile':config.wom_model_profile(),
          **config.wom_model_profile(),'financing':{'funding_timing_version':'lease_upfront_no_interest_v1',
             'loan_annual_interest_rate':0.,'loan_periods_per_year':4,'loan_period_interest_rate':0.,'gamma':.99}}
trainer.experiment_identity=helper['experiment_identity'](manifest)
trainer._remember_best_policy(records,1,'micro_threshold')
with (directory/'micro_best_policy.pkl').open('rb') as f:saved=pickle.load(f)
helper['verify_model_checkpoint'](saved,manifest)
wrong=copy.deepcopy(manifest);wrong['configuration']['LAMBDA_1']+=1
try:helper['verify_model_checkpoint'](saved,wrong)
except ValueError:pass
else:raise AssertionError('cross-threshold checkpoint accepted')
(directory/'passed.json').write_text(json.dumps({'threshold':threshold,'quarters':3,'nonzero_demand':True,
 'MILP_LP_rollout_residual_financing_WOM_and_checkpoint_identity':True}),encoding='utf-8')
'''


class ThresholdMicroTests(unittest.TestCase):
    def test_five_isolated_real_micro_cases(self):
        for percent in (75,80,85,90,95):
            with self.subTest(threshold=percent),tempfile.TemporaryDirectory() as temporary:
                directory=Path(temporary);code=directory/'c';code.mkdir()
                for name in ('config.py','model.py','network.py','adp_trainer.py','demand.py','funding.py','load_data.py','value_function.py','profit_reporting.py'):
                    source=Path(launcher._base.BASELINE_BATCH,'c',name)
                    (code/name).write_bytes(launcher.adapted_config(source.read_bytes()) if name=='config.py' else source.read_bytes())
                with (code/'config.py').open('a',encoding='utf-8') as f:
                    f.write('\n# Isolated validation only: never part of a scientific batch.\n'
                            'N_REGIONS=2\nT_PERIODS=5\nN_STAGES=3\nE_GIVE=[100000]*3\n'
                            'ROLLOUT_STAGE_MAX_FLEET=ROLLOUT_STAGE_MAX_FLEET[:2]\n'
                            'ROLLOUT_STAGE_STEPS=ROLLOUT_STAGE_STEPS[:2]\nROLLOUT_TIME_LIMIT=5\nROLLOUT_MIP_GAP=0\n')
                env=launcher.child_environment({'threshold_percent':percent,'credit_limit':100000,'wom_feedback_enabled':True})
                env['ADP_GUROBI_THREADS']='1'
                result=subprocess.run([sys.executable,'-B','-c',textwrap.dedent(MICRO),str(directory),
                                       str(Path(launcher._base.BASELINE_BATCH,'t/run_baseline_budgeted.py'))],
                                      cwd=directory,env=env,capture_output=True,text=True,encoding='utf-8',timeout=90)
                self.assertEqual(result.returncode,0,result.stdout+result.stderr)
                self.assertEqual(json.loads((directory/'passed.json').read_text('utf-8'))['threshold'],percent)


if __name__=='__main__':unittest.main()
