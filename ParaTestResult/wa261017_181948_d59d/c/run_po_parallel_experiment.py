"""Four isolated rival-price ADP scenarios, one 5000-wan credit and frozen algorithm.

This controller imports no optimizer. All training is in fresh scenario processes.
"""
from __future__ import annotations
import argparse
import contextlib
import datetime as dt
import math
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from profit_reporting import report_discounted_profit
import psutil
import run_capital_parallel_experiment as reference
from fixed_capital_common import ExperimentLock, fs_path, read_json, write_json, sha256 as digest, write_csv

ROOT=Path(__file__).resolve().parent
OUTPUT_ROOT=ROOT/'standard_experiment/po_parallel_experiment'
PROJECT_PYTHON=Path(r'C:\Users\RESEARCHER\anaconda3\envs\myenv3-gurobi13-python311\python.exe')
CREDIT_LIMIT=50_000_000
SCENARIOS=[('po_6',6.),('po_8',8.),('po_12',12.),('po_14',14.)]
THREADS_PER_SCENARIO=6
POLL_SECONDS=1.
CHINA_TZ=dt.timezone(dt.timedelta(hours=8))
RESEARCH_FILES=['config.py','funding.py','model.py','demand.py','network.py','load_data.py','value_function.py','adp_trainer.py']
TOOL_SOURCES={'run_baseline_budgeted.py':'scripts/run_baseline_budgeted.py',
 'analyze_po_parallel_experiment.py':'scripts/analyze_po_parallel_experiment.py',
 'baseline_analysis_reference.py':'scripts/analyze_baseline_run.py',
 'export_adp_prices.py':'scripts/export_po_adp_prices.py',
 'plot_adp_demand_weighted_prices.py':'scripts/plot_po_adp_demand_weighted_prices.py'}
now=reference.now
resolve_python=reference.resolve_python
child_flags=reference.child_flags
license_probe=reference.license_probe
validate_selected_financing=reference.validate_selected_financing


def publish_progress(path,payload):
    try:
        write_json(path,payload)
        return True
    except OSError as error:
        print(f'[control] status publication failed: {error}; retaining healthy child handles',flush=True)
        return False


def child_environment(credit,run_dir=None,*,p_o):
    if credit!=CREDIT_LIMIT or p_o not in [v for _,v in SCENARIOS]:
        raise ValueError('Only four authorized 5000-wan rival-price scenarios are supported')
    env=os.environ.copy()
    for key in ('ADP_OUTPUT_DIR','ADP_FILE_PREFIX','IIS_OUTPUT_DIR'):
        env.pop(key,None)
    env.update(ADP_CREDIT_LIMIT=str(credit),P_O=str(p_o),ADP_GUROBI_THREADS=str(THREADS_PER_SCENARIO),
     ADP_VERBOSE_INFEASIBLE_SKIP='0',PYTHONUTF8='1',PYTHONIOENCODING='utf-8',
     PYTHONDONTWRITEBYTECODE='1',PYTHONUNBUFFERED='1')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
        env[key]='1'
    if run_dir is not None:
        env.update(ADP_OUTPUT_DIR=str(run_dir),ADP_FILE_PREFIX='adp',IIS_OUTPUT_DIR=str(Path(run_dir)/'iis'))
    return env


def frozen_config(source_dir,p_o):
    keys=('ADP_CREDIT_LIMIT','P_O','ADP_GUROBI_THREADS','ADP_OUTPUT_DIR','ADP_FILE_PREFIX','IIS_OUTPUT_DIR')
    previous={key:os.environ.get(key) for key in keys}
    env=child_environment(CREDIT_LIMIT,p_o=p_o)
    try:
        for key in keys:
            if key in env:os.environ[key]=env[key]
            else:os.environ.pop(key,None)
        values=runpy.run_path(str(fs_path(Path(source_dir)/'config.py')))
    finally:
        for key,value in previous.items():
            if value is None:os.environ.pop(key,None)
            else:os.environ[key]=value
    required={'ADP_ENABLED':True,'N_STAGES':12,'GUROBI_THREADS':6,'ADP_CREDIT_LIMIT':CREDIT_LIMIT,
     'P_O':p_o,'GAMMA':.99,'LOAN_ANNUAL_INTEREST_RATE':0.,'LOAN_PERIODS_PER_YEAR':4,
     'LOAN_PERIOD_INTEREST_RATE':0.,'FUNDING_TIMING_VERSION':'lease_upfront_no_interest_v1',
     'PROFIT_REPORTING_VERSION':'undiscounted_stage_sum_v1'}
    if any(values.get(k)!=v for k,v in required.items()):raise ValueError('Frozen research parameters differ from authorization')
    return {k:v for k,v in values.items() if k.isupper() and isinstance(v,(str,int,float,bool,list,tuple,type(None)))}


def check_previous_workers(output_root):
    for path in fs_path(output_root).glob('batches/*/po_*/scenario.lock'):
        with ExperimentLock(path):pass


def verify_frozen_batch(batch,plan):
    batch=Path(batch).resolve()
    if plan['batch_id']!=batch.name or Path(plan['batch_directory']).resolve()!=batch:
        raise ValueError('Batch identity/path mismatch')
    source=Path(plan['source_dir']).resolve()
    if not source.is_relative_to(batch):raise ValueError('Frozen source escaped batch')
    for name,wanted in plan['source_sha256'].items():
        file=(source/name).resolve()
        if not file.is_relative_to(source) or digest(file)!=wanted:raise ValueError('Frozen source changed: '+name)
    if digest(plan['data_file'])!=plan['data_sha256'] or not Path(plan['data_file']).resolve().is_relative_to(batch):raise ValueError('Frozen data changed/escaped')
    for name,wanted in plan.get('tools_sha256',{}).items():
        file=(batch/'tool_snapshot'/name).resolve()
        if not file.is_relative_to(batch/'tool_snapshot') or digest(file)!=wanted:raise ValueError('Frozen tool changed/escaped: '+name)
    for name,wanted in plan.get('dependencies_sha256',{}).items():
        file=(batch/name).resolve()
        if not file.is_relative_to(batch) or digest(file)!=wanted:raise ValueError('Frozen dependency changed/escaped')
    cases=plan['scenarios']
    if [(x['name'],x['p_o']) for x in cases]!=SCENARIOS or any(x['credit_limit']!=CREDIT_LIMIT for x in cases):raise ValueError('Unauthorized scenario set')
    baseline=None
    for case in cases:
        cfg=case['configuration']
        if cfg!=plan['scenario_configuration'][case['name']] or cfg['P_O']!=case['p_o'] or cfg['ADP_CREDIT_LIMIT']!=CREDIT_LIMIT:raise ValueError('Scenario configuration mismatch')
        comparable={k:v for k,v in cfg.items() if k!='P_O'}
        if baseline is not None and comparable!=baseline:raise ValueError('Research settings differ beyond rival price')
        baseline=comparable
    if plan['time_budget'] is not None:raise ValueError('Unauthorized overall time limit')


def research_reference():
    directory=ROOT/'standard_experiment/capital_parallel_experiment/batches/run_20261012_033024_d8f193'
    saved=read_json(directory/'batch_manifest.json')
    if read_json(directory/'batch_state.json')['status']!='completed':raise ValueError('Historical ADP reference is not completed')
    for name in RESEARCH_FILES:
        wanted=saved['source_sha256'][name]
        if digest(Path(saved['source_dir'])/name)!=wanted:raise ValueError('Historical research core changed: '+name)
    if digest(ROOT/'data/real_data.npz')!=saved['data_sha256'] or digest(saved['data_file'])!=saved['data_sha256']:raise ValueError('Research data changed')
    return {'directory':str(directory),'manifest_sha256':digest(directory/'batch_manifest.json'),'research_sha256':{name:saved['source_sha256'][name] for name in RESEARCH_FILES},'data_sha256':saved['data_sha256'],
     'same_research_core':all(digest(ROOT/name)==saved['source_sha256'][name] for name in RESEARCH_FILES),
     'comparison_note':'Historical interest-bearing reference only; new experiments use zero interest and stage-profit sums.'}


def prepare_batch(output_root,python):
    output_root=Path(output_root).resolve()
    authenticated_reference=research_reference()
    identifier=dt.datetime.now(CHINA_TZ).strftime('run_%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:6]
    batch=output_root/'batches'/identifier
    for rel in ('code_snapshot','data_snapshot','tool_snapshot'):fs_path(batch/rel).mkdir(parents=True,exist_ok=False)
    code=batch/'code_snapshot';hashes={}
    for path in sorted(ROOT.glob('*.py')):
        before=digest(path);shutil.copy2(fs_path(path),fs_path(code/path.name))
        if digest(path)!=before or digest(code/path.name)!=before:raise RuntimeError('Source changed during freeze')
        hashes[path.name]=before
    data=ROOT/'data/real_data.npz';data_hash=digest(data)
    frozen_data=batch/'data_snapshot/real_data.npz';shutil.copy2(fs_path(data),fs_path(frozen_data))
    if digest(data)!=data_hash or digest(frozen_data)!=data_hash:raise RuntimeError('Data changed during freeze')
    tool_hashes={}
    for name,relative in TOOL_SOURCES.items():
        path=ROOT/relative;before=digest(path);shutil.copy2(fs_path(path),fs_path(batch/'tool_snapshot'/name))
        if digest(path)!=before or digest(batch/'tool_snapshot'/name)!=before:raise RuntimeError('Tool changed during freeze')
        tool_hashes[name]=before
    configs={name:frozen_config(code,po) for name,po in SCENARIOS};configuration=configs[SCENARIOS[0][0]]
    financing={k:configuration[v] for k,v in {'funding_timing_version':'FUNDING_TIMING_VERSION','loan_annual_interest_rate':'LOAN_ANNUAL_INTEREST_RATE',
     'loan_periods_per_year':'LOAN_PERIODS_PER_YEAR','loan_period_interest_rate':'LOAN_PERIOD_INTEREST_RATE','gamma':'GAMMA'}.items()}
    plan={'schema_version':1,'batch_id':identifier,'batch_directory':str(batch),'output_root':str(output_root),'prepared_at_utc':now(),'status':'prepared',
     'python_executable':str(python),'source_dir':str(code),'source_sha256':hashes,'data_file':str(frozen_data),'data_sha256':data_hash,
     'worker_script':str(batch/'tool_snapshot/run_baseline_budgeted.py'),'runner_sha256':tool_hashes['run_baseline_budgeted.py'],
     'launcher_script':str(code/'run_po_parallel_experiment.py'),'tools_sha256':tool_hashes,
     'dependencies_sha256':{'tool_snapshot/baseline_analysis_reference.py':tool_hashes['baseline_analysis_reference.py']},
     'configuration':configuration,'scenario_configuration':configs,'financing':financing,
     'resources':{'logical_cpu_count':os.cpu_count(),'available_RAM_GiB':psutil.virtual_memory().available/2**30,'total_RAM_GiB':psutil.virtual_memory().total/2**30,
      'simultaneous_scenarios':4,'gurobi_threads_per_scenario':6,'blas_threads_per_scenario':1},
     'scenarios':[{'name':name,'credit_limit':CREDIT_LIMIT,'p_o':po,'configuration':configs[name]} for name,po in SCENARIOS],
     'time_budget':None,'selection_objective':'stage_profit_sum','profit_reporting_version':configuration.get('PROFIT_REPORTING_VERSION'),
     'algorithm_note':'Same frozen zero-interest financing and training within this batch; only rival price differs.',
     'historical_po10_is_same_credit_control':False,'no_checkpoint_or_greedy_seed_reuse':True,'research_reference':authenticated_reference,
     'start_after_fixed_batch':str(ROOT/'standard_experiment/fixed_capital_7000/batches/run_20261012_205610_e4e7d7'),
     'prerequisite_fixed_manifest_sha256':'9bcbefafe9d9346c99d5222404f5e94dd22b3e129346f03069d1e69a60453307'}
    write_json(batch/'batch_manifest.json',plan);verify_frozen_batch(batch,plan)
    write_json(output_root/'latest_batch.json',{'batch_id':identifier,'batch_directory':str(batch),'status':'prepared'})
    return batch,plan


def run_preflight(batch,plan):
    probes=batch/'preflight';fs_path(probes).mkdir(exist_ok=False)
    jobs=[];results={};reason=None
    try:
        for scenario in plan['scenarios']:
            log=fs_path(probes/(scenario['name']+'.log')).open('x',encoding='utf-8')
            try:
                child=subprocess.Popen([plan['python_executable'],'-u','-B',str(fs_path(plan['launcher_script'])),'--license-probe','--probe-dir',str(probes),
                 '--probe-slot',scenario['name'],'--data-file',plan['data_file']],cwd=str(fs_path(batch)),env=child_environment(CREDIT_LIMIT,p_o=scenario['p_o']),
                 stdout=log,stderr=subprocess.STDOUT,creationflags=child_flags())
            except Exception:log.close();raise
            jobs.append((child,log,scenario['name']))
        deadline=time.monotonic()+60
        while len(results)<len(jobs):
            for child,_,name in jobs:
                result=read_json(probes/(name+'.json'))
                if result:
                    if result['status']!='ready':raise RuntimeError('Scenario license/dependency preflight failed: '+name)
                    results[name]=result
                elif child.poll() is not None:raise RuntimeError('License probe exited without receipt')
            if time.monotonic()>deadline:raise TimeoutError('Four-environment license preflight timed out; no training started')
            time.sleep(.1)
        if any(child.poll() is not None for child,_,_ in jobs):raise RuntimeError('Four environments were not simultaneously held')
    except BaseException as error:reason=str(error);raise
    finally:
        fs_path(probes/'release').touch()
        for child,log,_ in jobs:
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.terminate();child.wait(timeout=10)
            log.close()
        if reason is None and any(child.returncode!=0 for child,_,_ in jobs):reason='License probe failed on release'
        write_json(batch/'preflight_result.json',{'status':'passed' if reason is None else 'failed','timestamp':now(),'error':reason,
         'four_simultaneous_environments':len(results)==4 and reason is None,'results':results,'ADP_training_started':False})
    if reason is not None:raise RuntimeError(reason)


def prepare_scenario(output_root,batch,plan,scenario):
    run=batch/scenario['name'];fs_path(run).mkdir(exist_ok=False)
    manifest={'schema_version':1,'run_id':plan['batch_id']+'_'+scenario['name'],'batch_id':plan['batch_id'],'prepared_at_utc':now(),
     'scenario':scenario,'configuration':scenario['configuration'],'source_dir':plan['source_dir'],'source_sha256':plan['source_sha256'],
     'data_file':plan['data_file'],'data_sha256':plan['data_sha256'],'financing':plan['financing'],'resources':plan['resources'],
     'soft_stop_utc':None,'hard_stop_utc':None,'delivery_deadline_utc':None,'file_prefix':'adp','python_executable':plan['python_executable'],
     'runner_sha256':plan['runner_sha256'],'worker_script':plan['worker_script']}
    write_json(run/'run_manifest.json',manifest)
    write_json(run/'run_state.json',{'status':'prepared','phase':'not_started','updated_at_utc':now()})
    return run


def verify_checkpoint_identity(best,manifest):
    case=manifest['scenario']
    if best.get('p_o')!=case['p_o'] or best.get('credit_limit')!=case['credit_limit'] or best.get('n_stages')!=12:raise ValueError('Checkpoint price/capital/horizon differs from this scenario')
    metric='stage_profit_sum' if manifest['financing']['loan_annual_interest_rate']==0 else 'undiscounted_net_profit_after_interest'
    finance={**manifest['financing'],'credit_limit':case['credit_limit'],'policy_selection_metric':metric,'principal_repayment':'none','credit_revolving':False}
    if best.get('financing')!=finance:raise ValueError('Checkpoint financing differs')
    records=best.get('stage_records',[])
    if len(records)!=12 or [getattr(x,'stage',-1) for x in records]!=list(range(12)):raise ValueError('Checkpoint is not complete twelve-quarter trajectory')
    profits=[getattr(x,'objective',float('nan')) for x in records]
    if not all(math.isfinite(x) for x in profits) or abs(sum(profits)-best['total_profit'])>.001:raise ValueError('Checkpoint profit differs from full trajectory')


def scenario_worker(run_dir,recover=False):
    run_dir=Path(run_dir).resolve();manifest=read_json(run_dir/'run_manifest.json')
    os.environ.update(child_environment(CREDIT_LIMIT,run_dir,p_o=manifest['scenario']['p_o']))
    worker=Path(manifest['worker_script'])
    if digest(worker)!=manifest['runner_sha256']:raise ValueError('Frozen worker changed')
    with ExperimentLock(run_dir/'scenario.lock'):
        helper=runpy.run_path(str(fs_path(worker)),run_name='po_worker_helpers')
        from types import SimpleNamespace
        args=SimpleNamespace(run_dir=run_dir,recovery_reason='worker_error_recovery')
        if recover:
            helper['load_engine'](run_dir)
            import pickle
            with fs_path(run_dir/'adp_best_policy.pkl').open('rb') as stream:best=pickle.load(stream)
            verify_checkpoint_identity(best,manifest)
            if fs_path(run_dir/'recovery').exists():raise FileExistsError('Preserving previous recovery; choose separate authenticated repair')
            helper['recover'](args);return 0
        return helper['worker'](args)


def request_stop(jobs):
    for job in jobs:
        if job['process'].poll() is None:write_json(job['run_dir']/'stop_requested.json',{'reason':'user_cancelled','timestamp':now()})


def try_recover(job,plan):
    run=job['run_dir'];state=read_json(run/'run_state.json',{})
    if state.get('has_complete_selected_policy') or not fs_path(run/'adp_best_policy.pkl').exists():return
    with fs_path(run/'recovery_stdout.log').open('x',encoding='utf-8') as log:
        child=subprocess.run([plan['python_executable'],'-u','-B',str(fs_path(plan['launcher_script'])),'--scenario-recover','--run-dir',str(run)],
         cwd=str(fs_path(run)),env=child_environment(CREDIT_LIMIT,run,p_o=job['p_o']),stdout=log,stderr=subprocess.STDOUT,creationflags=child_flags(),timeout=120)
    if child.returncode:raise RuntimeError('Checkpoint recovery export failed')


def _collect_result(job, plan):
    run_dir = job["run_dir"]
    state = read_json(run_dir / "run_state.json", {})
    payload = read_json(run_dir / "run_stage_records.json", {})
    selected = payload.get("final_selected") or []
    n_stages, gamma = plan["configuration"]["N_STAGES"], plan["financing"]["gamma"]
    legacy_discount = report_discounted_profit(plan)
    def complete_forward(entry):
        records = entry.get("stage_records", [])
        try:
            return (len(records) == n_stages and [x["stage"] for x in records] == list(range(n_stages))
                    and all(math.isfinite(float(x["objective"])) for x in records))
        except (KeyError, TypeError, ValueError):
            return False
    completed_train = [entry for entry in payload.get("forwards", [])
                       if entry.get("phase_label") == "train" and complete_forward(entry)]
    selection = payload.get("selection") or state.get("final_policy_selection") or {}
    status = "failed"
    if state.get("status") == "cancelled" or job.get("cancelled"):
        status = "cancelled"
    elif state.get("status") == "error_recovered":
        status = "failed_recovered"
    elif job["returncode"] == 0 and state.get("status") == "completed":
        status = "completed_ADP" if completed_train else "baseline_only"
    total, discounted, funding = None, None, {}
    integrity_error = None
    if selected:
        try:
            if len(selected) != n_stages or [x["stage"] for x in selected] != list(range(n_stages)):
                raise ValueError("选中策略不是完整且顺序正确的12季度记录")
            total = sum(record["objective"] for record in selected)
            if legacy_discount:
                discounted = sum(record["objective"] * gamma ** record["stage"] for record in selected)
            if not math.isfinite(total) or abs(total - selection["selected_total_profit"]) > .001:
                raise ValueError("策略总利润与原始逐期纯利润不一致")
            selected_dir = Path(state.get("selected_results_dir", run_dir))
            if not selected_dir.resolve().is_relative_to(run_dir.resolve()):
                raise ValueError("selected_results_dir越出本场景目录")
            funding = read_json(selected_dir / "adp_funding_summary.json", {})
            validate_selected_financing(selected, funding, job, plan)
        except Exception as exc:
            integrity_error = str(exc)
            status = "invalid_result"
            total, discounted, funding = None, None, {}
    elif status in ("completed_ADP", "baseline_only"):
        status = "invalid_result"
        integrity_error = "正常退出但没有完整最终策略"
    if status == "baseline_only" and selection.get("selected_phase") != "greedy_init":
        status = "invalid_result"
        integrity_error = "未记录成功训练前向，最终来源也不是完整贪心兜底"
    demand = sum(x["total_demand"] for x in selected) if selected and integrity_error is None else None
    served = sum(x["total_served"] for x in selected) if selected and integrity_error is None else None
    result = {"scenario": job["name"], "credit_limit_yuan": job["credit_limit"], "p_o": job["p_o"],
              "status": status, "worker_returncode": job["returncode"], "worker_status": state.get("status"),
              "successful_training_forwards": len(completed_train),
              "failed_forward_count": len(payload.get("failed_forwards", [])),
              "selected_iteration": selection.get("selected_iteration"), "selected_phase": selection.get("selected_phase"),
              "reevaluation_status": selection.get("reevaluation_status"),
              "has_complete_selected_policy": len(selected) == n_stages and integrity_error is None,
              "actual_total_profit_yuan": total,
              **({"discounted_total_profit_yuan": discounted} if legacy_discount else
                 {"profit_reporting_version": "undiscounted_stage_sum_v1", "profit_metric": "stage_profit_sum"}),
              "total_credit_draw_yuan": funding.get("total_draw"), "total_interest_yuan": funding.get("total_interest"),
              "final_cash_yuan": funding.get("final_cash"), "final_remaining_credit_yuan": funding.get("final_remaining_credit"),
              "outstanding_principal_yuan": funding.get("outstanding_principal"),
              "first_quarter_fleet": selected[0].get("fleet_size") if selected and isinstance(selected[0], dict) else None,
              "final_quarter_fleet": selected[-1].get("fleet_size") if selected and isinstance(selected[-1], dict) else None,
              "weighted_service_rate": served / demand if demand else None,
              "loan_annual_interest_rate": plan["financing"]["loan_annual_interest_rate"], "value_function_gamma": gamma,
              "gurobi_threads": THREADS_PER_SCENARIO, "elapsed_seconds": state.get("elapsed_seconds"),
              "solve_count": state.get("solve_count"), "integrity_error": integrity_error,
              "run_directory": str(run_dir)}
    write_json(run_dir / "scenario_result.json", {**result, "training_stop": state.get("training_stop_diagnostic"),
               "failed_forwards": payload.get("failed_forwards", []), "financing": plan["financing"],
               "representative_day_counts_not_three_year_totals": True,
               "proxy_objective_not_actual_profit": True, "global_optimum_or_Bellman_convergence_claimed": False})
    if len(selected) == n_stages and integrity_error is None:
        quarter_rows = [{"scenario": job["name"], "credit_limit_yuan": job["credit_limit"],
                         "p_o": job["p_o"], "quarter": record["stage"] + 1,
                         **({"discounted_profit_yuan": record["objective"] * gamma ** record["stage"]} if legacy_discount else {}),
                         **record} for record in selected]
        columns = list(dict.fromkeys(key for row in quarter_rows for key in row))
        write_csv(run_dir / "final_quarterly_metrics.csv", quarter_rows, columns)
    training_rows = [{"iteration": entry["iteration"],
                      "actual_total_profit_yuan": sum(x["objective"] for x in entry["stage_records"]),
                      **({"discounted_total_profit_yuan": sum(x["objective"] * gamma ** x["stage"] for x in entry["stage_records"])} if legacy_discount else {}),
                      "selected_source": entry["iteration"] == selection.get("selected_iteration") and selection.get("selected_phase") == "train"}
                     for entry in completed_train]
    write_csv(run_dir / "training_iterations.csv", training_rows,
              ["iteration", "actual_total_profit_yuan"] + (["discounted_total_profit_yuan"] if legacy_discount else []) + ["selected_source"])
    return result


def load_verified_checkpoint(run_dir,manifest):
    import importlib.util
    path=Path(manifest['worker_script']).parent/'export_adp_prices.py'
    spec=importlib.util.spec_from_file_location('_po_checkpoint_reader',fs_path(path))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    with fs_path(Path(run_dir)/'adp_best_policy.pkl').open('rb') as stream:best=module.HistoricalUnpickler(stream).load()
    verify_checkpoint_identity(best,manifest)
    return best


def collect_result(job,plan):
    run=job['run_dir'];manifest=read_json(run/'run_manifest.json')
    if manifest['scenario']['p_o']!=job['p_o'] or manifest['scenario']['credit_limit']!=CREDIT_LIMIT:raise ValueError('Saved result scenario identity mismatch')
    if fs_path(run/'adp_best_policy.pkl').exists():
        best=load_verified_checkpoint(run,manifest)
        state=read_json(run/'run_state.json',{})
        payload=read_json(run/'run_stage_records.json',{})
        selection=payload.get('selection') or state.get('final_policy_selection') or {}
        if selection and (best['iteration']!=selection['selected_iteration'] or best['phase_label']!=selection['selected_phase']):raise ValueError('Checkpoint does not match formal selected source')
    return _collect_result(job,plan)



def run_scenarios(output_root,batch,plan):
    jobs=[];results=[];cancelled=False
    for scenario in plan['scenarios']:
        log=None
        try:
            run=prepare_scenario(output_root,batch,plan,scenario)
            log=fs_path(run/'run_stdout.log').open('x',encoding='utf-8')
            command=[plan['python_executable'],'-u','-B',str(fs_path(plan['launcher_script'])),'--scenario-worker','--run-dir',str(run)]
            child=subprocess.Popen(command,cwd=str(fs_path(run)),env=child_environment(CREDIT_LIMIT,run,p_o=scenario['p_o']),stdout=log,stderr=subprocess.STDOUT,creationflags=child_flags())
        except OSError as error:
            if log:log.close()
            results.append({'scenario':scenario['name'],'p_o':scenario['p_o'],'credit_limit_yuan':CREDIT_LIMIT,'status':'launch_failed','error':str(error)})
            continue
        job={**scenario,'run_dir':run,'process':child,'log':log};jobs.append(job)
        info={'pid':child.pid,'parent_pid':os.getpid(),'command':command,'create_time':None,'batch_id':plan['batch_id'],'started_at_utc':now()}
        try:
            proc=psutil.Process(child.pid);info.update(create_time=proc.create_time(),command=proc.cmdline(),identity_verified=True)
        except psutil.Error as error:info.update(identity_verified=False,identity_read_error=str(error))
        publish_progress(run/'process_identity.json',info)
        print(f"Started {scenario['name']}: po={scenario['p_o']}, credit={CREDIT_LIMIT}, PID={child.pid}",flush=True)
    publish_progress(batch/'batch_state.json',{'status':'running','started_at_utc':now(),'jobs':[{'name':j['name'],'pid':j['process'].pid,'run_directory':str(j['run_dir'])} for j in jobs]})
    try:
        while any(job['process'].poll() is None for job in jobs):time.sleep(POLL_SECONDS)
    except KeyboardInterrupt:
        cancelled=True;request_stop(jobs)
    for job in jobs:
        job['returncode']=job['process'].wait();job['cancelled']=cancelled;job['log'].close()
        try:
            try_recover(job,plan);result=collect_result(job,plan)
        except Exception:
            result={'scenario':job['name'],'p_o':job['p_o'],'credit_limit_yuan':CREDIT_LIMIT,'status':'export_failed','run_directory':str(job['run_dir']),'error':traceback.format_exc()}
            publish_progress(job['run_dir']/'scenario_result_error.json',result)
        results.append(result)
    if results:
        columns=list(dict.fromkeys(k for row in results for k in row))
        write_csv(batch/'po_parallel_summary.csv',results,columns);write_json(batch/'po_parallel_summary.json',results)
    success=len(results)==4 and all(x['status']=='completed_ADP' for x in results)
    status='completed' if success else 'cancelled' if cancelled else 'completed_with_failures'
    write_json(batch/'batch_state.json',{'status':status,'finished_at_utc':now(),'results':results})
    return 0 if success else 130 if cancelled else 1


def postprocess(batch,plan):
    price_states=[]
    for scenario in plan['scenarios']:
        run=batch/scenario['name'];result=read_json(run/'scenario_result.json',{})
        if not result.get('has_complete_selected_policy'):
            price_states.append({'scenario':scenario['name'],'p_o':scenario['p_o'],'status':'no_complete_selected_policy'});continue
        output=run/'price_export';plots=run/'demand_weighted_price_plots'
        try:
            with fs_path(run/'price_export_stdout.log').open('a',encoding='utf-8') as log:
                env=child_environment(CREDIT_LIMIT,run,p_o=scenario['p_o'])
                export=subprocess.run([plan['python_executable'],'-u','-B',str(fs_path(batch/'tool_snapshot/export_adp_prices.py')),'--run-dir',str(run),'--output-dir',str(output)],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=child_flags())
                if export.returncode:raise RuntimeError('Read-only complete price export failed')
                plot=subprocess.run([plan['python_executable'],'-u','-B',str(fs_path(batch/'tool_snapshot/plot_adp_demand_weighted_prices.py')),'--input-dir',str(output),'--output-dir',str(plots)],env=env,stdout=log,stderr=subprocess.STDOUT,creationflags=child_flags())
                if plot.returncode:raise RuntimeError('Read-only demand-weighted plots failed')
            price_states.append({'scenario':scenario['name'],'p_o':scenario['p_o'],'status':'completed','price_export':str(output),'plots':str(plots)})
        except Exception as error:
            price_states.append({'scenario':scenario['name'],'p_o':scenario['p_o'],'status':'failed_preserved','error':str(error),'price_export':str(output),'plots':str(plots)})
    write_json(batch/'price_delivery_state.json',{'updated_at_utc':now(),'scenarios':price_states,'no_solver_called':True})
    with fs_path(batch/'analysis_stdout.log').open('a',encoding='utf-8') as log:
        child=subprocess.run([plan['python_executable'],'-u','-B',str(fs_path(batch/'tool_snapshot/analyze_po_parallel_experiment.py')),
         '--batch-dir',str(batch),'--output-dir',str(batch/'analysis')],stdout=log,stderr=subprocess.STDOUT,creationflags=child_flags(),env=child_environment(CREDIT_LIMIT,p_o=6.))
    state=read_json(batch/'batch_state.json',{});state['analysis_returncode']=child.returncode
    state['analysis_directory']=str(batch/'analysis');state['updated_at_utc']=now();write_json(batch/'batch_state.json',state)
    return child.returncode


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python',type=Path);parser.add_argument('--prepare-only',action='store_true');parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--resume-batch',type=Path);parser.add_argument('--scenario-worker',action='store_true');parser.add_argument('--scenario-recover',action='store_true')
    parser.add_argument('--run-dir',type=Path);parser.add_argument('--license-probe',action='store_true');parser.add_argument('--probe-dir',type=Path);parser.add_argument('--probe-slot');parser.add_argument('--data-file',type=Path)
    args=parser.parse_args()
    if hasattr(sys.stdout,'reconfigure'):sys.stdout.reconfigure(encoding='utf-8',errors='replace')
    if args.license_probe:return license_probe(args)
    if args.scenario_worker or args.scenario_recover:return scenario_worker(args.run_dir,recover=args.scenario_recover)
    output=OUTPUT_ROOT
    if args.resume_batch:
        if args.python or args.prepare_only:raise ValueError('Resume must preserve frozen parameters')
        batch=args.resume_batch.resolve();plan=read_json(batch/'batch_manifest.json');output=Path(plan['output_root'])
    fs_path(output).mkdir(parents=True,exist_ok=True)
    with ExperimentLock(output/'experiment.lock'):
        check_previous_workers(output)
        if args.resume_batch:
            verify_frozen_batch(batch,plan)
            if fs_path(batch/'process_identity.json').exists():raise RuntimeError('A process identity already exists; inspect existing run instead of rerunning')
        else:batch,plan=prepare_batch(output,resolve_python(args.python))
        if args.prepare_only:print(str(batch),flush=True);return 0
        prerequisite=plan.get('start_after_fixed_batch')
        if prerequisite and not args.preflight_only:
            fixed=Path(prerequisite)
            if digest(fixed/'batch_manifest.json')!=plan['prerequisite_fixed_manifest_sha256']:raise ValueError('Fixed prerequisite identity changed')
            fixed_state=read_json(fixed/'batch_state.json',{})
            if fixed_state.get('status')!='completed' or fixed_state.get('analysis_returncode')!=0:raise RuntimeError('Waiting for the authorized fixed experiment and its successful analysis; no ADP started')
        proc=psutil.Process();write_json(batch/'process_identity.json',{'pid':proc.pid,'create_time':proc.create_time(),'command':proc.cmdline(),'batch_id':plan['batch_id']})
        if os.name=='nt':
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        with ExperimentLock(batch/'batch.lock'):
            run_preflight(batch,plan)
            if args.preflight_only:return 0
            code=run_scenarios(output,batch,plan)
            analysis_code=postprocess(batch,plan)
            state=read_json(batch/'batch_state.json',{})
            write_json(output/'latest_batch.json',{'batch_id':plan['batch_id'],'batch_directory':str(batch),'status':state['status'],'analysis_returncode':analysis_code})
            return code or analysis_code


if __name__=='__main__':raise SystemExit(main())
