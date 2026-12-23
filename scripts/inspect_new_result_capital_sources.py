"""Inspect existing completed capital source records only; no solver/pickle/ledger parse."""
from pathlib import Path
import csv, datetime, hashlib, json, math, zipfile

ROOT=Path(__file__).resolve().parents[1]
B=ROOT/'ParaTestResult/as261018_230205_a9d4'
A=B/'analysis_verified_six_20261020_v2'
checks=[]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for v in iter(lambda:f.read(1024*1024),b''):h.update(v)
    return h.hexdigest()
def rd(p):return json.loads(Path(p).read_text('utf-8-sig'))
def fp(p):return {'path':str(Path(p).resolve()),'sha256':sha(p),'bytes':Path(p).stat().st_size}
def cr(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def ck(k,v):
    checks.append({'name':k,'passed':bool(v)})
    if not v:raise AssertionError(k)

manifest=rd(B/'batch_manifest.json')
ck('old_formal_manifest',sha(B/'batch_manifest.json')=='a67860b7d208ba4b8e02e7d2fb982513c9b2949b4402e53e06e32210cd165b86')
accept=rd(A/'final_acceptance.json');dm=rd(A/'delivery_manifest.json');audit=rd(A/'delivery_audit.json')
ck('final_v2_passed',accept['passed'])
ck('final_manifest_bound',sha(A/'delivery_manifest.json')==accept['delivery_manifest']['sha256'])
for rel,h in dm['files'].items():ck('delivery_hash:'+rel,sha(A/rel)==h)
for p,h in audit['source_fingerprints'].items():ck('original_source_hash:'+p,sha(p)==h)
for rel,h in manifest['source_sha256'].items():ck('frozen_code_hash:'+rel,sha(B/'c'/rel)==h)
metrics=cr(A/'scenario_metrics_verified.csv');q=cr(A/'quarterly_metrics_verified.csv');annual=cr(A/'annual_metrics_verified.csv');nt=cr(A/'new_training_iterations_verified.csv');rt=cr(A/'reference_training_iterations_verified.csv')
ck('seven_capital_points',len(metrics)==7 and sorted(int(r['credit_limit_yuan']) for r in metrics)==[5000000,10000000,15000000,20000000,25000000,30000000,50000000])
ck('verified_rows',len(q)==84 and len(annual)==21 and len(nt)==78 and len(rt)==13)
casefiles=['adp_best_policy.pkl','run_stage_records.json','run_manifest.json','scenario_result.json','adp_policy_selection.json','adp_funding_summary.json','adp_financing_config.json','adp_model_variant.json','final_quarterly_metrics.csv','training_iterations.csv','adp_rollout_all_stages.csv','adp_rollout_training_diagnostics.json','adp_value_functions.txt','adp_value_functions_final.txt','adp_training_log.xlsx','run_state.json','run_stdout.log','solve_calls.jsonl','selected_capsules/index.json']
scenes=[]
for r in sorted(metrics,key=lambda x:int(x['credit_limit_yuan'])):
    name=r['scenario'];run=Path(r['source_run_directory']);raw=rd(run/'run_stage_records.json');rm=rd(run/'run_manifest.json');sr=rd(run/'scenario_result.json');idx=rd(run/'selected_capsules/index.json')
    ck(name+':same_frozen24',rm['source_sha256']==manifest['source_sha256'])
    ck(name+':same_data',rm['data_sha256']==manifest['data_sha256'])
    ck(name+':zero_interest',rm['financing']['loan_annual_interest_rate']==0)
    ck(name+':actual_scene_credit',int(r['credit_limit_yuan'])==int(rm['scenario']['credit_limit']))
    ck(name+':completed13',sr['status']=='completed_ADP' and sr['successful_training_forwards']==13)
    selected=raw['final_selected'];total=sum(x['objective'] for x in selected)
    ck(name+':ordered12_selected',[x['stage'] for x in selected]==list(range(12)))
    ck(name+':profit_sum_with_fp_tolerance',math.isclose(total,float(r['actual_total_profit_yuan']),rel_tol=0,abs_tol=2e-5))
    ck(name+':profit_selection_exact',raw['selection']['selected_total_profit']==float(r['actual_total_profit_yuan']))
    ck(name+':best_hash',sha(run/'adp_best_policy.pkl')==r['selected_checkpoint_sha256'])
    ck(name+':capsule_selection',idx['selected_iteration']==int(r['selected_iteration']) and idx['selected_phase']=='train' and idx['selected_total_profit']==float(r['actual_total_profit_yuan']))
    train=[x for x in raw['forwards'] if x['phase_label']=='train'];greedy=[x for x in raw['forwards'] if x['phase_label']=='greedy_init']
    ck(name+':train13_raw',[x['iteration'] for x in train]==list(range(1,14)))
    ck(name+':one_complete_greedy',len(greedy)==1 and greedy[0]['iteration']==0 and [x['stage'] for x in greedy[0]['stage_records']]==list(range(12)))
    cap=[]
    for x in idx['stages']:
        p=run/x['capsule_file'];ck(name+':capsule_hash:'+str(x['stage']),sha(p)==x['sha256']);cap.append(fp(p))
    with zipfile.ZipFile(run/idx['stages'][0]['capsule_file']) as z:arrays=z.namelist()
    scenes.append(dict(scenario=name,credit_limit_yuan=int(r['credit_limit_yuan']),p_o=10,source_run_directory=str(run),source_batch_id='wa261017_181948_d59d' if name=='capital_3000' else B.name,source_case_id='ao' if name=='capital_3000' else name,role='read_only_reference_shared_with_experiment_1_2' if name=='capital_3000' else ('new_50m_price10_baseline_shared_with_experiment_4' if name=='po_10' else 'new_capital_sensitivity'),selected_phase='train',selected_iteration=int(r['selected_iteration']),complete_train_count=13,actual_total_profit_yuan=float(r['actual_total_profit_yuan']),last_train_profit_yuan=float(r['last_train_profit_yuan']),max_train_drawdown_yuan=float(r['max_train_drawdown_yuan']),cost_accounting_complete=(r['cost_accounting_complete']=='True'),metrics_original_strings=r,selected_raw_json_path='final_selected',greedy=dict(source='forwards phase_label=greedy_init iteration=0',quarter_count=12,actual_total_profit_yuan=greedy[0]['total_profit'],matrices_available_in_this_source=False,wall_time_zero_is_placeholder=True,not_extra_experiment=True),files=[fp(run/x) for x in casefiles],selected_capsules=cap,NPZ_arrays=arrays))

plan=dict(passed=True,target='New_Result/experiment_3',generated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope=dict(recommended_funding_points_wanyuan=[500,1000,1500,2000,2500,3000,5000],new_scenes=6,read_only_reference_scenes=1,all_selected_strategies_completed=True,original_ten_queue_scope_partial=True,do_not_import_original_prepared_four_price_dirs=True),source_batch_manifest=fp(B/'batch_manifest.json'),canonical_verified_delivery_directory=str(A),canonical_verified_files=[fp(p) for p in A.iterdir() if p.is_file()],scenes=scenes,schemas=dict(quarterly=list(q[0]),annual=list(annual[0]),scenario=list(metrics[0]),training=list(nt[0])),row_counts=dict(summary=7,quarterly=84,annual=21,train_new=78,train_reference=13,total_train=91),code_and_data=dict(scientific_source_file_count=len(manifest['source_sha256']),all_7_same_scientific_source_hashes=True,data_sha256=manifest['data_sha256'],zero_interest=True,financing_profile=manifest['financing'],prices_all_10=True,profile='wom_feedback_on_v1',GAMMA=.99,N_ADP_ITER_cap=30,scene_override_warning='configuration.ADP_CREDIT_LIMIT=30000000 is module default; actual credit is run_manifest.scenario.credit_limit.'),capital2500_cost_gap=audit['known_cost_gaps'],original_cost_correction_evidence=rd(A/'cost_correction_evidence.json'),cost_totals_do_not_rescan_ledger=cr(A/'cost_scope_verified.csv'),cost_scope_notes=['22439 unique visible IDs vs22437 literal started lines vs22439 entry-attempt counts are different saved measures.','Six-new totals include po_10 once. Display of po_10 or AO in another experiment adds no solve costs.','3803/3917 lack started but have terminal; v2 corrects two returns/9.173 wall seconds/4.657 available Runtime seconds omitted originally.','3916 terminal missing: unknown outcome/time, never fill0/infer from CSV/repair raw/claim current solver in flight.','Three append PermissionError retained; occupant/root cause unknown. Research strategy completed, cost completeness false.','LP Runtime missing remains missing; stage quality subsets not additional costs; wall/Runtime/batch elapsed not summed.'],reuse_old_scripts=dict(layout_only=['scripts/build_result_tables.py monetary conversion/display3/schema/dictionary conventions','scripts/archive_result_sources.py byte-preserving ZIP/hash conventions'],do_not_run_old_entry_points=['Old Result is3% interest and includes time_budget partial2000 and mixed-capital price comparisons; do not copy old numbers to this zero-interest batch.','scripts/result_adp_extract.py generic full extraction may deserialize best pickle via helper; use final_selected JSON + selected_capsules NPZ.','scripts/archive_result_sources.py hardcodes old Result directories; adapt new isolated mapping.']),recommended_output=dict(summary='scenario_metrics_verified.csv7exact rows,3000 reference and50mshared baseline labeled',quarterly='quarterly_metrics_verified.csv84exact rows',annual='annual_metrics_verified.csv21exact rows',training='new_training_iterations_verified.csv78 + reference_training_iterations_verified.csv13 =91',capital_curve='capital_curve_verified.csv alone only6rows, excludes series=price po_10. For7funding points construct from scenario_metrics7.',source_archive='7 original run directories plus shared frozen c/t sources and verified final analysis. NPZ carries12full price/OD/flow arrays perrun without unpickling.',readme='Zero interest upfront rent, actual undiscounted12Qsum, cash includes draw, representative-day demand not3year people; completed science vs incomplete2500costledger.'),scientific_evidence=audit['scientific_evidence'],checks=checks,check_count=len(checks),no_solver_pickle_or_ledger_parse=True)
out=ROOT/'scripts/new_result_capital_source_plan.json';out.write_text(json.dumps(plan,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(path=str(out),passed=True,checks=len(checks),points=[(x['credit_limit_yuan'],x['selected_iteration'],x['actual_total_profit_yuan']) for x in scenes],bytes=out.stat().st_size),ensure_ascii=False))
