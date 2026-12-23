"""Independent archive audit, stdlib only; never parse solver ledgers or unpickle."""
from pathlib import Path
import csv, datetime, gzip, hashlib, json, math, zipfile
from decimal import Decimal, InvalidOperation

ROOT=Path(__file__).resolve().parents[1]
N=ROOT/'New_Result';E=N/'experiment_3';A=ROOT/'ParaTestResult/as261018_230205_a9d4/analysis_verified_six_20261020_v2'
checks=[];source_hashes={};warnings=[];floating_aggregation_differences=[]
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    source_hashes[str(Path(p).resolve())]=h.hexdigest();return h.hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def rows(p):return list(csv.DictReader(Path(p).open(encoding='utf-8-sig',newline='')))
def check(name,ok,detail=None):
    checks.append(dict(name=name,passed=bool(ok),detail=detail))
def eq(a,b):
    if a==b:return True
    try:return Decimal(str(a))==Decimal(str(b))
    except InvalidOperation:return False
def close(a,b):return math.isclose(float(a),float(b),rel_tol=0,abs_tol=2e-5)
def fieldcheck(prefix,new,old,fields):
    for k in fields:check(prefix+':'+k,eq(new.get(k,''),old.get(k,'')),None if eq(new.get(k,''),old.get(k,'')) else dict(new=new.get(k),old=old.get(k)))

plan=read(ROOT/'scripts/new_result_capital_source_plan.json')
check('source_plan243',plan['passed'] and plan['check_count']==243)
check('archived_source_plan_same',sha(N/'provenance/new_result_capital_source_plan.json')==sha(ROOT/'scripts/new_result_capital_source_plan.json'))
manifest=read(A/'delivery_manifest.json')
check('final_source_manifest',sha(A/'delivery_manifest.json')=='d6c4ff83746ad1022a824de7d0d1326321b77b53f85b0e1da927c7918539b5b0')
for rel,h in manifest['files'].items():check('source_v2_immutable:'+rel,sha(A/rel)==h)

origS=rows(A/'scenario_metrics_verified.csv');origQ=rows(A/'quarterly_metrics_verified.csv');origY=rows(A/'annual_metrics_verified.csv');origT=rows(A/'new_training_iterations_verified.csv')+rows(A/'reference_training_iterations_verified.csv')
S=rows(E/'tables/01_scenario_totals.csv');Q=rows(E/'tables/02_quarterly_metrics.csv');Y=rows(E/'tables/03_annual_metrics.csv');T=rows(E/'tables/05_adp_training_iterations.csv')
check('rows7_84_21_91',(len(S),len(Q),len(Y),len(T))==(7,84,21,91))
check('capital7exact',sorted(int(x['credit_limit_yuan']) for x in S)==[5000000,10000000,15000000,20000000,25000000,30000000,50000000])
byid={x['scenario_id']:x for x in S};catalog=read(E/'provenance/source_catalog.json')
check('catalog7',len(catalog)==7 and len({x['scenario_id'] for x in catalog})==7)
catalog={x['scenario_id']:x for x in catalog}
summary_numeric=[k for k in origS[0] if k not in ['scenario','series','kind','reused_reference','selected_checkpoint','source_run_directory','error']]
quarter_fields=[k for k in origQ[0] if k not in ['scenario','series','kind','reused_reference']]
training_fields=['credit_limit_yuan','p_o','wom_feedback_enabled','model_variant','iteration','actual_total_profit_yuan','selected_source']
annual_map={'year':'year','actual_profit_yuan':'actual_profit_yuan','credit_draw_yuan':'credit_draw_yuan','end_fleet':'end_fleet','end_own_wom':'end_wom','end_competitor_wom':'end_wom_o','end_cash_yuan':'end_cash_yuan','end_remaining_credit_yuan':'end_remaining_credit_yuan'}
for old in origS:
    credit=int(old['credit_limit_yuan']);sid='ADP_WOM_ON_'+str(credit//10000);new=byid[sid];cat=catalog[sid];source=Path(old['source_run_directory'])
    fieldcheck('summary:'+sid,new,old,summary_numeric)
    check(sid+':no_interest',float(new['total_interest_yuan'])==0 and new['profit_reporting_version']=='undiscounted_stage_sum_v1')
    check(sid+':train_complete_natural',new['status']=='completed_ADP' and int(new['complete_train_count'])==13 and new['selected_phase']=='train')
    check(sid+':sourcepath',Path(new['source_run_directory']).resolve()==source.resolve() and (ROOT/cat['source_run']).resolve()==source.resolve())
    check(sid+':selection',int(cat['source_iteration'])==int(old['selected_iteration']) and cat['source_phase']=='train')
    selectedQ=sorted([x for x in Q if x['scenario_id']==sid],key=lambda x:int(x['quarter']))
    oldQ=sorted([x for x in origQ if x['scenario']==old['scenario']],key=lambda x:int(x['quarter']))
    check(sid+':quarter_order',[int(x['quarter']) for x in selectedQ]==list(range(1,13)))
    for a,b in zip(selectedQ,oldQ):fieldcheck('quarter:'+sid+':'+a['quarter'],a,b,quarter_fields)
    dtQ=rows(E/'details'/sid/'selected_quarterly_metrics.csv')
    check(sid+':detail_quarter_same',len(dtQ)==len(selectedQ) and all(all(eq(a.get(k,''),b.get(k,'')) for k in set(a)|set(b)) for a,b in zip(dtQ,selectedQ)))
    newT=sorted([x for x in T if x['scenario_id']==sid],key=lambda x:int(x['iteration']));oldT=sorted([x for x in origT if x['scenario']==old['scenario']],key=lambda x:int(x['iteration']))
    check(sid+':train_order',[int(x['iteration']) for x in newT]==list(range(1,14)))
    for a,b in zip(newT,oldT):fieldcheck('train:'+sid+':'+a['iteration'],a,b,training_fields)
    dT=rows(E/'details'/sid/'training_iterations.csv')
    check(sid+':detail_train_same',len(dT)==len(newT) and all(all(eq(a.get(k,''),b.get(k,'')) for k in set(a)|set(b)) for a,b in zip(dT,newT)))
    newY=sorted([x for x in Y if x['scenario_id']==sid],key=lambda x:int(x['year']));oldY=sorted([x for x in origY if x['scenario']==old['scenario']],key=lambda x:int(x['year']))
    check(sid+':years_order',[int(x['year']) for x in newY]==[1,2,3])
    for a,b in zip(newY,oldY):
        for nk,ok in annual_map.items():
            exact=eq(a[nk],b[ok]);fp_close=close(a[nk],b[ok])
            if not exact and fp_close:floating_aggregation_differences.append(dict(scenario=sid,year=a['year'],field=nk,new=a[nk],old=b[ok],delta=float(a[nk])-float(b[ok]),tolerance_yuan=2e-5))
            check('annual:'+sid+':'+a['year']+':'+nk,exact or fp_close,None if exact else dict(new=a[nk],old=b[ok],allowed_float_aggregation_tolerance=fp_close))
        part=selectedQ[(int(a['year'])-1)*4:int(a['year'])*4]
        check('annual_rent:'+sid+a['year'],close(a['total_rent_yuan'],sum(float(x['total_lease_cost_yuan']) for x in part)))
        check('annual_demand:'+sid+a['year'],float(a['representative_day_demand_sum'])==sum(float(x['total_demand_representative_day']) for x in part))
        check('annual_served:'+sid+a['year'],float(a['representative_day_served_sum'])==sum(float(x['total_served_representative_day']) for x in part))
    check(sid+':profit_sum',close(new['actual_total_profit_yuan'],sum(float(x['actual_profit_yuan']) for x in selectedQ)))
    detail=read(E/'details'/sid/'result_summary.json')
    check(sid+':detail_summary',float(new['actual_total_profit_yuan'])==detail['actual_total_profit_yuan'] and int(new['selected_iteration'])==detail['selected_iteration'])
    for copy in (E/'details'/sid/'original').iterdir():
        if copy.is_file():check(sid+':original_bytecopy:'+copy.name,sha(copy)==sha(source/copy.name))
    idx=read(source/'selected_capsules/index.json')
    check(sid+':capsule_index_same',sha(E/'details'/sid/'selected_capsules/index.json')==sha(source/'selected_capsules/index.json'))
    for stage in idx['stages']:
        member=stage['capsule_file'];copy=E/'details'/sid/member
        check(sid+':capsule_bytecopy:'+member,sha(copy)==stage['sha256']==sha(source/member))
    check(sid+':archive_relative_to_experiment', (E/cat['archive']).resolve().is_file())

# Shared strategies are displayed in multiple experiments, never counted twice as runs.
for sid,other in [('ADP_WOM_ON_3000','experiment_1'),('ADP_WOM_ON_5000','experiment_4')]:
    new=byid[sid];check(sid+':shared_flag',new['shared_result_not_new_run']=='True' and catalog[sid]['shared_result'] is True)
    otherdir=N/other/'details'/sid
    if not otherdir.exists() and sid.endswith('5000'):
        candidates=[p for p in (N/other/'details').iterdir() if p.is_dir() and (p/'original/adp_best_policy.pkl').exists() and sha(p/'original/adp_best_policy.pkl')==new['selected_checkpoint_sha256']]
        check(sid+':other_experiment_unique_same_strategy',len(candidates)==1);otherdir=candidates[0] if len(candidates)==1 else otherdir
    check(sid+':shared_best_same_hash',sha(otherdir/'original/adp_best_policy.pkl')==new['selected_checkpoint_sha256'])
    for q in range(1,13):check(sid+':shared_q'+str(q),sha(otherdir/'selected_capsules'/f'q{q:02}.npz')==sha(E/'details'/sid/'selected_capsules'/f'q{q:02}.npz'))

g=read(E/'provenance/capital2500_cost_gap.json');og=read(A/'delivery_audit.json')['known_cost_gaps']
check('cost_gap_full_original_preserved',g==og)
check('capital2500_unknown3916_not_filled',g['missing_terminal_unknown_cost_calls']==[3916] and g['cost_completeness'] is False and g['do_not_zero_or_manufacture'] is True)
check('capital2500_orphans3803_3917_preserved',g['missing_entry_calls']==[3803,3917] and g['write_error_count']==3)
check('capital2500_completed_but_cost_incomplete',byid['ADP_WOM_ON_2500']['status']=='completed_ADP' and byid['ADP_WOM_ON_2500']['cost_accounting_complete']=='False')
for rel in ['cost_correction_evidence.json','cost_scope_verified.csv','delivery_audit.json','final_acceptance.json','research_report_zh.md']:
    check('original_verified_bytecopy:'+rel,sha(E/'provenance/original_verified'/rel)==sha(A/rel))

am=read(N/'provenance/raw_archive_manifest.json');archive_byid={x['id']:x for x in am['archives']}
catalog_ids=set(catalog)
support_archive_ids={'wa261017_181948_d59d_frozen_controls','as261018_230205_a9d4_frozen_controls','capital_verified'}
all_archive_ids=catalog_ids|support_archive_ids
sourcefile_rows=[x for x in rows(N/'provenance/source_files.csv') if x['archive_id'] in all_archive_ids]
check('archives7unique',len([x for x in am['archives'] if x['id'] in catalog_ids])==7)
checked_zip_members=0
for sid in sorted(all_archive_ids):
    ar=archive_byid[sid];p=ROOT/ar['path'];check('archive_sha:'+sid,sha(p)==ar['sha256'])
    listed=[x for x in sourcefile_rows if x['archive_id']==sid]
    with zipfile.ZipFile(p) as z:
        check(sid+':archive_member_mapping',len(z.namelist())==ar['files']==len(listed) and set(z.namelist())=={x['archive_member'] for x in listed})
        for r in listed:
            data=z.read(r['archive_member']);member_hash=hashlib.sha256(data).hexdigest();src=ROOT/r['source_path']
            check(sid+':ZIP_member_hash:'+r['archive_member'],len(data)==int(r['bytes']) and member_hash==r['sha256']==sha(src));checked_zip_members+=1

for p in (E/'tables').glob('*.csv'):
    with p.open(encoding='utf-8-sig',newline='') as f:headers=next(csv.reader(f),[])
    check('no_discounted_profit_column:'+p.name,not [x for x in headers if 'discounted' in x.lower()])
readme=(E/'README.txt').read_text('utf-8')
check('documentation_shared_scope','共享展示' in readme and '3000' in readme and '5000' in readme)
check('documentation_unknown3916','3916' in readme and '3803/3917' in readme and '不填0' in readme)
check('documentation_zero_interest','无息' in readme and '不还本' in readme and '现金包含提款' in readme)
failed=[x for x in checks if not x['passed']]
out=dict(passed=not failed,at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='New_Result/experiment_3 7capital points',row_counts=dict(scenarios=len(S),quarters=len(Q),annual=len(Y),training=len(T)),check_count=len(checks),failed_checks=failed,checks=checks,capital_points_wanyuan=[500,1000,1500,2000,2500,3000,5000],checked_zip_members=checked_zip_members,source_and_archive_sha256=source_hashes,floating_aggregation_differences=floating_aggregation_differences,shared_result_notes=['3000 AO is shared with experiment1/2, not additional experiment','5000 po10 is shared with experiment4, not additional experiment'],cost_unknown3916_preserved=True,cost_orphan3803_3917_preserved=True,metadata_mapping_notes=['capital_3000 in verified seven-point delivery is mapped to actual AO source scenario adp_wom_on in New_Result.','Legacy per-source reused_reference is metadata of original table; cross-experiment shared_result_not_new_run and source_catalog.shared_result are authoritative display-sharing flags.','Archive relative paths resolve from experiment_3 root, not provenance/source_catalog file parent.','Missing keys in per-case detail CSV vs blank keys in union table represent same blank metadata.','Annual sums may differ below2e-5 yuan solely from floating aggregation; original source quarter and training values remain exact.'],no_solver_call=True,pickle_deserializations=0,solver_ledger_parses=0,root_output_mutated=False,script_sha256=sha(__file__))
dest=N/'provenance/independent_capital_archive_audit.json';dest.write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(passed=out['passed'],check_count=len(checks),failed=failed,path=str(dest),checked_zip_members=checked_zip_members),ensure_ascii=False))
