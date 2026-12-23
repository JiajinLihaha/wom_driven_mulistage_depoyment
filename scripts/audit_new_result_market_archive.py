"""Independent market archive audit; no solver, pickle or cost ledger parsing."""
import ast,csv,gzip,hashlib,json,math,pathlib,sys,zipfile
from datetime import datetime,timezone
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,'C:/Users/RESEARCHER/.codex/tmp/adp_price5_plotdeps')
import numpy as np
OUT=ROOT/'New_Result'; E=OUT/'experiment_4'
B=ROOT/'ParaTestResult/as261020_224015_eede'
checks=[];sources={};counts={};issues=[]
def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()
def pin(p):
    p=pathlib.Path(p);h=sha(p);sources[str(p.relative_to(ROOT))]=h;return h
def read(p):pin(p);return json.loads(pathlib.Path(p).read_text('utf-8-sig'))
def check(label,v,detail=None):
    checks.append(dict(name=label,passed=bool(v),detail=detail))
    if not v:issues.append(dict(name=label,detail=detail));raise AssertionError((label,detail))
def close(a,b):return math.isclose(float(a),float(b),rel_tol=2e-12,abs_tol=2e-7)
def cr(p):
    pin(p)
    with pathlib.Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def gr(p):
    pin(p)
    with gzip.open(p,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def same_scalar(actual,expected):
    if isinstance(expected,bool):return actual==str(expected)
    if isinstance(expected,(int,float)) and math.isfinite(expected):return float(actual)==expected
    if expected is None:return actual==''
    return actual==str(expected)
def main():
    plan=read(ROOT/'scripts/new_result_market_source_plan.json')
    catalog=read(E/'provenance/source_catalog.json');summary=read(B/'analysis/scenario_summary.json')
    totals=cr(E/'tables/01_scenario_totals.csv');quarters=cr(E/'tables/02_quarterly_metrics.csv');annual=cr(E/'tables/03_annual_metrics.csv');train=cr(E/'tables/05_adp_training_iterations.csv');distall=cr(E/'tables/09_price_distribution.csv')
    check('five_totals_60quarters_15annual_65train',tuple(map(len,(totals,quarters,annual,train)))==(5,60,15,65))
    check('actual_five_prices50m',[int(float(r['p_o'])) for r in totals]==[6,8,10,12,14] and all(float(r['credit_limit_yuan'])==50000000 for r in totals))
    check('all_sources_map_correctly',[r['source_case'] for r in catalog]==['po_6','po_8','po_10','po_12','po_14'] and sum(bool(r['shared_result']) for r in catalog)==1)
    autoq=cr(B/'analysis/quarterly_metrics.csv');autot=cr(B/'analysis/training_iterations.csv')
    refs=read(B/'batch_manifest.json')['price_comparison_reference']['files_sha256']
    for p,h in refs.items():check('bound_reference_hash:'+pathlib.Path(p).name,pin(p)==h)
    arcs_names={0:'service',1:'rebalance',2:'wait',3:'charge',4:'source',5:'sink'}
    archived=read(OUT/'provenance/raw_archive_manifest.json')['archives']
    filemap=cr(OUT/'provenance/source_files.csv')
    case_reports=[];science_signature=None;configuration_signature=None;data_signature=None
    for item in catalog:
        id=item['scenario_id']; case=item['source_case'];src=ROOT/item['source_run'];d=E/'details'/id
        expected=next(x for x in summary['results'] if x['scenario']==case);total=next(x for x in totals if x['scenario_id']==id)
        for key,val in expected.items():
            if key=='scenario':continue
            check('headline:'+id+':'+key,same_scalar(total[key],val))
        manifest=read(src/'run_manifest.json');check(id+':zero_interest',manifest['scenario']['credit_limit']==50000000 and manifest['financing']['loan_annual_interest_rate']==0)
        qs=sorted([x for x in quarters if x['scenario_id']==id],key=lambda x:int(x['quarter']));ts=sorted([x for x in train if x['scenario_id']==id],key=lambda x:int(x['iteration']))
        for q in qs:
            prior=next(x for x in autoq if x['scenario']==case and x['quarter']==q['quarter'])
            for key,val in prior.items():
                if key=='scenario':continue
                try:ok=close(q[key],val)
                except (ValueError,TypeError):ok=q[key]==val
                check(id+':quarter:'+q['quarter']+':'+key,ok)
        for t in ts:
            prior=next(x for x in autot if x['scenario']==case and x['iteration']==t['iteration'])
            for key,val in prior.items():
                if key=='scenario':continue
                try:ok=close(t[key],val)
                except (ValueError,TypeError):ok=t[key]==val
                check(id+':train:'+t['iteration']+':'+key,ok)
        for y in [x for x in annual if x['scenario_id']==id]:
            ss=qs[(int(y['year'])-1)*4:int(y['year'])*4]
            check(id+':year'+y['year']+':profit',close(y['actual_profit_yuan'],sum(float(q['actual_profit_yuan']) for q in ss)))
            check(id+':year'+y['year']+':endWOM',close(y['end_own_wom'],ss[-1]['wom_post']) and close(y['end_competitor_wom'],ss[-1]['wom_o_post']))
        for p in (d/'original').iterdir():
            if p.is_file():check('original_byte_copy:'+id+':'+p.name,pin(p)==pin(src/p.name))
        index=read(src/'selected_capsules/index.json');check(id+':index_bytecopy',pin(d/'selected_capsules/index.json')==pin(src/'selected_capsules/index.json'))
        check(id+':selected_policy',index['selected_phase']=='train' and index['selected_iteration']==int(total['selected_iteration']) and len(index['stages'])==12)
        identity=index['experiment_identity'];cfg={k:v for k,v in identity['configuration'].items() if k!='P_O'}
        if science_signature is None:science_signature=identity['source_sha256'];configuration_signature=cfg;data_signature=identity['data_sha256']
        check(id+':same_24_scientific_sources',len(identity['source_sha256'])==24 and identity['source_sha256']==science_signature)
        check(id+':same_data_and_only_PO_configuration_diff',identity['data_sha256']==data_signature and cfg==configuration_signature and identity['configuration']['P_O']==float(total['p_o']))
        price_rows=gr(d/'selected_price_OD_service.csv.gz');flow_rows=gr(d/'selected_arc_flows.csv.gz');dist=cr(d/'price_distribution.csv');av=read(d/'matrix_availability.json')
        check(id+':matrix_counts',len(price_rows)==76800 and len(flow_rows)==147576 and 0<len(dist)<=180)
        check(id+':NPZ12',len(list((d/'selected_capsules').glob('q*.npz')))==12)
        quarter_reports=[]
        for z in range(12):
            q=qs[z];rec=index['stages'][z];sn=src/rec['capsule_file'];dn=d/rec['capsule_file'];h=pin(sn)
            check(id+':Q'+str(z+1)+':capsule_exact',h==rec['sha256']==pin(dn))
            with np.load(sn,allow_pickle=False) as npz:
                prices=npz['prices'];od=npz['od'];flow=npz['flows'];arc_ids=npz['arc_ids'];meta=npz['arc_meta'];un=npz['potential_demand']
            check(id+':Q'+str(z+1)+':fullshape',prices.shape==od.shape==un.shape==(10,10,64) and flow.shape==(12298,) and meta.shape==(12298,6))
            service=np.zeros((10,10,64),dtype=bool);served=np.zeros((10,10,64),dtype=float)
            for row,v in zip(meta,flow):
                if row[1]==0:
                    i,j,t=map(int,row[2:5]);service[i,j,t]=True;served[i,j,t]+=v
            real=service&(un>.5)&(float(q['fleet'])>0);positive=real&(od>0)
            check(id+':Q'+str(z+1)+':default_entries',np.all(prices[~real]==6) and np.all(od[~real]==0))
            check(id+':Q'+str(z+1)+':legal_prices',bool(np.isin(prices,np.arange(6,21)).all()))
            check(id+':Q'+str(z+1)+':demand_and_service_raw',close(od.sum(),q['total_demand_representative_day']) and close(served.sum(),q['total_served_representative_day']))
            check(id+':Q'+str(z+1)+':saved_service_weighted_avg',close((prices*served).sum()/served.sum(),q['service_weighted_avg_price_yuan_per_15min']))
            rr=price_rows[z*6400:(z+1)*6400];coords=np.array([[int(x[k]) for k in ['origin_index0','dest_index0','departure_index0']] for x in rr])
            check(id+':Q'+str(z+1)+':all_cartesian_rows',bool(np.array_equal(coords,np.indices((10,10,64)).reshape(3,-1).T)))
            check(id+':Q'+str(z+1)+':identities',all(x['scenario_id']==id and int(x['quarter'])==z+1 for x in rr))
            for col,array in [('price_yuan_per_15min',prices),('own_platform_demand',od),('actual_service_flow',served),('potential_demand_UN',un)]:
                got=np.array([float(x[col]) for x in rr]).reshape(10,10,64);check(id+':Q'+str(z+1)+':all_values:'+col,bool(np.array_equal(got,array)))
            for col,array in [('service_arc_exists',service),('is_real_quote',real),('positive_demand_quote',positive)]:
                got=np.array([x[col]=='True' for x in rr]).reshape(10,10,64);check(id+':Q'+str(z+1)+':all_masks:'+col,bool(np.array_equal(got,array)))
            ff=flow_rows[z*12298:(z+1)*12298]
            check(id+':Q'+str(z+1)+':all_flow_identity',all(x['scenario_id']==id and int(x['quarter'])==z+1 for x in ff))
            gotmeta=np.array([[int(x[k]) for k in ['arc_id','arc_type_code','origin_index0','dest_index0','departure_index0','arrival_index0']] for x in ff]);gotflow=np.array([float(x['vehicle_flow']) for x in ff])
            check(id+':Q'+str(z+1)+':all_arc_ids_meta',bool(np.array_equal(gotmeta,meta) and np.array_equal(gotmeta[:,0],arc_ids)))
            check(id+':Q'+str(z+1)+':all_arc_flow_values',bool(np.array_equal(gotflow,flow)))
            check(id+':Q'+str(z+1)+':arc_type_names',all(x['arc_type']==arcs_names[int(x['arc_type_code'])] for x in ff))
            dd=[x for x in dist if int(x['quarter'])==z+1];all_dd=[x for x in distall if x['scenario_id']==id and int(x['quarter'])==z+1]
            seen=[float(x['price_yuan_per_15min']) for x in dd]
            check(id+':Q'+str(z+1)+':distribution_prices_observed_or_full15',seen==list(map(float,np.unique(prices[real]))) or seen==list(range(6,21)))
            for row in dd:
                p=float(row['price_yuan_per_15min']);mask=real&(prices==p);demand=float(od[mask].sum());sv=float(served[mask].sum())
                check(id+':Q'+str(z+1)+':price'+str(p),int(row['real_quote_count'])==int(mask.sum()) and int(row['positive_demand_quote_count'])==int((positive&mask).sum()) and float(row['platform_demand'])==demand and float(row['actual_service_flow'])==sv and close(row['within_quarter_demand_weight'],demand/float(od.sum())) and close(row['within_quarter_service_weight'],sv/float(served.sum())))
                check(id+':Q'+str(z+1)+':distribution_flat_copy'+str(p),row==next(x for x in all_dd if x['price_yuan_per_15min']==row['price_yuan_per_15min']))
            quarter_reports.append(dict(quarter=z+1,source_npz_sha256=h,price_positions=6400,flow_rows=12298,real_quote_count=int(real.sum()),positive_demand_quote_count=int(positive.sum()),source_demand=float(od.sum()),source_service=float(served.sum()),price_OD_service_all_rows_exact=True,arc_flow_all_rows_exact=True,masks_exact=True,price_distribution_demand_and_service_weights_exact=True))
        arch=next(x for x in archived if x['id']==id);ap=ROOT/arch['path'];check(id+':archive_sha',pin(ap)==arch['sha256']);file_rows=[x for x in filemap if x['archive_id']==id]
        with zipfile.ZipFile(ap) as zz:
            check(id+':38_all_source_files',len(zz.namelist())==len(file_rows)==arch['files']==38)
            check(id+':source_members_exact',set(zz.namelist())=={str(p.relative_to(src)).replace('\\','/') for p in src.rglob('*') if p.is_file()})
            for row in file_rows:
                path=ROOT/row['source_path'];hh=hashlib.sha256()
                with zz.open(row['archive_member']) as f:
                    for block in iter(lambda:f.read(1024*1024),b''):hh.update(block)
                check(id+':zip_member_bytehash:'+row['archive_member'],hh.hexdigest()==row['sha256']==pin(path))
        case_reports.append(dict(scenario_id=id,source_case=case,price=int(float(total['p_o'])),credit_limit_yuan=50000000,actual_profit_yuan=float(total['actual_total_profit_yuan']),selected_iteration=int(total['selected_iteration']),complete_training_rounds=13,shared_result=item['shared_result'],quarter_reports=quarter_reports))
    baseline=E/'details/ADP_WOM_ON_5000';other=OUT/'experiment_3/details/ADP_WOM_ON_5000'
    for p in baseline.rglob('*'):
        if p.is_file() and p.name not in ('result_summary.json','selected_quarterly_metrics.csv','training_iterations.csv'):
            check('po10_shared_bytecopy:'+str(p.relative_to(baseline)),pin(p)==pin(other/p.relative_to(baseline)))
    base_summary=read(baseline/'result_summary.json')
    check('po10_scope_roles_summary',base_summary['reused_reference'] is True and base_summary['new_experiment_cost_included'] is False)
    for filename,key in [('selected_quarterly_metrics.csv','quarter'),('training_iterations.csv','iteration')]:
        rows=cr(baseline/filename);primary=[x for x in (quarters if key=='quarter' else train) if x['scenario_id']=='ADP_WOM_ON_5000']
        check('po10_scope_roles_'+filename,all(x['reused_reference']=='True' for x in rows))
        for row in rows:
            match=next(x for x in primary if x[key]==row[key])
            check('po10_shared_numeric_'+filename+':'+row[key],all(row[k]==match[k] for k in row if k in match))
    verified=B/'analysis_verified_price5_20261022_v2';dest=E/'provenance/original_verified'
    check('seven_original_verified_evidence_files',all((dest/name).is_file() for name in ['AB_projection_distortion.csv','local_slope_checks.csv','research_report_zh.txt','selected_active_VF_contexts.csv','solver_costs_separate.csv','solver_limits_and_selected_quality.txt','verification_summary.json']))
    for p in dest.rglob('*'):
        if p.is_file():check('verified_original_copy:'+str(p.relative_to(dest)),pin(p)==pin(verified/p.relative_to(dest)))
    cost=cr(dest/'solver_costs_separate.csv');new=[x for x in cost if x['scope']=='new_experiment'];ref=[x for x in cost if x['scope']=='read_only_historical_reference']
    check('cost_new4_reference10_separate',len(new)==4 and len(ref)==1 and sum(int(x['entries']) for x in new)==18409 and int(ref[0]['entries'])==4486 and sum(int(x['MILP_time_limits']) for x in new)==3)
    builder=ROOT/'scripts/build_new_result_archive.py';tree=ast.parse(builder.read_text('utf-8'));forbidden=[]
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)):
            names=[x.name for x in n.names] if isinstance(n,ast.Import) else [n.module or '']
            forbidden.extend(x for x in names if any(y in x for y in ['gurobipy','pickle','subprocess','adp_trainer','fixed_capital_worker']))
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='load':
            check('np_load_forbids_pickle:'+str(n.lineno),any(k.arg=='allow_pickle' and isinstance(k.value,ast.Constant) and k.value.value is False for k in n.keywords))
    check('builder_no_solver_pickle_process_imports',not forbidden,forbidden)
    pin(builder)
    counts.update(cases=5,selected_quarters=60,training_rows=65,annual_rows=15,full_price_OD_service_positions=384000,all_arc_flow_rows=737880,price_distribution_rows=len(distall),original_capsules=60,raw_ZIP_members=190,shared_reference_instances=1)
    report=dict(status='passed',passed=True,at_utc=datetime.now(timezone.utc).isoformat(),scope='experiment4 saved scientific tables, complete capsules, price/OD/service/flow gzip CSVs and shared baseline originals; XLSX/figures excluded while being authored',checks=checks,check_count=len(checks),issues=issues,counts=counts,case_reports=case_reports,cost_accounting='Original solver_costs_separate.csv byte copied;18409 new entries /4486 historical reference separate; no cost reaggregation beyond accepted summary rows',source_and_archive_sha256=sources,solver_calls=0,pickle_deserializations=0,solver_ledger_parses=0,root_artifacts_modified=False,read_npz_allow_pickle_false=True,script_sha256=sha(__file__))
    path=OUT/'provenance/independent_market_archive_audit.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');print(json.dumps(dict(status='passed',path=str(path),sha256=sha(path),check_count=len(checks),counts=counts),ensure_ascii=False))
try:main()
except Exception as exc:
    path=OUT/'provenance/independent_market_archive_audit.json';path.write_text(json.dumps(dict(status='failed',passed=False,error=repr(exc),checks=checks,issues=issues,check_count=len(checks),no_solver_pickle_ledger=True,at_utc=datetime.now(timezone.utc).isoformat()),ensure_ascii=False,indent=2)+'\n',encoding='utf-8');raise
