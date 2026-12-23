"""Organize only saved, completed zero-interest experiments. Never solve or unpickle."""
from __future__ import annotations
import csv,gzip,hashlib,json,math,os,pathlib,shutil,sys,zipfile
from datetime import datetime,timezone
ROOT=pathlib.Path(__file__).resolve().parents[1]
OUT=ROOT/'New_Result'; WORK=ROOT/'tmp/new_result_build_20261024'
sys.path.insert(0,'C:/Users/RESEARCHER/.codex/tmp/adp_price5_plotdeps')
import numpy as np
SOURCES={}; CHECKS=[]; CATALOG=[]; ARCHIVES=[]; CASES={}; PAYLOAD=[]
def fp(p):
    p=pathlib.Path(p).absolute();s=str(p)
    return pathlib.Path('\\\\?\\'+s) if os.name=='nt' and not s.startswith('\\\\?\\') else p
def sha(p):
    h=hashlib.sha256()
    with fp(p).open('rb') as f:
        for v in iter(lambda:f.read(1024*1024),b''):h.update(v)
    return h.hexdigest()
def pin(p,expected=None):
    p=pathlib.Path(p).resolve();h=sha(p)
    if expected:check('source_hash:'+str(p),h==expected)
    SOURCES[str(p)]=dict(sha256=h,bytes=fp(p).stat().st_size)
    return p
def read(p):return json.loads(fp(pin(p)).read_text('utf-8-sig'))
def check(name,condition):
    CHECKS.append(dict(name=name,passed=bool(condition)))
    if not condition:raise AssertionError(name)
def near(a,b):return math.isclose(float(a),float(b),rel_tol=2e-12,abs_tol=2e-5)
def typed(x):
    if not isinstance(x,str):return x
    if x=='':return None
    if x in ('True','False'):return x=='True'
    try:
        z=float(x)
        if math.isfinite(z):return int(z) if z.is_integer() and abs(z)<2**53 else z
    except ValueError:pass
    return x
def csvread(p):
    with fp(pin(p)).open(encoding='utf-8-sig',newline='') as f:return [{k:typed(v) for k,v in r.items()} for r in csv.DictReader(f)]
def fields(rows):return list(dict.fromkeys(k for r in rows for k in r))
def csvwrite(p,rows,cols=None):
    fp(p).parent.mkdir(parents=True,exist_ok=True)
    with fp(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols or fields(rows) or ['no_records']);w.writeheader();w.writerows(rows)
def jwrite(p,d):
    fp(p).parent.mkdir(parents=True,exist_ok=True);fp(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def copy(p,d):
    p=pin(p);fp(d).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(fp(p),fp(d));check('copy_hash:'+str(d),sha(d)==SOURCES[str(p)]['sha256'])
def rel(p):return pathlib.Path(p).resolve().relative_to(ROOT).as_posix()
def archive(label,source,files=None):
    source=pathlib.Path(source).resolve();dest=OUT/'raw_archive'/f'{label}.zip';fp(dest).parent.mkdir(parents=True,exist_ok=True)
    files=files or [pathlib.Path(str(p).removeprefix('\\\\?\\')) for p in fp(source).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    entries=[]
    with zipfile.ZipFile(fp(dest),'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for p in sorted(files):
            p=pathlib.Path(p).resolve();name=p.relative_to(source).as_posix();h=hashlib.sha256();size=0
            comp=zipfile.ZIP_STORED if p.suffix.lower() in ('.npz','.zip','.xlsx','.png') else zipfile.ZIP_DEFLATED
            zi=zipfile.ZipInfo(name);zi.compress_type=comp
            with fp(p).open('rb') as src,z.open(zi,'w',force_zip64=True) as dst:
                for chunk in iter(lambda:src.read(1024*1024),b''):dst.write(chunk);h.update(chunk);size+=len(chunk)
            observed=h.hexdigest();check('archive_source_still_same:'+rel(p),sha(p)==observed)
            SOURCES[str(p)]=dict(sha256=observed,bytes=size)
            entries.append(dict(archive_id=label,archive_member=name,source_path=rel(p),bytes=size,sha256=observed))
    # Check every member without extracting it; this is byte verification, no deserialization.
    with zipfile.ZipFile(fp(dest)) as z:
        check(label+':member_count',len(z.infolist())==len(entries))
        for e in entries:
            h=hashlib.sha256()
            with z.open(e['archive_member']) as f:
                for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
            check(label+':member_hash:'+e['archive_member'],h.hexdigest()==e['sha256'])
    CATALOG.extend(entries);ARCHIVES.append(dict(id=label,source=rel(source),path=rel(dest),sha256=sha(dest),files=len(entries),source_bytes=sum(x['bytes'] for x in entries),zip_bytes=fp(dest).stat().st_size))
    print(json.dumps(dict(archive=label,files=len(entries),zip_MB=round(fp(dest).stat().st_size/1e6,2))),flush=True)

def load_case(id,label,run,source_case,summary,qrows,trows,kind='adp',caps=None):
    run=pathlib.Path(run).resolve();q=[dict(x) for x in qrows if x['scenario']==source_case];q.sort(key=lambda x:int(x['quarter']))
    t=[dict(x) for x in trows if x['scenario']==source_case];t.sort(key=lambda x:int(x['iteration']))
    for x in q+t:x['source_scenario']=x.pop('scenario');x['scenario_id']=id
    s=dict(summary);s['source_scenario']=s.pop('scenario');s.update(scenario_id=id,label=label,kind=kind,source_run_directory=str(run),source_batch=run.parent.name,source_case=source_case,reference_shared=False)
    check(id+':12ordered',[int(x['quarter']) for x in q]==list(range(1,13)))
    check(id+':profit_sum',near(sum(x['actual_profit_yuan'] for x in q),s['actual_total_profit_yuan']))
    check(id+':zero_interest',all(x['interest_paid_yuan']==0 for x in q))
    for x in q:
        check(id+':Q'+str(x['quarter'])+':cash_profit_draw',near(x['cash_after_yuan']-x['cash_before_yuan'],x['actual_profit_yuan']+x['credit_draw_yuan']))
        check(id+':Q'+str(x['quarter'])+':upfront_rent',near(x['lease_draw_yuan'],max(x['total_lease_cost_yuan']-x['cash_before_yuan'],0)))
        check(id+':Q'+str(x['quarter'])+':demand_balance',near(x['total_served_representative_day']+x['total_unmet_representative_day'],x['total_demand_representative_day']))
    if kind=='adp':
        check(id+':13train',[x['iteration'] for x in t]==list(range(1,14)))
        check(id+':selected_train',s['selected_phase']=='train' and s['complete_train_count']==13)
    s['total_rent_yuan']=sum(x['total_lease_cost_yuan'] for x in q)
    s['matrix_availability']='complete_selected_12Q' if caps else 'not_saved_for_greedy'
    CASES[id]=dict(id=id,label=label,run=run,summary=s,q=q,t=t,kind=kind,caps=pathlib.Path(caps).resolve() if caps else None)

def greedy_case(info,id,label,raw):
    f=next(x for x in raw['forwards'] if x['phase_label']=='greedy_init' and x['iteration']==0);qs=[]
    mapping={'fleet':'fleet_size','actual_profit_yuan':'objective','total_lease_cost_yuan':'total_lease_cost','budget_before_yuan':'budget','cash_before_yuan':'cash_before','cash_after_yuan':'cash_after','remaining_credit_before_yuan':'remaining_credit_before','remaining_credit_after_yuan':'remaining_credit_after','outstanding_principal_yuan':'outstanding_principal_after','lease_draw_yuan':'lease_draw','operating_draw_yuan':'operating_draw','credit_draw_yuan':'credit_draw','interest_paid_yuan':'interest_paid','total_demand_representative_day':'total_demand','total_served_representative_day':'total_served','total_unmet_representative_day':'total_unmet','service_weighted_avg_price_yuan_per_15min':'avg_price','solve_time_sec':'solve_time'}
    for i,r in enumerate(f['stage_records'],1):
        q=dict(scenario=id,quarter=i,wom_feedback_enabled=info['wom_feedback_enabled'],credit_limit_yuan=30000000,p_o=10,kind='greedy',source_phase='greedy_init',source_iteration=0)
        q.update({k:r[v] for k,v in mapping.items()});q.update({k:r.get(k) for k in ['r_cont','r_new','wom_pre','wom_post','wom_o_pre','wom_o_post','kappa','comp_demand_total','proxy_objective','status','mip_gap','mip_gap_basis','obj_bound','absolute_gap','objective_offset']})
        q['lease_budget_slack_yuan']=q['budget_before_yuan']-q['total_lease_cost_yuan'];q['service_rate']=q['total_served_representative_day']/q['total_demand_representative_day'] if q['total_demand_representative_day'] else None;qs.append(q)
    s=dict(scenario=id,actual_total_profit_yuan=sum(x['actual_profit_yuan'] for x in qs),credit_limit_yuan=30000000,p_o=10,wom_feedback_enabled=info['wom_feedback_enabled'],selected_phase='greedy_init',selected_iteration=0,complete_train_count=0,worker_status='part_of_completed_ADP_initialization',status='complete_saved_greedy_trajectory',cost_accounting_complete=None,total_credit_draw_yuan=sum(x['credit_draw_yuan'] for x in qs),final_cash_yuan=qs[-1]['cash_after_yuan'],final_remaining_credit_yuan=qs[-1]['remaining_credit_after_yuan'],min_lease_budget_slack_yuan=min(x['lease_budget_slack_yuan'] for x in qs),sum_representative_day_demand=sum(x['total_demand_representative_day'] for x in qs),sum_representative_day_served=sum(x['total_served_representative_day'] for x in qs),max_train_drawdown_yuan=None,last_train_profit_yuan=None,best_train_profit_yuan=None,stop_reason='not_training',last_below_best_yuan=None)
    s['sum_representative_day_unmet']=s['sum_representative_day_demand']-s['sum_representative_day_served'];s['weighted_service_rate']=s['sum_representative_day_served']/s['sum_representative_day_demand'];s['service_flow_weighted_avg_price']=sum(x['service_weighted_avg_price_yuan_per_15min']*x['total_served_representative_day'] for x in qs)/s['sum_representative_day_served']
    check(id+':greedy_expected',near(s['actual_total_profit_yuan'],info['actual_profit_yuan']))
    load_case(id,label,ROOT/info['source_file'].rsplit('\\',1)[0],id,s,qs,[],kind='greedy')
    CASES[id]['greedy_source_selector']=info['source_JSON_path'];CASES[id]['raw_forward']=f

def extract_capsules(case):
    id=case['id'];p=WORK/'datasets'/id;p.mkdir(parents=True,exist_ok=True)
    if not case['caps']:
        jwrite(p/'matrix_availability.json',dict(available=False,reason='原greedy_init仅保留12季度标量。初始best0被训练best覆盖；当前无贪心价格/OD/逐弧flow矩阵。不以ADP矩阵替代。',no_reconstruction_or_solver=True))
        return [],[]
    dist=[];pricecount=0;flowcount=0;checks=[]
    pf=gzip.open(p/'selected_price_OD_service.csv.gz','wt',encoding='utf-8-sig',newline='');ff=gzip.open(p/'selected_arc_flows.csv.gz','wt',encoding='utf-8-sig',newline='')
    pw=csv.writer(pf);fw=csv.writer(ff)
    pw.writerow(['scenario_id','quarter','origin_index0','dest_index0','departure_index0','price_yuan_per_15min','own_platform_demand','actual_service_flow','potential_demand_UN','service_arc_exists','is_real_quote','positive_demand_quote'])
    fw.writerow(['scenario_id','quarter','arc_id','arc_type_code','arc_type','origin_index0','dest_index0','departure_index0','arrival_index0','vehicle_flow'])
    for i,q in enumerate(case['q'],1):
        src=pin(case['caps']/f'q{i:02d}.npz');copy(src,p/'selected_capsules'/src.name)
        with np.load(fp(src),allow_pickle=False) as z:
            prices=z['prices'];od=z['od'];flow=z['flows'];meta=z['arc_meta'];un=z['potential_demand'];ids=z['arc_ids'];check(id+f':Q{i}:matrix_shape',prices.shape==od.shape==un.shape==(10,10,64));check(id+f':Q{i}:finite',all(np.isfinite(a).all() for a in (prices,od,flow,un)))
            service=(meta[:,1]==0)&(meta[:,4]>=0)&(meta[:,5]<=63);sm=meta[service];sf=flow[service]
            weights=np.zeros_like(od);mask=np.zeros_like(od,dtype=bool)
            np.add.at(weights,(sm[:,2],sm[:,3],sm[:,4]),sf);mask[sm[:,2],sm[:,3],sm[:,4]]=True
            real=mask&(un>.5)&(q['fleet']>0);positive=real&(od>0)
            check(id+f':Q{i}:service_flow_sum',near(weights.sum(),q['total_served_representative_day']))
            check(id+f':Q{i}:od_sum',near(od.sum(),q['total_demand_representative_day']))
            if weights.sum()>0:check(id+f':Q{i}:service_price',near((weights*prices).sum()/weights.sum(),q['service_weighted_avg_price_yuan_per_15min']))
            selected_UN=un[mask&(un>.5)];kappa=math.floor(sum(float(un[tuple(x[2:5])]) for x in sm if un[tuple(x[2:5])]>.5)) if len(selected_UN) else 1
            check(id+f':Q{i}:kappa_unique_service',len({tuple(x[2:5]) for x in sm})==len(sm) and near(kappa,q['kappa']))
            for ii,jj,tt in np.ndindex(prices.shape):pw.writerow([id,i,ii,jj,tt,float(prices[ii,jj,tt]),float(od[ii,jj,tt]),float(weights[ii,jj,tt]),float(un[ii,jj,tt]),bool(mask[ii,jj,tt]),bool(real[ii,jj,tt]),bool(positive[ii,jj,tt])]);pricecount+=1
            types=['service','rebalance','wait','charge','source','sink']
            for row,v in zip(meta,flow):fw.writerow([id,i,*map(int,row[:2]),types[int(row[1])],*map(int,row[2:]),float(v)]);flowcount+=1
            for price in sorted(set(float(x) for x in prices[real])):
                m=real&(prices==price);dv=float(od[m].sum());sv=float(weights[m].sum());dist.append(dict(scenario_id=id,quarter=i,price_yuan_per_15min=price,real_quote_count=int(m.sum()),positive_demand_quote_count=int((m&positive).sum()),platform_demand=dv,actual_service_flow=sv,within_quarter_demand_weight=dv/float(od[real].sum()) if od[real].sum() else None,within_quarter_service_weight=sv/float(weights.sum()) if weights.sum() else None))
            checks.append(dict(quarter=i,price_matrix_positions=prices.size,real_quotes=int(real.sum()),positive_demand_quotes=int(positive.sum()),arc_rows=len(flow),source_npz_sha256=sha(src)))
    pf.close();ff.close();jwrite(p/'matrix_availability.json',dict(available=True,source='saved selected capsules; allow_pickle=False',price_matrix_positions=pricecount,arc_rows=flowcount,price_masks='service OD AND potential_demand>0.5 AND positive fleet; default matrix entries separate',quarterly=checks,arc_meta_columns=['arc_id','arc_type_code','origin_index0','dest_index0','departure_index0','arrival_index0']))
    csvwrite(p/'price_distribution.csv',dist)
    return dist,checks

def main():
    check('four_empty_targets',all((OUT/f'experiment_{i}').is_dir() and not any((OUT/f'experiment_{i}').iterdir()) for i in range(1,5)))
    check('new_work_area',not WORK.exists());WORK.mkdir(parents=True)
    ab=read(ROOT/'scripts/new_result_ablation_source_plan.json');cap=read(ROOT/'scripts/new_result_capital_source_plan.json');market=read(ROOT/'scripts/new_result_market_source_plan.json')
    for p,x in ab['source_pins'].items():pin(ROOT/p if not pathlib.Path(p).is_absolute() else p,x['sha256'] if isinstance(x,dict) else x)
    wb=ROOT/'ParaTestResult/wa261017_181948_d59d';cb=ROOT/'ParaTestResult/as261018_230205_a9d4';pb=ROOT/'ParaTestResult/as261020_224015_eede'
    am=csvread(wb/'analysis/scenario_metrics.csv');aq=csvread(wb/'analysis/quarterly_metrics.csv');at=csvread(wb/'analysis/training_iterations.csv')
    alias={'adp_wom_on':('ADP_WOM_ON_3000','口碑驱动ADP'),'adp_wom_off':('ADP_WOM_OFF_3000','无口碑ADP'),'fixed_wom_on':('FIXED_WOM_ON_8000','口碑驱动固定车队'),'fixed_wom_off':('FIXED_WOM_OFF_8000','无口碑固定车队')}
    for x in ab['formal_cases']:
        id,label=alias[x['case']];caps=ROOT/x['selected_capsules_directory'] if x['model_kind']=='adp' else ROOT/x['selected_candidate_directory'];s=next(y for y in am if y['scenario']==x['case']);load_case(id,label,ROOT/x['run_directory'],x['case'],s,aq,at,x['model_kind'],caps)
        CASES[id]['certificate']=ROOT/x['final_certificate']
    for x in ab['greedy_cases']:
        id='GREEDY_WOM_'+('ON' if x['wom_feedback_enabled'] else 'OFF')+'_3000';greedy_case(x,id,('口碑驱动' if x['wom_feedback_enabled'] else '无口碑')+'贪心',read(ROOT/x['source_file']))
    cd=cb/'analysis_verified_six_20261020_v2';cm=csvread(cd/'scenario_metrics_verified.csv');cq=csvread(cd/'quarterly_metrics_verified.csv');ct=csvread(cd/'new_training_iterations_verified.csv')+csvread(cd/'reference_training_iterations_verified.csv');capids=[]
    for x in sorted(cm,key=lambda x:x['credit_limit_yuan']):
        credit=int(x['credit_limit_yuan']/10000);id='ADP_WOM_ON_'+str(credit)
        if credit==3000:check('shared_AO_same_profit',x['actual_total_profit_yuan']==CASES[id]['summary']['actual_total_profit_yuan'])
        else:load_case(id,f'ADP额度{credit}万元',pathlib.Path(x['source_run_directory']),x['scenario'],x,cq,ct,caps=pathlib.Path(x['source_run_directory'])/'selected_capsules')
        capids.append(id)
    pd=pb/'analysis_verified_price5_20261022_v2';pm=csvread(pd/'scenario_metrics.csv');pq=csvread(pd/'quarterly_metrics.csv');pt=csvread(pd/'training_iterations.csv');priceids=[]
    for x in sorted(pm,key=lambda x:x['p_o']):
        po=int(x['p_o']);id='ADP_WOM_ON_5000' if po==10 else f'ADP_PO{po}_5000'
        if po==10:check('shared_po10_same_profit',x['actual_total_profit_yuan']==CASES[id]['summary']['actual_total_profit_yuan'])
        else:load_case(id,f'ADP竞争价{po}元',pathlib.Path(x['source_run_directory']),x['scenario'],x,pq,pt,caps=pathlib.Path(x['source_run_directory'])/'selected_capsules')
        priceids.append(id)
    expdefs=[(1,'口碑与部署方式对比',['ADP_WOM_ON_3000','FIXED_WOM_ON_8000','ADP_WOM_OFF_3000','FIXED_WOM_OFF_8000']),
        (2,'口碑与贪心ADP对比',['GREEDY_WOM_ON_3000','ADP_WOM_ON_3000','GREEDY_WOM_OFF_3000','ADP_WOM_OFF_3000']),
        (3,'资金限额ADP对比',capids),(4,'市场竞争价ADP对比',priceids)]
    for id,c in CASES.items():
        c['distribution'],_=extract_capsules(c);print(json.dumps(dict(extracted=id,quarters=len(c['q']),matrix=bool(c['caps']))),flush=True)
    # Preserve each unique scientific run once. Fixed search archives include every saved candidate.
    for id,c in CASES.items():
        if c['kind']!='greedy':archive(id,c['run'])
    for batch in (wb,cb,pb):
        files=[pathlib.Path(str(p).removeprefix('\\\\?\\')) for p in fp(batch/'c').rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        files += [p for p in batch.iterdir() if p.is_file() and p.suffix in ('.json','.log','.txt')]
        if (batch/'t').exists():files += [p for p in (batch/'t').iterdir() if p.is_file() and p.suffix=='.py']
        archive(batch.name+'_frozen_controls',batch,files)
    # Original accepted analyses and final evidence stay byte-for-byte separate.
    for label,d in [('ablation_verified',wb/'analysis_verified'),('ablation_autoanalysis',wb/'analysis'),('capital_verified',cd),('market_verified',pd),('market_autoanalysis',pb/'analysis')]:archive(label,d)
    evidence=set()
    for c in CASES.values():
        if c.get('certificate'):evidence.add(c['certificate'])
    evidence.add(ROOT/ab['greedy_cases'][0]['historical_initial_matrix_certificate'])
    evidence.add(pathlib.Path(cap['scientific_evidence']['file']));evidence.add(pathlib.Path(cap['capital2500_cost_gap']['review']['file']))
    evidence.add(ROOT/market['delivery_receipt'])
    for d in (wb/'monitoring',cb/'monitoring',pb/'monitoring'):
        evidence.update(p for p in d.iterdir() if p.is_file() and p.suffix=='.json' and any(w in p.name for w in ('finality','final_selected','delivery_receipt','training_checkpoint','worker_export','authorization','preparation','terminal_delivery')))
    for p in sorted(evidence):
        if p.exists():copy(p,OUT/'provenance/accepted_evidence'/p.parent.parent.name/p.name)
    for p in ROOT.glob('scripts/new_result_*_source_plan.json'):copy(p,OUT/'provenance'/p.name)
    for n,title,ids in expdefs:
        e=OUT/f'experiment_{n}';(e/'tables').mkdir();(e/'details').mkdir();(e/'figures').mkdir();(e/'provenance').mkdir()
        qs=[];ys=[];tr=[];sums=[];distribution=[];fundaudit=[];quality=[];search=[];availability=[]
        for id in ids:
            c=CASES[id];s=dict(c['summary']);s['included_in_experiment']=n;s['shared_result_not_new_run']=sum(id in x[2] for x in expdefs)>1
            sums.append(s);qs+=c['q'];tr+=c['t'];distribution+=c['distribution'];d=e/'details'/id;d.mkdir()
            for p in (WORK/'datasets'/id).rglob('*'):
                if p.is_file():dest=d/p.relative_to(WORK/'datasets'/id);fp(dest).parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(fp(p),fp(dest))
            csvwrite(d/'selected_quarterly_metrics.csv',c['q']);csvwrite(d/'training_iterations.csv',c['t']);jwrite(d/'result_summary.json',s)
            if c['kind']=='greedy':jwrite(d/'original_greedy_forward.json',c['raw_forward'])
            else:
                for name in ('run_manifest.json','scenario_result.json','run_stage_records.json','adp_best_policy.pkl','adp_policy_selection.json','adp_financing_config.json','adp_funding_summary.json','adp_rollout_training_diagnostics.json','adp_value_functions.txt','adp_value_functions_final.txt','search_result.json','search_scan.csv'):
                    p=c['run']/name
                    if p.exists():copy(p,d/'original'/name)
                if (c['caps']/'index.json').exists():copy(c['caps']/'index.json',d/'selected_capsules/index.json')
                if c['kind']=='fixed':
                    for p in c['caps'].iterdir():
                        if p.is_file() and p.suffix in ('.json','.csv'):copy(p,d/'selected_candidate_original'/p.name)
                    for r in csvread(c['run']/'search_scan.csv'):search.append(dict(scenario_id=id,**r))
            for year in (1,2,3):
                sub=c['q'][(year-1)*4:year*4];ys.append(dict(scenario_id=id,year=year,actual_profit_yuan=sum(x['actual_profit_yuan'] for x in sub),credit_draw_yuan=sum(x['credit_draw_yuan'] for x in sub),total_rent_yuan=sum(x['total_lease_cost_yuan'] for x in sub),representative_day_demand_sum=sum(x['total_demand_representative_day'] for x in sub),representative_day_served_sum=sum(x['total_served_representative_day'] for x in sub),end_fleet=sub[-1]['fleet'],end_own_wom=sub[-1]['wom_post'],end_competitor_wom=sub[-1]['wom_o_post'],end_cash_yuan=sub[-1]['cash_after_yuan'],end_remaining_credit_yuan=sub[-1]['remaining_credit_after_yuan']))
            for q in c['q']:
                funda=dict(scenario_id=id,quarter=q['quarter'],cash_change_yuan=q['cash_after_yuan']-q['cash_before_yuan'],profit_plus_draw_yuan=q['actual_profit_yuan']+q['credit_draw_yuan'],cash_identity_error_yuan=q['cash_after_yuan']-q['cash_before_yuan']-q['actual_profit_yuan']-q['credit_draw_yuan'],upfront_rent_draw_yuan=q['lease_draw_yuan'],recomputed_rent_draw_yuan=max(q['total_lease_cost_yuan']-q['cash_before_yuan'],0),lease_budget_slack_yuan=q['lease_budget_slack_yuan']);fundaudit.append(funda)
                quality.append({k:q.get(k) for k in ['scenario_id','quarter','status','mip_gap','mip_gap_basis','proxy_objective','obj_bound','absolute_gap','objective_offset','solve_time_sec']})
            availability.append(dict(scenario_id=id,source_phase=s['selected_phase'],source_iteration=s['selected_iteration'],complete_quarters=12,full_prices_OD_flows_saved=bool(c['caps']),reason=None if c['caps'] else 'greedy标量完整；初始best0被覆盖，矩阵未另存；未借用ADP矩阵',source_run_directory=rel(c['run'])))
        comparison=[]
        pairs=[(ids[i],ids[j]) for i in range(len(ids)) for j in range(i+1,len(ids))] if n==1 else [(ids[0],ids[1]),(ids[2],ids[3])] if n==2 else []
        for a,b in pairs:
            x=CASES[a]['summary'];y=CASES[b]['summary'];comparison.append(dict(from_scenario=a,to_scenario=b,actual_profit_difference_yuan=y['actual_total_profit_yuan']-x['actual_total_profit_yuan'],profit_difference_fraction=(y['actual_total_profit_yuan']/x['actual_total_profit_yuan']-1),same_capital=x['credit_limit_yuan']==y['credit_limit_yuan'],same_WOM=x['wom_feedback_enabled']==y['wom_feedback_enabled'],same_competitor_price=x['p_o']==y['p_o'],interpretation='已保存结果的差异；资金不同的部署方式比较不是同额度受控因果对照'))
        tables={'01_scenario_totals.csv':sums,'02_quarterly_metrics.csv':qs,'03_annual_metrics.csv':ys,'04_strategy_comparison.csv':comparison,'05_adp_training_iterations.csv':tr,'06_fixed_search_scan.csv':search,'07_funding_audit.csv':fundaudit,'08_selected_solver_quality.csv':quality,'09_price_distribution.csv':distribution,'10_matrix_availability.csv':availability}
        for name,data in tables.items():csvwrite(e/'tables'/name,data)
        if n==3:
            for name in ['cost_scope_verified.csv','cost_correction_evidence.json','research_report_zh.md','delivery_audit.json','final_acceptance.json']:
                if (cd/name).exists():copy(cd/name,e/'provenance/original_verified'/name)
            jwrite(e/'provenance/capital2500_cost_gap.json',cap['capital2500_cost_gap'])
        if n==4:
            for name in ['solver_costs_separate.csv','AB_projection_distortion.csv','local_slope_checks.csv','selected_active_VF_contexts.csv','research_report_zh.txt','solver_limits_and_selected_quality.txt','verification_summary.json']:
                if (pd/name).exists():copy(pd/name,e/'provenance/original_verified'/name)
        local_sources=[dict(scenario_id=id,source_run=rel(CASES[id]['run']),source_batch=CASES[id]['run'].parent.name,source_case=CASES[id]['summary']['source_case'],source_phase=CASES[id]['summary']['selected_phase'],source_iteration=CASES[id]['summary']['selected_iteration'],archive=None if CASES[id]['kind']=='greedy' else f'../raw_archive/{id}.zip',shared_result=sum(id in x[2] for x in expdefs)>1) for id in ids]
        jwrite(e/'provenance/source_catalog.json',local_sources)
        note=['本目录为已有结果的只读整理，未运行solver、未读取pickle对象、未重评/恢复/导出策略。','价格为元/15分钟；金额原始CSV为元、Excel展示为万元且保留3位显示小数。底层数值与源精度保留。','实际利润直接累加12季度，提款不计利润，现金包含提款。无息、先付租金、不还本、不恢复额度，GAMMA=.99仍用于VF/Rollout/奖励。','需求、服务和未服务是每季度64时段代表日计数；12期之和不是三年实际人次。','prices矩阵默认值不代表真实报价。真实报价=保存service OD、UN>.5且正车队；正需求报价和真实service flow分列。索引0起始，无虚构地名/钟时。','训练只计phase=train且完整12Q，greedy_init和final_eval不计训练；best与last/回撤并列，不称Bellman收敛或全局最优。','原来源字节归档在../raw_archive，完整SHA256与原始路径在../provenance/source_files.csv。相同策略在多个experiment出现是共享展示，不重复记实验次数或求解成本。']
        if n==1:note+=['本实验ADP额度3000万元、固定8000万元，不能称同等额度受控比较。固定车队逐季度按即时利润定价，无VF/WOM奖励；搜索选中834/414辆，仅在已搜索404/306规模中最好，不证明全整数规模/全期定价最优。']
        if n==2:note+=['ON/OFF下贪心与ADP均3000万元。贪心取同次ADP的初始完整12Q greedy_init/0，非额外求解；两条贪心矩阵未保存，只有完整标量与服务加权均价，不能绘制其精确逐OD成交价格分布。']
        if n==3:note+=['完整资金点500/1000/1500/2000/2500/3000/5000万元，竞争价10元、WOM开启。3000为实验1/2 AO只读引用，5000是实验4中10元共同基准，不是新增独立试验。','2500万元结果正常完成，但成本记录不完整：3803/3917有terminal缺started，3916缺terminal、结果及时间未知；保留v2修正和未知标记，不填0、不重算补造。','资金点的近似利润未必单调，5000万元实际利润低于部分较小额度不能由此解释为理论资金越多越差。']
        if n==4:note+=['四个新价格6/8/12/14元加旧批10元只读参考，均5000万元。新四组18409次入口与10元历史4486次分列；3次新TIME_LIMIT位于B校准，原Infinity字符串及来源不改。','本次五点观察利润随竞争价增加，不能宣称一般单调性。A/B/local投影失真、活动VF网格/样本外推与预算/竞争WOM状态压缩仍见原报告。']
        text=title+'\n'+'='*len(title)+'\n\n'+'\n'.join(note)+'\n\n场景及实际利润（万元）：\n'+'\n'.join(f'{x["scenario_id"]}: {x["actual_total_profit_yuan"]/10000:.6f}，额度{x["credit_limit_yuan"]/10000:g}万元，竞争价{x["p_o"]:g}，选择{x["selected_phase"]}/{x["selected_iteration"]}' for x in sums)+'\n\n文件：paper_tables.xlsx为可读汇总；tables为全精度统一CSV；details为每个选中策略、原件及NPZ/压缩逐OD与流CSV；figures为PNG/SVG。\n'
        (e/'README.txt').write_text(text,encoding='utf-8');(e/'PLOTTING_README.txt').write_text('使用具备matplotlib的Python运行本目录plot_experiment.py即可重绘已保存结果。只读统一CSV，不启动科研求解。图中金额为万元，代表日计数保留原定义。\n',encoding='utf-8')
        script="from pathlib import Path\nimport runpy,sys\np=Path(__file__).resolve();sys.argv=[str(p),str(p.parent)];runpy.run_path(str(p.parents[1]/'tools/plot_new_results.py'),run_name='__main__')\n";(e/'plot_experiment.py').write_text(script,encoding='utf-8')
        PAYLOAD.append(dict(experiment=n,title=title,path=str(e),ids=ids,summary=sums,quarters=qs,annual=ys,training=tr,comparison=comparison,search=search,availability=availability,notes=note))
        print(json.dumps(dict(experiment=n,scenarios=len(sums),quarters=len(qs),annual=len(ys),train=len(tr))),flush=True)
    (OUT/'tools').mkdir(exist_ok=True);jwrite(WORK/'workbook_payload.json',PAYLOAD)
    csvwrite(OUT/'provenance/source_files.csv',CATALOG)
    jwrite(OUT/'provenance/raw_archive_manifest.json',dict(byte_preserved=True,archives=ARCHIVES))
    jwrite(OUT/'provenance/pre_workbook_verification.json',dict(passed=True,checks=CHECKS,check_count=len(CHECKS),source_files=SOURCES,no_solver=True,no_pickle_deserialization=True,no_solver_ledger_parsed=True,scientific_source_mutations=False,case_count=len(CASES),shared_results_not_independent_runs=True))
    (OUT/'README.txt').write_text('本次归档：2026-10-24，全部为已完成的零息实验。\nexperiment_1：口碑×多阶段/固定。\nexperiment_2：口碑×贪心/ADP。\nexperiment_3：500/1000/1500/2000/2500/3000/5000万元ADP。\nexperiment_4：竞争价6/8/10/12/14元、全部5000万元ADP。\n每组见README.txt和paper_tables.xlsx；原始来源完整ZIP保存于raw_archive、SHA256目录保存于provenance。\n实验1固定80m与ADP30m不同额度；实验2同30m；3000 AO与50m po10跨文件夹是同一结果共享。\n贪心完整矩阵不可得及capital2500成本缺口均保留，不重跑或补造。\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,checks=len(CHECKS),unique_cases=len(CASES),archives=len(ARCHIVES),workbook_payload=str(WORK/'workbook_payload.json'))),flush=True)
if __name__=='__main__':main()
