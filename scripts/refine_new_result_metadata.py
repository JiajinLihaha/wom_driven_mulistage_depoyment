"""Complete contextual display metadata and explicit zero-count price levels."""
import csv,json,pathlib,hashlib
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'New_Result';W=ROOT/'tmp/new_result_build_20261024/workbook_payload.json'
def readcsv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writecsv(p,rows):
    cols=list(dict.fromkeys(k for r in rows for k in r)) or ['no_records']
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def jwrite(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
data=json.loads(W.read_text('utf-8'));log=[]
for exp in data:
    n=exp['experiment'];e=OUT/f'experiment_{n}'
    for s in exp['summary']:
        id=s['scenario_id'];q=sorted([q for q in exp['quarters'] if q['scenario_id']==id],key=lambda q:q['quarter']);ref=(n==3 and id=='ADP_WOM_ON_3000') or (n==4 and id=='ADP_WOM_ON_5000')
        vals=dict(first_quarter_fleet=q[0]['fleet'],final_quarter_fleet=q[-1]['fleet'],final_own_wom=q[-1]['wom_post'],final_competitor_wom=q[-1]['wom_o_post'])
        for k,v in vals.items():
            if s.get(k) is not None:assert abs(s[k]-v)<2e-10,(id,k)
            s[k]=v
        p=pathlib.Path(s['source_run_directory'])/'adp_best_policy.pkl'
        if s['kind']=='adp':
            h=sha(p)
            if s.get('selected_checkpoint_sha256'):assert s['selected_checkpoint_sha256']==h
            s['selected_checkpoint_sha256']=h
        s.setdefault('original_scope_reused_reference',s.get('reused_reference'))
        s.setdefault('original_scope_new_experiment_cost_included',s.get('new_experiment_cost_included'))
        s['reused_reference']=ref
        s['new_experiment_cost_included']=False if ref or s['kind']=='greedy' else True
        s['reference_shared']=s['shared_result_not_new_run']
        s['display_role']='read_only_reference' if ref else 'saved_initial_greedy' if s['kind']=='greedy' else 'shared_saved_result' if s['shared_result_not_new_run'] else 'original_completed_result'
        jwrite(e/'details'/id/'result_summary.json',s)
        for group in ('quarters','training'):
            for r in exp[group]:
                if r['scenario_id']==id:
                    r.setdefault('original_scope_reused_reference',r.get('reused_reference'));r['reused_reference']=ref;r['display_role']=s['display_role']
        # Raw/full originals remain byte-for-byte copies. Only unified tables gain context fields.
        log.append(dict(experiment=n,scenario_id=id,reused_reference=ref,new_experiment_cost_included=s['new_experiment_cost_included'],selected_checkpoint_sha256=s.get('selected_checkpoint_sha256')))
    for fname,key in [('01_scenario_totals.csv','summary'),('02_quarterly_metrics.csv','quarters'),('05_adp_training_iterations.csv','training')]:writecsv(e/'tables'/fname,exp[key])
    for s in exp['summary']:
        id=s['scenario_id'];d=e/'details'/id
        writecsv(d/'selected_quarterly_metrics.csv',[q for q in exp['quarters'] if q['scenario_id']==id]);writecsv(d/'training_iterations.csv',[q for q in exp['training'] if q['scenario_id']==id])
    p=e/'tables/09_price_distribution.csv';old=readcsv(p);lookup={(r['scenario_id'],int(r['quarter']),float(r['price_yuan_per_15min'])):r for r in old};new=[]
    for id in exp['ids']:
        if id.startswith('GREEDY_'):continue
        for q in range(1,13):
            # These are configured price choices, with observed zero counts where absent.
            for price in range(6,21):
                r=lookup.get((id,q,float(price)))
                if r is None:r=dict(scenario_id=id,quarter=q,price_yuan_per_15min=price,real_quote_count=0,positive_demand_quote_count=0,platform_demand=0,actual_service_flow=0,within_quarter_demand_weight=0,within_quarter_service_weight=0)
                new.append(r)
    writecsv(p,new)
    for id in exp['ids']:
        d=e/'details'/id
        if not id.startswith('GREEDY_'):
            writecsv(d/'price_distribution.csv',[r for r in new if r['scenario_id']==id])
            p=d/'matrix_availability.json';obj=json.loads(p.read_text('utf-8'));obj['distribution_price_levels']=list(range(6,21));obj['zero_count_configured_price_levels_retained']=True;jwrite(p,obj)
    p=e/'README.txt';text=p.read_text('utf-8');text+='\n价格分布按冻结配置6—20元共15价位逐季列出；未出现真实报价的配置价位保留0计数，不代表补造订单。贪心矩阵不可得的两条策略不生成分布行。\n';p.write_text(text,encoding='utf-8')
    p=e/'provenance/source_catalog.json';obj=json.loads(p.read_text('utf-8'))
    for r in obj:r['display_role']=next(s['display_role'] for s in exp['summary'] if s['scenario_id']==r['scenario_id'])
    jwrite(p,obj)
jwrite(W,data);jwrite(OUT/'provenance/contextual_metadata_reconciliation.json',dict(passed=True,description='Source summary fields completed from saved quarters and opaque checkpoint hashes. Display reference/cost scope separated from original scope. No scientific values changed.',rows=log))
print('context metadata completed; full15 distributions:',[len(readcsv(OUT/f'experiment_{i}/tables/09_price_distribution.csv')) for i in range(1,5)])
