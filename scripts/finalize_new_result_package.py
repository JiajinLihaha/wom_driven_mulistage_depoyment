"""Finalize the saved-result package; inspect exported XLSX without Excel/solver."""
import csv,hashlib,json,math,pathlib,shutil,zipfile,xml.etree.ElementTree as ET
from datetime import datetime,timezone
ROOT=pathlib.Path(__file__).resolve().parents[1];OUT=ROOT/'New_Result';WORK=ROOT/'tmp/new_result_build_20261024'
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main','r':'http://schemas.openxmlformats.org/package/2006/relationships','c':'http://schemas.openxmlformats.org/drawingml/2006/chart'}
checks=[]
def check(name,ok):
    checks.append(dict(name=name,passed=bool(ok)))
    if not ok:raise AssertionError(name)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1024*1024),b''):h.update(c)
    return h.hexdigest()
def jr(p):return json.loads(p.read_text('utf-8-sig'))
def jw(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def cr(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def cw(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def close(a,b):return math.isclose(float(a),float(b),rel_tol=2e-12,abs_tol=2e-5)
table_catalog=[];dictionary={};books=[]
payload=jr(WORK/'workbook_payload.json');bqa=jr(WORK/'workbook_verification.json')
descriptions={'scenario_id':'统一策略ID；同ID跨experiment是同一保存策略共享展示','source_scenario':'原正式输出场景名，不因重新分组更改','source_run_directory':'正式原始运行目录','label':'当前对比图/表的场景显示名','selected_phase':'选中策略来源；train/greedy_init；固定见best_fleet','selected_iteration':'原选中训练轮或greedy_init/0，固定不适用','complete_train_count':'只计phase=train且完整12季度的训练轮','selected_checkpoint_sha256':'选中策略PKL的SHA256，仅复制和hash，未反序列化','reused_reference':'当前experiment中的只读参考标记','original_scope_reused_reference':'原来源scope参考标记，区别于本次分组','new_experiment_cost_included':'当前展示成本scope标记，共享策略不重复累计','original_scope_new_experiment_cost_included':'原来源成本scope标记','shared_result_not_new_run':'多个experiment展示同一保存策略，不是新增科研运行','display_role':'当前文件夹中原完成结果/共享结果/只读参考/原始贪心身份','actual_total_profit_yuan':'12季度实际净利润直接相加，不含提款、不输出折扣总利润','actual_profit_yuan':'本季度已扣租金及适用利息的实际净利润，本批利率0','total_credit_draw_yuan':'先付租金时序下累计实际提款，不含任何还本/循环授信','total_lease_cost_yuan':'本季期初全部租金','service_weighted_avg_price_yuan_per_15min':'按本平台实际service flow加权的单位时间价格','sum_representative_day_demand':'12个季度代表日需求之和，不是三年实际人次','weighted_service_rate':'代表日总服务/总需求，按匹配总体计算','mip_gap':'阶段代理目标相对Gap，非全期实际利润误差界','proxy_objective':'阶段代理目标，区别于本季实际利润','matrix_availability':'完整选中NPZ或贪心未另存矩阵','cost_accounting_complete':'原有成本记录完整性；2500万元存在已知未知成本','max_train_drawdown_yuan':'训练完整前向相对截至当轮历史峰值的最大回撤','last_below_best_yuan':'最后完整train实际利润比best低的金额','real_quote_count':'真实service OD、UN>.5且正车队的报价位置数','positive_demand_quote_count':'真实报价且所选平台OD需求>0的位置数','platform_demand':'所选价位本平台代表日需求，含未服务','actual_service_flow':'所选价位代表日实际service流','within_quarter_demand_weight':'当季该价位平台需求/当季全部真实报价需求','within_quarter_service_weight':'当季该价位service流/当季全部service流','full_prices_OD_flows_saved':'是否保存完整12季度执行矩阵；greedy为False，不补造'}
def unit(k):
    if k.endswith('_yuan') or k in ('proxy_objective','obj_bound','absolute_gap','objective_offset','three_year_profit'):return '元'
    if 'price' in k or k=='p_o':return '元/15分钟' if 'trip' not in k else '元/次'
    if k in ('mip_gap','service_rate','weighted_service_rate','credit_usage_fraction','min_lease_budget_slack_fraction','profit_difference_fraction','within_quarter_demand_weight','within_quarter_service_weight'):return '比例（0—1）；显示百分比时乘100'
    if 'seconds' in k or k.endswith('_sec') or k in ('solve_time','elapsed_seconds'):return '秒'
    if 'wom' in k.lower() and k not in ('wom_feedback_enabled','model_variant') and not k.endswith('_role'):return '原始WOM指标（未舍入）'
    if 'fleet' in k or k in ('r_new','r_cont'):return '辆'
    if 'demand' in k or 'served' in k or 'unmet' in k:return '代表日计数（64时段）；非三年人次'
    if k in ('quarter','iteration','year','complete_train_count','recorded_candidate_count','feasible_candidate_count','unresolved_candidate_count','solve_count','solve_entry_attempt_count','real_quote_count','positive_demand_quote_count'):return '整数编号/计数（按字段定义）'
    return '文本/布尔/原定义；不自动补0'
for p in payload:
    n=p['experiment'];e=OUT/f'experiment_{n}';tables=e/'tables'
    for f in sorted(tables.glob('*.csv')):
        rs=cr(f);keys=list(rs[0]) if rs else next(csv.reader(f.open(encoding='utf-8-sig')),[])
        table_catalog.append(dict(experiment=n,file=f.relative_to(OUT).as_posix(),rows=len(rs),columns=len(keys),full_precision=True,sha256=sha(f)))
        for k in keys:dictionary.setdefault(k,dict(field=k,unit=unit(k),description=descriptions.get(k,'保留原正式输出字段含义；source_case/model_variant/状态等不按当前全局配置重解释。')))
    check(f'exp{n}:summary_count',len(cr(tables/'01_scenario_totals.csv'))==[4,4,7,5][n-1]);check(f'exp{n}:quarter_count',len(cr(tables/'02_quarterly_metrics.csv'))==[48,48,84,60][n-1]);check(f'exp{n}:annual_count',len(cr(tables/'03_annual_metrics.csv'))==[12,12,21,15][n-1]);check(f'exp{n}:train_count',len(cr(tables/'05_adp_training_iterations.csv'))==[26,26,91,65][n-1]);check(f'exp{n}:distribution_count',len(cr(tables/'09_price_distribution.csv'))==[720,360,1260,900][n-1])
    # Exact raw monetary inputs and saved formula caches in the exported workbook.
    with zipfile.ZipFile(e/'paper_tables.xlsx')as z:
        check(f'exp{n}:xlsx_crc',z.testzip() is None)
        wb=ET.fromstring(z.read('xl/workbook.xml'));rel=ET.fromstring(z.read('xl/_rels/workbook.xml.rels'));relmap={x.attrib['Id']:x.attrib['Target'] for x in rel}
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            strings=[''.join(x.itertext()) for x in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('s:si',NS)]
        sheets={};formula_count=0
        for s in wb.findall('s:sheets/s:sheet',NS):
            rid=s.attrib['{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id'];target=relmap[rid];target=target.lstrip('/') if target.startswith('/') else 'xl/'+target
            xml=ET.fromstring(z.read(target));cells={}
            for c in xml.findall('.//s:sheetData/s:row/s:c',NS):
                check(f'exp{n}:{s.attrib["name"]}:{c.attrib["r"]}:no_cell_error',c.attrib.get('t')!='e')
                v=c.find('s:v',NS);text=v.text if v is not None else None
                if c.attrib.get('t')=='s':value=strings[int(text)]
                elif c.attrib.get('t')=='inlineStr':value=''.join(c.find('s:is',NS).itertext())
                elif c.attrib.get('t')=='b':value=text=='1'
                else:
                    try:value=float(text) if text is not None else None
                    except ValueError:value=text
                cells[c.attrib['r']]=dict(value=value,formula=c.findtext('s:f',None,NS))
                if cells[c.attrib['r']]['formula']:formula_count+=1
            sheets[s.attrib['name']]=cells
        check(f'exp{n}:sheet_count',len(sheets)==(5 if n==1 else 4))
        for i,r in enumerate(p['summary'],6):
            c=sheets['结果总览'][f'D{i}'];check(f'exp{n}:{r["scenario_id"]}:xlsx_total_cache',bool(c['formula']) and close(c['value']*10000,r['actual_total_profit_yuan']))
            check(f'exp{n}:{r["scenario_id"]}:xlsx_draw_cache',close(sheets['结果总览'][f'G{i}']['value']*10000,r['total_credit_draw_yuan']))
        for i,r in enumerate(p['annual'],6):check(f'exp{n}:annual_cache:{i}',close(sheets['年度明细'][f'C{i}']['value']*10000,r['actual_profit_yuan']))
        for i,r in enumerate(p['quarters'],6):
            check(f'exp{n}:quarter_raw_profit:{i}',sheets['季度明细'][f'D{i}']['value']==r['actual_profit_yuan']);check(f'exp{n}:quarter_raw_WOM:{i}',sheets['季度明细'][f'H{i}']['value']==r['wom_post'])
        charts=[name for name in z.namelist() if name.startswith('xl/') and '/charts/' in name and name.endswith('.xml') and '/_rels/' not in name]
        check(f'exp{n}:native_chart',len(charts)==1)
        chart=ET.fromstring(z.read(charts[0]));minimum=chart.findall('.//c:valAx/c:scaling/c:min',NS);check(f'exp{n}:bar_zero_baseline',any(float(x.attrib['val'])==0 for x in minimum));check(f'exp{n}:live_chart_formula',bool(chart.findall('.//c:f',NS)))
        books.append(dict(experiment=n,sheets=list(sheets),formulas=formula_count,summary_and_annual_formula_caches_match=True,no_error_cells=True,native_chart_zero_baseline=True,sha256=sha(e/'paper_tables.xlsx')))
    for suffix in ('png','svg'):check(f'exp{n}:four_{suffix}',len(list((e/'figures').glob('*.'+suffix)))==4)
    text=(e/'README.txt').read_text('utf-8').replace('金额原始CSV为元、Excel展示为万元且保留3位显示小数。','金额原始CSV为元；Excel总览与年度用万元，季度原值页用元，训练页并列元/万元；金额显示保留3位小数，以表头为准。');(e/'README.txt').write_text(text,encoding='utf-8')
    inspector=e/'paper_tables.xlsx.inspect.ndjson'
    if inspector.exists():
        dest=OUT/f'provenance/workbook_inspection_experiment_{n}.ndjson';check('inspection_target_absent:'+str(n),not dest.exists());inspector.rename(dest)
    cw(e/'provenance/table_catalog.csv',[x for x in table_catalog if x['experiment']==n])
for fn in ['independent_ablation_archive_audit.json','independent_ablation_archive_amendment.json','independent_capital_archive_audit.json','independent_market_archive_audit.json']:
    obj=jr(OUT/'provenance'/fn);check('independent_audit_passed:'+fn,obj.get('passed',obj.get('status') in ('passed','PASS')))
for r in bqa:check('artifact_error_scan_zero:'+str(r['experiment']),'matched 0 entries' in r['error_scan'])
cw(OUT/'provenance/table_catalog.csv',table_catalog);cw(OUT/'provenance/data_dictionary.csv',list(dictionary.values()))
jw(OUT/'provenance/workbook_export_verification.json',dict(passed=True,workbooks=books,checks=checks,check_count=len(checks),visual_reviewed_sheets=17,visual_reviewed_scientific_figures=16,source_monetary_tolerance_yuan=2e-5,Excel_native_application_not_opened=True,formulas_recalculated_in_artifact_tool_and_saved_caches_verified=True))
for fn in ['build_new_result_archive.py','refine_new_result_metadata.py','finalize_new_result_package.py']:
    # Source builder provenance only, not a user-facing dependency or authoring claim.
    p=ROOT/'scripts'/fn
    if p.exists():shutil.copyfile(p,OUT/'provenance'/fn)
files=[p for p in OUT.rglob('*') if p.is_file() and p.name not in ('package_manifest.json','final_archive_receipt.json')]
manifest=dict(status='completed_existing_results_archive',created_at_utc=datetime.now(timezone.utc).isoformat(),reporting_date='2026-10-24',experiments=[dict(folder=f'experiment_{i}',strategies=[4,4,7,5][i-1],quarter_rows=[48,48,84,60][i-1],annual_rows=[12,12,21,15][i-1],training_rows=[26,26,91,65][i-1]) for i in range(1,5)],unique_saved_strategy_cases=16,unique_original_scientific_runs=14,greedy_trajectories_are_initialization_subsets=2,new_scientific_runs_started=0,pickle_deserializations=0,solver_cost_ledger_parses=0,original_source_or_old_Result_mutations=False,original_ZIP_archives=22,scientific_limitations_preserved=['experiment1 ADP30m versus fixed80m','two greedy matrices not separately saved','capital2500 unknown cost call3916 and missing starts3803/3917','shared AO and po10 across folders not additional independent experiments','no Bellman convergence/global optimum claims'],files={p.relative_to(OUT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(files)})
jw(OUT/'provenance/package_manifest.json',manifest)
receipt=dict(passed=True,at_utc=datetime.now(timezone.utc).isoformat(),final_manifest='provenance/package_manifest.json',final_manifest_sha256=sha(OUT/'provenance/package_manifest.json'),files=len(files),bytes=sum(v['bytes'] for v in manifest['files'].values()),workbooks=4,CSV_tables=len(table_catalog),scientific_figures_png_svg_pairs=16,source_byte_archives=22,source_byte_checks=jr(OUT/'provenance/pre_workbook_verification.json')['check_count'],independent_evidence_files=4,final_export_checks=len(checks),all_requested_folders_populated=True,new_solver_calls=0,no_source_modifications=True)
jw(OUT/'provenance/final_archive_receipt.json',receipt);print(json.dumps(receipt,ensure_ascii=False))
