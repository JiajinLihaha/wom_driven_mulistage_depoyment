"""Read-only five-threshold analysis. No solver or policy pickle is loaded."""
from __future__ import annotations
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def numeric(row):
    result = {}
    for key, value in row.items():
        if value in ('True', 'False'):
            result[key] = value == 'True'
        elif value == '':
            result[key] = None
        else:
            try:
                result[key] = float(value)
            except (ValueError, TypeError):
                result[key] = value
    return result


def analyze(batch, output=None, partial=False):
    batch = Path(batch).resolve()
    sys.path.insert(0, str(batch / 'c'))
    launcher = load(batch / 'c/run_wom_threshold_experiment.py', '_readonly_threshold_launcher')
    plan = launcher.verify_batch(batch)
    ref = load(batch / 't/wom_analysis_reference.py', '_readonly_wom_reference')
    core = load(batch / 't/sensitivity_analysis_core.py', '_readonly_sensitivity_core')
    output = Path(output or batch / 'analysis').resolve()
    if not output.is_relative_to(batch):
        raise ValueError('Analysis output must stay inside the new batch')
    output.mkdir(parents=True, exist_ok=False)
    sources, totals, quarters, training, details, artifacts = {}, [], [], [], {}, []
    for name, entry in plan['reference_tables'].items():
        ref.capture(entry['path'], sources)
        rows = [numeric(row) for row in csv_rows(Path(entry['path'])) if row.get('scenario_id') == 'ADP_WOM_ON_3000']
        if not rows:
            # Accepted archives use case_id in some table layouts.
            rows = [numeric(row) for row in csv_rows(Path(entry['path'])) if row.get('case_id') == 'ADP_WOM_ON_3000']
        if not rows:
            raise ValueError('Authenticated baseline table has no ADP_WOM_ON_3000 row: ' + name)
        target = totals if name.startswith('01') else quarters if name.startswith('02') else training
        for row in rows:
            row.update(scenario='threshold_75', threshold_percent=75, lambda_1=5, lambda_2=15,
                       reused_reference=True, new_experiment_cost_included=False)
            target.append(row)
    if len(totals) != 1 or len(quarters) != 12 or len(training) != 13:
        raise ValueError('Archived baseline table dimensions differ')
    for scene in plan['scenarios']:
        run = Path(scene['run_directory'])
        manifest = ref._load(run / 'run_manifest.json', sources)
        result = (ref._load(run / 'scenario_result.json', sources) if (run / 'scenario_result.json').is_file()
                  else {'status': 'not_started', 'has_complete_selected_policy': False})
        if not result.get('has_complete_selected_policy'):
            partial = True
            totals.append({'scenario': scene['name'], 'threshold_percent': scene['threshold_percent'],
                           'status': result.get('status', 'missing'), 'actual_total_profit_yuan': None,
                           'reused_reference': False, 'new_experiment_cost_included': True})
            details[scene['name']] = {'partial': True, 'result': result}
            continue
        metric, qs, ts, diagnostic, matrices = core.collect_scene(run, scene, manifest, plan, ref, sources)
        label = {'scenario': scene['name'], 'threshold_percent': scene['threshold_percent'],
                 'lambda_1': scene['lambda_1'], 'lambda_2': scene['lambda_2'], 'reused_reference': False}
        for row in [metric] + qs + ts:
            row.update(label)
        if metric['status'] != 'completed_ADP':
            partial = True
        totals.append(metric); quarters.extend(qs); training.extend(ts)
        diagnostic['reused_reference'] = False
        details[scene['name']] = diagnostic
        artifacts.extend(matrices)
    # Baseline table names and new normalized quarter names are intentionally reconciled explicitly.
    for row in quarters:
        aliases = {'quarter': ('quarter', 'stage'), 'actual_profit_yuan': ('actual_profit_yuan',),
                   'total_demand_representative_day': ('total_demand_representative_day',),
                   'total_served_representative_day': ('total_served_representative_day',)}
        for target, candidates in aliases.items():
            if row.get(target) is None:
                row[target] = next((row[k] for k in candidates if row.get(k) is not None), None)
        demand = row.get('total_demand_representative_day')
        served = row.get('total_served_representative_day')
        unmet = row.get('total_unmet_representative_day')
        if demand is not None and served is not None and unmet is not None and row.get('kappa'):
            row['service_rate'] = served / demand if demand else None
            feedback = (row['lambda_1'] * served - row['lambda_2'] * unmet) / row['kappa']
            row.update(operational_feedback=feedback, decay_contribution=-.1 * row['wom_pre'],
                       net_WOM_change=row['wom_post'] - row['wom_pre'],
                       operational_feedback_positive=feedback > 1e-10)
            ref.equal(row['wom_post'], .9 * row['wom_pre'] + feedback, 'threshold feedback decomposition')
    annual = []
    for percent in (75,80,85,90,95):
        rows = [q for q in quarters if q['threshold_percent'] == percent]
        if len(rows) != 12:
            continue
        rows.sort(key=lambda q: q['quarter'])
        for year in (1,2,3):
            ys = rows[(year-1)*4:year*4]
            annual.append({'threshold_percent':percent, 'year':year,
                           'actual_profit_yuan':sum(q['actual_profit_yuan'] for q in ys)})
    ref.write_csv(output / 'scenario_totals.csv', totals)
    ref.write_csv(output / 'quarterly_metrics.csv', quarters)
    ref.write_csv(output / 'annual_metrics.csv', annual)
    ref.write_csv(output / 'training_iterations.csv', training)
    costs = core.aggregate_costs(details, False)
    baseline = plan['baseline_reference']
    historical = json.loads(Path(baseline['run_directory'], 'scenario_result.json').read_text('utf-8'))
    summary = {'status':'partial' if partial else 'complete', 'thresholds_percent':[75,80,85,90,95],
               'baseline_read_only':True, 'new_costs_only':costs,
               'reference_costs_only':{'historical_calls':historical['solve_count'],
                                      'historical_elapsed_seconds':historical['elapsed_seconds'],
                                      'included_in_new_experiment_cost':False},
               'scenarios':totals, 'source_sha256':sources, 'selected_capsules':artifacts,
               'limitations':['Profit plateau is not Bellman convergence or global optimality.',
                              'Concave projection, budget/rival-WOM state compression and VF extrapolation remain.',
                              'Stage proxy gaps are not whole-policy actual-profit error bounds.',
                              'Counts are representative-day quantities, not three-year passenger totals.',
                              'No discounted total profit is computed or reported.']}
    ref.write_json(output / 'analysis_summary.json', summary)
    ref.write_json(output / 'diagnostics.json', details)
    lines = ['口碑反馈阈值敏感性实验', '状态：'+summary['status'],
             '3000万元额度、竞争价10元/15分钟、12季度、零息、先付租金。',
             '系数总和20；75%为历史只读基准，80/85/90/95%为独立新训练。', '',
             '门槛 | 实际总利润（万元） | 状态']
    for row in totals:
        value = row.get('actual_total_profit_yuan')
        lines.append(f"{row['threshold_percent']}% | {value/10000:.6f}" if value is not None else f"{row['threshold_percent']}% | unavailable")
    lines += ['', '运营反馈为正不等于累计口碑为正或口碑较上季上升。',
              '新四组成本与75%历史成本分列；不重复求解或扫描基准旧账本。']
    (output / 'research_report_zh.txt').write_text('\n'.join(lines), encoding='utf-8')
    for path, digest in sources.items():
        if ref.sha256(path) != digest:
            raise ValueError('Source changed during read-only analysis: '+path)
    return summary


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch-dir',required=True,type=Path)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    summary=analyze(a.batch_dir,a.output_dir,a.partial)
    print(json.dumps({'status':summary['status']},ensure_ascii=False))
