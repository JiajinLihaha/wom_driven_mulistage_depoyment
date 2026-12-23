# Experiment 2, Table 2: ablation of the value function approximation.
# Layout (user's choice of 2026-12-06): the three policies as rows, the selected metrics as columns.
# Data: Latest_Result/experiments_2/tables (amounts in CNY, service_rate as a fraction).
import csv
import json

import numpy as np

from plot_style import HERE, load_latest, series

M, K, HOUR = 1e-6, 1e-3, 3600.0

ORDER = ['GREEDY', 'ADP_CURVE', 'BASE']
LABEL = {'GREEDY': '(1) Greedy, no continuation value',
         'ADP_CURVE': '(2) ADP, fleet-value curve only',
         'BASE': '(3) ADP, fleet-value curve and reputation term'}

# Column groups: outcomes over the 12 quarters, the reputation levels they leave behind,
# and the computational price of each policy. Training and solver time are kept apart
# because they measure different things (see NOTES).
GROUPS = [('12-quarter outcomes', [('profit', 'Net profit (million CNY)', 2),
                                   ('demand', 'Platform demand (thousand requests)', 1),
                                   ('srate', 'Service rate (%)', 2)]),
          ('Reputation at Q12', [('wom', 'Focal platform', 2),
                                 ('wom_o', 'Competitor', 2)]),
          ('Computation', [('train_h', 'Training (h)', 1),
                           ('solve_s', 'Solver time (s)', 1)])]
COLUMNS = [c for _, cols in GROUPS for c in cols]

TITLE = 'Table 2. Ablation of the value function approximation: cumulative results over 12 quarters'
SETTING = ('Chengdu baseline: credit limit CNY 30 million, competitor price CNY 10 per 15 min, '
           'reputation feedback threshold 85%. All three policies face the same reputation-driven demand.')

NOTES = [
    'Policy (1) solves each quarter myopically, with no continuation value. Policies (2) and (3) '
    'use one concave piecewise-linear fleet-value curve per nonterminal quarter, with no reputation '
    'intervals; (2) sets the reputation coefficient $\\mu_s = 0$, and (3) adds the linear term '
    '$\\mu_s r_{s+1}$ that prices the demand which a better reputation brings in the next quarter. '
    'Both ADP policies train for 13 rounds; the reported results are the selected round, that is the '
    'round reaching the highest 12-quarter profit (round 4 for (2) and round 6 for (3)). Policy (1) '
    'has no training stage and supplies the initial trajectory from which both ADP policies start.',
    'Net profit is the undiscounted sum of the 12 quarterly profits, at 90 days per quarter; credit '
    'draws do not count as profit. Platform demand is summed over the 12 representative days, one '
    'per quarter, and includes demand left unserved, so it should not be read as three years of '
    'ridership. The service rate is total served requests divided by total platform demand. '
    'Reputation is the normalised word-of-mouth score at the end of quarter 12.',
    'Training time is the wall-clock time of the whole 13-round run, including the greedy '
    'initialization and the calibration step. Solver time is the summed Gurobi runtime of the 12 '
    'stage models along one forward pass of the selected policy, and is therefore comparable across '
    'all three policies. The relative MIP gap is 0.5% for forward passes and 1% for training '
    'rollouts, with no per-quarter time limit.',
]

qm = load_latest(2, 'quarterly_metrics')
tot = {r['scenario_id']: r for r in load_latest(2, 'scenario_totals')}
val = {}
for s in ORDER:
    t = tot[s]
    profit = series(qm, s, 'actual_profit_yuan')
    demand = series(qm, s, 'total_demand_representative_day')
    served = series(qm, s, 'total_served_representative_day')
    wom, wom_o = series(qm, s, 'wom_post'), series(qm, s, 'wom_o_post')
    solve = series(qm, s, 'solve_time_sec')
    assert abs(profit.sum() - float(t['actual_total_profit_yuan'])) < 1e-6, s
    assert abs(demand.sum() - float(t['sum_representative_day_demand'])) < 1e-6, s
    assert abs(served.sum() - float(t['sum_representative_day_served'])) < 1e-6, s
    assert abs(served.sum() / demand.sum() - float(t['weighted_service_rate'])) < 1e-12, s
    assert abs(wom[-1] - float(t['final_own_wom'])) < 1e-9, s
    assert abs(wom_o[-1] - float(t['final_competitor_wom'])) < 1e-9, s
    # The per-quarter solver times add up to the recorded Gurobi runtime of the forward pass.
    assert abs(solve.sum() - float(t['selected_path_available_gurobi_runtime_sec'])) < 1e-6, s
    # Greedy has no training stage at all: its phase is greedy_init and it reports no elapsed
    # time, so training time and selected round are not applicable rather than zero.
    trained = t['kind'] != 'greedy'
    assert trained == bool(t['elapsed_seconds']), s
    val[s] = dict(profit=profit.sum() * M, demand=demand.sum() * K,
                  srate=100.0 * served.sum() / demand.sum(),
                  wom=wom[-1], wom_o=wom_o[-1], solve_s=solve.sum(),
                  train_h=(float(t['elapsed_seconds']) / HOUR if trained else None),
                  rounds=(int(t['complete_train_count']) if trained else None),
                  selected=(int(t['selected_iteration']) if trained else None))

assert val['GREEDY']['train_h'] is None and val['GREEDY']['selected'] is None
assert all(val[s]['rounds'] == 13 for s in ('ADP_CURVE', 'BASE'))
assert (val['ADP_CURVE']['selected'], val['BASE']['selected']) == (4, 6)

base, curve, greedy = val['BASE']['profit'], val['ADP_CURVE']['profit'], val['GREEDY']['profit']
gains = {'curve_over_greedy': 100.0 * (curve / greedy - 1), 'base_over_greedy': 100.0 * (base / greedy - 1),
         'base_over_curve': 100.0 * (base / curve - 1), 'base_minus_curve': base - curve}


def fmt(scenario, key, dec, flavour='md'):
    v = val[scenario][key]
    if v is None:
        return {'md': '—', 'tex': '--', 'csv': ''}[flavour]
    s = ('%.' + str(dec) + 'f') % v
    if flavour == 'md':
        return s.replace('-', '−')
    if flavour == 'tex':
        return s.replace('-', '$-$')
    return s


out = HERE / 'tables' / 'exp2'
out.mkdir(parents=True, exist_ok=True)
with open(out / 'table2_ablation.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['policy'] + ['%s - %s' % (g, lab) for g, cols in GROUPS for _, lab, _ in cols])
    for s in ORDER:
        w.writerow([LABEL[s]] + [fmt(s, k, d, 'csv') for k, _, d in COLUMNS])
(out / 'table2_ablation.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_2', 'scenarios': {LABEL[s]: val[s] for s in ORDER},
     'profit_gains_pct': gains}, indent=1, default=float), encoding='utf-8')

md = ['### ' + TITLE, '', SETTING, '']
# Markdown has no colspan, so a group name sits in the first cell of its span and the
# remaining cells of that span are left blank (same convention as Table 1).
head1 = ['']
for g, cols in GROUPS:
    head1 += ['**%s**' % g] + [''] * (len(cols) - 1)
md.append('| ' + ' | '.join(head1) + ' |')
md.append('|---' + '|---:' * len(COLUMNS) + '|')
md.append('| Policy | ' + ' | '.join(lab for _, lab, _ in COLUMNS) + ' |')
for s in ORDER:
    md.append('| %s | %s |' % (LABEL[s], ' | '.join(fmt(s, k, d, 'md') for k, _, d in COLUMNS)))
md += ['', '*Notes.* ' + ' '.join(NOTES)]

spans = ' '.join('\\cmidrule(lr){%d-%d}' % (a, b) for a, b in
                 [(2, 4), (5, 6), (7, 8)])
tex = ['\\begin{tabular}{lrrrrrrr}', '\\toprule',
       ' & ' + ' & '.join('\\multicolumn{%d}{c}{%s}' % (len(cols), g) for g, cols in GROUPS) + ' \\\\',
       spans,
       'Policy & ' + ' & '.join(lab.replace('%', '\\%') for _, lab, _ in COLUMNS) + ' \\\\', '\\midrule']
for s in ORDER:
    tex.append('%s & %s \\\\' % (LABEL[s], ' & '.join(fmt(s, k, d, 'tex') for k, _, d in COLUMNS)))
tex += ['\\bottomrule', '\\end{tabular}']

(out / 'table2_ablation.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
(out / 'table2_ablation.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
print('\n'.join(md))
print('\nprofit gains: (2) over (1) %+.2f%%, (3) over (1) %+.2f%%, (3) over (2) %+.2f%% (%+.2f million)'
      % (gains['curve_over_greedy'], gains['base_over_greedy'],
         gains['base_over_curve'], gains['base_minus_curve']))
print('saved to', out)

