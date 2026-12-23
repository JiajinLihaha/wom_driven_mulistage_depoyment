# Section 5.5, experiment 1 table: ADP-Full under random quarterly demand fluctuations.
# Layout (user's choice of 2026-12-14): fluctuation ranges as rows, metrics as columns.
# Data: ParaTestResult/dr100_final_261214/summary only (amounts in CNY, rates as fractions).
import csv
import json

import numpy as np

from plot_style import HERE, PROJECT_ROOT, read_csv

SUMMARY = PROJECT_ROOT / 'ParaTestResult' / 'dr100_final_261214' / 'summary'
FACTORS = PROJECT_ROOT / 'ParaTestResult' / 'dr100_final_261214' / 'factors.csv'
GROUPS = ['base', 'R05', 'R10', 'R20', 'R30']
LABEL = {'base': 'Zero shock', 'R05': '±5%', 'R10': '±10%', 'R20': '±20%', 'R30': '±30%'}
N, M = 100, 1e-6

# Columns dropped by the user on 2026-12-14: Worst 10%, Within ±5% and Max drawdown.
# They are still computed and kept in the JSON for reference.
# Single header row (user, 2026-12-15): no group row above; each label names its metric in full.
COLUMNS = [('mean', 'Mean profit (million CNY)', 2), ('chg', 'Profit change (%)', 2),
           ('sd', 'Profit SD (million CNY)', 2), ('ci', '95% CI of mean profit', 2),
           ('srate', 'Fulfillment rate (%)', 2), ('wom', 'Terminal reputation gap', 2),
           ('draw', 'Capital drawdown (million CNY)', 2)]

TITLE = 'Table X. Performance of ADP-Full under random quarterly demand fluctuations'

# Setup text printed before the table (user, 2026-12-15): how both demand experiments are run.
# The procedure moved here from the notes, which are now short. Numbers are checked below.
SETUP_HEADING = 'Experimental setup for the demand tests (draft text for Section 5.5)'
SETUP = [
    'We test how ADP-Full responds when realized demand deviates from the forecast used for planning. '
    'The trained policy (the selected round in Section 5.X) is held fixed and is not retrained. Each test '
    'path is simulated over the 12 quarters with the same two-step procedure. At the start of quarter $s$, '
    'the stage model is solved with the Bass forecast of potential demand and the realized state carried '
    'over from quarter $s-1$, namely the fleet, the remaining capital and both reputations. This solution '
    'commits the numbers of new leases and renewals. The realized potential demand is then the forecast '
    'multiplied by a factor $\\varepsilon_s$, which applies to all OD pairs and time slots of the quarter. '
    'With the leases held fixed, the stage model is solved again on the realized demand to reset prices '
    'and vehicle flows. Only this second solution is booked: it determines the quarterly profit, the draw '
    'on initial capital, and the served and unserved demand that update both reputations. The forecast for '
    'the next quarter still follows the original Bass trend, so a deviation in one quarter does not alter '
    'the diffusion forecast. Total profit is the sum of the 12 realized quarterly profits. The zero-shock '
    'path ($\\varepsilon_s = 1$ for all $s$) follows the same two steps and earns CNY {base:.2f} million, '
    '{gap:.2f} million ({gap_pct:.2f}%) below the single-solve result in Section 5.X because of the 0.5% '
    'MIP gap and multiple optima. All differences are measured against this zero-shock path.',

    'Experiment 1 (random fluctuations) draws $\\varepsilon_s$ independently for each quarter from a '
    'uniform distribution on $[1-a, 1+a]$, with $a$ = 5%, 10%, 20% and 30%. Each range has {n} paths. '
    'The four ranges reuse the same {n} × 12 standardized draws, so a given path differs across ranges '
    'only in the scale of its deviations. Table X reports the mean, standard deviation and 95% confidence '
    'interval of total profit for each range, together with the path averages of the fulfillment rate, '
    'the terminal reputation gap and the drawdown of initial capital.',

    'Experiment 2 (one-quarter shocks) sets $\\varepsilon_s$ = 1.3 or 0.7 in a single quarter and '
    '$\\varepsilon_s = 1$ in all others. The shock falls in Q2, Q6 or Q10, which represent the early, '
    'middle and late phases of market growth: on the zero-shock path the fleet has {f2}, {f6} and {f10} '
    'vehicles in these quarters, and Q10 is the first quarter at the peak fleet. Quarters before the '
    'shock are identical to the zero-shock path. Because the leases are committed before the shock is '
    'observed, the fleet in the shock quarter equals that of the zero-shock path, and the policy can '
    'respond only through prices and vehicle flows; from the next quarter on it can also adjust the '
    'fleet. Fig. X traces the resulting changes in cumulative profit, service-weighted price and relative '
    'reputation. The two experiments comprise {paths} paths and {milp:,} stage MILPs, solved in '
    '{hours:.1f} hours of solver time.',
]
NOTES = [
    'Each range has 100 paths. Profit change is relative to the zero-shock path. The 95% CI uses a '
    '$t$ distribution with 99 degrees of freedom. Terminal reputation gap is $r_{13} - r^{o}_{13}$. '
    'The last three columns are path averages.',
]


def fmt(v, dec, flavour):
    if v is None:
        return {'md': '—', 'tex': '--', 'csv': ''}[flavour]
    if isinstance(v, tuple):
        a, b = (fmt(x, dec, flavour) for x in v)
        return {'md': '[%s, %s]' % (a, b), 'tex': '[%s, %s]' % (a, b), 'csv': '%s to %s' % (a, b)}[flavour]
    s = ('%.' + str(dec) + 'f') % v
    if flavour == 'md':
        return s.replace('-', '−')
    if flavour == 'tex':
        return s.replace('-', '$-$')
    return s


paths = read_csv(SUMMARY / '01_path_totals.csv')
summ = {r['scenario']: r for r in read_csv(SUMMARY / '02_random_summary.csv')}
base_profit = float(summ['base']['mean_profit_yuan'])
val = {}
for g in GROUPS:
    rows = [r for r in paths if r['scenario'] == g]
    assert len(rows) == (1 if g == 'base' else N), g
    p = np.array([float(r['total_profit_yuan']) for r in rows])
    srate = np.array([float(r['service_rate']) for r in rows])
    wom = np.array([float(r['terminal_relative_wom']) for r in rows])
    draw = np.array([float(r['draw_yuan']) for r in rows])
    s = summ[g]
    assert abs(p.mean() - float(s['mean_profit_yuan'])) < 1e-4, g
    assert abs(srate.mean() - float(s['mean_service_rate'])) < 1e-12, g
    assert abs(wom.mean() - float(s['mean_terminal_relative_wom'])) < 1e-9, g
    assert abs(draw.mean() - float(s['mean_draw_yuan'])) < 1e-4, g
    assert int(s['negative_feedback_quarters']) == 0, g  # no quarter fell below the 85% threshold
    v = dict(mean=p.mean() * M, chg=100 * (p.mean() / base_profit - 1), srate=100 * srate.mean(),
             wom=wom.mean(), draw=draw.mean() * M, draw_max=draw.max() * M)
    if g == 'base':
        v.update(sd=None, ci=None, cvar=None, within5=None)
    else:
        assert abs(p.std(ddof=1) - float(s['profit_sd_yuan'])) < 1e-4, g
        assert abs(np.sort(p)[:10].mean() - float(s['lower_cvar10_yuan'])) < 1e-4, g
        ci = (float(s['mean_profit_ci95_low_yuan']) * M, float(s['mean_profit_ci95_high_yuan']) * M)
        half = 1.9842169515086827 * p.std(ddof=1) / np.sqrt(N)  # t_{0.975, 99}
        assert abs(ci[0] - (p.mean() - half) * M) < 1e-6 and abs(ci[1] - (p.mean() + half) * M) < 1e-6, g
        assert abs(v['chg'] - float(s['mean_profit_change_pct'])) < 1e-9, g
        v.update(sd=p.std(ddof=1) * M, ci=ci, cvar=np.sort(p)[:10].mean() * M,
                 within5=100 * np.mean(np.abs(p / base_profit - 1) <= 0.05))
    val[g] = v

# Sampling check reported in the JSON and in the text, not in the table: the 100 draws happen to
# have a demand-weighted mean multiplier slightly below 1, which explains part of the mean loss.
fac = {r['path_id']: np.array([float(r['Q%d' % q]) for q in range(1, 13)]) for r in read_csv(FACTORS)}
bq = [r for r in read_csv(SUMMARY / '04_quarterly.csv') if r['scenario'] == 'base']
w = np.array([float(r['mean_total_demand']) for r in sorted(bq, key=lambda r: int(r['quarter']))])
w = w / w.sum()
decomp = {}
for g in GROUPS[1:]:
    rows = [r for r in paths if r['scenario'] == g]
    x = np.array([fac[r['path_id']] @ w - 1 for r in rows])
    y = np.array([float(r['profit_delta_yuan']) for r in rows]) * M
    slope, icpt = np.polyfit(x, y, 1)
    r2 = 1 - np.var(y - (slope * x + icpt)) / np.var(y)
    decomp[g] = dict(mean_weighted_shift_pct=100 * x.mean(), slope_million_per_pct=slope / 100,
                     intercept_million=icpt, r2=r2)

out = HERE / 'tables' / 'exp_demand'
out.mkdir(parents=True, exist_ok=True)
with open(out / 'table_random_fluctuations.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['Fluctuation range'] + [lab for _, lab, _ in COLUMNS])
    for g in GROUPS:
        wr.writerow([LABEL[g]] + [fmt(val[g][k], d, 'csv') for k, _, d in COLUMNS])
(out / 'table_random_fluctuations.json').write_text(json.dumps(
    {'source': str(SUMMARY.relative_to(PROJECT_ROOT)), 'rows': {LABEL[g]: val[g] for g in GROUPS},
     'demand_weighted_regression': decomp}, indent=1, ensure_ascii=False, default=float), encoding='utf-8')

# Numbers quoted in the setup text, each read from the batch files and checked.
BATCH = SUMMARY.parent
state = json.loads((BATCH / 'state.json').read_text(encoding='utf-8'))
assert state['status'] == 'completed' and state['checked'] == state['planned'] == 407
assert abs(state['max_mip_gap']) <= 0.005 + 1e-9
single = sum(q['original_profit'] for q in json.loads((BATCH / 'baseline_check.json').read_text(encoding='utf-8'))['quarters'])
fleet = {int(r['quarter']): int(float(r['mean_fleet_size'])) for r in bq}
assert max(fleet.values()) == fleet[10] and fleet[9] < fleet[10]  # Q10 is the first quarter at the peak
shock = {r['scenario']: r for r in read_csv(SUMMARY / '03_shock_effects.csv')}
assert all(shock[s]['matched_prefix_and_leases'] == 'True' for s in shock)
gap = (single - base_profit) * M
setup = [p.format(base=base_profit * M, gap=gap, gap_pct=100 * gap / (single * M), n=N,
                  f2=fleet[2], f6=fleet[6], f10=fleet[10], paths=state['planned'],
                  milp=state['milp_calls'], hours=state['solver_runtime_sec'] / 3600) for p in SETUP]

md = ['## ' + SETUP_HEADING, ''] + [x for p in setup for x in (p, '')] + ['### ' + TITLE, '']
md.append('| Fluctuation range | ' + ' | '.join(lab for _, lab, _ in COLUMNS) + ' |')
md.append('|---' + '|---:' * len(COLUMNS) + '|')
for g in GROUPS:
    md.append('| %s | %s |' % (LABEL[g], ' | '.join(fmt(val[g][k], d, 'md') for k, _, d in COLUMNS)))
md += ['', '*Notes.* ' + ' '.join(NOTES)]

tex_lab = lambda s: s.replace('%', '\\%').replace('±', '$\\pm$')
tex = ['\\begin{tabular}{l' + 'r' * len(COLUMNS) + '}', '\\toprule',
       'Fluctuation range & ' + ' & '.join(tex_lab(lab) for _, lab, _ in COLUMNS) + ' \\\\', '\\midrule']
for g in GROUPS:
    tex.append('%s & %s \\\\' % (tex_lab(LABEL[g]), ' & '.join(fmt(val[g][k], d, 'tex') for k, _, d in COLUMNS)))
    if g == 'base':
        tex.append('\\addlinespace')
tex += ['\\bottomrule', '\\end{tabular}']

# ---- Experiment 2 reference data (user, 2026-12-15): the numbers behind fig_shock_response,
# appended to the Markdown only, for quoting in the text. Read through the figure script's own
# loader so the values are exactly those plotted (and pass its asserts).
from dr_fig_shock_response import load as load_shocks, SHOCK_Q

shk = load_shocks()
by_q = {}
for r in read_csv(SUMMARY / '04_quarterly.csv'):
    by_q.setdefault(r['scenario'], {})[int(r['quarter'])] = r
base_q = by_q['base']
SC = [('S%02d%s' % (q, s), 'Q%d %s30%%' % (q, '+' if s == 'p' else '−')) for q in SHOCK_Q for s in 'pm']
sgn = lambda x, d: (('%+.' + str(d) + 'f') % x).replace('-', '−') if abs(x) >= 0.5 * 10 ** -d else ('%.' + str(d) + 'f') % 0


def qcol(s):
    return int(s[1:3])


md += ['', '## Data behind Fig. X (Experiment 2, one-quarter demand shocks)', '',
       'All values are differences from the zero-shock path in the same quarter, except where marked as levels. '
       'Profit in million CNY, price in CNY/15 min (service-weighted), fleet in vehicles. '
       'Quarters before the shock are identical to the zero-shock path (all differences 0).', '',
       '### Summary by shock', '',
       '| Shock | Profit, shock quarter | Profit, later quarters | Profit, 12 quarters | Price, shock quarter '
       '| Relative reputation, shock quarter | Relative reputation, Q12 | Fulfillment rate, shock quarter (%) |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
summary_rows = {}
for s, lab in SC:
    q, d, e = qcol(s), shk[s], shock[s]
    row = dict(direct=d['cum'][q - 1], later=d['cum'][-1] - d['cum'][q - 1], total=d['cum'][-1],
               price=d['price'][q - 1], wom_q=d['wom'][q - 1], wom_12=d['wom'][-1],
               svc=100 * d['service_rate'][q - 1])
    assert abs(row['later'] - float(e['subsequent_delta_yuan']) * M) < 1e-6, s
    assert abs(row['wom_q'] - float(e['relative_wom_delta_at_shock'])) < 1e-9, s
    summary_rows[lab] = row
    md.append('| %s | %s | %s | %s | %s | %s | %s | %.2f |' % (
        lab, sgn(row['direct'], 2), sgn(row['later'], 2), sgn(row['total'], 2), sgn(row['price'], 2),
        sgn(row['wom_q'], 3), sgn(row['wom_12'], 3), row['svc']))
svc0 = {q: 100 * float(base_q[q]['mean_service_rate']) for q in SHOCK_Q}
md += ['', 'Zero-shock fulfillment rate in Q2 / Q6 / Q10: %.2f / %.2f / %.2f%%. '
       '"Later quarters" is the change accumulated after the shock quarter through Q12.'
       % (svc0[2], svc0[6], svc0[10]), '']

QUARTERLY = [
    ('cum', 'Cumulative profit change (million CNY), panels (a)-(c)', 2, None),
    ('price', 'Price change (CNY/15 min), panels (d)-(f)', 2, 'mean_service_weighted_price'),
    ('wom', 'Relative reputation change, panels (g)-(i)', 3, 'mean_relative_wom'),
    ('profit_q', 'Quarterly profit change (million CNY), not plotted', 2, 'mean_profit_yuan'),
    ('fleet', 'Fleet size change (vehicles), not plotted', 0, 'mean_fleet_size'),
]
qhead = '| Shock | ' + ' | '.join('Q%d' % i for i in range(1, 13)) + ' |'
qrule = '|---' + '|---:' * 12 + '|'
long_rows = []
for key, title, dec, level_field in QUARTERLY:
    md += ['### ' + title, '', qhead, qrule]
    if level_field:
        scale = M if level_field == 'mean_profit_yuan' else 1.0
        lv = [float(base_q[i][level_field]) * scale for i in range(1, 13)]
        md.append('| *Zero-shock level* | ' + ' | '.join(('%.' + str(dec) + 'f') % x for x in lv).replace('-', '−') + ' |')
    for s, lab in SC:
        v = shk[s][key]
        md.append('| %s | %s |' % (lab, ' | '.join(sgn(x, dec) for x in v)))
        long_rows += [[lab, key, i + 1, round(float(x), 6)] for i, x in enumerate(v)]
    md.append('')
assert all(abs(shk[s]['fleet'][qcol(s) - 1]) < 1e-9 for s, _ in SC)  # fleet is locked in the shock quarter

with open(out / 'shock_response_quarterly.csv', 'w', newline='', encoding='utf-8') as f:
    wr = csv.writer(f)
    wr.writerow(['shock', 'metric', 'quarter', 'change_from_zero_shock'])
    wr.writerows(long_rows)

(out / 'table_random_fluctuations.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
(out / 'table_random_fluctuations.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
print('\n'.join(md))
print(json.dumps(decomp, indent=1))
print('saved to', out)
