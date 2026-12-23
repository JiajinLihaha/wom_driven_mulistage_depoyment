# Experiment 1, Table 1: 12-quarter totals of drawdown, payback, revenue, operating cost,
# lease expenditure, net profit, return on capital drawn and the Q12 platform market share.
# Layout: metrics as rows, the four scenarios as columns.
# Data: Latest_Result/experiments_1 tables, plus the stored quarterly matrices for the cost
# split and the per-stage records for the rival platform's demand D^o.
import csv
import json

import numpy as np

from plot_style import HERE, LATEST_ROOT, PROJECT_ROOT, capsule_paths, load_latest, read_csv, series

TOL = 1e-6
M = 1e-6  # CNY -> million CNY
C_A, ENERGY_PER_PERIOD, ELECTRICITY_COST, DAYS_PER_STAGE = 6.0, 1.55, 1.15, 90.0

ORDER = ['ADP_ON', 'FIX_ON', 'ADP_OFF', 'FIX_OFF']
NAME = {'ADP_ON': 'Multi-stage, reputation on', 'FIX_ON': 'Fixed fleet, reputation on',
        'ADP_OFF': 'Multi-stage, reputation off', 'FIX_OFF': 'Fixed fleet, reputation off'}

# Three panels (user's grouping of 2026-12-06): the income statement and the capital it ties up,
# then the demand-side outcome, then the supply-side decisions. Rows run from levels to ratios.
PANELS = [
    ('Panel A: Financial performance and capital use', [
        ('revenue', 'Revenue (million CNY)', 2),
        ('opcost', 'Operating cost (million CNY)', 2),
        ('lease', 'Lease expenditure (million CNY)', 2),
        ('profit', 'Cumulative net profit (million CNY)', 2),
        ('opc_share', 'Operating cost / revenue (%)', 2),
        ('lease_share', 'Lease / revenue (%)', 2),
        ('drawdown', 'Drawdown of initial capital (million CNY)', 2),
        ('min_cum', 'Deepest cumulative loss (million CNY)', 2),
        ('payback', 'Payback period (quarters)', 'Q'),
        ('multiple', 'Return on initial capital drawn', 'x')]),
    ('Panel B: Demand, service and market position', [
        ('demand_k', 'Total platform demand (thousand requests)', 1),
        ('served_k', 'Total served requests (thousand requests)', 1),
        ('srate', 'Service rate over 12 quarters (%)', 2),
        ('share_tot', 'Share of total demand over 12 quarters (%)', 2),
        ('share12', 'Platform market share at Q12 (%)', 2),
        ('wom12', 'Own reputation at Q12', 2),
        ('womo12', 'Rival reputation at Q12', 2)]),
    ('Panel C: Fleet deployment and pricing', [
        ('peak_fleet', 'Peak fleet size (vehicles)', 0),
        ('util', 'Vehicle time in service (%)', 2),
        ('trips_vd', 'Served trips per vehicle-day', 2),
        ('price', 'Service-weighted price (CNY/15 min)', 2),
        ('fare', 'Mean fare per served trip (CNY)', 2)]),
]
METRICS = [m for _, rows in PANELS for m in rows]

# Table note, kept here so the wording stays with the numbers it defines.
NOTES = (
    '*Notes.* Revenue is fare revenue, equal to the quoted price per 15 min times the trip duration; operating '
    'cost covers empty-vehicle repositioning and electricity. Revenue minus operating cost minus lease '
    'expenditure equals net profit in every quarter. The payback period is the first quarter-end at which '
    'cumulative pre-financing net cash flow turns nonnegative and remains nonnegative through Q12 (including '
    'after all subsequent lease payments); the deepest cumulative loss is the minimum of that cumulative cash '
    'flow. Return on initial capital drawn is total net profit divided by the total initial capital drawn over '
    'the 12-quarter horizon. Demand and served requests are summed over the 12 representative days, one per '
    'quarter, and should not be read as three years of ridership; the service rate is total served divided by '
    'total demand. Share of total demand is $\\sum D/\\sum(D+D^o)$ over the 12 representative days and platform '
    'market share at Q12 is $D/(D+D^o)$ in the final quarter, both measured against the competing platform '
    'rather than against the potential market. Reputation is the normalised word-of-mouth score and is '
    'identically zero when reputation feedback is disabled, shown as a dash. Vehicle time in service is the '
    'share of all vehicle time slots spent carrying passengers, and served trips per vehicle-day divides the '
    'representative-day served requests by the deployed fleet.')


def rival_demand(scenario):
    """Per-quarter demand of the competing platform, from the selected run's stage records."""
    src = LATEST_ROOT / 'experiments_1' / 'provenance' / 'selected_policy_sources.json'
    entry = next(s for s in json.loads(src.read_text(encoding='utf-8'))['scenarios']
                 if s['scenario_id'] == scenario)
    path = PROJECT_ROOT / entry['stage_records']
    if path.suffix == '.json':
        recs = sorted(json.loads(path.read_text(encoding='utf-8'))[entry['selected_section']],
                      key=lambda r: int(r['stage']))
    else:  # fixed fleet: the stage metrics sit beside the selected candidate
        recs = sorted(read_csv(path.with_name('fixed_fleet_stage_metrics.csv')),
                      key=lambda r: int(r['stage_idx']))
    assert len(recs) == 12, scenario
    return tuple(np.array([float(r[k]) for r in recs])
                 for k in ('total_demand', 'comp_demand_total', 'wom_post', 'wom_o_post'))


def cost_split(scenario, paths):
    """Revenue, rebalancing cost, electricity cost and vehicle-time split per quarter, in CNY."""
    rev, move, elec, in_service, all_slots = (np.zeros(12) for _ in range(5))
    for t, p in enumerate(paths):
        z = np.load(p)
        meta, flow, grid = z['arc_meta'], z['flows'], z['prices']
        kind, span = meta[:, 1], (meta[:, 5] - meta[:, 4]).astype(float)
        svc, reb = kind == 0, kind == 1
        quoted = grid[meta[svc, 2], meta[svc, 3], meta[svc, 4]]
        driving = (flow[svc] * span[svc]).sum() + (flow[reb] * span[reb]).sum()
        rev[t] = DAYS_PER_STAGE * (flow[svc] * quoted * span[svc]).sum()  # fare = price per 15 min x duration
        move[t] = DAYS_PER_STAGE * C_A * (flow[reb] * span[reb]).sum()
        elec[t] = DAYS_PER_STAGE * ELECTRICITY_COST * ENERGY_PER_PERIOD * driving
        in_service[t] = (flow[svc] * span[svc]).sum()
        # Service, repositioning, waiting and charging arcs together cover every vehicle time slot.
        all_slots[t] = sum((flow[kind == c] * span[kind == c]).sum() for c in (0, 1, 2, 3))
    return rev, move, elec, in_service, all_slots


qm = load_latest(1, 'quarterly_metrics')
tot = {r['scenario_id']: r for r in load_latest(1, 'scenario_totals')}
caps = capsule_paths(1)
val = {}
for s in ORDER:
    rev, move, elec, in_service, all_slots = cost_split(s, caps[s])
    opc = move + elec
    lease, prof = series(qm, s, 'lease_cost_yuan'), series(qm, s, 'actual_profit_yuan')
    # Objective of Eq. (15): 90 x (fare revenue - rebalancing cost) - 90 x electricity - lease.
    assert np.abs(rev - opc - lease - prof).max() < 1e-3, s  # closes to sub-cent on tens of millions
    assert abs(prof.sum() * M - float(tot[s]['actual_total_profit_yuan']) * M) < 1e-9, s
    assert abs(lease.sum() - float(tot[s]['total_lease_yuan'])) < 1e-6, s

    draw = np.cumsum(series(qm, s, 'draw_yuan'))
    assert np.allclose(draw, series(qm, s, 'outstanding_principal_yuan')), s  # no repayment in the model
    assert abs(draw[-1] - float(tot[s]['cumulative_draw_yuan'])) < 1e-6, s

    # Payback period (user's definition): the first quarter-end at which cumulative pre-financing
    # net cash flow turns nonnegative and stays nonnegative through Q12, including the low point
    # right after each subsequent upfront lease payment. Lease is paid at the start of a quarter
    # (Eq. 15n, A.1), so that low point is cum[q-1] - lease[q], which can fall below cum[q].
    cum = series(qm, s, 'cumulative_actual_profit_yuan')
    post_lease = np.array([(cum[i - 1] if i else 0.0) - lease[i] for i in range(12)])
    payback = next(q for q in range(1, 13)
                   if all(cum[j] >= -TOL for j in range(q - 1, 12))
                   and all(post_lease[j] >= -TOL for j in range(q, 12)))

    D, D_o, wom, wom_o = rival_demand(s)
    assert np.allclose(D, series(qm, s, 'representative_day_demand')), s
    assert np.allclose(wom, series(qm, s, 'own_wom_after')), s
    served, fleet = series(qm, s, 'representative_day_served'), series(qm, s, 'fleet')
    val[s] = dict(revenue=rev.sum() * M, opcost=opc.sum() * M, lease=lease.sum() * M, profit=prof.sum() * M,
                  opc_share=100.0 * opc.sum() / rev.sum(), lease_share=100.0 * lease.sum() / rev.sum(),
                  drawdown=draw[-1] * M, min_cum=cum.min() * M, payback=payback,
                  multiple=prof.sum() / draw[-1],
                  demand_k=D.sum() / 1e3, served_k=served.sum() / 1e3,
                  srate=100.0 * served.sum() / D.sum(),
                  share_tot=100.0 * D.sum() / (D.sum() + D_o.sum()),
                  share12=100.0 * D[-1] / (D[-1] + D_o[-1]),
                  wom12=wom[-1], womo12=wom_o[-1],
                  peak_fleet=fleet.max(), util=100.0 * in_service.sum() / all_slots.sum(),
                  trips_vd=served.sum() / fleet.sum(),
                  price=float(tot[s]['served_weighted_price_yuan_per_15min']),
                  fare=rev.sum() / (served.sum() * DAYS_PER_STAGE))
    assert abs(val[s]['srate'] - float(tot[s]['service_rate']) * 100) < 1e-9, s

# Values recomputed from Latest_Result on 2026-12-06; the payback quarters were Q8/Q9/Q5/Q7
# under the superseded New_Result setting.
assert {s: val[s]['payback'] for s in ORDER} == {'ADP_ON': 7, 'FIX_ON': 8, 'ADP_OFF': 5, 'FIX_OFF': 7}


DASH = {'md': '—', 'tex': '--', 'csv': ''}


def fmt(scenario, key, dec, flavour='md'):
    v = val[scenario][key]
    # Reputation is identically zero when the feedback loop is off: show a dash, not 0.00.
    if key in ('wom12', 'womo12') and scenario.endswith('_OFF'):
        assert v == 0.0, scenario
        return DASH[flavour]
    if dec == 'Q':
        return 'Q%d' % v
    if dec == 'x':
        return '%.2fx' % v
    s = ('%.' + str(dec) + 'f') % v
    if flavour == 'md':
        return s.replace('-', '−')          # typographic minus
    if flavour == 'tex':
        return s.replace('-', '$-$')        # text-mode hyphen would render too short
    return s


def tex_label(label):
    return label.replace('%', '\\%')        # a bare % comments out the rest of the LaTeX line


out = HERE / 'tables' / 'exp1'
out.mkdir(parents=True, exist_ok=True)
with open(out / 'table1_totals.csv', 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['panel', 'metric'] + [NAME[s] for s in ORDER])
    for panel, metrics in PANELS:
        for key, label, dec in metrics:
            w.writerow([panel, label] + [fmt(s, key, dec, 'csv') if key in ('wom12', 'womo12')
                                         else ('%d' if dec == 'Q' else '%.6f') % val[s][key]
                                         for s in ORDER])
(out / 'table1_totals.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_1',
     'panels': {panel: [k for k, _, _ in metrics] for panel, metrics in PANELS},
     'scenarios': {NAME[s]: val[s] for s in ORDER}}, indent=1, default=float), encoding='utf-8')

SHORT = ['Multi-stage', 'Fixed fleet', 'Multi-stage', 'Fixed fleet']
md = ['| | Reputation on | | Reputation off | |', '|---|---:|---:|---:|---:|',
      '| Metric | ' + ' | '.join(SHORT) + ' |']
tex = ['\\begin{tabular}{lrrrr}', '\\toprule',
       ' & \\multicolumn{2}{c}{Reputation on} & \\multicolumn{2}{c}{Reputation off} \\\\',
       '\\cmidrule(lr){2-3} \\cmidrule(lr){4-5}',
       'Metric & ' + ' & '.join(SHORT) + ' \\\\']
for i, (panel, metrics) in enumerate(PANELS):
    md.append('| **%s** | | | | |' % panel)
    tex.append(('\\midrule' if i == 0 else '\\addlinespace\\midrule'))
    tex.append('\\multicolumn{5}{l}{\\textit{%s}} \\\\' % tex_label(panel))
    tex.append('\\addlinespace[2pt]')
    for key, label, dec in metrics:
        md.append('| %s | %s |' % (label, ' | '.join(fmt(s, key, dec, 'md') for s in ORDER)))
        tex.append('%s & %s \\\\' % (tex_label(label), ' & '.join(fmt(s, key, dec, 'tex') for s in ORDER)))
md += ['', NOTES]
tex += ['\\bottomrule', '\\end{tabular}']
(out / 'table1_totals.tex').write_text('\n'.join(tex) + '\n', encoding='utf-8')
(out / 'table1_totals.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
print('\n'.join(md))
print('\nsaved to', out)
