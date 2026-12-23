# Experiments 4 and 5: quarterly trajectories (2 x 2) of total profit to date, deployed fleet,
# platform demand and relative reputation, one curve per parameter level.
# Data: Latest_Result/experiments_4 and _5, tables/02_quarterly_metrics.csv.
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import QTICKS, load_latest, panel_title, save_fig, series, setup_style

# Light-to-dark blue ramp, larger parameter darker (same five shades as the experiment 3 figure).
COLORS = ['#9CB8D4', '#729BC3', '#4A7EAF', '#2C619A', '#0D4580']

CASES = {
    4: dict(key='p_o', scale=1.0, levels=[6, 8, 10, 12, 14], fmt='%g',
            legend_title='Competitor price\n(CNY/15 min)',
            ylim=dict(profit=(-10, 220, 50), fleet=(0, 1800, 300), demand=(0, 45, 10), rel=(-4, 8, 2))),
    5: dict(key='feedback_threshold', scale=100.0, levels=[75, 80, 85, 90, 95], fmt='%g%%',
            legend_title='Feedback threshold',
            ylim=dict(profit=(-10, 140, 20), fleet=(0, 1400, 200), demand=(0, 35, 5), rel=(-4, 12, 4))),
}


def draw(exp):
    cfg = CASES[exp]
    qm = load_latest(exp, 'quarterly_metrics')
    tot = {r['scenario_id']: r for r in load_latest(exp, 'scenario_totals')}
    level = {s: float(tot[s][cfg['key']]) * cfg['scale'] for s in tot}
    ids = sorted(tot, key=level.get)
    assert [round(level[s]) for s in ids] == cfg['levels'], level
    q = np.arange(1, 13)

    data = {}
    for s in ids:
        profit = series(qm, s, 'actual_profit_yuan', 1e-6)
        cum = series(qm, s, 'cumulative_profit_wan', 1e-2)
        assert np.allclose(cum, np.cumsum(profit), atol=1e-4), s
        assert abs(cum[-1] - float(tot[s]['actual_total_profit_yuan']) * 1e-6) < 1e-4, s
        data[s] = dict(profit=cum, fleet=series(qm, s, 'fleet'),
                       demand=series(qm, s, 'total_demand', 1e-3),
                       rel=series(qm, s, 'wom_post') - series(qm, s, 'wom_o_post'))

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), constrained_layout=True)
    (ax1, ax2), (ax3, ax4) = axes
    kw = dict(lw=1.0, marker='o', ms=2.3, zorder=3)
    for col, s in zip(COLORS, ids):
        d = data[s]
        ax1.plot(q, d['profit'], color=col, mfc=col, mec=col, label=cfg['fmt'] % level[s], **kw)
        ax2.plot(q, d['fleet'], color=col, mfc=col, mec=col, **kw)
        ax3.plot(q, d['demand'], color=col, mfc=col, mec=col, **kw)
        ax4.plot(q, d['rel'], color=col, mfc=col, mec=col, **kw)
    for ax in (ax1, ax4):
        ax.axhline(0, color='#8A8A8A', lw=0.6, ls=':', zorder=2)

    spec = [(ax1, 'profit', 'Total profit (million CNY)', '(a) Total profit'),
            (ax2, 'fleet', 'Fleet size (vehicles)', '(b) Deployed fleet'),
            (ax3, 'demand', 'Requests per day (thousand)', '(c) Platform demand'),
            (ax4, 'rel', r'Relative reputation $r - r^{\mathrm{o}}$', '(d) Relative reputation')]
    for ax, key, ylabel, title in spec:
        lo, hi, step = cfg['ylim'][key]
        ax.set_ylim(lo, hi)
        ax.set_yticks(np.arange(max(lo, 0) if key != 'rel' else lo, hi + 1e-9, step))
        ax.set_ylabel(ylabel)
        panel_title(ax, title)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks(QTICKS)
        ax.set_xlabel('Quarter')
        vals = np.concatenate([data[s][key] for s in ids])
        assert lo <= vals.min() and vals.max() <= hi, (exp, key, vals.min(), vals.max())

    ax1.legend(title=cfg['legend_title'], title_fontsize=7.5, fontsize=7.5, loc='upper left',
               frameon=False, handlelength=1.8, labelspacing=0.4)

    name = 'fig_exp%d_trajectories' % exp
    out = save_fig(fig, exp, name)
    (out / (name + '_data.json')).write_text(json.dumps(
        {'source': 'Latest_Result/experiments_%d' % exp, 'levels': {s: level[s] for s in ids},
         'series': {s: {k: v.tolist() for k, v in data[s].items()} for s in ids}}, indent=1), encoding='utf-8')
    plt.close(fig)
    print('saved', out / name)
    for s in ids:
        d = data[s]
        print('  %-4s profit Q12 %7.2f | fleet Q12 %4d | demand Q12 %5.2f | rel Q12 %+.2f'
              % (s, d['profit'][-1], d['fleet'][-1], d['demand'][-1], d['rel'][-1]))


setup_style()
for exp in (4, 5):
    draw(exp)
