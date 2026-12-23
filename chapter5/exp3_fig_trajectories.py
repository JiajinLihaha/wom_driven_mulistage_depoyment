# Experiment 3: capital budget sensitivity, quarterly trajectories (2 x 3).
# Data: Latest_Result/experiments_3/tables (five credit levels, 4-12 million CNY; the 30 million
# baseline is kept in experiment 2 and is not part of this package).
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import QTICKS, load_latest, panel_title, save_fig, series, setup_style

M = 1e-6
setup_style()
qm = load_latest(3, 'quarterly_metrics')
tot = {r['scenario_id']: r for r in load_latest(3, 'scenario_totals')}
IDS = sorted(tot, key=lambda s: float(tot[s]['credit_limit_yuan']))
CREDIT = {s: float(tot[s]['credit_limit_yuan']) * M for s in IDS}
assert [CREDIT[s] for s in IDS] == [4, 6, 8, 10, 12], CREDIT
q = np.arange(1, 13)

# Light-to-dark blue ramp, higher credit darker. Five levels use the five darker shades of the
# chapter's six-shade ramp, so the lowest level stays visible.
COLORS = ['#9CB8D4', '#729BC3', '#4A7EAF', '#2C619A', '#0D4580']

data = {}
for s in IDS:
    profit = series(qm, s, 'actual_profit_yuan', M)
    cum = series(qm, s, 'cumulative_profit_wan', 1e-2)
    assert np.allclose(cum, np.cumsum(profit), atol=1e-4), s
    assert abs(cum[-1] - float(tot[s]['actual_total_profit_yuan']) * M) < 1e-4, s
    served, demand = series(qm, s, 'total_served'), series(qm, s, 'total_demand')
    assert np.allclose(series(qm, s, 'service_rate'), served / demand), s
    data[s] = dict(cum=cum, fleet=series(qm, s, 'fleet'),
                   draw=series(qm, s, 'cumulative_draw_wan', 1e-2),
                   rel=series(qm, s, 'wom_post') - series(qm, s, 'wom_o_post'),
                   capture=100.0 * served / series(qm, s, 'kappa'),
                   price=series(qm, s, 'avg_price'))
    assert data[s]['draw'].max() <= CREDIT[s] + 1e-6, s  # drawdown never exceeds the limit

fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.2), constrained_layout=True)
# Capital drawn sits top-right and reputation bottom-left, per the user's layout.
(ax1, ax2, ax4), (ax3, ax5, ax6) = axes
kw = dict(lw=1.0, marker='o', ms=2.3, zorder=3)
for col, s in zip(COLORS, IDS):
    d = data[s]
    ax1.plot(q, d['cum'], color=col, mfc=col, mec=col, label='%g M' % CREDIT[s], **kw)
    ax2.plot(q, d['fleet'], color=col, mfc=col, mec=col, **kw)
    ax3.plot(q, d['rel'], color=col, mfc=col, mec=col, **kw)
    ax4.plot(q, d['draw'], color=col, mfc=col, mec=col, **kw)
    ax5.plot(q, d['capture'], color=col, mfc=col, mec=col, **kw)
    ax6.plot(q, d['price'], color=col, mfc=col, mec=col, **kw)
    ax4.axhline(CREDIT[s], color=col, lw=0.6, ls='--', zorder=2)  # credit limit of this level

ax1.axhline(0, color='#8A8A8A', lw=0.6, ls=':', zorder=2)
ax6.axhline(10, color='#8A8A8A', lw=0.7, ls=':', zorder=2)
ax6.text(12.3, 10.15, 'Competitor', fontsize=7, color='#6E6E6E', ha='right', va='bottom')

for ax in axes.flat:
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(QTICKS)
    ax.set_xlabel('Quarter')

ax1.set_ylim(-5, 100); ax1.set_yticks(range(0, 101, 20))
ax1.set_ylabel('Total profit (million CNY)')
panel_title(ax1, '(a) Total profit')

ax2.set_ylim(0, 1000); ax2.set_yticks(range(0, 1001, 200))
ax2.set_ylabel('Fleet size (vehicles)')
panel_title(ax2, '(b) Deployed fleet')

ax3.set_ylim(0, 4); ax3.set_yticks(range(0, 5))
ax3.set_ylabel(r'Relative reputation $r - r^{\mathrm{o}}$')
panel_title(ax3, '(d) Relative reputation')

ax4.set_ylim(0, 14); ax4.set_yticks(range(0, 15, 2))
ax4.set_ylabel('Cumulative drawdown (million CNY)')
panel_title(ax4, '(c) Cumulative capital drawn')

ax5.set_ylim(0, 50); ax5.set_yticks(range(0, 51, 10))
ax5.set_ylabel(r'Market capture rate $Q/\kappa$ (%)')
panel_title(ax5, '(e) Potential market capture rate')

ax6.set_ylim(9, 17); ax6.set_yticks(range(9, 18, 2))
ax6.set_ylabel('Mean price (CNY/15 min)')
panel_title(ax6, '(f) Service-weighted mean price')

ax1.legend(title='Capital budget', title_fontsize=7.5, fontsize=7.5,
           loc='upper left', frameon=False, handlelength=1.8, labelspacing=0.4)

out = save_fig(fig, 3, 'fig_exp3_trajectories')
(out / 'fig_exp3_trajectories_data.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_3', 'credit_million': CREDIT,
     'series': {s: {k: v.tolist() for k, v in data[s].items()} for s in IDS}}, indent=1), encoding='utf-8')
print('saved to', out)
for s in IDS:
    d = data[s]
    print('%-6s credit %2g M | total %.2f | draw %.2f (%.1f%% of limit) | fleet Q12 %d | rel Q12 %.2f'
          % (s, CREDIT[s], d['cum'][-1], d['draw'][-1], 100 * d['draw'][-1] / CREDIT[s],
             d['fleet'][-1], d['rel'][-1]))
