# Experiment 1, Figure 2: fleet size, quarterly net profit, fulfillment rate, mean price.
# Data: Latest_Result/experiments_1/tables/02_quarterly_metrics.csv (amounts in CNY, service_rate as a fraction).
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (DASHED_FIRST, ORDER, QTICKS, SCEN, legend_handles, line_kw,
                        load_latest, panel_title, save_fig, series, setup_style)

M = 1e-6  # CNY -> million CNY

setup_style()
qm = load_latest(1, 'quarterly_metrics')
q = np.arange(1, 13)
fleet = {s: series(qm, s, 'fleet') for s in ORDER}
profit = {s: series(qm, s, 'actual_profit_yuan', M) for s in ORDER}
fulfil = {s: series(qm, s, 'service_rate', 100.0) for s in ORDER}
price = {s: series(qm, s, 'served_weighted_price_yuan_per_15min') for s in ORDER}
for s in ORDER:
    served, demand = series(qm, s, 'representative_day_served'), series(qm, s, 'representative_day_demand')
    assert np.allclose(fulfil[s], 100.0 * served / demand), s
    assert np.allclose(series(qm, s, 'representative_day_unmet'), demand - served), s
    assert abs(profit[s].sum() - series(qm, s, 'cumulative_actual_profit_yuan', M)[-1]) < 1e-6, s

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), constrained_layout=True)
(ax1, ax2), (ax3, ax4) = axes
for s in DASHED_FIRST:
    kw = line_kw(s)
    ax1.plot(q, fleet[s], zorder=3, **kw)
    ax2.plot(q, profit[s], zorder=3, **kw)
    ax3.plot(q, fulfil[s], zorder=3, **kw)
    ax4.plot(q, price[s], zorder=3, **kw)
ax2.axhline(0, color='#8A8A8A', lw=0.7, ls=':', zorder=2)
# No competitor-price reference line in panel (d): removed on request, 2026-12-06.

for ax in axes.flat:
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(QTICKS)
    ax.set_xlabel('Quarter')
ax1.set_ylim(0, 1000)
ax1.set_yticks(range(0, 1001, 200))
ax1.set_ylabel('Fleet size (vehicles)')
panel_title(ax1, '(a) Deployed fleet')
ax2.set_ylim(-15, 20)
ax2.set_yticks(range(-15, 21, 5))
ax2.set_ylabel('Quarterly profit (million CNY)')
panel_title(ax2, '(b) Quarterly profit')
ax3.set_ylim(0, 105)
ax3.set_yticks(range(0, 101, 20))
ax3.set_ylabel('Fulfillment rate $Q/D$ (%)')
panel_title(ax3, '(c) Fulfillment rate')
ax4.set_ylim(9, 19)
ax4.set_yticks(range(9, 20, 2))
ax4.set_ylabel('Mean price (CNY/15 min)')
panel_title(ax4, '(d) Service-weighted mean price')

opts = dict(handles=legend_handles('full'), ncol=2, frameon=False,
            columnspacing=3.0, handlelength=2.4, labelspacing=0.5)
try:
    fig.legend(loc='outside upper center', **opts)
except Exception:
    fig.legend(loc='upper center', **opts)

out = save_fig(fig, 1, 'fig2_trajectories')
audit = {s: {'fleet': fleet[s].tolist(), 'quarterly_net_profit_million': profit[s].tolist(),
             'fulfillment_pct': fulfil[s].tolist(), 'service_weighted_price': price[s].tolist()} for s in ORDER}
(out / 'fig2_trajectories_data.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_1', 'scenarios': audit}, indent=1), encoding='utf-8')
print('saved to', out)
for s in ORDER:
    print('%s profit Q1 %7.2f Q12 %6.2f min %7.2f max %6.2f | fleet Q1 %4d Q12 %4d | Q/D Q1 %5.1f%% Q12 %5.1f%% | price Q12 %.2f'
          % (SCEN[s]['short'], profit[s][0], profit[s][-1], profit[s].min(), profit[s].max(),
             fleet[s][0], fleet[s][-1], fulfil[s][0], fulfil[s][-1], price[s][-1]))
