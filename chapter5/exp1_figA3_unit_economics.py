# Experiment 1, Appendix figure A3: per-vehicle-day revenue and net profit.
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (ORDER, QTICKS, SCEN, legend_handles, line_kw, load_long,
                        panel_title, save_fig, series, setup_style)

setup_style()
ue = load_long(1, 'E1_UNIT_ECONOMICS')
eco = load_long(1, 'E1_ECONOMICS')
dep = load_long(1, 'E1_DEPLOYMENT')
q = np.arange(1, 13)
rev, net = {}, {}
for s in ORDER:
    rev[s] = series(ue, s, 'revenue_per_vehicle_day')
    net[s] = series(ue, s, 'net_profit_per_vehicle_day')
    # Net profit per vehicle-day is after lease expenditure: check against the quarterly profit over 90 days.
    fleet = series(dep, s, 'fleet')
    assert np.allclose(net[s], series(eco, s, 'profit_m') * 1e6 / fleet / 90.0, atol=1e-6), s
    assert np.allclose(rev[s], series(ue, s, 'gross_revenue_daily') / fleet, atol=1e-6), s

DRAW = ['ADP_WOM_OFF_3000', 'FIXED_WOM_OFF_8000', 'ADP_WOM_ON_3000', 'FIXED_WOM_ON_8000']  # dashed first

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
for s in DRAW:
    kw = line_kw(s)
    ax1.plot(q, rev[s], zorder=3, **kw)
    ax2.plot(q, net[s], zorder=3, **kw)
ax2.axhline(0, color='#8A8A8A', lw=0.6, ls=':', zorder=2)

for ax in (ax1, ax2):
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(QTICKS)
    ax.set_xlabel('Quarter')
ax1.set_ylim(0, 700)
ax1.set_yticks(range(0, 701, 100))
ax1.set_ylabel('Revenue (CNY per vehicle-day)')
panel_title(ax1, '(a) Revenue per vehicle-day')
ax2.set_ylim(-300, 350)
ax2.set_yticks(range(-300, 351, 100))
ax2.set_ylabel('Net profit (CNY per vehicle-day)')
panel_title(ax2, '(b) Net profit per vehicle-day')

opts = dict(handles=legend_handles('full'), ncol=2, frameon=False,
            columnspacing=3.0, handlelength=2.4, labelspacing=0.5)
try:
    fig.legend(loc='outside upper center', **opts)
except Exception:
    fig.legend(loc='upper center', **opts)

out = save_fig(fig, 1, 'figA3_unit_economics')
(out / 'figA3_unit_economics_data.json').write_text(json.dumps(
    {s: {'revenue_per_vehicle_day': rev[s].tolist(), 'net_profit_per_vehicle_day': net[s].tolist()} for s in ORDER},
    indent=1), encoding='utf-8')
print('saved to', out)
for s in ORDER:
    print('%s rev Q1 %.1f Q12 %.1f | net Q1 %.1f Q12 %.1f | net turns positive Q%s'
          % (SCEN[s]['short'], rev[s][0], rev[s][-1], net[s][0], net[s][-1],
             next((i + 1 for i, v in enumerate(net[s]) if v >= 0), '-')))
