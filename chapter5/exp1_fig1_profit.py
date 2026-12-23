# Experiment 1, Figure 1: 12-quarter cumulative profit and drawdown of the initial capital reserve.
# Data: Latest_Result/experiments_1/tables/02_quarterly_metrics.csv (amounts in CNY).
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from plot_style import (BLUE, BLUE_L, INK, RED, RED_L, load_latest, panel_title,
                        save_fig, series, setup_style)

ON = ('ADP_ON', 'FIX_ON')
OFF = ('ADP_OFF', 'FIX_OFF')
GROUPS = [('Reputation on', ON, RED, BLUE, None), ('Reputation off', OFF, RED_L, BLUE_L, '///')]
W, GAP = 0.28, 0.36
M = 1e-6  # CNY -> million CNY

setup_style()
qm = load_latest(1, 'quarterly_metrics')
tot = {r['scenario_id']: r for r in load_latest(1, 'scenario_totals')}
profit, draw = {}, {}
for s in ON + OFF:
    q = series(qm, s, 'actual_profit_yuan', M)
    profit[s] = series(qm, s, 'cumulative_actual_profit_yuan', M)[-1]
    assert abs(profit[s] - q.sum()) < 1e-6, s
    assert abs(profit[s] - float(tot[s]['actual_total_profit_yuan']) * M) < 1e-9, s
    d = np.cumsum(series(qm, s, 'draw_yuan', M))
    # The outstanding principal equals the cumulative drawdown: no repayment in the model.
    assert np.allclose(d, series(qm, s, 'outstanding_principal_yuan', M)), s
    assert abs(d[-1] - float(tot[s]['cumulative_draw_yuan']) * M) < 1e-9, s
    draw[s] = d[-1]


def bars(ax, val, label_fmt, pad):
    for g, (_, (m, f), cm, cf, hatch) in enumerate(GROUPS):
        for x, s, colour in ((g - GAP / 2, m, cm), (g + GAP / 2, f, cf)):
            ax.bar(x, val[s], W, color=colour, edgecolor='white' if hatch else colour,
                   hatch=hatch, lw=0.6, zorder=3)
            if hatch:  # clean coloured outline on top of the hatch
                ax.bar(x, val[s], W, fill=False, edgecolor=colour, lw=0.7, zorder=4)
            ax.text(x, val[s] + pad, label_fmt % val[s], ha='center', va='bottom',
                    fontsize=8, color=INK, zorder=5)
    ax.set_xlim(-0.62, 1.62)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([g[0] for g in GROUPS])
    ax.tick_params(axis='x', length=0)
    ax.tick_params(top=False, right=False)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.1), constrained_layout=True)
bars(ax1, profit, '%.2f', 1.3)
ax1.set_ylim(0, 100)
ax1.set_yticks(range(0, 101, 20))
ax1.set_ylabel('Total profit (million CNY)')
panel_title(ax1, '(a) Total profit')
bars(ax2, draw, '%.2f', 0.5)
ax2.set_ylim(0, 40)
ax2.set_yticks(range(0, 41, 10))
ax2.set_ylabel('Drawdown of initial capital (million CNY)')
panel_title(ax2, '(b) Drawdown of initial capital')

# The hatch of a legend patch takes the edge colour, so reputation-off entries use a white
# edge to reproduce the white hatch of the bars, with the coloured outline drawn separately.
handles = [Patch(facecolor=RED, edgecolor=RED, lw=0.7, label='Multistage fleet, reputation on'),
           Patch(facecolor=BLUE, edgecolor=BLUE, lw=0.7, label='Fixed fleet, reputation on'),
           Patch(facecolor=RED_L, edgecolor='white', lw=0.7, hatch='///', label='Multistage fleet, reputation off'),
           Patch(facecolor=BLUE_L, edgecolor='white', lw=0.7, hatch='///', label='Fixed fleet, reputation off')]
ax2.legend(handles=handles, loc='upper right', frameon=False, fontsize=7.5,
           handlelength=1.5, handleheight=1.0, labelspacing=0.45, borderpad=0.2)

out = save_fig(fig, 1, 'fig1_profit_and_capital')
rec = {s: dict(net_profit_million=profit[s], drawdown_million=draw[s], multiple=profit[s] / draw[s]) for s in ON + OFF}
diff = {k: dict(profit_abs=profit[g[0]] - profit[g[1]], profit_rel=profit[g[0]] / profit[g[1]] - 1,
                draw_abs=draw[g[0]] - draw[g[1]], draw_rel=draw[g[0]] / draw[g[1]] - 1)
        for k, g in (('on', ON), ('off', OFF))}
rep = {m: dict(profit_abs=profit[m + '_ON'] - profit[m + '_OFF'],
               profit_rel=profit[m + '_ON'] / profit[m + '_OFF'] - 1) for m in ('ADP', 'FIX')}
(out / 'fig1_profit_and_capital_data.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_1', 'scenarios': rec,
     'multistage_minus_fixed': diff, 'reputation_on_minus_off': rep}, indent=1), encoding='utf-8')
print('saved to', out)
for s in ON + OFF:
    print('%-8s profit %7.2f  drawdown %6.2f  multiple %6.2fx' % (s, profit[s], draw[s], profit[s] / draw[s]))
for k, v in diff.items():
    print('multi-stage - fixed, reputation %s: profit %+.2f (%+.1f%%)  drawdown %+.2f (%+.1f%%)'
          % (k, v['profit_abs'], 100 * v['profit_rel'], v['draw_abs'], 100 * v['draw_rel']))
for k, v in rep.items():
    print('%s reputation on - off: profit %+.2f (%+.1f%%)' % (k, v['profit_abs'], 100 * v['profit_rel']))
