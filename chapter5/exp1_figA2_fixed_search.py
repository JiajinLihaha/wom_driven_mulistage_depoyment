# Experiment 1, Appendix figure A2: fixed-fleet search curve (profit vs fleet size).
# Data: Latest_Result/experiments_1/tables/05_fixed_candidates.csv, completed_feasible points only.
# Sizes beyond the plotted range failed the lease-budget precheck (see 06_fixed_search_scope.json).
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (BLUE, BLUE_L, INK, LATEST_ROOT, LW, load_latest, panel_title,
                        save_fig, setup_style)

CASES = [('FIX_ON', 'Reputation on', BLUE, 'o'),
         ('FIX_OFF', 'Reputation off', BLUE_L, 's')]

setup_style()
rows = load_latest(1, 'fixed_candidates')
scope = json.loads((LATEST_ROOT / 'experiments_1' / 'tables'
                    / '06_fixed_search_scope.json').read_text(encoding='utf-8'))
tot = {r['scenario_id']: r for r in load_latest(1, 'scenario_totals')}
data = {}
for s, _, _, _ in CASES:
    pts = sorted((int(r['fixed_fleet']), float(r['actual_total_profit_yuan']) / 1e6)
                 for r in rows if r['scenario_id'] == s and r['feasible'].lower() == 'true'
                 and r['status_tag'] == 'completed_feasible')
    x = np.array([p[0] for p in pts])
    y = np.array([p[1] for p in pts])
    assert len(x) == len(set(x.tolist())), s  # one record per searched size
    assert len(x) == scope[s]['feasible_count'], s
    k = int(np.argmax(y))
    assert x[k] == scope[s]['best_fleet'], s
    assert abs(y[k] - float(tot[s]['actual_total_profit_yuan']) / 1e6) < 1e-9, s
    assert x[k] == int(tot[s]['first_fleet']) == int(tot[s]['last_fleet']), s
    data[s] = (x, y)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
for i, (ax, (s, label, colour, marker)) in enumerate(zip(axes, CASES)):
    x, y = data[s]
    k = int(np.argmax(y))
    ax.plot(x, y, color=colour, lw=LW, zorder=3)
    ax.plot(x, y, ls='none', marker=marker, ms=2.0, mfc='white', mec=colour, mew=0.5, zorder=4)
    ax.plot([x[k]], [y[k]], marker='*', ms=8, color='#C44E4E', mec='#C44E4E', zorder=5, ls='none')
    # Annotate the optimum with the fleet size only; the profit is in the text (2026-12-06).
    ax.annotate('%d vehicles' % x[k], xy=(x[k], y[k]),
                xytext=(0, -30), textcoords='offset points', fontsize=7.5, color=INK, ha='center',
                arrowprops=dict(arrowstyle='-', lw=0.6, color='#8A8A8A'))
    ax.set_xlabel('Fixed fleet size (vehicles)')
    ax.set_ylabel('Total profit (million CNY)')
    panel_title(ax, '(%s) %s' % ('ab'[i], label))
for ax in axes:
    ax.set_xlim(0, 1000)
    ax.set_xticks(range(0, 1001, 200))
    ax.set_ylim(-10, 70)
    ax.set_yticks(range(0, 61, 20))
    ax.axhline(0, color='#8A8A8A', lw=0.6, ls=':', zorder=2)

out = save_fig(fig, 1, 'figA2_fixed_search')
(out / 'figA2_fixed_search_data.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_1',
     **{s: {'fleet': data[s][0].tolist(), 'profit_million': data[s][1].tolist(),
            'best_fleet': scope[s]['best_fleet'], 'evaluated_count': scope[s]['evaluated_count'],
            'budget_precheck_count': scope[s]['budget_precheck_count'],
            'untested_count': scope[s]['untested_count']} for s, _, _, _ in CASES}},
    indent=1), encoding='utf-8')
print('saved to', out)
for s, label, _, _ in CASES:
    x, y = data[s]
    k = int(np.argmax(y))
    print('%-8s %d complete trajectories in [%d, %d] of %d evaluated | best %d -> %.4f million'
          % (s, len(x), x.min(), x.max(), scope[s]['evaluated_count'], x[k], y[k]))
