# Experiment 1, Figure 3: potential market and platform demand.
# Platform demand D from Latest_Result tables; potential market kappa from the stored
# quarterly matrix capsules of the selected policies (identical across the four scenarios).
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import (LW, MEW, MS, ORDER, DASHED_FIRST, QTICKS, SCEN, capsule_paths,
                        legend_handles, line_kw, load_latest, panel_title, save_fig,
                        series, setup_style)

setup_style()
qm = load_latest(1, 'quarterly_metrics')
q = np.arange(1, 13)
D = {s: series(qm, s, 'representative_day_demand') for s in ORDER}

caps = capsule_paths(1)
kappa = None
for s in ORDER:
    k = np.array([float(np.load(p)['potential_demand'].sum()) for p in caps[s]])
    # The potential market follows the exogenous diffusion path, identical in all four scenarios.
    if kappa is None:
        kappa = k
    else:
        assert np.allclose(kappa, k), s
    # The matrices also reproduce the tabulated platform demand.
    assert np.allclose(D[s], [float(np.load(p)['od'].sum()) for p in caps[s]]), s
    assert np.all(D[s] <= kappa + 1e-6), s

KC = '#6E6E6E'

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.9), constrained_layout=True)
ax1.fill_between(q, 0, kappa / 1000, color='#EDEDED', linewidth=0, zorder=1)
ax1.plot(q, kappa / 1000, color=KC, lw=LW, marker='o', ms=MS, mfc=KC, mec=KC, mew=MEW, zorder=3)
for s in DASHED_FIRST:
    ax2.plot(q, D[s] / 1000, zorder=3, **line_kw(s))

for ax in (ax1, ax2):
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(QTICKS)
    ax.set_xlabel('Quarter')
ax1.set_ylim(0, 100)
ax1.set_yticks(range(0, 101, 20))
ax1.set_ylabel('Requests per day (thousand)')
panel_title(ax1, '(a) Potential market')
ax2.set_ylim(0, 25)
ax2.set_yticks(range(0, 26, 5))
ax2.set_ylabel('Requests per day (thousand)')
panel_title(ax2, '(b) Platform demand')

opts = dict(handles=legend_handles('full'), ncol=2, frameon=False,
            columnspacing=3.0, handlelength=2.4, labelspacing=0.5)
try:
    fig.legend(loc='outside upper center', **opts)
except Exception:
    fig.legend(loc='upper center', **opts)

out = save_fig(fig, 1, 'fig3_demand')
audit = {'source': 'Latest_Result/experiments_1', 'quarters': q.tolist(), 'kappa': kappa.tolist(),
         'demand': {s: D[s].tolist() for s in ORDER},
         'capture_rate_pct': {s: (100.0 * D[s] / kappa).tolist() for s in ORDER}}
(out / 'fig3_demand_data.json').write_text(json.dumps(audit, indent=1), encoding='utf-8')
print('saved to', out)
print('kappa Q1 %d Q12 %d ratio %.2f' % (kappa[0], kappa[-1], kappa[-1] / kappa[0]))
for s in ORDER:
    print('%s D Q1 %5d Q12 %6d | D/kappa Q1 %5.1f%% Q12 %5.1f%%'
          % (SCEN[s]['short'], D[s][0], D[s][-1], 100 * D[s][0] / kappa[0], 100 * D[s][-1] / kappa[-1]))
