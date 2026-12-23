# Experiment 1, Appendix figure A1: service-weighted price distribution by quarter.
# Built from the stored quarterly matrix capsules of the four selected policies:
# the share of each quarter's served flow that was carried at each price level.
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from plot_style import QTICKS, capsule_paths, panel_title, save_fig, setup_style

ORDER = ['ADP_ON', 'FIX_ON', 'ADP_OFF', 'FIX_OFF']
TITLE = {'ADP_ON': '(a) Multistage fleet, reputation on', 'FIX_ON': '(b) Fixed fleet, reputation on',
         'ADP_OFF': '(c) Multistage fleet, reputation off', 'FIX_OFF': '(d) Fixed fleet, reputation off'}
CMAP = LinearSegmentedColormap.from_list('paper_seq', ['#FFFFFF', '#F6DAD6', '#E09A94', '#C44E4E', '#8E2F32'])
SERVICE_ARC = 0  # arc_type_codes in the capsule index

setup_style()
caps = capsule_paths(1)
prices = [float(p) for p in range(6, 21)]
W = {}
for s in ORDER:
    m = np.zeros((len(prices), 12))
    for t, path in enumerate(caps[s]):
        z = np.load(path)
        meta, flow, grid = z['arc_meta'], z['flows'], z['prices']
        svc = meta[:, 1] == SERVICE_ARC
        quoted = grid[meta[svc, 2], meta[svc, 3], meta[svc, 4]]
        served = flow[svc]
        total = served.sum()
        for i, p in enumerate(prices):
            m[i, t] = 100.0 * served[np.isclose(quoted, p)].sum() / total
        assert np.isclose(served[~np.isin(np.round(quoted, 6), prices)].sum(), 0.0), (s, t)
    assert np.allclose(m.sum(axis=0), 100.0), s  # each quarter is normalised to 100%
    W[s] = m
vmax = max(W[s].max() for s in ORDER)
# Colour scale capped at CAP (user decision 2026-12-11): cells above the cap take the top colour and are
# labelled with their value. All such cells are the 20 CNY row of the fixed-fleet panels, Q8-Q12.
CAP = 25.0
over = {s: [(prices[i], int(j) + 1) for i, j in np.argwhere(W[s] > CAP)] for s in ORDER}
assert all(p == 20.0 for s in ORDER for p, _ in over[s]), over
assert not over['ADP_ON'] and not over['ADP_OFF'], over
assert sum(len(v) for v in over.values()) == 9, over

fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), constrained_layout=True)
for ax, s in zip(axes.flat, ORDER):
    im = ax.pcolormesh(np.arange(0.5, 13.5), np.array(prices + [prices[-1] + 1]) - 0.5, W[s],
                       cmap=CMAP, vmin=0, vmax=CAP, edgecolors='white', linewidth=0.3)
    for i, j in np.argwhere(W[s] > CAP):
        ax.text(j + 1, prices[i], '%.0f' % W[s][i, j], ha='center', va='center',
                fontsize=5.5, color='white', zorder=5)
    ax.axhline(10, color='#2F6FA8', lw=0.9, ls='--', zorder=4)
    ax.set_xlim(0.5, 12.5)
    ax.set_xticks(QTICKS)
    ax.set_ylim(prices[0] - 0.5, prices[-1] + 0.5)
    ax.set_yticks([6, 8, 10, 12, 14, 16, 18, 20])
    ax.set_xlabel('Quarter')
    ax.set_ylabel('Price (CNY/15 min)')
    ax.grid(False)
    ax.tick_params(top=False, right=False)
    panel_title(ax, TITLE[s])
cb = fig.colorbar(im, ax=axes, orientation='horizontal', location='bottom',
                  fraction=0.05, shrink=0.55, aspect=35, pad=0.02, extend='max',
                  ticks=[0, 5, 10, 15, 20, 25])
cb.set_label('Share of served requests (%)')
cb.ax.tick_params(length=2.5, width=0.7)
cb.outline.set_linewidth(0.8)
cb.outline.set_edgecolor('#555555')

out = save_fig(fig, 1, 'figA1_price_heatmap')
(out / 'figA1_price_heatmap_data.json').write_text(json.dumps(
    {'source': 'Latest_Result/experiments_1 selected-policy capsules', 'prices': prices,
     'quarters': list(range(1, 13)), 'color_cap_pct': CAP,
     'cells_above_cap': {s: [[p, q, round(float(W[s][prices.index(p), q - 1]), 1)] for p, q in over[s]]
                         for s in ORDER},
     'service_weight_pct': {s: W[s].tolist() for s in ORDER}},
    indent=1), encoding='utf-8')
print('saved to', out, '| vmax %.1f%% | colour cap %.0f%%' % (vmax, CAP))
for s in ORDER:
    if over[s]:
        print('%-8s above cap: %s' % (s, ', '.join('Q%d %.1f%%' % (q, W[s][prices.index(p), q - 1])
                                                    for p, q in over[s])))
for s in ORDER:
    mode = [prices[int(np.argmax(W[s][:, t]))] for t in (0, 5, 11)]
    print('%-8s modal price Q1/Q6/Q12: %s | share >=15 CNY in Q12: %.1f%%'
          % (s, mode, W[s][prices.index(15.0):, 11].sum()))
