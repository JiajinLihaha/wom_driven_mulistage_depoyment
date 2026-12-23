# Experiments 4 and 5: price distribution by quarter, one heatmap per parameter level, with the
# service-weighted mean price drawn on top. Colour = share of the quarter's served requests carried
# at each price level (each quarter sums to 100%); the five panels share one linear colour scale.
# Data: Latest_Result/experiments_4 and _5, tables/09_price_distribution.csv; the mean-price line is
# checked against avg_price in tables/02_quarterly_metrics.csv.
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from plot_style import INK, QTICKS, load_latest, panel_title, save_fig, series, setup_style

# Same colour map as the experiment 1 heatmap (figA1).
CMAP = LinearSegmentedColormap.from_list('paper_seq', ['#FFFFFF', '#F6DAD6', '#E09A94', '#C44E4E', '#8E2F32'])
MEAN_C, COMP_C = '#222222', '#2F6FA8'
PRICES = [float(p) for p in range(6, 21)]

CASES = {
    4: dict(key='p_o', scale=1.0, levels=[6, 8, 10, 12, 14],
            title='Competitor price = %g CNY/15 min'),
    5: dict(key='feedback_threshold', scale=100.0, levels=[75, 80, 85, 90, 95],
            title='Feedback threshold = %g%%'),
}


def draw(exp):
    cfg = CASES[exp]
    tot = {r['scenario_id']: r for r in load_latest(exp, 'scenario_totals')}
    level = {s: float(tot[s][cfg['key']]) * cfg['scale'] for s in tot}
    ids = sorted(tot, key=level.get)
    assert [round(level[s]) for s in ids] == cfg['levels'], level
    comp = {s: float(tot[s]['p_o']) for s in ids}
    rows = load_latest(exp, 'price_distribution')
    qm = load_latest(exp, 'quarterly_metrics')

    W, mean = {}, {}
    for s in ids:
        m = np.zeros((len(PRICES), 12))
        for r in rows:
            if r['scenario_id'] == s:
                m[PRICES.index(float(r['price_yuan_per_15min'])), int(r['quarter']) - 1] = \
                    100.0 * float(r['within_quarter_service_weight'])
        assert np.allclose(m.sum(axis=0), 100.0), s          # each quarter normalised to 100%
        mean[s] = (np.array(PRICES)[:, None] * m).sum(axis=0) / 100.0
        assert np.allclose(mean[s], series(qm, s, 'avg_price')), s  # line = tabulated mean price
        W[s] = m
    vmax = max(W[s].max() for s in ids)

    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), constrained_layout=True)
    for i, (ax, s) in enumerate(zip(axes.flat, ids)):
        im = ax.pcolormesh(np.arange(0.5, 13.5), np.array(PRICES + [PRICES[-1] + 1]) - 0.5, W[s],
                           cmap=CMAP, vmin=0, vmax=vmax, edgecolors='white', linewidth=0.3)
        ax.axhline(comp[s], color=COMP_C, lw=0.9, ls='--', zorder=4)
        ax.plot(np.arange(1, 13), mean[s], color=MEAN_C, lw=1.2, marker='o', ms=2.6,
                mfc=MEAN_C, mec='white', mew=0.5, zorder=5)
        ax.set_xlim(0.5, 12.5)
        ax.set_xticks(QTICKS)
        ax.set_ylim(PRICES[0] - 0.5, PRICES[-1] + 0.5)
        ax.set_yticks(range(6, 21, 2))
        ax.set_xlabel('Quarter')
        ax.set_ylabel('Price (CNY/15 min)')
        ax.grid(False)
        ax.tick_params(top=False, right=False)
        panel_title(ax, '(%s) %s' % ('abcde'[i], cfg['title'] % level[s]))

    # The sixth slot holds the colour bar and the key to the two lines.
    key = axes.flat[5]
    key.axis('off')
    cax = key.inset_axes([0.08, 0.62, 0.84, 0.07])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal')
    cb.set_label('Share of served requests (%)')
    cb.ax.tick_params(length=2.5, width=0.7)
    cb.outline.set_linewidth(0.8)
    cb.outline.set_edgecolor('#555555')
    handles = [Line2D([], [], color=MEAN_C, lw=1.2, marker='o', ms=2.6, mfc=MEAN_C, mec='white', mew=0.5,
                      label='Service-weighted mean price'),
               Line2D([], [], color=COMP_C, lw=0.9, ls='--', label='Competitor price')]
    key.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.36), frameon=False,
               fontsize=8, handlelength=2.6, labelspacing=0.6)

    name = 'fig_exp%d_price_heatmap' % exp
    out = save_fig(fig, exp, name)
    (out / (name + '_data.json')).write_text(json.dumps(
        {'source': 'Latest_Result/experiments_%d/tables/09_price_distribution.csv' % exp,
         'prices': PRICES, 'vmax_pct': vmax,
         'levels': {s: level[s] for s in ids},
         'service_weight_pct': {s: W[s].tolist() for s in ids},
         'mean_price': {s: mean[s].tolist() for s in ids}}, indent=1), encoding='utf-8')
    plt.close(fig)
    print('saved', out / name, '| shared vmax %.1f%%' % vmax)
    for s in ids:
        top = W[s][PRICES.index(18.0):, 11].sum()
        below = W[s][:PRICES.index(comp[s]), 0].sum()
        print('  %-4s mean Q1 %.2f Q12 %.2f | Q1 share below competitor %.1f%% | Q12 share at 18-20 CNY %.1f%%'
              % (s, mean[s][0], mean[s][-1], below, top))


setup_style()
for exp in (4, 5):
    draw(exp)
