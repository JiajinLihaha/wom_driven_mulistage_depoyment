# Experiments 3, 4, 5: sensitivity of total profit. Three panels side by side, each with its own y-axis.
# Data: Latest_Result/experiments_3, _4, _5 tables/01_scenario_totals.csv (12-quarter actual profit).
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from plot_style import INK, load_latest, panel_title, save_fig, setup_style

M = 1e-6
W = 0.55  # bar width as a fraction of the tick spacing

# Palette sampled from Wang et al. (2026, TR-C 193, Fig. 22): yellow, blue, green with blue in the middle.
YELLOW, BLUEG, GREEN = '#E0CFAB', '#7F94B1', '#BCC9C2'

setup_style()


def totals(exp, key, scale=1.0):
    rows = load_latest(exp, 'scenario_totals')
    pts = sorted((float(r[key]) * scale, float(r['actual_total_profit_yuan']) * M, r['scenario_id']) for r in rows)
    return [p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts]


x3, y3, id3 = totals(3, 'credit_limit_yuan', M)        # credit limit, million CNY
x4, y4, id4 = totals(4, 'p_o')                           # competitor price, CNY/15 min
x5, y5, id5 = totals(5, 'feedback_threshold', 100.0)     # reputation feedback threshold, %
assert x3 == [4, 6, 8, 10, 12] and x4 == [6, 8, 10, 12, 14] and x5 == [75, 80, 85, 90, 95]

# The baseline point of experiments 4 and 5 (p_o = 10, threshold 85%) is the experiment-1 ADP_ON run.
base = sum(float(r['actual_profit_yuan']) for r in load_latest(1, 'quarterly_metrics')
           if r['scenario_id'] == 'ADP_ON') * M
assert abs(y4[x4.index(10)] - base) < 1e-6 and abs(y5[x5.index(85)] - base) < 1e-6

PANELS = [(x3, y3, YELLOW, 'Initial capital budget (million CNY)', '(a) Capital limit sensitivity', (0, 100), 20),
          (x4, y4, BLUEG, 'Competitor price (CNY/15 min)', '(b) Competitor price sensitivity', (0, 240), 40),
          (x5, y5, GREEN, 'Reputation feedback threshold (%)', '(c) Service quality standard sensitivity', (0, 150), 30)]

fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.0), constrained_layout=True)
for ax, (xs, ys, fill, xlabel, ptitle, ylim, step) in zip(axes, PANELS):
    bw = float(np.min(np.diff(xs))) * W
    ax.bar(xs, ys, width=bw, color=fill, edgecolor='white', lw=0.6, zorder=3)
    for x, y in zip(xs, ys):
        ax.text(x, y + ylim[1] * 0.015, '%.1f' % y, ha='center', va='bottom', fontsize=7, color=INK, zorder=5)
    ax.set_xticks(xs)
    ax.set_xticklabels(['%g' % v for v in xs])
    ax.set_xlabel(xlabel)
    ax.set_ylim(*ylim)
    ax.set_yticks(range(ylim[0], ylim[1] + 1, step))
    ax.set_ylabel('Total profit (million CNY)')
    panel_title(ax, ptitle)

out = save_fig(fig, 345, 'fig_sensitivity_profit')
data = {'source': 'Latest_Result/experiments_3, _4, _5',
        'exp3': dict(scenario=id3, credit_million=x3, profit_million=y3),
        'exp4': dict(scenario=id4, competitor_price=x4, profit_million=y4),
        'exp5': dict(scenario=id5, threshold_pct=x5, profit_million=y5)}
(out / 'fig_sensitivity_profit_data.json').write_text(json.dumps(data, indent=1), encoding='utf-8')
print('saved to', out)
for label, xs, ys in (('credit', x3, y3), ('p_o', x4, y4), ('threshold', x5, y5)):
    print('%-9s %s | span %.2f (%.1f%% of min)' % (label, ' '.join('%g:%.2f' % p for p in zip(xs, ys)),
                                                   max(ys) - min(ys), 100 * (max(ys) - min(ys)) / min(ys)))
