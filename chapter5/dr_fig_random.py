"""Section 5.5, experiment 1: ADP-Full under random quarterly demand fluctuations.

Four box-plot panels (median line, box = IQR, whiskers = 1.5 IQR, circles = paths beyond) over the
+/-5/10/20/30% ranges (100 paths each), with the zero-shock path as a dotted reference.
Based on the batch figure `dr100_final_261214/figures/random_fluctuations`; user changes of
2026-12-14: wider fixed y range for fulfillment, no mean marker, panel order.
Reads only ParaTestResult/dr100_final_261214/summary.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, ScalarFormatter

from plot_style import setup_style, panel_title, read_csv, PROJECT_ROOT

SUMMARY = PROJECT_ROOT / 'ParaTestResult' / 'dr100_final_261214' / 'summary'
OUT = Path(__file__).resolve().parent / 'figures' / 'exp_demand'
NAME = 'fig_random_fluctuations'
GROUPS = ('R05', 'R10', 'R20', 'R30')
XLAB = ['±5%', '±10%', '±20%', '±30%']
FILL = ('#C6D5E5', '#9CB8D4', '#729BC3', '#4A7EAF')
EDGE, MEDIAN = '#346898', '#112D46'
N = 100

# Panel order (user, 2026-12-14): profit, drawdown / fulfillment, reputation.
# Fulfillment: the default range (about 99.0-99.8%) made 0.1-point differences look large.
PANELS = [
    ('total_profit_yuan', 1e-6, '(a) Total profit', 'Total profit (million CNY)', None),
    ('draw_yuan', 1e-6, '(b) Drawdown of initial capital', 'Drawdown (million CNY)', None),
    ('service_rate', 100, '(c) Fulfillment rate', 'Fulfillment rate (%)', ((98.5, 100.0), [98.5, 99.0, 99.5, 100.0])),
    ('terminal_relative_wom', 1, '(d) Terminal relative reputation', r'$r_{13}-r^{\mathrm{o}}_{13}$', None),
]


def load():
    paths = {r['path_id']: r for r in read_csv(SUMMARY / '01_path_totals.csv')}
    summ = {r['scenario']: r for r in read_csv(SUMMARY / '02_random_summary.csv')}
    data = {}
    for key, scale, *_ in PANELS:
        base = float(paths['base'][key]) * scale
        vals = {}
        for g in GROUPS:
            ids = ['%s_%02d' % (g, j) for j in range(1, N + 1)]
            assert all(paths[i]['scenario'] == g for i in ids), g
            assert sum(r['scenario'] == g for r in paths.values()) == N, g
            vals[g] = np.array([float(paths[i][key]) for i in ids]) * scale
        data[key] = dict(baseline=base, by_scenario=vals)
    # Cross-check against the batch's own summary table.
    for g in GROUPS:
        s = summ[g]
        assert int(s['complete_paths']) == N
        p = data['total_profit_yuan']['by_scenario'][g] / 1e-6
        assert abs(p.mean() - float(s['mean_profit_yuan'])) < 1e-4, g
        assert abs(p.std(ddof=1) - float(s['profit_sd_yuan'])) < 1e-4, g
        assert abs(np.sort(p)[:10].mean() - float(s['lower_cvar10_yuan'])) < 1e-4, g
        assert abs(data['service_rate']['by_scenario'][g].mean() / 100 - float(s['mean_service_rate'])) < 1e-12, g
        assert abs(data['draw_yuan']['by_scenario'][g].mean() / 1e-6 - float(s['mean_draw_yuan'])) < 1e-4, g
        assert abs(data['terminal_relative_wom']['by_scenario'][g].mean()
                   - float(s['mean_terminal_relative_wom'])) < 1e-9, g
    assert abs(data['total_profit_yuan']['baseline'] - float(summ['base']['mean_profit_yuan']) * 1e-6) < 1e-9
    return data


def main():
    setup_style()
    data = load()
    fig, axes = plt.subplots(2, 2, figsize=(7.35, 5.05))
    fig.subplots_adjust(left=.096, right=.985, bottom=.1, top=.878, hspace=.56, wspace=.29)
    for ax, (key, scale, title, ylabel, yfix) in zip(axes.flat, PANELS):
        d = data[key]
        values = [d['by_scenario'][g] for g in GROUPS]
        if yfix:
            lo, hi = yfix[0]
            assert lo < min(v.min() for v in values) and max(v.max() for v in values) <= hi, key
        # No mean marker (user, 2026-12-14): every mean lies within 0.1 IQR of its median,
        # so the two symbols overlapped. Means are reported in the table.
        # Whiskers reach the furthest path within 1.5 IQR of the box; circles are paths beyond that.
        # (A min-max whisker version without circles was tried on 2026-12-14; user reverted to this.)
        for v in values:
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            assert abs(v.mean() - med) <= 0.11 * (q3 - q1), key
        boxes = ax.boxplot(values, widths=.48, patch_artist=True, showmeans=False, whis=1.5,
                           medianprops=dict(color=MEDIAN, linewidth=1.1),
                           boxprops=dict(edgecolor=EDGE, linewidth=.75),
                           capprops=dict(color=EDGE, linewidth=.75),
                           whiskerprops=dict(color=EDGE, linewidth=.75),
                           flierprops=dict(marker='o', markeredgecolor=EDGE, markerfacecolor='white',
                                           markersize=2.8, markeredgewidth=.6))
        for item, c in zip(boxes['boxes'], FILL):
            item.set_facecolor(c)
        ax.axhline(d['baseline'], color='#666666', linestyle=':', linewidth=1, zorder=3)
        ax.set_xticks(range(1, 5), XLAB)
        ax.set_xlabel('Demand fluctuation range')
        ax.set_ylabel(ylabel)
        panel_title(ax, title)
        if yfix:
            ax.set_ylim(*yfix[0])
            ax.set_yticks(yfix[1])
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
            ax.margins(y=.11)
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    fig.legend(handles=[
        Line2D([], [], ls=':', color='#666666', label='Zero-shock baseline'),
        Line2D([], [], color=MEDIAN, label='Median'),
        # Same marker as flierprops above (user, 2026-12-14: label the outlier circles).
        Line2D([], [], marker='o', ls='', markeredgecolor=EDGE, markerfacecolor='white',
               markersize=3.4, markeredgewidth=.6, label='Outlier'),
    ], loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(.5, .995))
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ('pdf', 'svg'):
        fig.savefig(OUT / (NAME + '.' + ext))
    fig.savefig(OUT / (NAME + '.png'), dpi=600)
    payload = {k: dict(baseline=v['baseline'], by_scenario={g: x.tolist() for g, x in v['by_scenario'].items()})
               for k, v in data.items()}
    payload['_source'] = str(SUMMARY.relative_to(PROJECT_ROOT))
    (OUT / (NAME + '_data.json')).write_text(json.dumps(payload, indent=1), encoding='utf-8')
    print('saved', OUT / NAME)


if __name__ == '__main__':
    main()
