"""Section 5.5, experiment 2: response to a one-quarter +/-30% demand shock in Q2, Q6 or Q10.

Reads only ParaTestResult/dr100_final_261214/summary (04_quarterly.csv, 03_shock_effects.csv).
Rows: cumulative profit change -> price change -> relative reputation change, all vs the
zero-shock path of the same batch. The final figure uses --layout stage (user choice 2026-12-14).

  python dr_fig_shock_response.py --layout stage   # columns = shock quarter, lines = +/-30%
  python dr_fig_shock_response.py --layout sign    # columns = +/-30%, lines = shock quarter
  python dr_fig_shock_response.py --layout stage --out <folder>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from plot_style import (setup_style, panel_title, read_csv, PROJECT_ROOT, QTICKS,
                        RED, BLUE, LW, MS, MEW)

BATCH = PROJECT_ROOT / 'ParaTestResult' / 'dr100_final_261214'
SUMMARY = BATCH / 'summary'
OUT = Path(__file__).resolve().parent / 'figures' / 'exp_demand'
SHOCK_Q = (2, 6, 10)
GREEN = '#338171'
BAND = '#EFEFEF'
REF = dict(color='#8A8A8A', ls=':', lw=0.85, zorder=1)

# Row order chosen by the user (2026-12-14): profit, then price, then relative reputation.
ROWS = [
    ('cum', 'Cumulative profit', 'Cumulative profit change\n(million CNY)'),
    ('price', 'Price', 'Price change\n(CNY/15 min)'),
    ('wom', 'Relative reputation', 'Relative reputation change'),
]


def load():
    rows = read_csv(SUMMARY / '04_quarterly.csv')
    by = {}
    for r in rows:
        by.setdefault(r['scenario'], {})[int(r['quarter'])] = r
    base = by['base']
    assert sorted(base) == list(range(1, 13))
    effects = {r['scenario']: r for r in read_csv(SUMMARY / '03_shock_effects.csv')}
    data = {}
    for q in SHOCK_Q:
        for sign in 'pm':
            s = 'S%02d%s' % (q, sign)
            d = by[s]
            assert sorted(d) == list(range(1, 13)), s
            f = np.array([float(d[i]['mean_factor']) for i in range(1, 13)])
            expect = np.ones(12); expect[q - 1] = 1.3 if sign == 'p' else 0.7
            assert np.allclose(f, expect), s
            price = np.array([float(d[i]['mean_service_weighted_price']) - float(base[i]['mean_service_weighted_price'])
                              for i in range(1, 13)])
            wom = np.array([float(d[i]['relative_wom_delta']) for i in range(1, 13)])
            wom_check = np.array([float(d[i]['mean_relative_wom']) - float(base[i]['mean_relative_wom'])
                                  for i in range(1, 13)])
            assert np.allclose(wom, wom_check, atol=1e-9), s
            dq = np.array([float(d[i]['profit_delta_yuan']) for i in range(1, 13)]) / 1e6
            cum = np.array([float(d[i]['cumulative_profit_delta_yuan']) for i in range(1, 13)]) / 1e6
            assert np.allclose(np.cumsum(dq), cum, atol=1e-6), s
            # Pre-shock quarters reuse the baseline: every difference is exactly zero.
            assert np.allclose(price[:q - 1], 0) and np.allclose(wom[:q - 1], 0) and np.allclose(cum[:q - 1], 0), s
            e = effects[s]
            assert abs(cum[q - 1] - float(e['direct_delta_yuan']) / 1e6) < 1e-6, s
            assert abs(cum[-1] - float(e['total_delta_yuan']) / 1e6) < 1e-6, s
            assert abs((cum[-1] - cum[q - 1]) - float(e['subsequent_delta_yuan']) / 1e6) < 1e-6, s
            assert abs(wom[-1] - float(e['terminal_relative_wom_delta'])) < 1e-9, s
            svc = np.array([float(d[i]['mean_service_rate']) for i in range(1, 13)])
            data[s] = dict(price=price, wom=wom, cum=cum, profit_q=dq, service_rate=svc,
                           fleet=np.array([float(d[i]['mean_fleet_size']) - float(base[i]['mean_fleet_size'])
                                           for i in range(1, 13)]))
    return data


def style_axis(ax):
    ax.set_xticks(QTICKS)
    ax.set_xlim(0.5, 12.5)
    ax.axhline(0, **REF)


def draw_stage(data):
    """Columns: shock quarter. Each panel compares the +30% and -30% shock."""
    fig, axes = plt.subplots(3, 3, figsize=(7.35, 6.6), sharey='row')
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.075, top=0.905, hspace=0.5, wspace=0.12)
    letters = 'abcdefghi'
    sign_kw = {
        'p': dict(color=RED, ls='-', marker='o', mfc=RED, mec=RED, label='+30% demand shock'),
        'm': dict(color=BLUE, ls='--', marker='s', mfc='white', mec=BLUE, label='−30% demand shock'),
    }
    for r, (key, title, ylabel) in enumerate(ROWS):
        for c, q in enumerate(SHOCK_Q):
            ax = axes[r, c]
            ax.axvspan(q - 0.5, q + 0.5, color=BAND, zorder=0, lw=0)
            style_axis(ax)
            for sign in 'pm':
                ax.plot(range(1, 13), data['S%02d%s' % (q, sign)][key], lw=LW, ms=MS, mew=MEW,
                        zorder=3, **sign_kw[sign])
            panel_title(ax, '(%s) %s, shock in Q%d' % (letters[3 * r + c], title, q))
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 2:
                ax.set_xlabel('Quarter')
        axes[r, 0].margins(y=0.12)
    fig.align_ylabels(axes[:, 0])
    handles = [Line2D([0], [0], lw=LW, ms=MS + 0.6, mew=MEW, **sign_kw[s]) for s in 'pm']
    handles.append(Patch(facecolor=BAND, edgecolor='none', label='Shock quarter'))
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, bbox_to_anchor=(0.55, 0.995))
    return fig


def draw_sign(data):
    """Columns: shock direction. Each panel overlays the Q2, Q6 and Q10 shocks."""
    fig, axes = plt.subplots(3, 2, figsize=(7.35, 6.6), sharey='row')
    fig.subplots_adjust(left=0.115, right=0.985, bottom=0.075, top=0.905, hspace=0.5, wspace=0.1)
    q_kw = {2: dict(color=BLUE, ls='-', marker='o', mfc=BLUE),
            6: dict(color=RED, ls='--', marker='s', mfc='white'),
            10: dict(color=GREEN, ls='-.', marker='^', mfc=GREEN)}
    for r, (key, title, ylabel) in enumerate(ROWS):
        for c, (sign, lab) in enumerate((('p', '+30%'), ('m', '−30%'))):
            ax = axes[r, c]
            style_axis(ax)
            for q in SHOCK_Q:
                kw = q_kw[q]
                ax.plot(range(1, 13), data['S%02d%s' % (q, sign)][key], lw=LW, ms=MS, mew=MEW,
                        mec=kw['color'], zorder=3, label='Shock in Q%d' % q, **kw)
            panel_title(ax, '(%s) %s, %s shock' % ('abcdef'[2 * r + c], title, lab))
            if c == 0:
                ax.set_ylabel(ylabel)
            if r == 2:
                ax.set_xlabel('Quarter')
        axes[r, 0].margins(y=0.12)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False,
               bbox_to_anchor=(0.55, 0.995))
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--layout', choices=('stage', 'sign'), default='stage')
    ap.add_argument('--out', type=Path, default=OUT)
    a = ap.parse_args()
    setup_style()
    data = load()
    fig = (draw_stage if a.layout == 'stage' else draw_sign)(data)
    a.out.mkdir(parents=True, exist_ok=True)
    name = 'fig_shock_response' if a.out == OUT else 'fig_shock_response_' + a.layout
    for ext in ('pdf', 'svg'):
        fig.savefig(a.out / (name + '.' + ext))
    fig.savefig(a.out / (name + '.png'), dpi=600 if a.out == OUT else 200)
    payload = {s: {k: np.round(v, 6).tolist() for k, v in d.items()} for s, d in data.items()}
    payload['_source'] = str(SUMMARY.relative_to(PROJECT_ROOT))
    (a.out / (name + '_data.json')).write_text(json.dumps(payload, indent=1), encoding='utf-8')
    print('saved', a.out / name)


if __name__ == '__main__':
    main()
