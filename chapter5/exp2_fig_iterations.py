# Experiment 2, ablation figure: ADP training curves of the two value-function variants with the
# greedy benchmark, on a broken y-axis (greedy profit is far below the two ADP policies).
# Data: Latest_Result/experiments_2/tables/01_scenario_totals.csv and 05_adp_training_iterations.csv.
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_style import BLUE, INK, LW, MEW, MS, RED, load_latest, save_fig, setup_style

M = 1e-6  # CNY -> million CNY
MYOPIC_C = '#DAA520'  # goldenrod yellow: distinct from the red/blue curves and the grey frame
ADP = ('BASE', 'ADP_CURVE')  # draw BASE on top
FLW = 1.7  # a slightly heavier line than the chapter default, so the figure does not read empty
STYLE = {'BASE': dict(color=RED, marker='o', ls='-', hollow=False, label='ADP-Full'),
         'ADP_CURVE': dict(color=BLUE, marker='s', ls='-', hollow=False, label='ADP-Fleet'),
         'GREEDY': dict(color=MYOPIC_C, label='Myopic')}

setup_style()
tot = {r['scenario_id']: r for r in load_latest(2, 'scenario_totals')}
rows = load_latest(2, 'adp_training_iterations')
assert not [r for r in rows if r['scenario_id'] == 'GREEDY'], 'greedy has no training rounds'

greedy = float(tot['GREEDY']['actual_total_profit_yuan']) * M
curves = {}
for s in ADP:
    seq = sorted((r for r in rows if r['scenario_id'] == s), key=lambda r: int(r['iteration']))
    rounds = [int(r['iteration']) for r in seq]
    values = np.array([float(r['actual_total_profit_yuan']) * M for r in seq])
    picked = [int(r['iteration']) for r in seq if r['selected_source'].lower() == 'true']
    assert rounds == list(range(1, len(rounds) + 1)) and len(picked) == 1, s
    assert int(tot[s]['selected_iteration']) == picked[0], s
    # The reported scenario profit is the selected round, and it is the best round.
    assert abs(values[picked[0] - 1] - float(tot[s]['actual_total_profit_yuan']) * M) < 1e-6, s
    assert abs(values.max() - values[picked[0] - 1]) < 1e-6, s
    curves[s] = (np.array(rounds), values, picked[0])

# Broken y-axis: a tall upper panel for the two ADP policies and a short lower panel for greedy.
fig, (top, low) = plt.subplots(2, 1, figsize=(7.0, 4.3), sharex=True,
                               gridspec_kw=dict(height_ratios=[3.2, 1], hspace=0.08))
fig.subplots_adjust(left=0.10, right=0.975, top=0.965, bottom=0.11)
for s in ADP:
    rounds, values, picked = curves[s]
    st = STYLE[s]
    top.plot(rounds, values, color=st['color'], ls=st['ls'], marker=st['marker'], lw=FLW, ms=MS + 0.7,
             mew=MEW, mec=st['color'], mfc=st['color'], zorder=3)

# Greedy has no training rounds, so it is a horizontal benchmark (solid, no markers).
low.axhline(greedy, color=MYOPIC_C, ls='-', lw=FLW, zorder=3)

top.set_ylim(72.5, 90)  # headroom above the top curve (~87.5); ceiling at 90
top.set_yticks([76, 80, 84, 88])  # no tick at the bottom spine, so the break marks stay clear
low.set_ylim(25.2, 26.9)  # tight band so the greedy line sits mid-panel
low.set_yticks([26])
for ax in (top, low):
    ax.set_xlim(0.5, 13.5)
# Hide the spines and ticks on the broken edge; keep the house frame on the other three sides.
top.spines['bottom'].set_visible(False)
top.tick_params(bottom=False, top=True)
low.spines['top'].set_visible(False)
low.tick_params(top=False)
low.set_xticks(range(1, 14))
low.set_xlabel('ADP training round')

# Diagonal break marks (matplotlib's recommended recipe): fixed-size path markers drawn at the
# cut on each panel's broken spine, so the two pairs stay equal-length and parallel.
dk = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=8, ls='none', color=INK, mec=INK,
          mew=1.0, clip_on=False)
top.plot([0, 1], [0, 0], transform=top.transAxes, **dk)
low.plot([0, 1], [1, 1], transform=low.transAxes, **dk)

# Shared y-label: shortened wording, size 10, nudged up a little, centred across both panels.
fig.supylabel('Total profit (million CNY)', fontsize=10, x=0.048, y=0.56)

handles = [Line2D([], [], color=STYLE[s]['color'], ls=STYLE[s]['ls'], marker=STYLE[s]['marker'],
                  lw=FLW, ms=MS + 0.7, mew=MEW, mec=STYLE[s]['color'], mfc=STYLE[s]['color'],
                  label=STYLE[s]['label'])
           for s in ('BASE', 'ADP_CURVE')]
handles.append(Line2D([], [], color=MYOPIC_C, ls='-', lw=FLW, label=STYLE['GREEDY']['label']))
# Legend inside the upper panel, right of centre, where the flat tails leave room.
top.legend(handles=handles, loc='center right', bbox_to_anchor=(0.985, 0.40), frameon=False,
           fontsize=7.8, handlelength=2.2, labelspacing=0.6, borderaxespad=0.0)

out = save_fig(fig, 2, 'fig_ablation_iterations')
audit = {'source': 'Latest_Result/experiments_2', 'greedy_profit_million': greedy,
         'curves': {s: dict(rounds=curves[s][0].tolist(), profit_million=curves[s][1].tolist(),
                            selected_round=curves[s][2]) for s in ADP}}
(out / 'fig_ablation_iterations_data.json').write_text(json.dumps(audit, indent=1), encoding='utf-8')
print('saved to', out)
print('greedy %.2f' % greedy)
for s in ADP:
    r, v, p = curves[s]
    print('%-10s rounds %d | selected r%d = %.2f | min %.2f max %.2f' % (s, len(r), p, v[p - 1], v.min(), v.max()))
