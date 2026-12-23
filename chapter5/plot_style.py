# Shared plotting style and data helpers for Chapter 5 figures.
import csv
import json
import os
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
OUT_ROOT = HERE / 'figures'
EXP_DIRS = {1: '实验1_部署方式与口碑', 3: '实验3_资金限额', 4: '实验4_竞争价格', 5: '实验5_反馈门槛'}

# Current data source (confirmed 2026-12-06): Latest_Result only. New_Result and the
# tables derived from it are from the superseded experimental setting.
LATEST_ROOT = HERE.parent / 'Latest_Result'
PROJECT_ROOT = HERE.parent

_CANDIDATES = [
    os.environ.get('TRC_QUARTERLY_DIR', ''),
    str(HERE.parent / 'outputs' / 'NEW_trc_quarterly_research_data_20261103'),
    str(HERE.parent.parent / 'NEW_trc_quarterly_research_data_20261103'),
]

# Palette sampled from the author's earlier figure.
# Colour = method (multi-stage red, fixed fleet blue); light tint + dashed line + hollow marker = reputation off.
RED, RED_L = '#C44E4E', '#DC958F'
BLUE, BLUE_L = '#346898', '#82A9CA'
INK = '#333333'
AXIS = '#555555'
QTICKS = [1, 3, 5, 7, 9, 12]
LW, MS, MEW = 1.0, 2.3, 0.6  # line width, marker size, marker edge width

SCEN = {
    'ADP_ON': dict(short='M+', label='Multistage fleet, reputation on', color=RED, tcolor=RED, ls='-', marker='o', hollow=False),
    'ADP_OFF': dict(short='M-', label='Multistage fleet, reputation off', color=RED_L, tcolor='#B8625C', ls='--', marker='o', hollow=True),
    'FIX_ON': dict(short='F+', label='Fixed fleet, reputation on', color=BLUE, tcolor=BLUE, ls='-', marker='s', hollow=False),
    'FIX_OFF': dict(short='F-', label='Fixed fleet, reputation off', color=BLUE_L, tcolor='#5A87B0', ls='--', marker='s', hollow=True),
}
ORDER = ['ADP_ON', 'FIX_ON', 'ADP_OFF', 'FIX_OFF']
LEGEND_ORDER = ['ADP_ON', 'ADP_OFF', 'FIX_ON', 'FIX_OFF']
DASHED_FIRST = ['ADP_OFF', 'FIX_OFF', 'ADP_ON', 'FIX_ON']  # draw solid lines on top


def setup_style():
    mpl.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Liberation Serif', 'Times New Roman', 'Nimbus Roman', 'STIXGeneral', 'DejaVu Serif'],
        'mathtext.fontset': 'stix',
        'font.size': 8.5, 'axes.titlesize': 9, 'axes.labelsize': 8.5,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'text.color': INK, 'axes.labelcolor': INK,
        'xtick.color': AXIS, 'ytick.color': AXIS,
        'xtick.labelcolor': INK, 'ytick.labelcolor': INK,
        'axes.edgecolor': AXIS, 'axes.linewidth': 0.8,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True,
        'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'axes.spines.top': True, 'axes.spines.right': True,
        'axes.grid': True, 'axes.grid.axis': 'y',
        'grid.color': '#E6E6E6', 'grid.linewidth': 0.5,
        'axes.axisbelow': True,
        'lines.linewidth': LW, 'lines.markersize': MS,
        'hatch.linewidth': 0.9,
        'figure.dpi': 150, 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'svg.fonttype': 'none',
    })


def line_kw(key):
    c = SCEN[key]
    return dict(color=c['color'], ls=c['ls'], marker=c['marker'],
                mfc='white' if c['hollow'] else c['color'], mec=c['color'],
                lw=LW, ms=MS, mew=MEW)


def legend_handles(mode='factor'):
    # 'factor': method (colour + marker shape) and reputation (solid/filled vs dashed/hollow) as two groups.
    # 'full': one entry per scenario.
    if mode == 'full':
        return [Line2D([0], [0], label=SCEN[k]['label'], **line_kw(k)) for k in LEGEND_ORDER]
    g_on, g_off = '#555555', '#9A9A9A'
    return [
        Line2D([0], [0], color=RED, ls='-', marker='o', mfc=RED, mec=RED, lw=LW, ms=MS, mew=MEW, label='Multistage fleet'),
        Line2D([0], [0], color=BLUE, ls='-', marker='s', mfc=BLUE, mec=BLUE, lw=LW, ms=MS, mew=MEW, label='Fixed fleet'),
        Line2D([0], [0], color=g_on, ls='-', marker='o', mfc=g_on, mec=g_on, lw=LW, ms=MS, mew=MEW, label='Reputation on'),
        Line2D([0], [0], color=g_off, ls='--', marker='o', mfc='white', mec=g_off, lw=LW, ms=MS, mew=MEW, label='Reputation off'),
    ]


def panel_title(ax, text):
    ax.set_title(text, loc='left', pad=6)


def data_root():
    for c in _CANDIDATES:
        if c and Path(c).is_dir():
            return Path(c)
    raise FileNotFoundError('quarterly data folder not found; set TRC_QUARTERLY_DIR')


def load_long(exp, table):
    p = data_root() / EXP_DIRS[exp] / '长表CSV' / (table + '.csv')
    with open(p, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def load_latest(exp, table):
    """Read a table from Latest_Result/experiments_<exp>/tables.

    Amounts in these tables are in CNY (divide by 1e6 for million CNY) and
    service_rate is a 0-1 fraction, unlike the superseded New_Result tables.
    """
    folder = LATEST_ROOT / ('experiments_%d' % exp) / 'tables'
    hits = sorted(p for p in folder.glob('*.csv') if p.stem == table or p.stem.split('_', 1)[-1] == table)
    if not hits:
        raise FileNotFoundError('%s not found in %s' % (table, folder))
    return read_csv(hits[0])


def capsule_paths(exp=1):
    """Per-scenario quarterly matrix capsules, from provenance/selected_policy_sources.json."""
    src = LATEST_ROOT / ('experiments_%d' % exp) / 'provenance' / 'selected_policy_sources.json'
    out = {}
    for s in json.loads(src.read_text(encoding='utf-8'))['scenarios']:
        d = PROJECT_ROOT / s['case_directory']
        folder = d / 'selected_capsules' if (d / 'selected_capsules').is_dir() else d
        files = [folder / ('q%02d.npz' % q) for q in range(1, 13)]
        missing = [p.name for p in files if not p.is_file()]
        assert not missing, '%s: missing %s in %s' % (s['scenario_id'], missing, folder)
        out[s['scenario_id']] = files
    return out


def series(rows, scenario, field, scale=1.0):
    sel = sorted((r for r in rows if r['scenario_id'] == scenario), key=lambda r: int(r['quarter']))
    assert [int(r['quarter']) for r in sel] == list(range(1, 13)), scenario
    return np.array([float(r[field]) for r in sel]) * scale


def save_fig(fig, exp, name):
    out = OUT_ROOT / ('exp%d' % exp)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / (name + '.pdf'))
    fig.savefig(out / (name + '.svg'))
    fig.savefig(out / (name + '.png'), dpi=600)
    return out
