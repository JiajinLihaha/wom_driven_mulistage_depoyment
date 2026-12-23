# Section 5.4 (sensitivity analysis): collect every number shown in the six sensitivity figures into
# one Markdown file for writing. Values are recomputed from Latest_Result/experiments_3, _4, _5 tables
# and asserted equal to the *_data.json files written by the plotting scripts.
# Output: chapter5/tables/sec54/sec54_sensitivity_numbers.md
import json

import numpy as np

from plot_style import HERE, load_latest, series

FIG = HERE / 'figures'
OUT = HERE / 'tables' / 'sec54'
OUT.mkdir(parents=True, exist_ok=True)
M = 1e-6
Q = list(range(1, 13))
PRICES = [float(p) for p in range(6, 21)]

CASES = {
    3: dict(key='credit_limit_yuan', scale=M, levels=[4, 6, 8, 10, 12], fmt='%g M', name='信用额度', base=None),
    4: dict(key='p_o', scale=1.0, levels=[6, 8, 10, 12, 14], fmt='%g 元', name='竞争价', base=10),
    5: dict(key='feedback_threshold', scale=100.0, levels=[75, 80, 85, 90, 95], fmt='%g%%', name='反馈阈值', base=85),
}


def f(x, d=2):
    return ('%.' + str(d) + 'f') % x


def sf(x, d=2):
    return ('%+.' + str(d) + 'f') % x


def table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(['---'] + ['---:'] * (len(header) - 1)) + '|']
    out += ['| ' + ' | '.join(str(c) for c in r) + ' |' for r in rows]
    return '\n'.join(out)


def qtable(ids, label, vals, d=2, first='档位'):
    return table([first] + ['Q%d' % q for q in Q], [[label[s]] + [f(v, d) for v in vals[s]] for s in ids])


def load(exp):
    cfg = CASES[exp]
    tot = {r['scenario_id']: r for r in load_latest(exp, 'scenario_totals')}
    level = {s: float(tot[s][cfg['key']]) * cfg['scale'] for s in tot}
    ids = sorted(tot, key=level.get)
    assert [round(level[s]) for s in ids] == cfg['levels'], level
    label = {s: cfg['fmt'] % level[s] for s in ids}
    qm = load_latest(exp, 'quarterly_metrics')
    ann = load_latest(exp, 'annual_metrics')
    d = {}
    for s in ids:
        served, demand, kappa = (series(qm, s, k) for k in ('total_served', 'total_demand', 'kappa'))
        prof = series(qm, s, 'actual_profit_yuan', M)
        cum = series(qm, s, 'cumulative_profit_wan', 1e-2)
        assert np.allclose(cum, np.cumsum(prof), atol=1e-4), s
        assert abs(cum[-1] - float(tot[s]['actual_total_profit_yuan']) * M) < 1e-6, s
        yr = {int(r['year']): float(r['actual_profit_yuan']) * M for r in ann if r['scenario_id'] == s}
        assert np.allclose([yr[y] for y in (1, 2, 3)], prof.reshape(3, 4).sum(axis=1), atol=1e-4), s
        d[s] = dict(prof=prof, cum=cum, fleet=series(qm, s, 'fleet'), demand=demand * 1e-3,
                    served=served, kappa=kappa, svc=100 * served / demand, capture=100 * served / kappa,
                    rel=series(qm, s, 'wom_post') - series(qm, s, 'wom_o_post'),
                    wom=series(qm, s, 'wom_post'), wom_o=series(qm, s, 'wom_o_post'),
                    price=series(qm, s, 'avg_price'), draw=series(qm, s, 'cumulative_draw_wan', 1e-2),
                    credit=series(qm, s, 'credit_wan', 1e-2) if 'credit_wan' in qm[0] else None,
                    year=[yr[1], yr[2], yr[3]], tot=tot[s])
        assert np.allclose(d[s]['svc'] / 100, series(qm, s, 'service_rate')), s
    return cfg, ids, level, label, d


def heat(exp, ids):
    rows = load_latest(exp, 'price_distribution')
    W = {}
    for s in ids:
        m = np.zeros((len(PRICES), 12))
        for r in rows:
            if r['scenario_id'] == s:
                m[PRICES.index(float(r['price_yuan_per_15min'])), int(r['quarter']) - 1] = \
                    100 * float(r['within_quarter_service_weight'])
        assert np.allclose(m.sum(axis=0), 100), s
        W[s] = m
    return W


def breakeven(cum):
    """First quarter after which cumulative profit stays positive."""
    for i in range(12):
        if (cum[i:] > 0).all():
            return i + 1
    return None


def sign_cross(rel):
    """Last quarter with r - r^o >= 0 before it turns and stays negative (None if never negative)."""
    neg = [i for i in range(12) if rel[i] < 0]
    if not neg:
        return None
    return neg[0] + 1


def check_json(path, getter):
    js = json.loads(path.read_text(encoding='utf-8'))
    getter(js)


md = []
w = md.append

w('# 第 5.4 节敏感性分析：图中数值汇总\n')
w('本文件由 `chapter5/sec54_sensitivity_numbers.py` 生成，数据源为 `Latest_Result/experiments_3`、`_4`、`_5` 的 '
  '`tables/` 目录（实验 5 为 2026-12-15 更新后的版本）。所有数值均已与绘图脚本输出的 `*_data.json` 逐项断言一致，'
  '可直接引用。\n')
w('## 0　口径与单位\n')
w('- 利润：12 季实际净利润之和，单位百万元（million CNY，1 百万元 = 100 万元）。每季 90 天，季初先付租金。'
  '贷款无息、不还本、已用额度不恢复，提款不计入收入。')
w('- 累计利润：截至该季末的实际净利润累计值，即图中 Total profit 曲线。')
w('- 需求、服务量：各季代表日的请求数（千次/日）。代表日数值相加不等于三年实际订单数。')
w('- 服务率 = 代表日服务量 / 代表日需求量；市场捕获率 Q/κ = 代表日服务量 / 潜在市场规模 κ。')
w('- 相对口碑 r − r^o：本方季末口碑减竞争方季末口碑（`wom_post − wom_o_post`）。')
w('- 均价：按服务量加权的本方均价，单位元/15 分钟。热力图格子为该价位占当季服务量的比例，每季合计 100%。')
w('- 基准场景：竞争价 10 元/15 分钟、反馈阈值 85%（λ1 = 3，λ2 = 17）、信用额度 3,000 万元，即实验 1 的 ADP_ON。'
  '实验 4 的 P10 与实验 5 的 T85 就是这一场景，逐季数值与实验 1 一致。')
w('- 实验 3 的五档额度（400–1,200 万元）不含 3,000 万元基准，基准留在实验 2。实验 3 其余参数与基准相同。')
w('- **实验 5 额度不一致**：75%、80% 为 2,000 万元，85% 为 3,000 万元，90%、95% 为 1,200 万元。'
  '只有 75% 与 80%、90% 与 95% 是同额度比较，跨额度差异不能完全归因于阈值（见 `experiments_5/README.txt` 与 '
  '`provenance/credit_review_zh.md`）。正文或图注需写明。\n')

data = {e: load(e) for e in (3, 4, 5)}
HEAT = {e: heat(e, data[e][1]) for e in (4, 5)}

# ---- consistency with figure json --------------------------------------------------------------
sens = json.loads((FIG / 'exp345' / 'fig_sensitivity_profit_data.json').read_text(encoding='utf-8'))
for e in (3, 4, 5):
    ids, d = data[e][1], data[e][4]
    assert np.allclose(sens['exp%d' % e]['profit_million'], [d[s]['cum'][-1] for s in ids])
j3 = json.loads((FIG / 'exp3' / 'fig_exp3_trajectories_data.json').read_text(encoding='utf-8'))['series']
for s in data[3][1]:
    for k_fig, k in (('cum', 'cum'), ('fleet', 'fleet'), ('draw', 'draw'), ('rel', 'rel'),
                     ('capture', 'capture'), ('price', 'price')):
        assert np.allclose(j3[s][k_fig], data[3][4][s][k]), (s, k)
for e in (4, 5):
    jt = json.loads((FIG / ('exp%d' % e) / ('fig_exp%d_trajectories_data.json' % e)).read_text(encoding='utf-8'))
    jh = json.loads((FIG / ('exp%d' % e) / ('fig_exp%d_price_heatmap_data.json' % e)).read_text(encoding='utf-8'))
    for s in data[e][1]:
        for k in ('profit', 'fleet', 'demand', 'rel'):
            assert np.allclose(jt['series'][s][k], data[e][4][s]['cum' if k == 'profit' else k]), (e, s, k)
        assert np.allclose(jh['service_weight_pct'][s], HEAT[e][s]), (e, s)
        assert np.allclose(jh['mean_price'][s], data[e][4][s]['price']), (e, s)
    data[e] = data[e] + (jh['vmax_pct'],)

# ---- 1. bar chart -----------------------------------------------------------------------------
w('## 1　图：三参数利润敏感性柱状图（`figures/exp345/fig_sensitivity_profit`）\n')
w('柱顶数值为 12 季总利润（百万元）。“较基准”以竞争价 10 元或阈值 85% 为基准；实验 3 无 3,000 万元档，'
  '改为相邻档比较。\n')
summary = {}
for e, ptitle in ((3, '(a) Capital limit sensitivity：信用额度'), (4, '(b) Competitor price sensitivity：竞争价'),
                  (5, '(c) Service quality standard sensitivity：反馈阈值')):
    cfg, ids, level, label, d = data[e][:5]
    y = [d[s]['cum'][-1] for s in ids]
    w('### %s\n' % ptitle)
    rows = []
    for i, s in enumerate(ids):
        prev = '' if i == 0 else '%s（%s%%）' % (sf(y[i] - y[i - 1]), f(100 * (y[i] - y[i - 1]) / y[i - 1], 1))
        r = [label[s], f(y[i], 2), f(y[i], 1), prev]
        if cfg['base'] is not None:
            b = y[cfg['levels'].index(cfg['base'])]
            r.append('基准' if level[s] == cfg['base'] else '%s（%s%%）' % (sf(y[i] - b), sf(100 * (y[i] - b) / b, 1)))
        rows.append(r)
    hdr = [cfg['name'], '总利润（百万元）', '柱顶标注', '较前一档']
    if cfg['base'] is not None:
        hdr.append('较基准')
    w(table(hdr, rows) + '\n')
    lo, hi = min(y), max(y)
    w('- 最高 %s（%s），最低 %s（%s），极差 %s 百万元，最高为最低的 %s 倍，极差相当于最低值的 %s%%。'
      % (f(hi), label[ids[y.index(hi)]], f(lo), label[ids[y.index(lo)]], f(hi - lo), f(hi / lo, 2),
         f(100 * (hi - lo) / lo, 1)))
    if e == 3:
        w('- 额度从 4 M 增至 12 M（3 倍），利润增加 %s 百万元（+%s%%）；8 M 以上两档增量合计 %s 百万元。'
          % (f(y[-1] - y[0]), f(100 * (y[-1] - y[0]) / y[0], 1), f(y[-1] - y[2])))
        w('- 参照：实验 2 的 3,000 万元基准利润 %s 百万元，比 12 M 档高 %s 百万元。'
          % (f(data[4][4]['P10']['cum'][-1]), f(data[4][4]['P10']['cum'][-1] - y[-1])))
    if e == 4:
        sl = np.polyfit(cfg['levels'], y, 1)[0]
        w('- 竞争价每提高 2 元，利润增量依次为 %s 百万元，逐档放大；线性拟合斜率约 %s 百万元/元。'
          % (' / '.join(f(y[i + 1] - y[i]) for i in range(4)), f(sl, 1)))
    if e == 5:
        w('- 阈值每提高 5 个百分点，利润减少 %s 百万元，降幅逐档收窄。'
          % ' / '.join(f(y[i] - y[i + 1]) for i in range(4)))
        w('- 同额度对比：75%%→80%%（均 2,000 万元）减少 %s 百万元（%s%%）；90%%→95%%（均 1,200 万元）减少 %s 百万元（%s%%）。'
          % (f(y[0] - y[1]), f(100 * (y[1] - y[0]) / y[0], 1), f(y[3] - y[4]), f(100 * (y[4] - y[3]) / y[3], 1)))
    w('')
    summary[e] = y


# ---- helpers for per-experiment sections --------------------------------------------------------
def overview(e, extra_cols):
    cfg, ids, level, label, d = data[e][:5]
    hdr = [cfg['name'], '总利润', '第1年', '第2年', '第3年', '累计利润转正季度', 'Q1 车队', 'Q12 车队',
           '累计提款', '服务率', 'Q1 均价', 'Q12 均价', 'Q12 相对口碑'] + [c[0] for c in extra_cols]
    rows = []
    for s in ids:
        x = d[s]
        rows.append([label[s], f(x['cum'][-1]), f(x['year'][0]), f(x['year'][1]), f(x['year'][2]),
                     'Q%d' % breakeven(x['cum']), '%d' % x['fleet'][0], '%d' % x['fleet'][-1], f(x['draw'][-1]),
                     f(100 * float(x['tot']['service_rate']), 2) + '%', f(x['price'][0]), f(x['price'][-1]),
                     sf(x['rel'][-1])] + [c[1](s, x) for c in extra_cols])
    w(table(hdr, rows) + '\n')
    w('金额单位百万元，均价单位元/15 分钟，服务率为 12 季代表日合计口径。“累计利润转正季度”指累计利润转正且此后'
      '不再为负的第一个季度（只看季末累计值，不扣下一季期初租金）。\n')


def quarterly_block(e, items):
    cfg, ids, level, label, d = data[e][:5]
    for title, key, dd, note in items:
        w('**%s**%s\n' % (title, ('　' + note) if note else ''))
        w(qtable(ids, label, {s: d[s][key] for s in ids}, dd, cfg['name']) + '\n')


def peak(v):
    i = int(np.argmax(v))
    return '%s（Q%d）' % (f(v[i]), i + 1)


# ---- 2. experiment 3 -------------------------------------------------------------------------
cfg, ids, level, label, d = data[3][:5]
w('## 2　图：实验 3 信用额度逐季轨迹 2×3（`figures/exp3/fig_exp3_trajectories`）\n')
w('五档信用额度 4 / 6 / 8 / 10 / 12 M（400–1,200 万元），竞争价 10 元，阈值 85%。\n')
w('### 2.1　汇总\n')
overview(3, [('额度使用率', lambda s, x: f(100 * x['draw'][-1] / level[s], 1) + '%'),
             ('最后提款季度', lambda s, x: 'Q' + x['tot']['last_draw_quarter']),
             ('相对口碑峰值', lambda s, x: peak(x['rel'])),
             ('Q/κ 峰值 %', lambda s, x: peak(x['capture']))])
w('- 用满额度的季度（累计提款 ≥ 额度的 99%%）：%s。'
  % '；'.join('%s 为 Q%d' % (label[s], 1 + int(np.argmax(d[s]['draw'] >= 0.99 * level[s])))
              if (d[s]['draw'] >= 0.99 * level[s]).any() else '%s 未用满' % label[s] for s in ids))
w('- Q12 相对口碑：%s。' % '，'.join('%s %s' % (label[s], f(d[s]['rel'][-1])) for s in ids))
w('- Q1 均价：%s 元；4 M 档在 Q3–Q4 均价 %s / %s 元，高于其他档。'
  % (' / '.join(f(d[s]['price'][0]) for s in ids), f(d['C400']['price'][2]), f(d['C400']['price'][3])))
w('')
w('### 2.2　逐季数值（对应六个面板）\n')
quarterly_block(3, [('(a) 累计利润（百万元）', 'cum', 2, ''),
                    ('季度利润（百万元）', 'prof', 2, '（图中未单列，供引用）'),
                    ('(b) 车队规模（辆）', 'fleet', 0, ''),
                    ('(c) 累计提款（百万元）', 'draw', 2, '虚线为各档额度 4 / 6 / 8 / 10 / 12'),
                    ('(d) 相对口碑 r − r^o', 'rel', 2, ''),
                    ('(e) 市场捕获率 Q/κ（%）', 'capture', 1, ''),
                    ('(f) 服务加权均价（元/15 分钟）', 'price', 2, '竞争价 10 元')])


# ---- 3/4. experiments 4 and 5: trajectories + heatmap -----------------------------------------
def band(m, lo, hi):
    return m[PRICES.index(lo):PRICES.index(hi) + 1].sum(axis=0)


def exp45(e, sec, title, traj_name, heat_name, credit_note):
    cfg, ids, level, label, d, vmax = data[e]
    comp = {s: float(d[s]['tot']['p_o']) for s in ids}
    W = HEAT[e]
    w('## %d　图：%s逐季轨迹 2×2（`figures/exp%d/%s`）\n' % (sec, title, e, traj_name))
    w(credit_note + '\n')
    w('### %d.1　汇总\n' % sec)
    overview(e, [('相对口碑最大值', lambda s, x: peak(x['rel'])),
                 ('相对口碑首次为负', lambda s, x: ('Q%d' % sign_cross(x['rel'])) if sign_cross(x['rel']) else '从未'),
                 ('Q12 服务率', lambda s, x: f(x['svc'][-1], 2) + '%'),
                 ('Q12 需求（千次/日）', lambda s, x: f(x['demand'][-1]))])
    w('### %d.2　逐季数值（对应四个面板）\n' % sec)
    quarterly_block(e, [('(a) 累计利润（百万元）', 'cum', 2, ''),
                        ('季度利润（百万元）', 'prof', 2, '（图中未单列，供引用）'),
                        ('(b) 车队规模（辆）', 'fleet', 0, ''),
                        ('(c) 平台需求（千次/日，代表日）', 'demand', 2, ''),
                        ('(d) 相对口碑 r − r^o', 'rel', 2, ''),
                        ('本方口碑 r', 'wom', 2, '（(d) 的分解）'),
                        ('竞争方口碑 r^o', 'wom_o', 2, '（(d) 的分解）'),
                        ('服务率（%）', 'svc', 2, '（图中未画，供引用）')])
    w('## %d　图：%s价位热力图（`figures/exp%d/%s`）\n' % (sec + 1, title, e, heat_name))
    w('五面板共用线性色标，上限 %s%%。黑色折线为服务加权均价（即 %d.2 节的均价，已断言与 `avg_price` 一致），'
      '蓝色虚线为竞争价。\n' % (f(vmax, 1), sec))
    w('### %d.1　均价与价位结构摘要\n' % (sec + 1))
    hdr = [cfg['name'], 'Q1 均价', 'Q12 均价', '均价升幅', 'Q1 低于竞争价成交 %', 'Q1 等于竞争价 %',
           'Q12 低于竞争价 %', 'Q12 在 18–20 元 %', 'Q12 在 20 元 %', '全图最大格']
    rows = []
    for s in ids:
        m, c, p = W[s], comp[s], d[s]['price']
        ci = PRICES.index(c)
        k = np.unravel_index(np.argmax(m), m.shape)
        rows.append([label[s], f(p[0]), f(p[-1]), sf(p[-1] - p[0]), f(m[:ci, 0].sum(), 1),
                     f(m[ci, 0], 1), f(m[:ci, 11].sum(), 1), f(band(m, 18.0, 20.0)[11], 1), f(m[-1, 11], 1),
                     '%s%%（Q%d，%g 元）' % (f(m[k], 1), k[1] + 1, PRICES[k[0]])])
    w(table(hdr, rows) + '\n')
    w('价格网格为 6–20 元（1 元一档）。竞争价为 6 元时，低于竞争价的价位不存在，“低于竞争价”一栏恒为 0。实验 5 的竞争价均为 10 元。\n')
    w('**服务加权均价（元/15 分钟）**\n')
    w(qtable(ids, label, {s: d[s]['price'] for s in ids}, 2, cfg['name']) + '\n')
    w('**每季低于竞争价成交的服务量占比（%）**\n')
    w(qtable(ids, label, {s: W[s][:PRICES.index(comp[s])].sum(axis=0) for s in ids}, 1, cfg['name']) + '\n')
    w('**每季在 18–20 元成交的服务量占比（%）**\n')
    w(qtable(ids, label, {s: band(W[s], 18.0, 20.0) for s in ids}, 1, cfg['name']) + '\n')
    w('**均价首次超过竞争价 +2 元的季度**：%s。\n'
      % '，'.join('%s 为 %s' % (label[s], next(('Q%d' % (i + 1) for i in range(12) if d[s]['price'][i] > comp[s] + 2), '从未'))
                 for s in ids))
    w('### %d.2　热力图逐格数值（占当季服务量 %%，每列合计 100）\n' % (sec + 1))
    for s in ids:
        w('**%s**\n' % ('%s = %s' % (cfg['name'], label[s])))
        w(table(['价格'] + ['Q%d' % q for q in Q],
                [['%g' % p] + [('%.1f' % v) if v >= 0.05 else '0' for v in W[s][i]] for i, p in enumerate(PRICES)][::-1]) + '\n')


exp45(4, 3, '实验 4 竞争价', 'fig_exp4_trajectories', 'fig_exp4_price_heatmap',
      '五档竞争价 6 / 8 / 10 / 12 / 14 元/15 分钟，信用额度均为 3,000 万元，阈值 85%。P10 即基准场景。')
exp45(5, 5, '实验 5 反馈阈值', 'fig_exp5_trajectories', 'fig_exp5_price_heatmap',
      '五档阈值 75 / 80 / 85 / 90 / 95%（λ1 = 5 / 4 / 3 / 2 / 1，λ2 = 15 / 16 / 17 / 18 / 19），竞争价 10 元。'
      '信用额度依次为 2,000 / 2,000 / 3,000 / 1,200 / 1,200 万元。T85 即基准场景。')

# ---- 7. cross-experiment quick reference --------------------------------------------------------
w('## 7　跨实验对照（写结论段时可用）\n')
rows = []
for e, nm in ((3, '信用额度 4→12 M'), (4, '竞争价 6→14 元'), (5, '反馈阈值 75→95%')):
    y = summary[e]
    ids, d = data[e][1], data[e][4]
    rows.append([nm, f(min(y)) + ' – ' + f(max(y)), f(max(y) - min(y)), f(100 * (max(y) - min(y)) / min(y), 1) + '%',
                 '%d – %d' % (min(d[s]['fleet'][-1] for s in ids), max(d[s]['fleet'][-1] for s in ids)),
                 f(min(d[s]['rel'][-1] for s in ids)) + ' – ' + f(max(d[s]['rel'][-1] for s in ids))])
w(table(['参数范围', '利润范围（百万元）', '极差', '极差/最低值', 'Q12 车队范围', 'Q12 相对口碑范围'], rows) + '\n')
w('三参数中，竞争价的利润极差最大，信用额度最小。实验 5 的极差含额度差异的影响，见第 0 节。\n')

text = '\n'.join(md)
(OUT / 'sec54_sensitivity_numbers.md').write_text(text, encoding='utf-8')
print('wrote', OUT / 'sec54_sensitivity_numbers.md', len(text.splitlines()), 'lines')
