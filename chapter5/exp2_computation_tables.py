# Experiment 2, computation tables, rebuilt from the current baseline run (reputation-on BASE,
# selected iteration 6 = the experiment-1 ADP_ON run). Two tables:
#   Table X  stage-wise model-size increment and MILP solution times
#   Table Y  breakdown of offline ADP training effort
# The uploaded versions were built on 2026-12-01 from the superseded wa261017 run.
import csv
import json
import re
from pathlib import Path

import numpy as np

from plot_style import HERE, LATEST_ROOT, PROJECT_ROOT, capsule_paths, load_latest, series

# Frozen model dimensions (reconstructed from the frozen code, Gurobi presolve-free):
# SP has 12303 + 30|Omega| variables, so each omega cell adds 30.
VARS_PER_OMEGA, BASE_VARS = 30, 12303


def run_dir(scenario='ADP_ON'):
    src = LATEST_ROOT / 'experiments_1' / 'provenance' / 'selected_policy_sources.json'
    entry = next(s for s in json.loads(src.read_text(encoding='utf-8'))['scenarios']
                 if s['scenario_id'] == scenario)
    return PROJECT_ROOT / entry['case_directory']


def omega_per_quarter():
    """|Omega_s|: origin-destination-departure cells with a feasible service arc and
    potential demand strictly above 0.5 (paper Eq. 14), one count per quarter."""
    counts = []
    for p in capsule_paths(1)['ADP_ON']:
        z = np.load(p)
        meta, pot = z['arc_meta'], z['potential_demand']
        svc = meta[meta[:, 1] == 0]
        counts.append(int((pot[svc[:, 2], svc[:, 3], svc[:, 4]] > 0.5).sum()))
    return counts


def pwl_segments(path):
    """Segment count of each stage's fleet-value curve in the selected policy.
    The selected policy uses a single curve per nonterminal quarter, so the added
    continuous-variable count equals the segment count; Q12 carries no curve."""
    txt = path.read_text(encoding='utf-8')
    out = {}
    for m in re.finditer(r'=== 阶段 (\d+) Family VFA ===(.*?)(?=(=== 阶段|\Z))', txt, re.S):
        segs = [int(x) for x in re.findall(r'段数:\s*(\d+)', m.group(2))]
        out[int(m.group(1))] = segs
    return out


def phase_accounting(scenario='ADP_ON'):
    """MILP counts and wall/solver time per training phase, from solve_calls.jsonl.
    The 13 train_iter* phases are merged into one forward-pass group."""
    rows = [json.loads(l) for l in (run_dir(scenario) / 'solve_calls.jsonl').open(encoding='utf-8')]

    def group(ph):
        return 'training_forward' if ph.startswith('train_iter') else ph

    acc = {}
    for r in rows:
        g = group(r['phase'])
        a = acc.setdefault(g, dict(milp=0, skip=0, wall=0.0, gurobi=0.0))
        if r['event'] == 'returned_result':
            a['milp'] += 1
            a['wall'] += r.get('wall_seconds') or 0.0
            a['gurobi'] += (r.get('quality') or {}).get('solve_time_sec', 0.0) or 0.0
        elif r['event'] == 'no_result':
            a['skip'] += 1
            a['wall'] += r.get('wall_seconds') or 0.0
    return acc


# ------------------------------------------------------------------ Table X
qm = load_latest(2, 'quarterly_metrics')
sp = series(qm, 'GREEDY', 'solve_time_sec')      # greedy initial trajectory (no continuation value)
adp = series(qm, 'BASE', 'solve_time_sec')       # selected ADP policy (iteration 6)
omega = np.array(omega_per_quarter())
sp_total_vars = VARS_PER_OMEGA * omega + BASE_VARS

segs = pwl_segments(run_dir() / 'adp_value_functions_final.txt')
added = np.array([segs[s][0] if s in segs else 0 for s in range(12)])  # Q12 (stage 11) has no curve
var_inc = 100.0 * added / sp_total_vars

tableX = HERE / 'tables' / 'exp2'
tableX.mkdir(parents=True, exist_ok=True)
rowsX = []
for i in range(12):
    rowsX.append(dict(stage='Q%d' % (i + 1), added=int(added[i]), var_inc=var_inc[i],
                      sp_total_vars=int(sp_total_vars[i]), sp=sp[i], adp=adp[i]))
meanX = dict(added=added.mean(), var_inc=var_inc.mean(), sp=sp.mean(), adp=adp.mean())
# Sums match the published per-forward-pass solver time.
assert abs(sp.sum() - 80.338) < 0.01 and abs(adp.sum() - 126.959) < 0.01

NOTES_X = ('*Notes.* Added PWL vars counts the continuous segment variables introduced by the value '
           'function approximation; no binary or general integer variables are added. Var. increase (%) '
           'is measured against the presolve-free variable count of $[\\mathrm{SP}_s]$. SP time and ADP '
           'time are the Gurobi runtimes (6 threads, solved to optimality) of stage $s$ along the greedy '
           'initial trajectory and the selected ADP policy, respectively. Q12 carries no continuation '
           'value, so it adds no variables.')

md = ['*Table X. Stage-wise model size increment and MILP solution times.*', '',
      '| Stage | Added PWL vars | Var. increase (%) | SP time (s) | ADP time (s) |',
      '|---|---:|---:|---:|---:|']
for r in rowsX:
    md.append('| %s | %d | %.3f | %.2f | %.2f |' % (r['stage'], r['added'], r['var_inc'], r['sp'], r['adp']))
md.append('| **Mean** | **%.1f** | **%.3f** | **%.2f** | **%.2f** |'
          % (meanX['added'], meanX['var_inc'], meanX['sp'], meanX['adp']))
md += ['', NOTES_X]
(tableX / 'table_single_stage_computational_performance.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
with (tableX / 'table_single_stage_computational_performance.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['stage', 'added_pwl_vars', 'var_increase_percent', 'sp_total_vars', 'sp_time_s', 'adp_time_s'])
    for r in rowsX:
        w.writerow([r['stage'], r['added'], '%.6f' % r['var_inc'], r['sp_total_vars'], '%.6f' % r['sp'], '%.6f' % r['adp']])
    w.writerow(['Mean', '%.4f' % meanX['added'], '%.6f' % meanX['var_inc'], '', '%.6f' % meanX['sp'], '%.6f' % meanX['adp']])
print('\n'.join(md))
print()


# ------------------------------------------------------------------ Table Y
acc = phase_accounting('ADP_ON')
# Training excludes the final re-evaluation (final_eval_candidate): it scores the chosen
# policy, it is not part of building it. Rows follow the training pipeline in order.
PHASES = [('greedy_init', 'Initial greedy trajectory'),
          ('training_forward', 'Forward passes'),
          ('bootstrap_A', 'Calibration A (greedy rollouts)'),
          ('bootstrap_B', 'Calibration B (value-function rollouts)'),
          ('local_refresh', 'Local updates')]
total_milp = sum(acc[k]['milp'] for k, _ in PHASES)
total_wall = sum(acc[k]['wall'] for k, _ in PHASES)

rowsY = []
for key, label in PHASES:
    a = acc[key]
    rowsY.append(dict(phase=label, calls=a['milp'],
                      milp_share=100.0 * a['milp'] / total_milp,
                      minutes=a['wall'] / 60.0,
                      time_share=100.0 * a['wall'] / total_wall))
assert abs(sum(r['milp_share'] for r in rowsY) - 100.0) < 1e-6
assert abs(sum(r['time_share'] for r in rowsY) - 100.0) < 1e-6

NOTES_Y = ('*Notes.* Shares are relative to %s MILP solves and %.2f min (%.2f h) of total training '
           'time, and exclude the final re-evaluation that scores the selected policy. Computation time '
           'is wall-clock time covering model construction, solving and solution extraction. The two '
           'calibration phases bootstrap every fleet-value curve by rollout, first from the greedy '
           'policy and then from the value-function policy.'
           % ('{:,}'.format(total_milp), total_wall / 60.0, total_wall / 3600.0))

md = ['*Table Y. Breakdown of offline ADP training effort in the baseline scenario.*', '',
      '| Training phase | Model | Calls | MILP share (%) | Computation time (min) | Time share (%) |',
      '|---|---|---:|---:|---:|---:|']
for r in rowsY:
    md.append('| %s | MILP | %s | %.2f | %.2f | %.2f |'
              % (r['phase'], '{:,}'.format(r['calls']), r['milp_share'], r['minutes'], r['time_share']))
md += ['', NOTES_Y]
(tableX / 'table_adp_training_effort.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
with (tableX / 'table_adp_training_effort.csv').open('w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['training_phase', 'model', 'calls', 'milp_share_percent', 'computation_time_min', 'time_share_percent'])
    for r in rowsY:
        w.writerow([r['phase'], 'MILP', r['calls'], '%.6f' % r['milp_share'], '%.6f' % r['minutes'], '%.6f' % r['time_share']])
    w.writerow(['Total', 'MILP', total_milp, '100', '%.6f' % (total_wall / 60.0), '100'])
(tableX / 'exp2_computation_tables.json').write_text(json.dumps(
    {'source': str(run_dir().relative_to(PROJECT_ROOT)).replace('\\', '/'),
     'table_x': {'rows': rowsX, 'mean': meanX, 'sp_sum_s': sp.sum(), 'adp_sum_s': adp.sum()},
     'table_y': {'rows': rowsY, 'total_milp': total_milp, 'total_minutes': total_wall / 60.0}},
    indent=1, default=float), encoding='utf-8')
print('\n'.join(md))
print('\nsaved to', tableX)


