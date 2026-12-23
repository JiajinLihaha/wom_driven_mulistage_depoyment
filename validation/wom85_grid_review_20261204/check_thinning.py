"""Replay A-only candidate thinning on old G5 targets. No model solves or training."""
from bisect import bisect_right
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent
G5 = HERE.parents[1] / 'ParaTestResult' / 'vfs261203' / 'g5'


def projected(points, values):
    # Weighted pool-adjacent-violators on secant slopes; blocks carry their total rise and width.
    blocks = []
    for lo, hi in zip(points, points[1:]):
        blocks.append((lo, hi, values[hi] - values[lo]))
        while len(blocks) > 1:
            a, b = blocks[-2:]
            if a[2] / (a[1]-a[0]) >= b[2] / (b[1]-b[0]):
                break
            blocks[-2:] = [(a[0], b[1], a[2]+b[2])]
    knots = [points[0]] + [x[1] for x in blocks]
    slopes = [dy / (hi-lo) for lo, hi, dy in blocks]
    levels = [values[points[0]]]
    for lo, hi, dy in blocks:
        levels.append(levels[-1] + dy)
    def evaluate(n):
        i = min(max(bisect_right(knots, n)-1, 0), len(slopes)-1)
        return levels[i] + (n-knots[i]) * slopes[i]
    return evaluate


def main():
    cfg = json.loads((G5/'run_manifest.json').read_text(encoding='utf-8'))['configuration']
    assert (cfg['LAMBDA_1'],cfg['LAMBDA_2']) == (5,15)
    raw = json.loads((G5/'run_stage_records.json').read_text(encoding='utf-8'))
    greedy = next(r['stage_records'] for r in raw['forwards'] if r['phase_label']=='greedy_init')
    groups = defaultdict(dict)
    with (G5/'adp_rollout_all_stages.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['round']=='A':
                groups[int(row['stage_idx'])][int(row['candidate_fleet'])] = float(row['vf_continuation_value'])
    calls = {}
    for line in (G5/'solve_calls.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        if row['phase']=='bootstrap_A':
            calls.setdefault(row['call_id'],{}).update(row)
    group_cost = defaultdict(lambda: [0,0.0])
    for _,call in sorted(calls.items()):
        if call.get('fixed_fleet') is not None:
            key=(int(call['stage']), int(call['fixed_fleet']))
        group_cost[key][0] += 1
        group_cost[key][1] += call['wall_seconds']
    logged={}
    current=None
    for line in (G5/'run_stdout.log').read_text(encoding='utf-8-sig').splitlines():
        match=re.search(r'\[RolloutVF\] 阶段(\d+):.*候选网格=', line)
        if match:
            current=int(match[1])
        match=re.search(r'投影边际=(\[[^\]]+\])', line)
        if match and current is not None and current not in logged:
            logged[current]=json.loads(match[1])
    by_stage=[]
    for s in range(cfg['N_STAGES']-1):
        v=groups[s]
        full=sorted(v)
        ref=int(greedy[s]['fleet_size'])
        prev=int(greedy[s-1]['fleet_size']) if s else 0
        budget=greedy[s]['budget']
        if s:
            step=cfg['ROLLOUT_STAGE_STEPS'][s]
            cap=max(ref,cfg['ROLLOUT_STAGE_MAX_FLEET'][s])
            original={ref,*range(0,cap+1,step)}
        else:
            original=set(cfg['ROLLOUT_STAGE0_FLEET_POINTS'])
        def rent(f):
            return cfg['DAYS_PER_STAGE']*cfg['C_LEASE_BASE']*(min(f,prev)*cfg['LEASE_RENEWAL_RATE']+max(f-prev,0))
        affordable=sorted(f for f in original if f<=cfg['HARD_MAX_FLEET'] and rent(f)<=budget+cfg['FLOOR_EPSILON'])
        if not s:
            subset=set(affordable)
        else:
            subset={f for f in affordable if f%(2*step)==0}
            subset.update([affordable[0],affordable[-1],min(f for f in affordable if f>0)])
            neighborhood=sorted(f for f in affordable if f!=ref)
            subset.update(x for x in (
                ref if ref in affordable else None,max((f for f in neighborhood if f<ref),default=None),
                min((f for f in neighborhood if f>ref),default=None)) if x is not None)
        chosen=sorted(subset.intersection(full))
        assert chosen[0]==full[0] and chosen[-1]==full[-1]
        kept_fit, full_fit=projected(chosen,v),projected(full,v)
        secants=[(full_fit(b)-full_fit(a))/(b-a) for a,b in zip(full,full[1:])]
        assert len(secants)==len(logged[s]) and all(math.isclose(a,b,abs_tol=1e-6,rel_tol=1e-9)
                                                    for a,b in zip(secants,logged[s]))
        skipped=sorted(set(full)-set(chosen))
        assert all(group_cost[s,f][0]==cfg['N_STAGES']-s for f in full)
        old_hours_saved=sum(group_cost[s,f][1] for f in skipped)/3600
        gaps=[(abs(kept_fit(n)-full_fit(n)),n) for n in full]
        max_gap,where=max(gaps)
        max_slope_gap=max(abs((kept_fit(b)-kept_fit(a)-full_fit(b)+full_fit(a))/(b-a)) for a,b in zip(full,full[1:]))
        by_stage.append(dict(quarter=s+1,full=len(full),kept=len(chosen),greedy_ref=ref,
                             kept_fleets=chosen,skipped_fleets=skipped,old_call_hours_of_skipped_successes=old_hours_saved,
                             max_projected_value_change_yuan=max_gap,fleet_at_max_gap=where,
                             max_projected_secant_change_yuan_per_car=max_slope_gap))
    out=dict(scope='G5 before regional day balance, 75% threshold. A only; B and local sampling unchanged. No new solve.',
             rule='Q1 unchanged. For Q2-Q11 retain affordable extremes, smallest positive point, greedy reference and its nearest affordable original point on each side; keep other regular candidates at even multiples of the original step. Current-quarter rent screen only. No outcomes or future forward fleets used for point selection.',
             metric='Same successful historical residual targets, compared after width-weighted concavity projection on sample grids, before mapping onto optimizer breakpoints. Differences are not realized profit or an error bound. Cost is sum of archived call wall times on dropped successful paths, not prospective elapsed time.',
             full_A=sum(r['full'] for r in by_stage),kept_A=sum(r['kept'] for r in by_stage),
             saved_quarter_calls=sum((r['full']-r['kept'])*(13-r['quarter']) for r in by_stage),
             original_projected_slopes_verified_quarters=len(by_stage),
             archived_call_hours_dropped=sum(r['old_call_hours_of_skipped_successes'] for r in by_stage),
             by_quarter=by_stage)
    (HERE/'A_thinning_replay.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for k in ('full_A','kept_A','saved_quarter_calls','archived_call_hours_dropped'):
        print(k,out[k])
    print(sorted(((r['max_projected_value_change_yuan'],r['quarter']) for r in by_stage),reverse=True)[:4])


if __name__=='__main__':
    main()
