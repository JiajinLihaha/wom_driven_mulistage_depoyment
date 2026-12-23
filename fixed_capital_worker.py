"""Independent fixed-fleet, myopic pricing trajectories with committed full capsules.

Core imports are lazy. Only this entry point imposes canonical lease renewal;
the ADP optimizer and its frozen research versions are unchanged.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace
import uuid

import numpy as np

from fixed_capital_common import (
    atomic_replace, close, fs_path, read_json, sha256, temporary_path,
    verify_candidate_summary, write_csv, write_json,
    verify_model_profile,
)

ARC_TYPES = ('service', 'rebalance', 'wait', 'charge', 'source', 'sink')
ARC_META_COLUMNS = ('arc_id', 'arc_type_code', 'origin_index0', 'dest_index0',
                    'departure_index0', 'arrival_index0')
_RUNTIME_CACHE = {}


def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def canonical_optimizer_class(base_class):
    """Add lease equalities inside new fixed models, before optimization."""
    class CanonicalFixedOptimizer(base_class):
        def __init__(self, *args, canonical_fleet, **kwargs):
            self.canonical_fleet = int(canonical_fleet)
            super().__init__(*args, **kwargs)

        def _add_financing(self, mdl, total_lease_cost, *, relaxation=False):
            mdl.update()
            renewed = mdl.getVarByName('r_cont')
            new = mdl.getVarByName('r_new')
            if renewed is None or new is None:
                raise RuntimeError('Core lease variables missing; refuse a noncanonical fixed model')
            retained = min(self.prev_fleet, self.canonical_fleet)
            mdl.addConstr(renewed == retained, name='fixed_canonical_renewal')
            mdl.addConstr(new == self.canonical_fleet - retained, name='fixed_canonical_new')
            return super()._add_financing(mdl, total_lease_cost, relaxation=relaxation)

    return CanonicalFixedOptimizer


def load_runtime(expected):
    """Authenticate frozen imports/data and cache the immutable network per process."""
    import config
    from demand import DemandModel
    from funding import FundingAccount
    from load_data import load_data
    from model import StageOptimizer
    from network import TSEN

    if 'wom_feedback_enabled' in expected:
        verify_model_profile(config.wom_model_profile(), expected)

    for name, wanted in expected.get('configuration', {}).items():
        if name in ('ADP_CREDIT_LIMIT', 'ADP_OUTPUT_DIR', 'ADP_FILE_PREFIX'):
            continue  # Explicit candidate/account arguments supply these values.
        actual = getattr(config, name, object())
        if json.loads(json.dumps(actual)) != json.loads(json.dumps(wanted)):
            raise ValueError(f'Frozen configuration mismatch: {name}')
    close(config.P_O, expected['p_o'], 'loaded rival price')
    close(config.LOAN_ANNUAL_INTEREST_RATE,
          expected['financing_profile'].get('loan_annual_interest_rate',
              expected['financing_profile']['loan_period_interest_rate'] * config.LOAN_PERIODS_PER_YEAR),
          'loaded annual rate')
    close(config.LOAN_PERIOD_INTEREST_RATE,
          expected['financing_profile']['loan_period_interest_rate'], 'loaded period rate')
    close(config.GAMMA, expected['financing_profile']['gamma'], 'loaded gamma')
    source_root = Path(config.__file__).resolve().parent
    for name, wanted in expected['source_sha256'].items():
        if sha256(source_root / name) != wanted:
            raise ValueError(f'Frozen source fingerprint mismatch: {name}')
    if sha256(expected['data_file']) != expected['data_sha256']:
        raise ValueError('Frozen data fingerprint mismatch')
    key = (str(source_root), expected['data_sha256'], expected.get('model_variant'))
    if key not in _RUNTIME_CACHE:
        data = load_data(str(fs_path(expected['data_file'])))
        _RUNTIME_CACHE[key] = (data, TSEN(data['tau']))
    data, tsen = _RUNTIME_CACHE[key]
    return SimpleNamespace(config=config, data=data, tsen=tsen,
                           demand_model_factory=DemandModel, account_factory=FundingAccount,
                           optimizer_class=canonical_optimizer_class(StageOptimizer))


def atomic_npz(path, **arrays):
    path = Path(path)
    temporary = temporary_path(path)
    with fs_path(temporary).open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    atomic_replace(temporary, path)


def _validate_finance_prefix(rows, fleet, credit, expected):
    cfg = expected.get('configuration', {})
    days, daily = float(cfg.get('DAYS_PER_STAGE', 90)), float(cfg.get('C_LEASE_BASE', 300))
    discount = float(cfg.get('LEASE_RENEWAL_RATE', .8))
    rate = float(expected['financing_profile']['loan_period_interest_rate'])
    cash, remaining, debt, cumulative_interest, cumulative_profit = 0., float(credit), 0., 0., 0.
    for index, row in enumerate(rows):
        verify_model_profile(row, expected)
        if expected.get('wom_feedback_enabled') is False:
            for key in ('wom_pre', 'wom_o_pre', 'wom_post', 'wom_o_post'):
                close(row[key], 0., 'disabled ' + key)
        renewed = 0 if index == 0 else fleet
        close(row['r_cont'], renewed, 'canonical renewed fleet')
        close(row['r_new'], fleet - renewed, 'canonical new fleet')
        lease = days * daily * (fleet - renewed + discount * renewed)
        close(row['total_lease_cost'], lease, 'canonical lease cost')
        close(row['cash_before'], cash, 'opening cash')
        close(row['remaining_credit_before'], remaining, 'opening credit')
        close(row['outstanding_principal_before'], debt, 'opening debt')
        close(row['budget_before'], cash + remaining, 'upfront budget')
        lease_draw = max(lease - cash, 0.)
        interest = rate * (debt + lease_draw)
        net_profit = float(row['profit_before_interest']) - interest
        operating_draw = max(-(cash + lease_draw + net_profit), 0.)
        total_draw = lease_draw + operating_draw
        if lease_draw > remaining + 1e-3 or total_draw > remaining + 1e-3:
            raise ValueError('Committed quarter exceeds available credit')
        close(row['cash_after_lease'], cash + lease_draw - lease, 'cash after lease')
        close(row['interest_paid'], interest, 'cash interest')
        close(row['current_profit'], net_profit, 'net profit')
        close(row['operating_profit_before_lease'], float(row['profit_before_interest']) + lease, 'operating profit')
        for name, wanted in (('lease_draw', lease_draw), ('operating_draw', operating_draw), ('credit_draw', total_draw)):
            close(row[name], wanted, name)
        cash += total_draw + net_profit
        remaining -= total_draw
        debt += total_draw
        cumulative_interest += interest
        cumulative_profit += net_profit
        for name, wanted in (('cash_after', cash), ('remaining_credit_after', remaining),
                             ('outstanding_principal_after', debt), ('cumulative_credit_draw', debt),
                             ('cumulative_interest_paid', cumulative_interest)):
            close(row[name], wanted, name)
        close(float(row['total_demand']), float(row['total_served']) + float(row['total_unmet']), 'demand identity')
        if index:
            close(row['wom_pre'], rows[index - 1]['wom_post'], 'own WOM continuity')
            close(row['wom_o_pre'], rows[index - 1]['wom_o_post'], 'rival WOM continuity')
        else:
            close(row['wom_pre'], 0., 'initial own WOM')
            close(row['wom_o_pre'], 0., 'initial rival WOM')


def _validate_capsule_arrays(prices, od, arc_ids, flows, meta, shape, fleet, demand, served):
    if (prices.shape != shape or od.shape != shape or not np.isfinite(prices).all()
            or not np.isfinite(od).all() or (od < 0).any()
            or arc_ids.ndim != 1 or not np.issubdtype(arc_ids.dtype, np.integer)
            or flows.shape != arc_ids.shape or not np.isfinite(flows).all() or (flows < -1e-6).any()
            or len(set(arc_ids.tolist())) != len(arc_ids)
            or meta.shape != (len(arc_ids), len(ARC_META_COLUMNS))
            or not np.issubdtype(meta.dtype, np.integer) or not np.isfinite(meta).all()
            or not np.array_equal(meta[:, 0], arc_ids) or (arc_ids < 0).any()
            or ((meta[:, 1] < 0) | (meta[:, 1] >= len(ARC_TYPES))).any()):
        raise ValueError('Committed price/demand/flow capsule is invalid')
    close(od.sum(), demand, 'capsule demand')
    close(flows[meta[:, 1] == 0].sum(), served, 'capsule services')
    close(flows[meta[:, 1] == 4].sum(), fleet, 'capsule initial fleet')
    close(flows[meta[:, 1] == 5].sum(), fleet, 'capsule final fleet')


def load_committed_prefix(candidate_dir, expected, fleet, credit_limit):
    """Pure offline capsule/finance verification; never import a core or solver."""
    directory = Path(candidate_dir)
    rows = []
    n_stages = int(expected.get('n_stages', 12))
    paths = {int(path.stem[1:]): path for path in fs_path(directory).glob('q[0-9][0-9].json')}
    if sorted(paths) != list(range(1, len(paths) + 1)) or len(paths) > n_stages:
        raise ValueError('Committed quarters are not a contiguous valid prefix')
    cfg = expected.get('configuration', {})
    shape = (int(cfg.get('N_REGIONS', 10)), int(cfg.get('N_REGIONS', 10)), int(cfg.get('T_PERIODS', 64)))
    for stage in sorted(paths):
        row = read_json(paths[stage])
        if (row.get('provenance') != expected or int(row.get('stage', -1)) != stage
                or int(row.get('fleet', -1)) != fleet or float(row.get('credit_limit', -1)) != credit_limit):
            raise ValueError('Committed quarter identity/provenance mismatch')
        filename = f'q{stage:02d}.npz'
        if row.get('capsule_file') != filename or not fs_path(directory / filename).is_file():
            raise ValueError('Committed full capsule is missing or outside candidate directory')
        if sha256(directory / filename) != row.get('capsule_sha256'):
            raise ValueError('Committed capsule fingerprint mismatch')
        if (row.get('stage_capsule_file', filename) != filename
                or row.get('stage_capsule_sha256', row['capsule_sha256']) != row['capsule_sha256']):
            raise ValueError('Committed capsule aliases disagree')
        if row.get('arc_table_file'):
            if (row['arc_table_file'] != '../arc_table.json'
                    or sha256(directory.parent / 'arc_table.json') != row.get('arc_table_sha256')):
                raise ValueError('Committed shared arc table fingerprint mismatch')
        attempt_file = row.get('solve_attempt_file')
        if attempt_file:
            if (Path(attempt_file).name != attempt_file
                    or sha256(directory / attempt_file) != row.get('solve_attempt_sha256')):
                raise ValueError('Committed solver attempt fingerprint mismatch')
        with np.load(fs_path(directory / filename), allow_pickle=False) as saved:
            prices, od = saved['prices'], saved['od']
            arc_ids, flows, meta = saved['arc_ids'], saved['flows'], saved['arc_meta']
            _validate_capsule_arrays(prices, od, arc_ids, flows, meta, shape, fleet,
                                     row['total_demand'], row['total_served'])
        rows.append(row)
    _validate_finance_prefix(rows, fleet, credit_limit, expected)
    return rows


def _arc_arrays(tsen):
    arcs = sorted(tsen.arcs, key=lambda arc: arc.id)
    meta = np.asarray([[arc.id, ARC_TYPES.index(arc.arc_type.value), arc.origin, arc.dest,
                        arc.time_start, arc.time_end] for arc in arcs], dtype=np.int64)
    return meta[:, 0].copy(), meta


def _quality(result):
    names = ('status', 'mip_gap', 'mip_gap_basis', 'obj_bound', 'absolute_gap',
             'objective', 'objective_offset', 'solve_time_sec')
    output = {}
    for name in names:
        value = result.get(name)
        if isinstance(value, (int, float, np.number)):
            value = float(value)
            value = value if math.isfinite(value) else None
        output[name] = value
    return output


def _attempt_statistics(directory, rows, expected, fleet, credit):
    attempts = []
    for path in fs_path(directory).glob('attempt_*.json'):
        item = read_json(path)
        if (item.get('provenance') != expected or item.get('fixed_fleet') != fleet
                or item.get('credit_limit') != credit):
            raise ValueError('Solver attempt identity/provenance mismatch')
        attempts.append(item)
    known_files = {path.name for path in fs_path(directory).glob('attempt_*.json')}
    # Backward compatible accounting for an otherwise valid committed capsule.
    legacy = [row for row in rows if not row.get('solve_attempt_file')
              or row['solve_attempt_file'] not in known_files]
    wall = sum(float(item.get('wall_seconds') or 0.) for item in attempts)
    wall += sum(float(row.get('solve_wall_time_sec') or row.get('solve_time_sec') or 0.) for row in legacy)
    gurobi = sum(float((item.get('quality') or {}).get('solve_time_sec') or 0.) for item in attempts)
    gurobi += sum(float(row.get('solve_time_sec') or 0.) for row in legacy)
    pending = sum(item.get('status') == 'started' for item in attempts)
    return {
        'solve_attempt_count': len(attempts) + len(legacy),
        'returned_solver_call_count': sum(item.get('status') in ('returned_result', 'no_result') for item in attempts) + len(legacy),
        'returned_result_attempt_count': sum(item.get('status') == 'returned_result' for item in attempts) + len(legacy),
        'no_result_attempt_count': sum(item.get('status') == 'no_result' for item in attempts),
        'exception_attempt_count': sum(item.get('status') == 'exception' for item in attempts),
        'incomplete_attempt_count': pending,
        'total_solve_time': wall, 'total_solver_wall_time_sec': wall,
        'total_solve_time_basis': 'recorded_StageOptimizer_solve_invocation_wall_time_including_build_and_failed_calls',
        'total_solve_time_is_lower_bound': bool(pending),
        'total_gurobi_runtime_available_sec': gurobi,
        'selected_path_gurobi_runtime_sec': sum(row['solve_time_sec'] or 0. for row in rows),
        'attempt_count_note': 'Started records precede the optimizer invocation; incomplete attempts have unknown solver outcome and duration, never silently count as zero-cost successful solves.',
    }


def _funding_summary_from_prefix(rows, credit, expected):
    """Reconstruct a verified complete cache without importing any core module."""
    finance, cfg = expected['financing_profile'], expected.get('configuration', {})
    draw = sum(row['credit_draw'] for row in rows)
    interest = sum(row['interest_paid'] for row in rows)
    last = rows[-1]
    used = [row for row in rows if row['credit_draw'] > 1e-4]
    peak = max(rows, key=lambda row: row['credit_draw'])
    periods = int(finance.get('loan_periods_per_year', cfg.get('LOAN_PERIODS_PER_YEAR', 4)))
    rate = float(finance['loan_period_interest_rate'])
    version = finance.get('funding_timing_version', cfg.get('FUNDING_TIMING_VERSION', 'lease_upfront_no_interest_v1'))
    return {
        'financing_version': version, 'funding_timing_version': version,
        'annual_interest_rate': rate * periods, 'periods_per_year': periods,
        'loan_period_interest_rate': rate, 'interest_payment_timing': 'quarter_end' if rate else 'none',
        'interest_base': 'opening_principal_plus_lease_draw' if rate else 'none', 'principal_repayment': 'none',
        'credit_revolving': False, 'initial_cash': 0.,
        'credit_limit_total': last['remaining_credit_after'] + last['outstanding_principal_after'],
        'total_draw': draw, 'outstanding_principal': last['outstanding_principal_after'],
        'total_interest': interest, 'usage_rate': draw / credit,
        'max_draw': peak['credit_draw'], 'max_draw_stage': peak['stage'] - 1,
        'first_draw_stage': used[0]['stage'] - 1 if used else None,
        'final_cash': last['cash_after'], 'final_remaining_credit': last['remaining_credit_after'],
    }


def _summary(fleet, credit, directory, expected, rows, account, status, failure=None):
    complete = status == 'completed_feasible'
    demands = sum(row['total_demand'] for row in rows)
    served = sum(row['total_served'] for row in rows)
    result = {
        'fixed_fleet': fleet, 'credit_limit': credit, 'p_o': expected['p_o'],
        'candidate_dir': str(Path(directory).resolve()), 'provenance': expected,
        'financing_profile': expected['financing_profile'], 'status_tag': status,
        'feasible': True if complete else False if status == 'budget_precheck_infeasible' else None,
        'completed_stage_count': len(rows), 'failed_stage': failure.get('stage') if failure else None,
        'failure': failure, 'stage_metrics': rows, 'funding': account.summary(),
        'three_year_profit': sum(row['current_profit'] for row in rows) if complete else None,
        'partial_profit': sum(row['current_profit'] for row in rows),
        'total_profit_before_interest': sum(row['profit_before_interest'] for row in rows),
        'total_interest_paid': sum(row['interest_paid'] for row in rows),
        'total_demand': demands, 'total_served': served, 'total_unmet': sum(row['total_unmet'] for row in rows),
        'weighted_service_rate': served / demands if demands else 0.,
        'mean_service_rate': float(np.mean([row['service_rate'] for row in rows])) if rows else None,
        'mean_mip_gap': float(np.mean([row['mip_gap'] for row in rows if row['mip_gap'] is not None]))
                        if any(row['mip_gap'] is not None for row in rows) else None,
        'final_wom': rows[-1]['wom_post'] if complete else None,
        'final_wom_o': rows[-1]['wom_o_post'] if complete else None,
        'updated_at_utc': timestamp(), 'global_optimum_certified': False,
        'pricing_policy': 'per_quarter_current_profit_without_VF_or_WOM_reward_canonical_renewal',
    }
    from profit_reporting import report_discounted_profit
    if report_discounted_profit(expected):
        gamma = float(expected['financing_profile']['gamma'])
        result['discounted_profit'] = sum(gamma ** i * row['current_profit'] for i, row in enumerate(rows)) if complete else None
    else:
        result['profit_reporting_version'] = 'undiscounted_stage_sum_v1'
    result.update(_attempt_statistics(directory, rows, expected, fleet, credit))
    for key in ('wom_feedback_enabled', 'model_variant'):
        if key in expected:
            result[key] = expected[key]
    return result


def _write_stage_csv(directory, rows):
    write_csv(directory / 'fixed_fleet_stage_metrics.csv',
              [{k: v for k, v in row.items() if k not in ('provenance', 'quality', 'arc_type_codes', 'arc_meta_columns')}
               for row in rows])


def run_candidate(fleet, credit_limit, candidate_dir, expected, resume=False, onprogress=None):
    if isinstance(fleet, bool) or int(fleet) != fleet:
        raise ValueError('Fixed F must be an integer')
    fleet, credit = int(fleet), float(credit_limit)
    if fleet <= 0 or not math.isfinite(credit) or credit <= 0:
        raise ValueError('Fixed F and credit must be positive')
    directory = Path(candidate_dir).resolve()
    fs_path(directory).mkdir(parents=True, exist_ok=True)
    os.environ['IIS_OUTPUT_DIR'] = str(fs_path(directory / 'iis'))
    identity = {'fixed_fleet': fleet, 'credit_limit': credit, 'provenance': expected}
    manifest_path = directory / 'candidate_manifest.json'
    if fs_path(manifest_path).exists():
        if not resume:
            raise FileExistsError('Candidate already exists; explicit resume is required')
        if read_json(manifest_path) != identity:
            raise ValueError('Candidate identity/provenance mismatch')
    else:
        if list(fs_path(directory).glob('q[0-9][0-9].json')):
            raise ValueError('Quarter commits exist without candidate identity')
        write_json(manifest_path, identity)
    rows = load_committed_prefix(directory, expected, fleet, credit)
    if len(rows) == int(expected.get('n_stages', 12)):
        funding = _funding_summary_from_prefix(rows, credit, expected)
        summary = _summary(fleet, credit, directory, expected, rows,
                           SimpleNamespace(summary=lambda: funding), 'completed_feasible')
        verify_candidate_summary(summary, expected, fleet=fleet, credit_limit=credit)
        write_json(directory / 'fixed_fleet_summary.json', summary)
        write_json(directory / 'candidate_state.json', {
            'status_tag': 'completed_feasible', 'fixed_fleet': fleet, 'credit_limit': credit,
            'completed_stage_count': len(rows), 'updated_at_utc': timestamp(), 'cache_restored_without_core_import': True,
        })
        _write_stage_csv(directory, rows)
        if onprogress:
            onprogress(summary)
        return summary
    runtime = load_runtime(expected)
    cfg, tsen = runtime.config, runtime.tsen
    n_stages = int(expected.get('n_stages', cfg.N_STAGES))
    if n_stages != cfg.N_STAGES:
        raise ValueError('Number of frozen stages differs from expected')
    account = runtime.account_factory.new(credit_limit=credit,
        annual_interest_rate=cfg.LOAN_ANNUAL_INTEREST_RATE, periods_per_year=cfg.LOAN_PERIODS_PER_YEAR)
    dm = runtime.demand_model_factory(runtime.data)
    for index, row in enumerate(rows):
        dm.compute_bass_diffusion(index)
        account.settle(row['profit_before_interest'], stage_idx=index, lease_cost=row['total_lease_cost'])
        dm.wom, dm.wom_o = row['wom_post'], row['wom_o_post']
    arc_ids, arc_meta = _arc_arrays(tsen)
    arc_path = directory.parent / 'arc_table.json'
    arc_table = {'columns': ARC_META_COLUMNS, 'type_codes': dict(enumerate(ARC_TYPES)),
                 'data_sha256': expected['data_sha256'], 'arcs': arc_meta.tolist()}
    if fs_path(arc_path).exists():
        if read_json(arc_path) != json.loads(json.dumps(arc_table)):
            raise ValueError('Shared arc table differs from the frozen network')
    else:
        write_json(arc_path, arc_table)
    arc_hash = sha256(arc_path)

    def commit_state(status, failure=None):
        summary = _summary(fleet, credit, directory, expected, rows, account, status, failure)
        if status == 'completed_feasible':
            verify_candidate_summary(summary, expected, fleet=fleet, credit_limit=credit)
        write_json(directory / 'fixed_fleet_summary.json', summary)
        write_json(directory / 'candidate_state.json', {
            'status_tag': status, 'fixed_fleet': fleet, 'credit_limit': credit,
            'completed_stage_count': len(rows), 'updated_at_utc': timestamp(), 'failure': failure,
        })
        if onprogress:
            onprogress(summary)
        return summary

    for index in range(len(rows), n_stages):
        dm.compute_bass_diffusion(index)
        before_wom, before_rival = float(dm.wom), float(dm.wom_o)
        prev_fleet = 0 if index == 0 else fleet
        optimizer = runtime.optimizer_class(tsen=tsen, stage=index,
            initial_budget=account.available_budget, prev_fleet=prev_fleet,
            canonical_fleet=fleet, **account.optimizer_kwargs)
        if not optimizer.is_fleet_budget_feasible(fleet):
            return commit_state('budget_precheck_infeasible', {
                'stage': index + 1, 'reason': 'canonical_lease_exceeds_available_budget',
                'proof_scope': 'lease_unaffordable_given_committed_myopic_prefix',
                'minimum_lease_cost': optimizer.min_lease_cost_for_fleet(fleet),
                'available_budget': account.available_budget,
            })
        write_json(directory / 'candidate_state.json', {
            'status_tag': 'running', 'fixed_fleet': fleet, 'credit_limit': credit,
            'completed_stage_count': len(rows), 'current_stage': index + 1, 'updated_at_utc': timestamp(),
        })
        attempt_path = directory / ('attempt_' + uuid.uuid4().hex[:12] + '.json')
        attempt = {'status': 'started', 'stage': index + 1, 'fixed_fleet': fleet,
                   'credit_limit': credit, 'provenance': expected, 'started_at_utc': timestamp(),
                   'outcome_unknown_if_interrupted': True}
        write_json(attempt_path, attempt)
        started = time.monotonic()
        try:
            result = optimizer.solve(od_upper=dm.UN.copy(), wom=before_wom, wom_o=before_rival,
                                     stage_vf=None, gamma=cfg.GAMMA, fixed_fleet=fleet, wom_marginal_value=0.)
        except BaseException as error:
            attempt.update(status='exception', wall_seconds=time.monotonic() - started,
                           finished_at_utc=timestamp(), error=repr(error), solver_outcome_unknown=True)
            write_json(attempt_path, attempt)
            commit_state('unresolved', {'stage': index + 1, 'reason': 'optimizer_exception',
                'error': repr(error), 'not_a_proof_of_infeasibility': True})
            raise
        elapsed = time.monotonic() - started
        attempt.update(status='no_result' if result is None else 'returned_result', wall_seconds=elapsed,
                       finished_at_utc=timestamp(), quality=_quality(result) if result is not None else None)
        write_json(attempt_path, attempt)
        if result is None:
            return commit_state('unresolved', {'stage': index + 1,
                'reason': 'no_incumbent_or_solver_failure_status_unavailable', 'wall_seconds': elapsed,
                'not_a_proof_of_infeasibility': True})
        renewed, new = (0, fleet) if index == 0 else (fleet, 0)
        if result['r_cont'] != renewed or result['r_new'] != new or result['fleet_size'] != fleet:
            raise ValueError('Canonical fixed fleet composition was not respected')
        lease = float(result['total_lease_cost'])
        close(lease, cfg.DAYS_PER_STAGE * cfg.C_LEASE_BASE * (new + cfg.LEASE_RENEWAL_RATE * renewed), 'lease')
        flows = np.asarray([result['flows'][int(aid)] for aid in arc_ids], dtype=float)
        prices, od = np.asarray(result['prices']), np.asarray(result['od'])
        _validate_capsule_arrays(prices, od, arc_ids, flows, arc_meta, runtime.data['M'].shape,
                                 fleet, np.sum(od), result['total_served'])
        account.settle(float(result['profit_before_interest']), stage_idx=index, lease_cost=lease)
        event = account.draw_log[-1]
        close(result['current_profit'], event.profit, 'optimizer/settlement net profit')
        quality = _quality(result)
        served = float(result['total_served'])
        weighted_price = sum(result['flows'][aid] * result['prices'][tsen.arcs[aid].origin,
            tsen.arcs[aid].dest, tsen.arcs[aid].time_start] for aid in tsen.service_arcs)
        row = {
            'stage': index + 1, 'stage_idx': index, 'fleet': fleet, 'fixed_fleet': fleet,
            'credit_limit': credit, 'provenance': expected, 'r_cont': renewed, 'r_new': new,
            'budget_before': event.cash_before + event.remaining_credit_before,
            'cash_before': event.cash_before, 'remaining_credit_before': event.remaining_credit_before,
            'outstanding_principal_before': event.outstanding_principal_before,
            'profit_before_interest': event.profit_before_interest,
            'operating_profit_before_lease': event.operating_profit_before_lease,
            'current_profit': event.profit, 'total_lease_cost': lease, 'interest_paid': event.interest_paid,
            'lease_draw': event.lease_draw, 'operating_draw': event.operating_draw, 'credit_draw': event.draw,
            'cash_after_lease': event.cash_after_lease, 'cash_after': account.cash,
            'remaining_credit_after': account.remaining_credit, 'outstanding_principal_after': account.outstanding_principal,
            'cumulative_credit_draw': account.total_draw, 'cumulative_interest_paid': account.total_interest,
            'lease_budget_slack': event.cash_before + event.remaining_credit_before - lease,
            'wom_pre': before_wom, 'wom_o_pre': before_rival,
            'wom_post': float(result['wom_post']), 'wom_o_post': float(result['wom_o_post']),
            'total_demand': float(np.sum(result['od'])), 'total_served': served,
            'total_unmet': float(result['total_unmet']),
            'service_rate': served / float(np.sum(result['od'])) if np.sum(result['od']) else 0.,
            'avg_price': float(weighted_price / served) if served else 0.,
            'avg_choice_prob': float(result['avg_choice_prob']), 'quality': quality,
            **{key: float(result[key]) for key in ('kappa', 'comp_demand_total') if key in result},
            **{key: quality[key] for key in ('status', 'mip_gap', 'mip_gap_basis', 'obj_bound',
                'absolute_gap', 'objective_offset', 'solve_time_sec')},
            'proxy_objective': quality['objective'], 'solve_wall_time_sec': elapsed,
            'solve_attempt_file': attempt_path.name, 'solve_attempt_sha256': sha256(attempt_path),
            'capsule_file': f'q{index + 1:02d}.npz', 'arc_meta_columns': ARC_META_COLUMNS,
            'arc_type_codes': dict(enumerate(ARC_TYPES)), 'arc_table_file': '../arc_table.json',
            'arc_table_sha256': arc_hash, 'financing_version': cfg.FUNDING_TIMING_VERSION,
            'loan_annual_interest_rate': cfg.LOAN_ANNUAL_INTEREST_RATE,
        }
        for key in ('wom_feedback_enabled', 'model_variant'):
            if key in expected:
                row[key] = expected[key]
        capsule = directory / row['capsule_file']
        if fs_path(capsule).exists():
            # A crash after NPZ but before JSON left an uncommitted artifact.
            atomic_replace(capsule, capsule.with_name(capsule.name + '.uncommitted.' + uuid.uuid4().hex))
        atomic_npz(capsule, prices=result['prices'], od=result['od'], flows=flows,
                   arc_ids=arc_ids, arc_meta=arc_meta, potential_demand=dm.UN)
        row['capsule_sha256'] = sha256(capsule)
        row['stage_capsule_file'] = row['capsule_file']
        row['stage_capsule_sha256'] = row['capsule_sha256']
        _validate_finance_prefix(rows + [row], fleet, credit, expected)
        write_json(directory / f'q{index + 1:02d}.json', row)
        rows.append(row)
        dm.wom, dm.wom_o = row['wom_post'], row['wom_o_post']
        commit_state('completed_feasible' if len(rows) == n_stages else 'running')
    summary = commit_state('completed_feasible')
    _write_stage_csv(directory, rows)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fleet', type=int, required=True)
    parser.add_argument('--credit-limit', type=float, required=True)
    parser.add_argument('--candidate-dir', type=Path, required=True)
    parser.add_argument('--expected', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    arguments = parser.parse_args()
    result = run_candidate(arguments.fleet, arguments.credit_limit, arguments.candidate_dir,
                           read_json(arguments.expected), resume=arguments.resume)
    print(json.dumps({'status_tag': result['status_tag'], 'candidate_dir': result['candidate_dir']}))
