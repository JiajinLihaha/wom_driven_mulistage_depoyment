"""Fixed worker full capsules/recovery plus one genuinely tiny canonical MILP."""
import contextlib
import copy
import io
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from funding import FundingAccount
from fixed_capital_common import fs_path, read_json, sha256, verify_candidate_summary, write_json
import fixed_capital_worker as worker


ROOT = Path(__file__).resolve().parents[1]


class FixedCapitalWorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name) / 'F0002'
        self.calls = []
        self.expected = {
            'protocol_version': 'fixed_myopic_canonical_renewal_v1', 'n_stages': 3, 'p_o': 10.,
            'source_sha256': {}, 'data_sha256': 'offline_data_hash',
            'configuration': {'N_REGIONS': 2, 'T_PERIODS': 4, 'N_STAGES': 3,
                              'DAYS_PER_STAGE': 90., 'C_LEASE_BASE': 300., 'LEASE_RENEWAL_RATE': .8},
            'financing_profile': {'loan_period_interest_rate': .0075, 'gamma': .99},
        }

    def runtime(self, return_none=False, nonfinite_prices=False):
        calls = self.calls

        class Optimizer:
            def __init__(self, stage, initial_budget, prev_fleet, canonical_fleet,
                         cash_before, outstanding_principal, loan_period_interest_rate, **kwargs):
                self.stage, self.initial_budget, self.prev_fleet = stage, initial_budget, prev_fleet
                self.fleet, self.cash = canonical_fleet, cash_before
                self.debt, self.rate = outstanding_principal, loan_period_interest_rate

            def min_lease_cost_for_fleet(self, fleet):
                return 27000. * (fleet - min(fleet, self.prev_fleet)) + 21600. * min(fleet, self.prev_fleet)

            def is_fleet_budget_feasible(self, fleet):
                return self.min_lease_cost_for_fleet(fleet) <= self.initial_budget

            def solve(self, od_upper, wom, wom_o, stage_vf, gamma, fixed_fleet, wom_marginal_value):
                calls.append(self.stage)
                if return_none:
                    return None
                if stage_vf is not None or wom_marginal_value:
                    raise AssertionError('Fixed pricing must stay myopic')
                lease = self.min_lease_cost_for_fleet(self.fleet)
                before = 60000. - lease
                interest = self.rate * (self.debt + max(lease - self.cash, 0.))
                prices, od = np.full((2, 2, 4), 8.), np.zeros((2, 2, 4))
                od[0, 1, 0] = 1.
                if nonfinite_prices:
                    prices[0, 1, 0] = np.nan
                return {'r_cont': min(self.fleet, self.prev_fleet),
                        'r_new': self.fleet - min(self.fleet, self.prev_fleet), 'fleet_size': self.fleet,
                        'total_lease_cost': lease, 'profit_before_interest': before,
                        'current_profit': before - interest, 'prices': prices, 'od': od,
                        'flows': {0: 1., 1: float(self.fleet), 2: float(self.fleet)},
                        'total_served': 1., 'total_unmet': 0., 'avg_choice_prob': .5,
                        'wom_post': wom + .1, 'wom_o_post': wom_o + .05,
                        'status': 'OPTIMAL', 'mip_gap': 0., 'mip_gap_basis': 'variable_objective',
                        'obj_bound': before - interest, 'objective': before - interest,
                        'absolute_gap': 0., 'objective_offset': 0., 'solve_time_sec': .01}

        class Demand:
            def __init__(self, data):
                self.wom = self.wom_o = 0.
                self.UN = np.zeros_like(data['M'])

            def compute_bass_diffusion(self, stage):
                self.UN += 1.

        arcs = [SimpleNamespace(id=0, arc_type=SimpleNamespace(value='service'), origin=0, dest=1,
                                time_start=0, time_end=1),
                SimpleNamespace(id=1, arc_type=SimpleNamespace(value='source'), origin=0, dest=0,
                                time_start=-1, time_end=0),
                SimpleNamespace(id=2, arc_type=SimpleNamespace(value='sink'), origin=1, dest=1,
                                time_start=3, time_end=-1)]
        cfg = SimpleNamespace(N_STAGES=3, LOAN_ANNUAL_INTEREST_RATE=.03, LOAN_PERIODS_PER_YEAR=4,
                              DAYS_PER_STAGE=90., C_LEASE_BASE=300., LEASE_RENEWAL_RATE=.8,
                              GAMMA=.99, FUNDING_TIMING_VERSION='lease_upfront_interest_v1')
        return SimpleNamespace(config=cfg, tsen=SimpleNamespace(arcs=arcs, service_arcs=[0]),
                               data={'M': np.ones((2, 2, 4))}, demand_model_factory=Demand,
                               account_factory=FundingAccount, optimizer_class=Optimizer)

    def run_candidate(self, **kwargs):
        with mock.patch.object(worker, 'load_runtime', return_value=self.runtime()):
            return worker.run_candidate(2, 100000., self.directory, self.expected, **kwargs)

    def test_complete_candidate_commits_all_arrays_and_financial_quality(self):
        summary = self.run_candidate()
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertEqual(summary['status_tag'], 'completed_feasible')
        self.assertTrue(verify_candidate_summary(summary, self.expected))
        loaded = worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)
        self.assertEqual(len(loaded), 3)
        self.assertEqual([row['r_cont'] for row in loaded], [0, 2, 2])
        self.assertEqual([row['r_new'] for row in loaded], [2, 0, 0])
        for row in loaded:
            with np.load(fs_path(self.directory / row['capsule_file']), allow_pickle=False) as capsule:
                self.assertEqual(set(capsule.files), {'prices', 'od', 'arc_ids', 'flows', 'arc_meta', 'potential_demand'})
            self.assertEqual(row['stage_capsule_sha256'], sha256(self.directory / row['capsule_file']))
            self.assertEqual(row['quality']['objective'], row['proxy_objective'])
        self.assertTrue(fs_path(self.directory.parent / 'arc_table.json').is_file())

    def test_resume_does_not_resolve_committed_quarter(self):
        def interrupt(summary):
            if summary['completed_stage_count'] == 1:
                raise RuntimeError('offline interruption after durable commit')

        with self.assertRaisesRegex(RuntimeError, 'durable commit'):
            self.run_candidate(onprogress=interrupt)
        first_hash = sha256(self.directory / 'q01.npz')
        summary = self.run_candidate(resume=True)
        self.assertEqual(self.calls, [0, 1, 2])
        self.assertEqual(sha256(self.directory / 'q01.npz'), first_hash)
        self.assertEqual(summary['completed_stage_count'], 3)

    def test_complete_resume_performs_no_solver_call(self):
        self.run_candidate()
        self.calls.clear()
        with mock.patch.object(worker, 'load_runtime', side_effect=AssertionError('No core import for a complete cache')):
            summary = worker.run_candidate(2, 100000., self.directory, self.expected, resume=True)
        self.assertEqual(self.calls, [])
        self.assertEqual(summary['solve_attempt_count'], 3)
        self.assertTrue(read_json(self.directory / 'candidate_state.json')['cache_restored_without_core_import'])

    def test_none_solver_result_is_unresolved_not_proved_infeasible(self):
        with mock.patch.object(worker, 'load_runtime', return_value=self.runtime(return_none=True)):
            summary = worker.run_candidate(2, 100000., self.directory, self.expected)
        self.assertEqual(summary['status_tag'], 'unresolved')
        self.assertIsNone(summary['feasible'])
        self.assertIsNone(summary['three_year_profit'])
        self.assertTrue(summary['failure']['not_a_proof_of_infeasibility'])
        self.assertEqual(summary['solve_attempt_count'], 1)
        self.assertEqual(summary['no_result_attempt_count'], 1)

    def test_failed_call_cost_and_count_survive_a_successful_resume(self):
        runtime = self.runtime(return_none=True)
        original = runtime.optimizer_class.solve
        clock = SimpleNamespace(elapsed=0.)

        def delayed_none(optimizer, *args, **kwargs):
            clock.elapsed += 7.
            return original(optimizer, *args, **kwargs)

        runtime.optimizer_class.solve = delayed_none
        with mock.patch.object(worker, 'load_runtime', return_value=runtime), \
                mock.patch.object(worker.time, 'monotonic', side_effect=lambda: clock.elapsed):
            failed = worker.run_candidate(2, 100000., self.directory, self.expected)
        self.assertEqual(failed['total_solve_time'], 7.)
        self.assertEqual(failed['no_result_attempt_count'], 1)
        complete = self.run_candidate(resume=True)
        self.assertEqual(complete['solve_attempt_count'], 4)
        self.assertEqual(complete['returned_result_attempt_count'], 3)
        self.assertEqual(complete['no_result_attempt_count'], 1)
        self.assertGreaterEqual(complete['total_solve_time'], 7.)
        self.assertFalse(complete['total_solve_time_is_lower_bound'])

    def test_interrupted_attempt_is_counted_without_invented_time_or_outcome(self):
        self.run_candidate()
        write_json(self.directory / 'attempt_interrupted.json', {
            'status': 'started', 'stage': 2, 'fixed_fleet': 2, 'credit_limit': 100000.,
            'provenance': self.expected, 'started_at_utc': worker.timestamp(),
        })
        with mock.patch.object(worker, 'load_runtime', side_effect=AssertionError('No core import for cache')):
            summary = worker.run_candidate(2, 100000., self.directory, self.expected, resume=True)
        self.assertEqual(summary['solve_attempt_count'], 4)
        self.assertEqual(summary['incomplete_attempt_count'], 1)
        self.assertEqual(summary['returned_result_attempt_count'], 3)
        self.assertTrue(summary['total_solve_time_is_lower_bound'])

    def test_optimizer_exception_has_durable_attempt_and_unresolved_summary(self):
        runtime = self.runtime()
        runtime.optimizer_class.solve = mock.Mock(side_effect=RuntimeError('offline optimizer failure'))
        with mock.patch.object(worker, 'load_runtime', return_value=runtime):
            with self.assertRaisesRegex(RuntimeError, 'offline optimizer failure'):
                worker.run_candidate(2, 100000., self.directory, self.expected)
        summary = read_json(self.directory / 'fixed_fleet_summary.json')
        self.assertEqual(summary['status_tag'], 'unresolved')
        self.assertEqual(summary['exception_attempt_count'], 1)
        self.assertEqual(summary['solve_attempt_count'], 1)
        self.assertIsNone(summary['feasible'])

    def test_unaffordable_initial_lease_is_prechecked_without_solver(self):
        with mock.patch.object(worker, 'load_runtime', return_value=self.runtime()):
            summary = worker.run_candidate(4, 100000., self.directory, self.expected)
        self.assertEqual(summary['status_tag'], 'budget_precheck_infeasible')
        self.assertFalse(summary['feasible'])
        self.assertEqual(self.calls, [])
        self.assertEqual(summary['failure']['proof_scope'], 'lease_unaffordable_given_committed_myopic_prefix')

    def test_missing_or_hash_changed_capsule_is_refused(self):
        self.run_candidate()
        path = self.directory / 'q02.npz'
        content = fs_path(path).read_bytes()
        fs_path(path).write_bytes(content + b'changed')
        with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
            worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)
        fs_path(path).unlink()
        with self.assertRaisesRegex(ValueError, 'capsule is missing'):
            worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)

    def test_fingerprinted_nan_capsule_is_still_refused(self):
        self.run_candidate()
        path = self.directory / 'q01.npz'
        with np.load(fs_path(path), allow_pickle=False) as saved:
            arrays = {name: saved[name].copy() for name in saved.files}
        arrays['prices'][0, 1, 0] = np.nan
        worker.atomic_npz(path, **arrays)
        row = read_json(self.directory / 'q01.json')
        row['capsule_sha256'] = row['stage_capsule_sha256'] = sha256(path)
        write_json(self.directory / 'q01.json', row)
        with self.assertRaisesRegex(ValueError, 'capsule is invalid'):
            worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)

    def test_new_nonfinite_result_is_not_committed(self):
        with mock.patch.object(worker, 'load_runtime', return_value=self.runtime(nonfinite_prices=True)):
            with self.assertRaisesRegex(ValueError, 'capsule is invalid'):
                worker.run_candidate(2, 100000., self.directory, self.expected)
        self.assertFalse(fs_path(self.directory / 'q01.json').exists())

    def test_wrong_provenance_or_finance_is_refused_before_resume_solver(self):
        self.run_candidate()
        changed = copy.deepcopy(self.expected)
        changed['protocol_version'] = 'different_fixed_policy'
        with self.assertRaisesRegex(ValueError, 'identity/provenance'):
            worker.load_committed_prefix(self.directory, changed, 2, 100000.)
        row = read_json(self.directory / 'q01.json')
        row['cash_after'] += 1.
        write_json(self.directory / 'q01.json', row)
        with self.assertRaisesRegex(ValueError, 'cash_after mismatch'):
            worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)

    def test_gap_in_committed_quarters_is_refused(self):
        self.run_candidate()
        fs_path(self.directory / 'q02.json').unlink()
        with self.assertRaisesRegex(ValueError, 'contiguous'):
            worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)

    def test_existing_candidate_requires_explicit_resume(self):
        self.run_candidate()
        with self.assertRaises(FileExistsError):
            self.run_candidate()

    @unittest.skipUnless(os.name == 'nt', 'Windows extended-path filesystem check')
    def test_windows_long_candidate_path_commits_and_resumes(self):
        owned_root = Path(self.temporary.name).resolve()
        first = owned_root / ('long_candidate_segment_' + 'a' * 20)
        self.directory = first / ('b' * 48) / ('c' * 48) / ('d' * 48) / 'F0002'
        self.assertGreater(len(str(self.directory.resolve())), 300)

        def cleanup_long_subtree():
            target = first.resolve()
            if not target.is_relative_to(owned_root) or not target.is_relative_to(ROOT.resolve()):
                raise RuntimeError('Long-path test cleanup escaped its owned workspace subtree')
            if fs_path(target).exists():
                shutil.rmtree(fs_path(target))

        # Runs before TemporaryDirectory cleanup, which otherwise traverses an
        # unprefixed Windows path and can misreport the existing long subtree.
        self.addCleanup(cleanup_long_subtree)
        summary = self.run_candidate()
        self.assertEqual(summary['status_tag'], 'completed_feasible')
        self.assertEqual(len(worker.load_committed_prefix(self.directory, self.expected, 2, 100000.)), 3)
        for quarter in range(1, 4):
            self.assertTrue(fs_path(self.directory / f'q{quarter:02d}.json').is_file())
            self.assertTrue(fs_path(self.directory / f'q{quarter:02d}.npz').is_file())
        self.calls.clear()
        with mock.patch.object(worker, 'load_runtime', side_effect=AssertionError('Complete long-path cache imports no core')):
            restored = worker.run_candidate(2, 100000., self.directory, self.expected, resume=True)
        self.assertEqual(restored['status_tag'], 'completed_feasible')
        self.assertEqual(self.calls, [])
        self.assertEqual(restored['solve_attempt_count'], 3)


class CanonicalFixedMicroTests(unittest.TestCase):
    def test_real_tiny_milp_enforces_all_possible_renewals(self):
        import model
        import network

        with mock.patch.object(network, 'N_REGIONS', 2), mock.patch.object(network, 'T_PERIODS', 5), \
                contextlib.redirect_stdout(io.StringIO()):
            tsen = network.TSEN(np.array([[0, 1], [1, 0]]))
            od = np.zeros((2, 2, 5))
            od[0, 1, 0], od[1, 0, 0] = 10., 7.
            optimizer = worker.canonical_optimizer_class(model.StageOptimizer)(
                tsen=tsen, stage=1, initial_budget=1000000., prev_fleet=3, canonical_fleet=3,
                time_limit=5, mip_gap_override=0, cash_before=1000000.,
                outstanding_principal=0., loan_period_interest_rate=.0075)
            result = optimizer.solve(od, fixed_fleet=3, stage_vf=None, wom_marginal_value=0.)
        self.assertIsNotNone(result)
        self.assertEqual(result['r_cont'], 3)
        self.assertEqual(result['r_new'], 0)
        self.assertEqual(result['fleet_size'], 3)
        self.assertAlmostEqual(result['total_lease_cost'], 3 * 90 * 300 * .8)
        self.assertAlmostEqual(result['objective'], result['current_profit'], places=5)
        self.assertEqual(result['mip_gap_basis'], 'variable_objective')


if __name__ == '__main__':
    unittest.main()
