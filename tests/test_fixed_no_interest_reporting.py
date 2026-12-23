"""Current fixed-fleet experiments use no interest and a direct profit sum."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from fixed_capital_common import read_json, verify_candidate_summary
import fixed_capital_worker as worker
from funding import FundingAccount
import run_fixed_capital_experiment as experiment
import run_fixed_fleet as fixed
import search_optimal_fixed_fleet as search


MARKER = 'undiscounted_stage_sum_v1'


class FixedNoInterestReportingTests(unittest.TestCase):
    def test_preparation_rejects_interest_before_creating_a_batch(self):
        config = {'N_STAGES': 12, 'P_O': 10, 'GAMMA': .99,
                  'LOAN_ANNUAL_INTEREST_RATE': .03, 'LOAN_PERIOD_INTEREST_RATE': .0075,
                  'FUNDING_TIMING_VERSION': 'lease_upfront_interest_v1',
                  'PROFIT_REPORTING_VERSION': MARKER}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'not_created'
            with mock.patch.object(experiment, 'capture_config', return_value=config):
                with self.assertRaisesRegex(ValueError, 'zero-interest'):
                    experiment.prepare_batch(output_root=output)
            self.assertFalse(output.exists())

    def test_current_config_rejects_a_nonzero_loan_rate(self):
        import config
        with mock.patch.object(config, 'LOAN_ANNUAL_INTEREST_RATE', .03):
            with self.assertRaises(ValueError):
                config.validate_config()

    def test_price_reference_needs_no_deleted_historical_directory(self):
        import run_po_parallel_experiment as price_experiment
        with tempfile.TemporaryDirectory() as directory:
            with mock.patch.object(price_experiment, 'ROOT', Path(directory)):
                reference = price_experiment.research_reference()
        self.assertFalse(reference['historical_result_dependency'])

    def test_fixed_and_search_profiles_separate_training_gamma_from_profit(self):
        self.assertEqual(fixed.financing_profile(), search.financing_profile())
        profile = fixed.financing_profile()
        self.assertEqual(profile['loan_annual_interest_rate'], 0.)
        self.assertEqual(profile['loan_period_interest_rate'], 0.)
        self.assertEqual(profile['value_function_gamma'], .99)
        self.assertEqual(profile['profit_reporting_version'], MARKER)
        self.assertEqual(profile['selection_metric'], 'stage_profit_sum')

    def test_replay_uses_direct_sum_and_drops_legacy_discount_metric(self):
        source = {'fixed_fleet': 2, 'p_o': search.P_O, 'credit_limit': 100.,
                  'feasible': True, 'discounted_profit': -987.,
                  'stage_metrics': [
                      {'stage': 1, 'current_profit': -50., 'total_lease_cost': 60.},
                      {'stage': 2, 'current_profit': 10., 'total_lease_cost': 20.}]}
        original = copy.deepcopy(source)
        replay = search.replay_funding(source, 100.)
        self.assertEqual(source, original)
        self.assertEqual(replay['three_year_profit'], -40.)
        self.assertEqual(replay['total_interest_paid'], 0.)
        self.assertEqual(replay['funding']['total_draw'], 70.)
        self.assertEqual(replay['profit_reporting_version'], MARKER)
        self.assertNotIn('discounted_profit', replay)

    def trajectory(self):
        expected = {'n_stages': 3, 'p_o': 10., 'profit_reporting_version': MARKER,
                    'configuration': {'PROFIT_REPORTING_VERSION': MARKER},
                    'financing_profile': {'loan_period_interest_rate': 0., 'gamma': .99}}
        account = FundingAccount.new(100., annual_interest_rate=0., periods_per_year=4)
        rows = []
        for stage, (profit, lease) in enumerate([(-50., 60.), (10., 20.), (30., 20.)]):
            account.settle(profit, stage_idx=stage, lease_cost=lease)
            event = account.draw_log[-1]
            rows.append({'stage': stage + 1, 'fleet': 2,
                         'budget_before': event.cash_before + event.remaining_credit_before,
                         'cash_before': event.cash_before, 'remaining_credit_before': event.remaining_credit_before,
                         'outstanding_principal_before': event.outstanding_principal_before,
                         'total_lease_cost': lease, 'lease_draw': event.lease_draw,
                         'cash_after_lease': event.cash_after_lease,
                         'profit_before_interest': profit, 'interest_paid': event.interest_paid,
                         'current_profit': event.profit, 'operating_profit_before_lease': event.operating_profit_before_lease,
                         'operating_draw': event.operating_draw, 'credit_draw': event.draw,
                         'cash_after': account.cash, 'remaining_credit_after': account.remaining_credit,
                         'outstanding_principal_after': account.outstanding_principal,
                         'wom_pre': float(stage), 'wom_post': float(stage + 1),
                         'wom_o_pre': float(stage), 'wom_o_post': float(stage + 1),
                         'total_demand': 1., 'total_served': 1., 'total_unmet': 0.,
                         'service_rate': 1., 'mip_gap': 0., 'solve_time_sec': 0.})
        return expected, account, rows

    def test_worker_and_summary_verification_need_no_discounted_metric(self):
        expected, account, rows = self.trajectory()
        with tempfile.TemporaryDirectory() as directory:
            summary = worker._summary(2, 100., directory, expected, rows, account, 'completed_feasible')
        self.assertEqual(summary['three_year_profit'], -10.)
        self.assertEqual(summary['total_interest_paid'], 0.)
        self.assertNotIn('discounted_profit', summary)
        self.assertTrue(verify_candidate_summary(summary, expected))
        changed = copy.deepcopy(summary)
        changed['three_year_profit'] += 1.
        with self.assertRaisesRegex(ValueError, 'total profit'):
            verify_candidate_summary(changed, expected)
        changed = copy.deepcopy(summary)
        changed['discounted_profit'] = -9.
        with self.assertRaisesRegex(ValueError, 'must not contain'):
            verify_candidate_summary(changed, expected)

    def test_search_publishes_only_stage_sum_for_new_experiment(self):
        expected, _, _ = self.trajectory()
        manifest = {'expected': expected, 'scenario': {'name': 'capital_test', 'credit_limit': 100.,
                    'initial_upper_bound': 3}, 'coarse_step': 50, 'near_fraction': .02}
        rows = [{'fixed_fleet': 2, 'status_tag': 'completed_feasible', 'feasible': True,
                 'three_year_profit': -10., 'candidate_dir': 'F0002'}]
        with tempfile.TemporaryDirectory() as directory:
            result = experiment.publish_search(Path(directory), manifest, rows, {}, 'completed', 0.)
            header = (Path(directory) / 'search_scan.csv').read_text(encoding='utf-8-sig').splitlines()[0]
        self.assertEqual(result['best_profit'], -10.)
        self.assertNotIn('best_discounted_profit', result)
        self.assertNotIn('discounted_profit', header)

    def test_new_batch_preparation_does_not_require_old_interest_sources(self):
        config = {'N_STAGES': 12, 'P_O': 10, 'GAMMA': .99,
                  'LOAN_ANNUAL_INTEREST_RATE': 0., 'LOAN_PERIOD_INTEREST_RATE': 0.,
                  'LOAN_PERIODS_PER_YEAR': 4, 'FUNDING_TIMING_VERSION': 'lease_upfront_no_interest_v1',
                  'PROFIT_REPORTING_VERSION': MARKER, 'DAYS_PER_STAGE': 90, 'C_LEASE_BASE': 300}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in experiment.CORE_FILES + experiment.CONTROL_FILES:
                (root / name).write_text('# Offline source fixture\n', encoding='utf-8')
            (root / 'data').mkdir()
            (root / 'data/real_data.npz').write_bytes((experiment.ROOT / 'data/real_data.npz').read_bytes())
            (root / 'scripts').mkdir()
            for name in ('analyze_fixed_capital_experiment.py', 'analyze_fixed_capital_single.py'):
                (root / 'scripts' / name).write_text('# Offline analysis fixture\n', encoding='utf-8')
            python = root / 'python.exe'
            python.write_bytes(b'Not executed')
            with mock.patch.multiple(experiment, ROOT=root, PYTHON=python, OUTPUT_ROOT=root / 'output'), \
                 mock.patch.object(experiment, 'capture_config', return_value=config), \
                 mock.patch.object(experiment, 'adp_sources', side_effect=AssertionError('Old 3% ADP is not a same-model reference')), \
                 mock.patch.object(experiment, 'fixed_reference', side_effect=AssertionError('Old fixed search is not a same-model reference')):
                batch, plan = experiment.prepare_batch()
            self.assertEqual(plan['adp_sources'], [])
            self.assertIsNone(plan['reference_fixed_batch'])
            self.assertFalse(plan['same_capital_comparison_ready'])
            self.assertIn('profit_reporting.py', plan['source_sha256'])
            saved = read_json(Path(plan['scenarios'][0]['run_directory']) / 'run_manifest.json')
            self.assertEqual(saved['expected']['profit_reporting_version'], MARKER)
            self.assertEqual(saved['expected']['financing_profile']['loan_period_interest_rate'], 0.)
            self.assertEqual(plan['profit_reporting_version'], MARKER)
            self.assertTrue(batch.is_relative_to(root / 'output'))


if __name__ == '__main__':
    unittest.main()
