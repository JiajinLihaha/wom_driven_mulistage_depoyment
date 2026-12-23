"""Mode-bound recovery, selected execution capsules and optional progress I/O."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import network
from adp_trainer import StageRecord
from scripts import run_baseline_budgeted as worker
from test_budgeted_worker_control import fake_engine


PROFILE = {'wom_feedback_enabled': False, 'model_variant': 'wom_feedback_off_v1'}


def bound_manifest():
    return {'model_profile': PROFILE, 'scenario': {'credit_limit': 1000., 'p_o': 10.},
            'configuration': {'N_STAGES': 3}, 'batch_id': 'offline_unique_batch',
            'source_sha256': {'model.py': 'frozen_source'}, 'data_sha256': 'frozen_data',
            'financing': {'funding_timing_version': 'lease_upfront_no_interest_v1',
                          'loan_annual_interest_rate': 0., 'loan_periods_per_year': 4,
                          'loan_period_interest_rate': 0., 'gamma': .99}}


def bound_checkpoint(manifest):
    records = [StageRecord(i, objective=10. + i) for i in range(3)]
    return {**PROFILE, 'experiment_identity': worker.experiment_identity(manifest),
            'credit_limit': 1000., 'p_o': 10., 'n_stages': 3,
            'total_profit': sum(row.objective for row in records), 'stage_records': records,
            'financing': {**manifest['financing'], 'credit_limit': 1000.,
                          'policy_selection_metric': 'stage_profit_sum',
                          'principal_repayment': 'none', 'credit_revolving': False}}


class WomAblationWorkerTests(unittest.TestCase):
    def test_mode_and_frozen_identity_cannot_be_mixed_on_recovery(self):
        manifest = bound_manifest()
        best = bound_checkpoint(manifest)
        worker.verify_model_checkpoint(best, manifest)
        for defect in ('mode', 'missing_mode', 'source', 'credit', 'finance', 'incomplete', 'profit'):
            wrong = copy.deepcopy(best)
            if defect == 'mode':
                wrong.update(wom_feedback_enabled=True, model_variant='wom_feedback_on_v1')
            elif defect == 'missing_mode':
                wrong.pop('wom_feedback_enabled')
            elif defect == 'source':
                wrong['experiment_identity']['source_sha256']['model.py'] = 'another_source'
            elif defect == 'credit':
                wrong['credit_limit'] += 1.
            elif defect == 'finance':
                wrong['financing']['loan_annual_interest_rate'] = .03
            elif defect == 'incomplete':
                wrong['stage_records'].pop()
            else:
                wrong['total_profit'] += 1.
            with self.subTest(defect=defect), self.assertRaises(ValueError):
                worker.verify_model_checkpoint(wrong, manifest)

    def test_profile_requires_boolean_and_matching_variant(self):
        for value in ({'wom_feedback_enabled': 0, 'model_variant': PROFILE['model_variant']},
                      {'wom_feedback_enabled': False, 'model_variant': 'wom_feedback_on_v1'}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                worker.requested_model_profile({'model_profile': value})
        self.assertIsNone(worker.requested_model_profile({}))
        self.assertEqual(worker.requested_model_profile(PROFILE), PROFILE)

    def test_large_execution_arrays_never_enter_scalar_progress_json(self):
        row = StageRecord(0, flows={1: 2.}, prices=np.ones((1, 1, 2)), od=np.zeros((1, 1, 2)),
                          kappa=7., comp_demand_total=3.)
        values = worker.scalar_records([row])[0]
        self.assertNotIn('flows', values)
        self.assertNotIn('prices', values)
        self.assertNotIn('od', values)
        self.assertEqual((values['kappa'], values['comp_demand_total']), (7., 3.))
        json.dumps(values, allow_nan=False)

    def test_selected_flow_capsules_are_exported_without_a_solver(self):
        data = {'tau': np.zeros((1, 1)), 'M': np.zeros((1, 1, 2))}
        with tempfile.TemporaryDirectory() as temporary, patch.object(network, 'N_REGIONS', 1), \
                patch.object(network, 'T_PERIODS', 2), contextlib.redirect_stdout(io.StringIO()):
            with patch('load_data.load_data', return_value=data):
                tsen = network.TSEN(data['tau'])
                records = [StageRecord(i, objective=-10., fleet_size=1, prices=np.full((1, 1, 2), 6.),
                                       od=np.zeros((1, 1, 2)), flows={arc.id: 1. for arc in tsen.arcs}) for i in range(3)]
                trainer = SimpleNamespace(n_stages=3, tsen=tsen,
                    final_policy_selection={'selected_iteration': 1, 'selected_phase': 'train'})
                manifest = {**bound_manifest(), 'save_selected_capsules': True, 'data_file': 'not_opened'}
                with patch('model.StageOptimizer.solve', side_effect=AssertionError('export must not solve')):
                    worker.save_selected_capsules(trainer, records, Path(temporary), manifest)
                index = worker.read_json(Path(temporary)/'selected_capsules/index.json')
                self.assertEqual(index['model_profile'], PROFILE)
                self.assertEqual(index['selected_total_profit'], -30.)
                self.assertEqual(len(index['stages']), 3)
                for entry in index['stages']:
                    path = Path(temporary) / entry['capsule_file']
                    self.assertEqual(worker.digest(path), entry['sha256'])
                    with np.load(path, allow_pickle=False) as saved:
                        self.assertTrue(np.array_equal(saved['prices'], records[entry['stage']].prices))
                        self.assertEqual(saved['flows'].sum(), len(tsen.arcs))
                        self.assertFalse(bool(saved['wom_feedback_enabled']))
                records[0].flows = None
                with self.assertRaisesRegex(ValueError, 'lacks saved vehicle flows'):
                    worker.save_selected_capsules(trainer, records, Path(temporary), manifest)

    def test_progress_permission_error_does_not_cancel_the_model(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = Path(temporary)
            engine = fake_engine(run, 'normal')
            configuration = ModuleType('config')
            configuration.dump_config = lambda *a: None
            data = ModuleType('load_data')
            data.load_data = lambda _: {'tau': [[0]]}
            demand = ModuleType('demand')
            demand.DemandModel = lambda value: value
            net = ModuleType('network')
            net.TSEN = lambda value: value
            manifest = {**bound_manifest(), 'soft_stop_utc': None,
                        'data_file': 'not_opened', 'file_prefix': 'micro'}
            original = worker.write_json
            def writer(path, value):
                if Path(path).name == 'run_state.json' and value.get('phase') != 'finished':
                    raise PermissionError('temporary display-reader sharing violation')
                return original(path, value)
            with patch.object(worker, 'load_engine', return_value=(manifest, engine)), \
                    patch.object(worker, 'write_json', side_effect=writer), \
                    patch.dict(sys.modules, {'adp_trainer': engine, 'config': configuration,
                               'load_data': data, 'demand': demand, 'network': net}), \
                    contextlib.redirect_stdout(io.StringIO()):
                code = worker.worker(SimpleNamespace(run_dir=run))
            self.assertEqual(code, 0)
            state = worker.read_json(run/'run_state.json')
            self.assertEqual(state['status'], 'completed')
            self.assertGreater(state['progress_publication_warning_count'], 0)
            self.assertEqual(state['solve_count'], 7)
            ledger = [json.loads(line) for line in (run/'solve_calls.jsonl').read_text('utf-8').splitlines()]
            self.assertEqual(sum(row['event'] == 'started' for row in ledger), 7)
            self.assertEqual(sum(row['event'] == 'returned_result' for row in ledger), 7)
            self.assertEqual(state['model_profile'], PROFILE)


if __name__ == '__main__':
    unittest.main()
